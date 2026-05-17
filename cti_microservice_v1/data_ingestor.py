import json
import logging
import os
import glob
from typing import List, Dict, Any

# LangChain Imports
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Import configurations
from config import Config

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("Data_Ingestor")


class DataIngestor:
    """
    Enterprise-grade dual-source ingestor for the CCTI RAG Pipeline.
    Ingests Global STIX 2.1 Threat Intel AND Local AI-Curated Recommendations.
    """

    def __init__(self):
        logger.info("Initializing Unified Data Ingestor module...")
        
        # 1. Initialize the Embedding Model
        logger.info(f"Loading Embedding Model: {Config.EMBEDDING_MODEL_NAME}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cuda' if self._check_cuda() else 'cpu'}
        )
        
        # 2. Initialize ChromaDB Connection
        logger.info(f"Connecting to ChromaDB at: {Config.CHROMA_PERSIST_DIR}")
        self.vector_store = Chroma(
            collection_name=Config.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=Config.CHROMA_PERSIST_DIR
        )
        
        # 3. Initialize Text Splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    @staticmethod
    def _check_cuda() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Flattens metadata to prevent ChromaDB insertion crashes."""
        sanitized = {}
        for key, value in metadata.items():
            if value is None:
                sanitized[key] = "None"
            elif isinstance(value, list):
                sanitized[key] = ", ".join([str(v) for v in value])
            elif isinstance(value, dict):
                sanitized[key] = json.dumps(value)
            else:
                sanitized[key] = value
        return sanitized

    def _ingest_documents(self, raw_docs: List[Document], source_name: str):
        """Helper to chunk and insert documents into ChromaDB."""
        if not raw_docs:
            logger.warning(f"No documents found for {source_name}. Skipping.")
            return

        logger.info(f"Chunking {len(raw_docs)} documents from {source_name}...")
        chunked_docs = self.text_splitter.split_documents(raw_docs)
        
        logger.info(f"Inserting {len(chunked_docs)} chunks into ChromaDB...")
        batch_size = 100
        for i in range(0, len(chunked_docs), batch_size):
            batch = chunked_docs[i : i + batch_size]
            self.vector_store.add_documents(documents=batch)
        
        logger.info(f"[+] Successfully ingested {source_name}.")

    # ==========================================
    # SOURCE 1: STIX 2.1 THREAT INTELLIGENCE
    # ==========================================
    def process_stix_bundle(self, filepath: str):
        """Reads the global STIX 2.1 JSON file."""
        logger.info(f"--- Processing STIX Intel: {filepath} ---")
        if not os.path.exists(filepath):
            logger.error(f"STIX file not found: {filepath}")
            return
            
        with open(filepath, 'r', encoding='utf-8') as f:
            bundle = json.load(f)

        raw_documents = []
        for obj in bundle.get("objects", []):
            obj_type = obj.get("type")
            if obj_type not in ["indicator", "vulnerability"]:
                continue

            name = obj.get("name", "Unnamed Threat")
            desc = obj.get("description", "No description provided.")
            
            metadata = {
                "source_type": "global_stix",
                "stix_id": obj.get("id", "Unknown"),
                "threat_type": obj_type
            }

            if obj_type == "indicator":
                labels = obj.get("labels", [])
                content = f"GLOBAL THREAT (IoC)\nName: {name}\nDescription: {desc}\nPattern: {obj.get('pattern', 'N/A')}\nTargeted Technologies: {', '.join(labels)}"
                metadata["labels"] = labels
            else:
                content = f"GLOBAL VULNERABILITY\nCVE: {name}\nDescription: {desc}"

            raw_documents.append(Document(page_content=content, metadata=self._sanitize_metadata(metadata)))

        self._ingest_documents(raw_documents, "STIX Bundle")

    # ==========================================
    # SOURCE 2: AI-CURATED RECOMMENDATIONS
    # ==========================================
    def process_recommendations(self, folder_path: str):
        """Crawls the recommendations folder and ingests organization-specific advice."""
        logger.info(f"--- Processing AI Recommendations from: {folder_path} ---")
        if not os.path.exists(folder_path):
            logger.error(f"Recommendations folder not found: {folder_path}")
            return

        search_pattern = os.path.join(folder_path, "recommendations_*.json")
        rec_files = glob.glob(search_pattern)
        
        raw_documents = []
        for filepath in rec_files:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            org_id = data.get("org_id", "Unknown-ORG")
            
            for rank, rec in enumerate(data.get("recommendations", []), start=1):
                title = rec.get("title", "Unknown Threat")
                summary = rec.get("entities", {}).get("summary", "")
                llm_reasoning = rec.get("llm_explanation", "No AI reasoning provided.")
                score = rec.get("score", 0)
                
                content = (
                    f"ORGANIZATION SPECIFIC ADVICE FOR: {org_id}\n"
                    f"Threat Rank: #{rank}\n"
                    f"Threat Title: {title}\n"
                    f"Relevance Score: {score}\n"
                    f"Technical Summary: {summary}\n"
                    f"AI Reasoning: {llm_reasoning}"
                )
                
                metadata = {
                    "source_type": "curated_recommendation",
                    "org_id": org_id,
                    "relevance_score": float(score),
                    "severity": rec.get("severity", "unknown")
                }
                
                raw_documents.append(Document(page_content=content, metadata=self._sanitize_metadata(metadata)))

        self._ingest_documents(raw_documents, f"{len(rec_files)} Recommendation Profiles")

    def finish(self):
        """Forces ChromaDB to write to disk."""
        self.vector_store.persist()
        logger.info("====== INGESTION PIPELINE COMPLETE ======")


if __name__ == "__main__":
    import os
    
    # 1. Dynamically get the folder where this script lives
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # 2. Dynamically build paths relative to the script's location
    # This goes up one level (..) and into the cti_rag_microservice folder
    PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
    STIX_FILE = os.path.join(BASE_DIR, "curated_threats_stix3.json")
    RECOMMENDATIONS_DIR = os.path.join(PROJECT_ROOT, "data", "recommendations")
    
    # Run the unified ingestion workflow
    try:
        ingestor = DataIngestor()
        
        # 1. Ingest Global STIX Intel
        ingestor.process_stix_bundle(STIX_FILE)
        
        # 2. Ingest Local AI Recommendations
        ingestor.process_recommendations(RECOMMENDATIONS_DIR)
        
        # 3. Save to disk
        ingestor.finish()
        
    except Exception as err:
        logger.error(f"Failed to execute data_ingestor.py: {err}", exc_info=True)
