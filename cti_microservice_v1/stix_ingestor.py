import json
import logging
import os
from typing import List, Dict, Any, Optional

# LangChain Imports
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Import configurations
from config import Config

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("STIX_Ingestor")


class STIXIngestor:
    """
    Enterprise-grade ingestor for processing STIX 2.1 Threat Intelligence Bundles.
    Transforms raw JSON into vectorized LangChain Documents with sanitized metadata.
    """

    def __init__(self):
        logger.info("Initializing STIX Ingestor module...")
        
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
        
        # 3. Initialize Text Splitter (Protects the LLM token limits)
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
        """
        CRITICAL: ChromaDB only accepts strings, integers, and floats in metadata.
        Nested dictionaries or lists will cause fatal crashes. This method flattens them.
        """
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

    def parse_stix_bundle(self, filepath: str) -> List[Document]:
        """
        Reads the STIX 2.1 JSON file and extracts intelligence into LangChain Documents.
        """
        logger.info(f"Parsing STIX 2.1 payload from {filepath}...")
        
        if not os.path.exists(filepath):
            logger.error(f"File not found: {filepath}")
            raise FileNotFoundError(f"Cannot locate STIX bundle at {filepath}")

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                bundle = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to decode JSON payload: {e}")
            raise

        objects = bundle.get("objects", [])
        if not objects:
            logger.warning("STIX bundle contains no objects.")
            return []

        raw_documents = []
        
        for obj in objects:
            obj_type = obj.get("type")
            if obj_type not in ["indicator", "vulnerability"]:
                continue # Skip identities, relationships, etc. for this specific context

            # Base properties
            stix_id = obj.get("id", "Unknown-ID")
            name = obj.get("name", "Unnamed Threat")
            description = obj.get("description", "No description provided.")
            created = obj.get("created", "Unknown Date")
            
            page_content = ""
            metadata = {
                "stix_id": stix_id,
                "type": obj_type,
                "created_date": created,
                "source": "CTI_Pipeline"
            }

            # Handle Indicators (Malware, IPs, Phishing)
            if obj_type == "indicator":
                pattern = obj.get("pattern", "N/A")
                labels = obj.get("labels", [])
                
                page_content = (
                    f"THREAT TYPE: Indicator of Compromise (IoC).\n"
                    f"NAME: {name}\n"
                    f"DESCRIPTION: {description}\n"
                    f"TECHNICAL PATTERN: {pattern}\n"
                    f"TARGETS / LABELS: {', '.join(labels)}\n"
                    f"DETECTED ON: {created}"
                )
                
                metadata["indicator_pattern"] = pattern
                metadata["threat_labels"] = labels # Will be sanitized to a string

            # Handle Vulnerabilities (CVEs)
            elif obj_type == "vulnerability":
                page_content = (
                    f"THREAT TYPE: Software Vulnerability.\n"
                    f"CVE ID: {name}\n"
                    f"DESCRIPTION: {description}\n"
                    f"STATUS: Exploited in the wild.\n"
                    f"DISCOVERED ON: {created}"
                )
                
                metadata["cve_id"] = name

            # Sanitize metadata before creating Document
            clean_metadata = self._sanitize_metadata(metadata)
            
            # Create LangChain Document
            doc = Document(page_content=page_content, metadata=clean_metadata)
            raw_documents.append(doc)

        logger.info(f"Successfully extracted {len(raw_documents)} raw threat objects.")
        return raw_documents

    def ingest(self, filepath: str) -> None:
        """
        Main pipeline function: Loads, chunks, embeds, and stores the threat data.
        """
        try:
            # 1. Parse raw documents
            raw_docs = self.parse_stix_bundle(filepath)
            
            if not raw_docs:
                logger.warning("No valid documents found to ingest. Aborting.")
                return

            # 2. Chunk documents (Handles massive threat reports gracefully)
            logger.info("Chunking documents to protect LLM context windows...")
            chunked_docs = self.text_splitter.split_documents(raw_docs)
            logger.info(f"Created {len(chunked_docs)} embedded chunks from {len(raw_docs)} original documents.")

            # 3. Insert into Vector Database
            logger.info("Generating embeddings and persisting to ChromaDB...")
            
            # Add documents in batches of 100 to prevent SQLite limits
            batch_size = 100
            for i in range(0, len(chunked_docs), batch_size):
                batch = chunked_docs[i : i + batch_size]
                self.vector_store.add_documents(documents=batch)
                logger.info(f" -> Processed batch {i // batch_size + 1}/{(len(chunked_docs) - 1) // batch_size + 1}")

            # Note: Langchain's Chroma integration persists automatically in recent versions 
            # if persist_directory is set, but calling persist() manually ensures safety.
            self.vector_store.persist()
            logger.info("[+] INGESTION COMPLETE. Database is ready for queries.")

        except Exception as e:
            logger.error(f"Critical failure during ingestion pipeline: {e}", exc_info=True)


if __name__ == "__main__":
    # Define the path to your main pipeline's STIX output
    target_stix_file = "curated_threats_stix2.json"
    
    # Run the ingestion workflow
    try:
        ingestor = STIXIngestor()
        ingestor.ingest(target_stix_file)
    except Exception as err:
        print(f"Failed to execute stix_ingestor.py: {err}")