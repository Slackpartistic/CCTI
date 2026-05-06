import logging
import torch
import os
from typing import Dict, Any, List

# LangChain components
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Import centralized configuration
from config import Config

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("RAG_Engine")


class ThreatIntelRAG:
    """
    Advanced RAG orchestrator for CCTI.
    Bypasses simsimd conflicts and optimizes inference speed for local hardware.
    """

    def __init__(self):
        logger.info("Initializing Stable Threat Intelligence RAG Engine...")
        
        # 1. Determine Hardware Acceleration
        self.device = self._get_device()
        logger.info(f"Using compute device: {self.device}")

        # 2. Initialize Vector Database & Retriever
        self.retriever = self._initialize_retriever()

        # 3. Initialize Generative LLM
        self.llm = self._initialize_llm()

        # 4. Construct the SOC Analyst Prompt Template
        self.prompt = self._build_prompt_template()

        # 5. Build the LangChain Orchestrator
        logger.info("Constructing LangChain RetrievalQA Pipeline...")
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff", 
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt}
        )
        logger.info("[+] RAG Engine Boot Sequence Complete.")

    def _get_device(self) -> str:
        """Optimized for MacBook Air (MPS) or CPU."""
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _initialize_retriever(self):
        """Connects to ChromaDB using standard similarity to avoid simsimd bugs."""
        logger.info(f"Connecting to Vector Store at {Config.CHROMA_PERSIST_DIR}...")
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name=Config.EMBEDDING_MODEL_NAME,
                model_kwargs={'device': self.device}
            )
            
            vector_store = Chroma(
                collection_name=Config.COLLECTION_NAME,
                embedding_function=embeddings,
                persist_directory=Config.CHROMA_PERSIST_DIR
            )
            
            # Use 'similarity' search instead of 'mmr' to bypass DistancesTensor errors.
            # Reduced k to 3 to decrease token pressure on the 14B model.
            return vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 3}
            )
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB retriever: {e}")
            raise

    def _initialize_llm(self):
        model_name = "deepseek-r1:14b"
        logger.info(f"Loading Generative LLM: {model_name}...")
        try:
            return Ollama(
                model=model_name,
                temperature=0.1,
                timeout=300  
            )
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            raise

    def _build_prompt_template(self) -> PromptTemplate:
        """Advanced prompt for dual-source intelligence and clarifying questions."""
        template = """
        You are an elite Level 3 SOC Analyst AI assistant. 
        Your task is to answer the user's threat intelligence query using ONLY the provided Context.
        
        The context contains two types of data:
        1. GLOBAL THREATS: STIX 2.1 data containing general IoCs and CVEs.
        2. ORGANIZATION SPECIFIC ADVICE: AI-curated recommendations for specific Org IDs (e.g., ORG-EN-001).

        RULES:
        - If the user asks about a specific organization, prioritize the "ORGANIZATION SPECIFIC ADVICE".
        - [CRITICAL] If the query is broad (e.g., "What are the threats?") and the context contains data for multiple organizations, provide a high-level summary and then EXPLICITLY ASK the user for their Organization ID or Industry.
        - Do not hallucinate. If the answer is not in the context, state that clearly.

        --- THREAT CONTEXT ---
        {context}
        ---------------------------

        ANALYST QUERY: {question}

        SUMMARY RESPONSE:
        """
        return PromptTemplate(template=template, input_variables=["context", "question"])

    def query(self, user_query: str) -> Dict[str, Any]:
        """Executes the RAG pipeline and labels sources for the UI."""
        logger.info(f"Executing RAG Query: '{user_query}'")
        try:
            response = self.qa_chain.invoke({"query": user_query})
            answer = response.get('result', '').strip()
            
            source_docs = response.get('source_documents', [])
            formatted_sources = []
            
            for doc in source_docs:
                meta = doc.metadata
                s_type = meta.get("source_type", "unknown")
                
                if s_type == "curated_recommendation":
                    label = f"[AI ADVICE] Org: {meta.get('org_id')} | Score: {meta.get('relevance_score')}"
                else:
                    label = f"[GLOBAL STIX] {meta.get('threat_type', 'Indicator')}"

                formatted_sources.append({
                    "label": label,
                    "content": doc.page_content,
                    "metadata": meta
                })
                
            return {
                "status": "success",
                "answer": answer,
                "sources": formatted_sources
            }
            
        except Exception as e:
            logger.error(f"Error during RAG query execution: {e}")
            return {
                "status": "error",
                "answer": f"System Error: Connection to LLM timed out or failed. {e}",
                "sources": []
            }

if __name__ == "__main__":
    print("\n" + "="*60)
    print(" CCTI SOC Assistant (Stable RAG Mode)")
    print("="*60)
    
    try:
        rag = ThreatIntelRAG()
        test_q = "tell me about electranet"
        print(f"\n[QUERY]: {test_q}\n")
        result = rag.query(test_q)
        print(f"[AI Assistant]:\n{result['answer']}\n")
    except Exception as err:
        print(f"\n[!] Initialization Failed: {err}")