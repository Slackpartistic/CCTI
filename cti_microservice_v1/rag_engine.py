import logging
import torch
from typing import Dict, Any, List

# LangChain components
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# HuggingFace Transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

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
    Core RAG orchestrator for Cyber Threat Intelligence.
    Combines ChromaDB vector retrieval with a local HuggingFace LLM to answer SOC analyst queries.
    """

    def __init__(self):
        logger.info("Initializing Threat Intelligence RAG Engine...")
        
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
            chain_type="stuff", # "Stuff" jams all retrieved docs into the prompt context
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt}
        )
        logger.info("[+] RAG Engine Boot Sequence Complete.")

    def _get_device(self) -> int:
        """Returns 0 for GPU (CUDA) or -1 for CPU."""
        if torch.cuda.is_available():
            return 0
        return -1

    def _initialize_retriever(self):
        """Connects to the local ChromaDB and sets up the semantic retriever."""
        logger.info(f"Connecting to Vector Store at {Config.CHROMA_PERSIST_DIR}...")
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name=Config.EMBEDDING_MODEL_NAME,
                model_kwargs={'device': 'cuda' if self.device == 0 else 'cpu'}
            )
            
            vector_store = Chroma(
                collection_name=Config.COLLECTION_NAME,
                embedding_function=embeddings,
                persist_directory=Config.CHROMA_PERSIST_DIR
            )
            
            # Retrieve the top 'K' most mathematically similar STIX objects
            return vector_store.as_retriever(search_kwargs={"k": Config.RETRIEVER_K})
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB retriever: {e}")
            raise

    def _initialize_llm(self):
        """Loads the HuggingFace model and wraps it in a LangChain pipeline."""
        logger.info(f"Loading Generative LLM: {Config.LLM_MODEL_ID}...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(Config.LLM_MODEL_ID)
            model = AutoModelForSeq2SeqLM.from_pretrained(Config.LLM_MODEL_ID)
            
            # Configure pipeline specifically for factual QA (low temperature, strict limits)
            hf_pipeline = pipeline(
                "text2text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=300,
                temperature=0.1,         # Strict deterministic output to prevent hallucinations
                repetition_penalty=1.2,  # Prevent the model from repeating the same STIX IDs
                device=self.device
            )
            
            return HuggingFacePipeline(pipeline=hf_pipeline)
        except Exception as e:
            logger.error(f"Failed to load HuggingFace LLM: {e}")
            raise

    def _build_prompt_template(self) -> PromptTemplate:
        """Constructs the strict system prompt to govern the LLM's behavior."""
        # The prompt is heavily engineered to prevent hallucination in security contexts.
        template = """
        You are an elite Level 3 SOC Analyst AI assistant. 
        Your task is to answer the user's threat intelligence query using ONLY the provided STIX Context.
        
        RULES:
        1. Base your answer strictly on the provided Context. Do NOT use outside knowledge.
        2. Be concise, professional, and highlight specific IoCs (IPs, Hashes) or CVEs if they are present.
        3. Write your answer as a complete, human-readable sentence. Do NOT just list keywords or repeat labels.

        --- STIX THREAT CONTEXT ---
        {context}
        ---------------------------

        ANALYST QUERY: {question}

        SUMMARY RESPONSE:
        """

        return PromptTemplate(template=template, input_variables=["context", "question"])

    def query(self, user_query: str) -> Dict[str, Any]:
        """
        Executes the RAG pipeline for a given user query.
        Returns the generated answer and the exact STIX source documents used to generate it.
        """
        logger.info(f"Executing RAG Query: '{user_query}'")
        
        try:
            # Invoke the LangChain pipeline
            response = self.qa_chain.invoke({"query": user_query})
            
            # Extract the generative answer
            answer = response.get('result', '').strip()
            
            # Extract and format the source documents for transparency/auditing
            source_docs = response.get('source_documents', [])
            formatted_sources = []
            
            for doc in source_docs:
                formatted_sources.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata
                })
                
            logger.info(f"Query successful. Retrieved {len(formatted_sources)} supporting documents.")
            
            return {
                "status": "success",
                "answer": answer,
                "sources": formatted_sources
            }
            
        except Exception as e:
            logger.error(f"Error during RAG query execution: {e}", exc_info=True)
            return {
                "status": "error",
                "answer": "An internal error occurred while processing the threat intelligence query.",
                "sources": []
            }


if __name__ == "__main__":
    # --- Local Testing Block ---
    # This block allows you to test the engine directly from the terminal 
    # without needing the FastAPI server running.
    
    print("\n" + "="*50)
    print("Testing ThreatIntelRAG Engine...")
    print("="*50)
    
    try:
        rag = ThreatIntelRAG()
        
        # Define a mock query based on the tech stack you built in the main pipeline
        test_query = "What active threats are targeting our Ubuntu Linux infrastructure?"
        
        print(f"\n[QUERY]: {test_query}\n")
        result = rag.query(test_query)
        
        print(f"[ANSWER]: {result['answer']}\n")
        print("[SOURCES CITED]:")
        for i, source in enumerate(result['sources']):
            print(f"  --- Source {i+1} ---")
            print(f"  Type: {source['metadata'].get('type', 'Unknown')}")
            print(f"  ID: {source['metadata'].get('stix_id', 'N/A')}")
            print(f"  Content snippet: {source['content'][:150]}...\n")
            
    except Exception as err:
        print(f"\n[!] Test Failed: {err}")