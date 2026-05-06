import os

class Config:
    # --- Vector Database Settings ---
    # Directory where ChromaDB will save the SQLite files locally
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./vector_store")
    
    # The name of the "table" storing the threat intelligence
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "soc_threat_intel")
    
    # --- Embedding Model Settings ---
    # The Hugging Face model used to convert STIX text into vector math
    EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    
    # --- LLM (Generative AI) Settings ---
    # The model used to read the retrieved data and write the final human-readable answer
    # Using flan-t5-large for better reasoning capabilities in a 15-hour scope
    LLM_MODEL_ID = os.getenv("LLM_MODEL_ID", "google/flan-t5-large")

    OLLAMA_MODEL = "deepseek-r1:14b"  # Change to "deepseek-r1:7b" if you want it faster
    OLLAMA_BASE_URL = "http://localhost:11434" # Default Ollama port
    
    # --- RAG Retrieval Settings ---
    # The number of top-matching STIX chunks to retrieve for the LLM to read (k=4 is a solid default)
    RETRIEVER_K = int(os.getenv("RETRIEVER_K", 4))