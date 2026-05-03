import time
import logging
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Import your RAG Engine
from rag_engine import ThreatIntelRAG
# Threats / dashboard endpoints (DEV-XX: Basic Output / Frontend Display)
from threats_endpoints import router as threats_router

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("RAG_API_Gateway")

# Global variable to hold the RAG engine instance
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI.
    Ensures the heavy Transformer models and Vector DB connections are 
    fully loaded into memory BEFORE the API starts accepting traffic.
    """
    logger.info("Initializing Machine Learning Models and Vector Database...")
    try:
        ml_models["rag_engine"] = ThreatIntelRAG()
        logger.info("RAG Engine successfully loaded into memory.")
        yield
    except Exception as e:
        logger.critical(f"Failed to load RAG Engine during startup: {e}")
        raise e
    finally:
        # Cleanup resources on shutdown (if necessary)
        logger.info("Shutting down API and releasing ML resources...")
        ml_models.clear()


# --- API Initialization ---
app = FastAPI(
    title="SOC RAG Threat Intelligence API",
    description="Enterprise Microservice for Natural Language Querying of Curated STIX 2.1 CTI Data",
    version="1.0.0",
    lifespan=lifespan
)

# --- Middleware ---
# Configure CORS so your frontend SOC Dashboards can securely call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace "*" with your specific frontend domains
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# --- Pydantic Data Models ---
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500, description="The natural language question from the SOC analyst.")
    
class SourceDocument(BaseModel):
    content: str
    metadata: Dict[str, Any]

class QueryResponse(BaseModel):
    status: str
    processing_time_seconds: float
    answer: str
    sources: List[SourceDocument]


# --- Dependency Injection ---
def get_rag_engine() -> ThreatIntelRAG:
    """Dependency to safely inject the RAG engine into endpoints."""
    engine = ml_models.get("rag_engine")
    if not engine:
        raise HTTPException(status_code=503, detail="RAG Engine is currently unavailable or still initializing.")
    return engine


# --- API Endpoints ---

# Mount the threats / dashboard router (cleaned dataset + entity views).
app.include_router(threats_router)


@app.get("/api/v1/health", tags=["System"])
async def health_check():
    """Diagnostic endpoint to verify API and AI model status."""
    return {
        "status": "operational",
        "service": "CTI RAG Microservice",
        "ai_model_loaded": "rag_engine" in ml_models
    }


@app.post("/api/v1/threats/query", response_model=QueryResponse, tags=["Threat Intelligence"])
async def query_threat_intel(
    request: QueryRequest, 
    rag_engine: ThreatIntelRAG = Depends(get_rag_engine)
):
    """
    Core RAG Endpoint. Takes a natural language query, searches the ChromaDB 
    vector store, and generates a contextual answer using the local LLM.
    """
    start_time = time.time()
    logger.info(f"Received query request: '{request.query}'")
    
    try:
        # Execute the LangChain workflow
        result = rag_engine.query(request.query)
        
        # Calculate execution speed
        processing_time = round(time.time() - start_time, 2)
        logger.info(f"Query processed successfully in {processing_time} seconds.")
        
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["answer"])
            
        return QueryResponse(
            status="success",
            processing_time_seconds=processing_time,
            answer=result["answer"],
            sources=[SourceDocument(**src) for src in result["sources"]]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unhandled exception during query processing: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An internal server error occurred while processing the threat intelligence query.")


if __name__ == "__main__":
    import uvicorn
    # Allows running the file directly via `python api.py`
    # In production, you would run this via a WSGI/ASGI server like Gunicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)