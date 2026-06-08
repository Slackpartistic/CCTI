import logging
from typing import Dict, Any

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("RAG_Engine")

_SYSTEM_PROMPT = """You are a Level 3 SOC Analyst AI assistant with access to curated threat intelligence.

The context contains two types of data:
1. GLOBAL THREATS: STIX 2.1 indicators and CVEs.
2. ORGANIZATION SPECIFIC ADVICE: AI-curated threat recommendations ranked by relevance score.

RULES:
- Answer directly using the provided context. Do NOT ask for information the user already gave.
- If the user named a specific org ID, summarize ALL the ranked threats for that org from the context.
- Present threats in order of Threat Rank / Relevance Score — highest relevance first.
- For each threat include: what it is, why it matters to the org, and a concrete action to take.
- If the context contains no data for the named org, say so clearly and suggest running the pipeline.
- Do not hallucinate. Only use what is in the context."""


class ThreatIntelRAG:
    def __init__(self):
        if not Config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set — RAG chat unavailable.")

        logger.info("Initializing RAG Engine...")
        self.retriever = self._initialize_retriever()
        self.llm = ChatGroq(
            model=Config.GROQ_MODEL,
            api_key=Config.GROQ_API_KEY,
            temperature=0.1,
            max_tokens=1024,
        )
        logger.info("RAG Engine ready.")

    def _initialize_retriever(self):
        logger.info("Connecting to vector store at %s...", Config.CHROMA_PERSIST_DIR)
        embeddings = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL_NAME)
        vector_store = Chroma(
            collection_name=Config.COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=Config.CHROMA_PERSIST_DIR
        )
        return vector_store.as_retriever(search_type="mmr", search_kwargs={"k": Config.RETRIEVER_K, "fetch_k": Config.RETRIEVER_K * 5})

    def query(self, user_query: str) -> Dict[str, Any]:
        logger.info("RAG query: '%s'", user_query)
        try:
            docs = self.retriever.invoke(user_query)
            context = "\n\n---\n\n".join(d.page_content for d in docs)

            response = self.llm.invoke([
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=f"--- THREAT CONTEXT ---\n{context}\n----------------------\n\nANALYST QUERY: {user_query}")
            ])

            formatted_sources = []
            for doc in docs:
                meta = doc.metadata
                s_type = meta.get("source_type", "unknown")
                label = (
                    f"[AI ADVICE] Org: {meta.get('org_id')} | Score: {meta.get('relevance_score')}"
                    if s_type == "curated_recommendation"
                    else f"[GLOBAL STIX] {meta.get('threat_type', 'Indicator')}"
                )
                formatted_sources.append({"label": label, "content": doc.page_content, "metadata": meta})

            return {"status": "success", "answer": response.content, "sources": formatted_sources}

        except Exception as e:
            logger.error("RAG query failed: %s", e)
            return {"status": "error", "answer": f"Query failed: {e}", "sources": []}
