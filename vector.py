"""
vector.py — Vector Store Pipeline for Customer Reviews
Embeds reviews into ChromaDB for semantic search and RAG Q&A.
"""

import os
import json
import httpx
from typing import List, Dict
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from llm import llm_call
import strings

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
API_ENDPOINT    = os.getenv("API_ENDPOINT")
API_KEY         = os.getenv("API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

# Tiktoken cache
TIKTOKEN_CACHE = "tiktoken_cache"
os.makedirs(TIKTOKEN_CACHE, exist_ok=True)
os.environ["TIKTOKEN_CACHE_DIR"] = TIKTOKEN_CACHE

http_client = httpx.Client(verify=False)

CHROMA_DIR = "chroma_db"


# ============================================================
# 1. EMBEDDING MODEL
# ============================================================

def get_embedding_model() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=API_KEY,
        base_url=API_ENDPOINT,
        http_client=http_client
    )


# ============================================================
# 2. INGEST REVIEWS INTO CHROMA
# ============================================================

def ingest_reviews(reviews: List[Dict], persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Convert a list of review dicts into LangChain Documents and store in ChromaDB.
    Each review's text becomes the document content; metadata carries all other fields.
    """
    documents = []
    for r in reviews:
        text = r.get("review_text", "")
        metadata = {
            "id":       r.get("id", ""),
            "product":  r.get("product", ""),
            "reviewer": r.get("reviewer", ""),
            "rating":   str(r.get("rating", 0)),
            "date":     r.get("date", ""),
            "sentiment": r.get("sentiment", ""),
            "sentiment_score": str(r.get("sentiment_score", 0.0)),
        }
        documents.append(Document(page_content=text, metadata=metadata))

    embeddings = get_embedding_model()
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    vectorstore.persist()
    print(f"[VectorDB] Ingested {len(documents)} reviews into ChromaDB at '{persist_dir}'")
    return vectorstore


# ============================================================
# 3. QUERY CHROMA
# ============================================================

def query_reviews(query: str, persist_dir: str = CHROMA_DIR, k: int = 5) -> List[Document]:
    """
    Semantic search over stored review embeddings.
    Returns top-k most relevant review Documents.
    """
    embeddings = get_embedding_model()
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
    results = vectorstore.similarity_search(query, k=k)
    return results


# ============================================================
# 4. RAG Q&A WITH VECTOR RETRIEVAL
# ============================================================

def rag_answer(question: str, persist_dir: str = CHROMA_DIR, k: int = 7) -> str:
    """
    Full RAG pipeline: retrieve relevant reviews → generate answer using LLM.
    """
    retrieved_docs = query_reviews(question, persist_dir=persist_dir, k=k)

    if not retrieved_docs:
        return "No relevant reviews found in the database to answer this question."

    context = "\n---\n".join(
        f"[{doc.metadata.get('rating', '?')}★ | {doc.metadata.get('sentiment', '?')}] {doc.page_content}"
        for doc in retrieved_docs
    )

    prompt = strings.RAG_QA_PROMPT.format(context=context, question=question)
    return llm_call(prompt)


# ============================================================
# 5. CHECK IF CHROMA DB EXISTS
# ============================================================

def chroma_exists(persist_dir: str = CHROMA_DIR) -> bool:
    return os.path.exists(os.path.join(persist_dir, "chroma.sqlite3"))


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_generator import generate_dataset

    reviews = generate_dataset("Wireless Bluetooth Headphones", n=10)

    print("Ingesting reviews into ChromaDB...")
    ingest_reviews(reviews)

    print("\nQuerying: 'What do customers say about battery life?'")
    docs = query_reviews("What do customers say about battery life?", k=3)
    for doc in docs:
        print(f"  [{doc.metadata.get('rating')}★] {doc.page_content[:100]}...")
