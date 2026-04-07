from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import sys
import os

sys.path.append(os.path.dirname(__file__))

from rag_pipeline import load_vector_store, build_rag_chain, answer_question

app = FastAPI(title="RAG Document Q&A")
rag_chain = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_chain
    print("Loading RAG chain...")
    vector_store = load_vector_store()
    rag_chain = build_rag_chain(vector_store)
    print("RAG chain ready!")
    yield
    print("Shutting down...")

app = FastAPI(title="RAG Document Q&A", lifespan=lifespan)

class QuestionRequest(BaseModel):
    question: str

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "RAG app is running"}

@app.post("/ask")
def ask_question(request: QuestionRequest):
    if rag_chain is None:
        raise HTTPException(status_code=500, detail="RAG chain not loaded")
    
    answer, source_docs = answer_question(rag_chain, request.question)
    
    sources = [
        {
            "page": doc.metadata["page"],
            "content": doc.page_content[:200]
        }
        for doc in source_docs
    ]
    
    return {
        "question": request.question,
        "answer": answer,
        "sources": sources
    }