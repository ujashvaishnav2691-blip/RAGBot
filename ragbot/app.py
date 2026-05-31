"""
RAGBot – LLM-powered Document Q&A System
Author: Ujash Vaishnav

Upload any PDF → ask questions in natural language → get cited answers.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional, List
import os, shutil, time, logging
from pathlib import Path

from rag_engine import RAGEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAGBot API",
    description="Upload PDFs and ask questions. Powered by LangChain + FAISS + OpenAI.",
    version="1.0.0"
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

rag = RAGEngine()

# ── Schemas ──────────────────────────────────────────────────────────────────
class QuestionInput(BaseModel):
    question: str
    doc_id: Optional[str] = None
    class Config:
        json_schema_extra = {"example": {"question": "What are the main conclusions?", "doc_id": "my_paper"}}

class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    doc_id: str
    processing_time_ms: float

class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    message: str

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse, tags=["UI"])
def ui():
    with open("static/index.html") as f:
        return f.read()

@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy", "loaded_docs": rag.list_docs()}

@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF and index it for Q&A."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    doc_id = Path(file.filename).stem.replace(" ", "_").lower()
    file_path = UPLOAD_DIR / file.filename

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    logger.info(f"Indexing document: {doc_id}")
    chunks = rag.ingest(str(file_path), doc_id)

    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        chunks=chunks,
        message=f"Document indexed successfully. {chunks} chunks created. Ready for questions."
    )

@app.post("/ask", response_model=AnswerResponse, tags=["Q&A"])
def ask(input: QuestionInput):
    """Ask a question about an uploaded document."""
    if not input.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    docs = rag.list_docs()
    if not docs:
        raise HTTPException(status_code=404, detail="No documents uploaded yet. Upload a PDF first.")

    doc_id = input.doc_id or docs[0]
    if doc_id not in docs:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found. Available: {docs}")

    start = time.time()
    result = rag.query(input.question, doc_id)
    elapsed = round((time.time() - start) * 1000, 2)

    return AnswerResponse(
        question=input.question,
        answer=result["answer"],
        sources=result["sources"],
        doc_id=doc_id,
        processing_time_ms=elapsed
    )

@app.get("/docs-list", tags=["Documents"])
def list_documents():
    """List all indexed documents."""
    return {"documents": rag.list_docs()}

@app.delete("/docs/{doc_id}", tags=["Documents"])
def delete_document(doc_id: str):
    """Remove a document from the index."""
    rag.delete_doc(doc_id)
    return {"message": f"Document '{doc_id}' removed from index."}
