"""
rag_engine.py – Core RAG logic: ingestion, embedding, retrieval, generation
Author: Ujash Vaishnav
"""

import os
import logging
from typing import Dict, List, Optional
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful document assistant. Use ONLY the provided context to answer the question.
If the answer is not in the context, say "I cannot find this information in the document."
Always be concise and accurate. Cite the relevant section when possible.

Context:
{context}

Question: {question}

Answer:"""
)


class RAGEngine:
    """
    Manages multiple document indices (one FAISS index per doc_id).
    Supports ingest, query, list, and delete operations.
    """

    def __init__(self, index_dir: str = "indices"):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(exist_ok=True)
        self.indices: Dict[str, FAISS] = {}
        self.chains: Dict[str, RetrievalQA] = {}

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY environment variable not set. See README.")

        self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        self.llm = ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0,
            openai_api_key=api_key,
            max_tokens=500
        )
        self._load_existing_indices()

    def _load_existing_indices(self):
        """Load any previously saved FAISS indices from disk."""
        for path in self.index_dir.iterdir():
            if path.is_dir():
                doc_id = path.name
                try:
                    self.indices[doc_id] = FAISS.load_local(
                        str(path), self.embeddings, allow_dangerous_deserialization=True
                    )
                    self._build_chain(doc_id)
                    logger.info(f"Loaded existing index: {doc_id}")
                except Exception as e:
                    logger.warning(f"Could not load index {doc_id}: {e}")

    def _build_chain(self, doc_id: str):
        """Build a RetrievalQA chain for the given doc_id."""
        retriever = self.indices[doc_id].as_retriever(
            search_type="mmr",
            search_kwargs={"k": 4, "fetch_k": 10}
        )
        self.chains[doc_id] = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": SYSTEM_PROMPT}
        )

    def ingest(self, file_path: str, doc_id: str) -> int:
        """Load PDF, chunk, embed, and store in FAISS index. Returns chunk count."""
        logger.info(f"Loading PDF: {file_path}")
        loader = PyPDFLoader(file_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["doc_id"] = doc_id

        logger.info(f"Creating FAISS index for {len(chunks)} chunks")
        self.indices[doc_id] = FAISS.from_documents(chunks, self.embeddings)

        save_path = self.index_dir / doc_id
        self.indices[doc_id].save_local(str(save_path))
        self._build_chain(doc_id)

        logger.info(f"Index saved: {doc_id} ({len(chunks)} chunks)")
        return len(chunks)

    def query(self, question: str, doc_id: str) -> Dict:
        """Query the RAG chain and return answer + source snippets."""
        if doc_id not in self.chains:
            raise ValueError(f"Document '{doc_id}' not indexed")

        result = self.chains[doc_id]({"query": question})
        answer = result["result"].strip()

        sources = []
        for doc in result.get("source_documents", []):
            snippet = doc.page_content[:200].replace("\n", " ").strip()
            page = doc.metadata.get("page", "?")
            sources.append(f"[Page {page}] {snippet}...")

        return {"answer": answer, "sources": sources[:3]}

    def list_docs(self) -> List[str]:
        return list(self.indices.keys())

    def delete_doc(self, doc_id: str):
        self.indices.pop(doc_id, None)
        self.chains.pop(doc_id, None)
        path = self.index_dir / doc_id
        if path.exists():
            import shutil
            shutil.rmtree(path)
        logger.info(f"Deleted index: {doc_id}")
