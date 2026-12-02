"""Shared RAG logic used by ingest.py, rag_pipeline.py and app.py.

Stack: Ollama (llama3.2:3b + qwen3-embedding:0.6b), ChromaDB, LangChain.
"""
import os
import pymupdf  # PyMuPDF
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

DOCS_DIR = "docs"                 # PDFs to index
DB_DIR = "chroma_db"              # persistent vector database
COLLECTION = "university_docs"
LLM_MODEL = "llama3.2:3b"
EMBED_MODEL = "qwen3-embedding:0.6b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful university assistant. Answer the question using ONLY the context below, "
     "which comes from the uploaded documents. If the answer is not in the context, say "
     "\"I could not find this in the provided documents.\" Do not make up information. "
     "Keep the answer clear and concise.\n\nContext:\n{context}"),
    ("human", "{question}"),
])


def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL)


def get_vectorstore():
    return Chroma(collection_name=COLLECTION, embedding_function=get_embeddings(),
                  persist_directory=DB_DIR)


def get_llm():
    return ChatOllama(model=LLM_MODEL, temperature=0)


def load_pdf(path):
    """Return one Document per page, with file name and page number as metadata."""
    docs = []
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf):
            text = page.get_text().strip()
            if text:
                docs.append(Document(page_content=text,
                                     metadata={"source": os.path.basename(path), "page": i + 1}))
    return docs


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(docs)


def indexed_sources(vs):
    """Names of the PDF files already stored in the vector database."""
    data = vs.get(include=["metadatas"])
    return sorted({m.get("source", "?") for m in data["metadatas"] if m})


def add_pdf(vs, path):
    """Load, chunk and embed one PDF. Re-adding the same file replaces its old chunks."""
    name = os.path.basename(path)
    vs.delete(where={"source": name})          # avoid duplicate chunks if re-uploaded
    pages = load_pdf(path)
    if not pages:
        return 0, 0                            # scanned PDF with no text layer
    chunks = split_documents(pages)
    ids = [f"{name}-{i}" for i in range(len(chunks))]
    vs.add_documents(chunks, ids=ids)
    return len(pages), len(chunks)


def format_context(docs):
    return "\n\n".join(f"[{d.metadata.get('source')} p.{d.metadata.get('page')}]\n{d.page_content}"
                       for d in docs)


def answer(vs, llm, question, k=TOP_K, sources=None):
    """Retrieve the top-k chunks (optionally only from selected PDFs) and generate a grounded answer."""
    search_kwargs = {"k": k}
    if sources:
        search_kwargs["filter"] = ({"source": sources[0]} if len(sources) == 1
                                   else {"source": {"$in": list(sources)}})
    docs = vs.as_retriever(search_kwargs=search_kwargs).invoke(question)
    if not docs:
        return "No documents are indexed yet. Please add a PDF first.", []
    msg = (PROMPT | llm).invoke({"context": format_context(docs), "question": question})
    return msg.content, docs
