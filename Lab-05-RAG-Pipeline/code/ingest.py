"""Step 1: read every PDF in ./docs, split into chunks, embed with Qwen3 Embedding and store in ChromaDB."""
import glob
import os
from rag_core import DOCS_DIR, get_vectorstore, add_pdf, indexed_sources

os.makedirs(DOCS_DIR, exist_ok=True)
pdfs = sorted(glob.glob(os.path.join(DOCS_DIR, "*.pdf")))
if not pdfs:
    print(f"No PDFs found. Put your university PDFs in the '{DOCS_DIR}' folder and run again.")
    raise SystemExit

vs = get_vectorstore()
total = 0
for path in pdfs:
    pages, chunks = add_pdf(vs, path)
    total += chunks
    note = "  (no text found: scanned PDF?)" if pages == 0 else ""
    print(f"Indexed {os.path.basename(path)}: {pages} pages -> {chunks} chunks{note}")

print(f"\nDone. {total} chunks stored in ChromaDB.")
print("Documents in database:", ", ".join(indexed_sources(vs)))
