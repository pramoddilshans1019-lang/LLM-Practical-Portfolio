"""Step 2: ask questions in the terminal. Retrieves relevant chunks from ChromaDB and answers with Llama 3.2 3B."""
from rag_core import get_vectorstore, get_llm, answer

vs = get_vectorstore()
llm = get_llm()

while True:
    q = input("\nAsk a university question (or exit): ").strip()
    if q.lower() in ("exit", "quit"):
        break
    if not q:
        continue
    reply, docs = answer(vs, llm, q)
    print(f"\nAnswer: {reply}")
    if docs:
        print("\nSources:", ", ".join(sorted({f"{d.metadata['source']} p.{d.metadata['page']}" for d in docs})))
