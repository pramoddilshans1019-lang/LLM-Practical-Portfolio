"""Lab 6 Part C: a RAG-powered agent with memory.

Tools: calculator, search_student_memory (SQLite) and search_university_knowledge
(the ChromaDB knowledge base built in Lab 5 with ingest.py / app.py).
Put this file in the same folder as rag_core.py and chroma_db from Lab 5.
Run:  python mem_rag_agent.py
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from agent_core import calculator, get_llm, run_agent
from memory_store import all_memories, extract_and_save, search_student_memory
from rag_core import get_vectorstore, indexed_sources

VS = get_vectorstore()


@tool
def search_university_knowledge(query: str) -> str:
    """Search the university documents (handbooks, module guides, coursework briefs, lab sheets) for information."""
    print(f"\n[EXECUTING] Searching university knowledge for: '{query}'...")
    docs = VS.similarity_search(query, k=4)
    if not docs:
        return "No documents found in the knowledge base."
    return "\n\n".join(f"Source: {d.metadata.get('source')}, Page: {d.metadata.get('page')}\n{d.page_content}"
                       for d in docs)


TOOLS = [calculator, search_student_memory, search_university_knowledge]
SHORT_TERM_TURNS = 6

SYSTEM = SystemMessage(content=(
    "You are an intelligent university assistant with three tools. "
    "Use search_university_knowledge for any question about the university, courses, modules, coursework, labs, "
    "deadlines or rules, and answer only from what it returns, mentioning the source file. "
    "Use search_student_memory when the user asks about themselves or something they said before. "
    "Use calculator for calculations. If the tools do not contain the answer, say you could not find it."))


def main():
    base_llm = get_llm()
    llm = base_llm.bind_tools(TOOLS)
    history = []
    print("=" * 36 + "\n RAG-POWERED STUDENT AI AGENT\n Tools: calculator, memory, university knowledge\n" + "=" * 36)
    print(f"Knowledge base: {', '.join(indexed_sources(VS)) or '(empty: run ingest.py first)'}")
    print(f"Long-term memories stored: {len(all_memories())}")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        extract_and_save(base_llm, q)
        messages = [SYSTEM] + history + [HumanMessage(content=q)]
        answer = run_agent(llm, TOOLS, messages)
        history += [HumanMessage(content=q), messages[-1]]
        history = history[-SHORT_TERM_TURNS * 2:]
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    main()
