"""Lab 6 Part B: an agent with memory.

- Short-term memory: the recent conversation is kept in the message list.
- Long-term memory: facts about the user are extracted by the LLM and stored in SQLite (agent_memory.db),
  so they survive after the program is closed.
- Tools: calculator and search_student_memory.
Run:  python memory_agent.py
"""
from langchain_core.messages import HumanMessage, SystemMessage

from agent_core import calculator, get_llm, run_agent
from memory_store import all_memories, extract_and_save, search_student_memory

TOOLS = [calculator, search_student_memory]
SHORT_TERM_TURNS = 6          # how many recent user/agent exchanges to keep

SYSTEM = SystemMessage(content=(
    "You are a friendly student assistant with memory. "
    "Use search_student_memory whenever the user asks about themselves or something they told you before "
    "(for example 'What is my name?'). Use calculator for any calculation. "
    "Otherwise answer normally. Never invent personal facts that are not in memory or in the conversation."))


def main():
    base_llm = get_llm()
    llm = base_llm.bind_tools(TOOLS)
    history = []   # short-term memory
    print("=" * 36 + "\n INTELLIGENT STUDENT AI AGENT\n SHORT-TERM MEMORY\n LONG-TERM SQLITE MEMORY\n WORKING MEMORY\n" + "=" * 36)
    print(f"(Long-term memories already stored: {len(all_memories())})")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        if q.lower() == "/memories":
            print("\n".join(all_memories()) or "(empty)")
            continue
        extract_and_save(base_llm, q)                            # long-term memory
        messages = [SYSTEM] + history + [HumanMessage(content=q)]  # working memory for this turn
        answer = run_agent(llm, TOOLS, messages)
        history += [HumanMessage(content=q), messages[-1]]       # short-term memory
        history = history[-SHORT_TERM_TURNS * 2:]
        print("\n[SHORT-TERM MEMORY] Conversation updated.")
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    main()
