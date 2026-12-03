# Lab 06: Building Tool-Using AI Agents with Ollama

## Session
Week 6 practical: AI agents with tools, memory and RAG (LangChain + Ollama `llama3.2:3b`).  
Code: [`code/`](code/) (`agent_core.py`, `agent.py`, `memory_store.py`, `memory_agent.py`, `mem_rag_agent.py`, `RUN_LAB6.md`). Run locally on a Windows 11 laptop (CPU), in the same environment and folder as Lab 05.

## Objective
Build an AI agent that decides **which tool to call** to complete a user's request, then extend it with **memory** (short-term and long-term) and with **RAG** over the university knowledge base built in Lab 05.

## Tasks & Implementation

**Shared agent loop (`agent_core.py`).** The LLM is given the tool definitions with `bind_tools`. On each turn it either answers directly or returns tool calls. The loop runs each tool, sends the result back as a `ToolMessage`, and asks the LLM again until it gives a final answer (up to 5 steps). Every step is printed as `[TOOL SELECTED]`, `[TOOL ARGUMENTS]` and `[TOOL RESULT]`.

**Part A + Exercise: tool-using agent (`agent.py`).** Six tools:

| Tool | What it does |
|---|---|
| `calculator` | Evaluates the expression safely (a small AST parser, not Python's `eval`), then opens **Windows Calculator** and types it with `pyautogui` so the result appears on screen |
| `get_current_datetime` | Current date, weekday and time |
| `open_notepad_and_write` | Opens Notepad, starts a **new blank tab**, and types the text |
| `search_files` | Finds files by name or extension in a folder and its subfolders |
| `create_text_file` | Creates a text file with given content; **refuses to overwrite** an existing file |
| `get_system_info` | OS, processor, CPU cores and RAM (`platform`, `psutil`) |

**Part B: memory (`memory_store.py`, `memory_agent.py`).**
- **Short-term memory:** the last 6 exchanges are kept in the message list.
- **Long-term memory:** after every user message, the LLM extracts facts about the user (in Ollama **JSON mode**), backed up by simple pattern rules ("my name is…", "I study…"). Facts are stored in **SQLite** (`agent_memory.db`), so they survive restarts.
- **Working memory:** the tool calls and results within the current turn.
- Tools: `calculator` and `search_student_memory` (keyword search over the stored facts).

**Part C: RAG-powered agent (`mem_rag_agent.py`).** Adds a third tool, `search_university_knowledge`, which searches the Lab 05 ChromaDB collection (Qwen3 embeddings) and returns the top 4 chunks with file and page.

**Not completed:** Part D (Google Calendar tools, which need Google Cloud OAuth credentials) and Part E (n8n workflows in Docker). Both need extra accounts and installation that I could not set up within the submission deadline.

## Results & Evidence

| Part | Test | Tool chosen | Result |
|---|---|---|---|
| A | Calculate 25 × 4 | `calculator` | ✅ 100, typed into Windows Calculator automatically |
| A | What is the date today? | `get_current_datetime` | ✅ tool correct (Thursday, 03 December 2026); ⚠️ final reply was an odd "What is the current time?" |
| A | Open Notepad and write Hello Students | `open_notepad_and_write` | ❌ first attempt: malformed arguments, then a **false claim of success** → ✅ after fix |
| A | Find all PDF files in a folder | `search_files` | ✅ 10 PDFs found, including subfolders |
| A | Create test.txt with Hello World | `create_text_file` | ✅ file created |
| A | Show my computer specifications | `get_system_info` | ✅ Windows 11, AMD (6 cores / 12 threads), 7.3 GB RAM (only 0.8 GB free while the model was loaded) |
| B | "Hi, my name is Pramod and I study Data Science" | memory extraction | ❌ first version saved nothing → ✅ after fix: 2 facts saved to SQLite |
| B | "What is my name?" **after restarting the program** | `search_student_memory` | ✅ "Your name is Pramod" (2 memories loaded from SQLite) |
| C | What should each lab README include? | `search_university_knowledge` | ❌ right tool, wrong chunks retrieved; the agent **invented** a generic list instead of the brief's six headings |
| C | What is my name? | `search_student_memory` | ⚠️ correct name, but confused by junk memories |
| C | What is 3000 minus 2500? | `calculator` | ✅ 500 |

**Screenshots**

*Part A: calculator tool opens Windows Calculator*

![Calculator](screenshots/A1_calculator.png)

*Part A: date tool, and the Notepad tool failing with malformed arguments while the agent claims success*

![Date and Notepad error](screenshots/A2_date_notepad_error.png)

*Part A: Notepad tool after the fix*

![Notepad fixed](screenshots/A3_notepad_fixed.png)

*Part A: file search, file creation and system information*

![Files and system](screenshots/A4_files_system.png)

*Part B: first version, where short-term memory worked but nothing was saved long-term*

![Memory not saved](screenshots/B1_memory_not_saved.png)

*Part B: after the fix, facts saved to SQLite*

![Memory saved](screenshots/B2_memory_saved.png)

*Part B: after restarting, the agent still remembers*

![Memory after restart](screenshots/B3_memory_after_restart.png)

*Part C: RAG agent retrieves the wrong chunks and answers from general knowledge*

![RAG agent](screenshots/C1_rag_agent.png)

*Part C: memory search with polluted memories, and the calculator*

![Memory and calculator](screenshots/C2_memory_calculator.png)

## Observations
- **Tool selection was the strong part.** In every test, Llama 3.2 3B chose the correct tool and usually filled in the arguments correctly, including Windows paths.
- **Small models make format errors, then hide them.** In the first Notepad test, the model wrapped its arguments in the wrong structure (`{'type': 'function', 'parameters': {...}}`), the tool rejected them, and the agent still replied as if it had written the text. I fixed this in the agent loop by unwrapping that structure and by returning an explicit "TOOL FAILED … do not claim it worked" message on errors. **Agents need to report tool failures honestly; the LLM cannot be trusted to.**
- **Desktop tools need safeguards.** Windows 11 Notepad reopens previously open tabs, so the first working version typed into one of my existing notes. The tool now opens a new tab first, and `create_text_file` refuses to overwrite files. Tools that act on a real computer must be designed defensively.
- **Long-term memory depends on reliable extraction.** The first version asked the model for a JSON list and saved nothing, because the small model did not follow the format. Using Ollama's JSON mode plus simple pattern rules fixed it, and the SQLite memory then survived a restart, which is the key difference from short-term memory.
- **Memory pollution:** the extractor also saved useless "facts" such as "User's name is not mentioned" from a question that contained no personal information. These then appeared in memory search and confused the agent. A real system needs filtering or confidence checks before saving.
- **Agentic RAG can be worse than a fixed RAG pipeline.** The Lab 05 pipeline answered "What should each lab README include?" correctly, but here the agent rewrote the query as "lab README content", retrieved unrelated chunks, and then **ignored them and invented an answer**. Giving the LLM control over the search query and a less strict prompt reduced reliability. This is the same retrieval-versus-generation problem as Lab 05, and the same conclusion as my C1 report: grounding must be enforced, not just requested.
- **Resources:** with the model loaded, only 0.8 GB of the laptop's 7.3 GB RAM was free, and answers took several seconds. Local agents are private and free, but limited by hardware.

## Learning Outcomes
- Implemented a tool-calling agent loop with LangChain `bind_tools` and Ollama.
- Built tools that act on the operating system (Calculator, Notepad, files, system info) and learned to make them safe.
- Implemented short-term, long-term (SQLite) and working memory, and saw how unreliable fact extraction pollutes memory.
- Combined tools, memory and RAG in one agent, and compared it critically with the fixed RAG pipeline from Lab 05.
- Learned to debug agents by tracing every tool call, argument and result.
