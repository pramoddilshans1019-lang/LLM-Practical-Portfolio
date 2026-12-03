# Lab 06: AI Agents: How to run (Windows)

These files go **inside your Lab 5 `RAG_Lab` folder** (the folder with `rag_core.py`, `chroma_db` and `rag_env`), because Part C reuses the Lab 5 knowledge base.

| File | Part |
|---|---|
| `agent_core.py` | shared: LLM, safe calculator tool, agent loop |
| `agent.py` | **Part A + Exercise**: calculator, date/time, Notepad, file search, file creation, system info |
| `memory_store.py` | shared: SQLite long-term memory |
| `memory_agent.py` | **Part B**: agent with memory |
| `mem_rag_agent.py` | **Part C**: RAG-powered agent with memory |

## 1. Setup (once)
Open PowerShell in `RAG_Lab`, then:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\rag_env\Scripts\Activate.ps1
pip install pyautogui pygetwindow psutil
ollama list
```
`llama3.2:3b` must be in the list.

## 2. Part A + Exercise: tool-using agent
```powershell
python agent.py
```
Type each test query, wait for the answer, and **screenshot** each one (the `[TOOL SELECTED]` lines are the evidence):
1. `Calculate 25 x 4`  → Windows Calculator opens and shows 100. **Don't touch the mouse or keyboard while it types.**
2. `What is the date today?`
3. `Open Notepad and write Hello Students`  → Notepad opens and types the text. Again, don't touch anything.
4. `Find all PDF files in C:\Users\HP\Desktop\PUSL3205 sheet`
5. `Create a file called test.txt in C:\Users\HP\Desktop\PUSL3205 sheet with Hello World`
6. `Show my computer specifications`

Type `exit` to stop. (The lab sheet uses `D:\MSC AI`, which is the lecturer's folder. Use a folder that exists on your laptop.)

## 3. Part B: memory
```powershell
python memory_agent.py
```
Try:
1. `Hi, my name is Drak and I study Data Science`  → `[NEW MEMORIES DETECTED]`
2. `What is my name?`  → it should use `search_student_memory` and answer Drak
3. `Calculate 15 percent of 2000` or `What is 2000 * 0.15?`
4. Type `exit`, then **run `python memory_agent.py` again** and ask `What is my name?`. It should still remember, because the memory is stored in SQLite (`agent_memory.db`). This is the key test.

Type `/memories` to list everything stored.

## 4. Part C: RAG agent
```powershell
python mem_rag_agent.py
```
Try:
1. `What should each lab README include?`  → uses `search_university_knowledge`
2. `What is the total word count for the report?`
3. `What is my name?`  → uses memory
4. `What is 3000 minus 2500?`  → uses the calculator

## Tips
- Llama 3.2 3B is small, so it sometimes picks the wrong tool or answers without one. If that happens, ask again more directly (e.g. "Use the calculator to compute 25*4"). Write down what happened; it's a good observation.
- Each answer can take 10–60 seconds on a laptop.
