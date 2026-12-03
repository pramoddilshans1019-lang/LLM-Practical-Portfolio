"""Long-term memory for the Lab 6 agents, stored in SQLite (agent_memory.db)."""
import json
import re
import sqlite3
from datetime import datetime

from langchain_core.tools import tool

DB_PATH = "agent_memory.db"
STOP = {"what", "is", "my", "the", "a", "an", "do", "you", "know", "about", "me", "i", "am", "your", "of", "to",
        "and", "for", "in", "on", "tell", "remember", "did", "say", "user", "user's", "are", "was", "who", "where"}


def _conn():
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "content TEXT UNIQUE, created TEXT)")
    return con


def save_memory(fact: str) -> bool:
    with _conn() as con:
        cur = con.execute("INSERT OR IGNORE INTO memories (content, created) VALUES (?, ?)",
                          (fact.strip(), datetime.now().isoformat(timespec="seconds")))
        return cur.rowcount > 0


def all_memories():
    with _conn() as con:
        return [r[0] for r in con.execute("SELECT content FROM memories ORDER BY id")]


def _words(text):
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP and len(w) > 1}


@tool
def search_student_memory(query: str) -> str:
    """Search long-term memory for information the user shared before (name, programme, interests, goals, preferences)."""
    mems = all_memories()
    if not mems:
        return "No matching memories found."
    q = _words(query)
    scored = sorted(((len(q & _words(m)), m) for m in mems), reverse=True)
    hits = [m for s, m in scored if s > 0][:5]
    if not hits:
        return "No matching memories found."
    return "Stored memories:\n" + "\n".join(f"- {m}" for m in hits)


EXTRACT_PROMPT = (
    "Extract facts about the USER from their message that are worth remembering in future conversations "
    "(name, degree or programme, year, interests, goals, preferences). Write each fact as a short sentence "
    "starting with 'User' (for example 'User's name is Alex', 'User studies Data Science'). "
    "Questions and greetings with no personal facts give an empty list. "
    'Reply ONLY with JSON in this exact form: {{"facts": ["...", "..."]}}\n\nUser message: {msg}')

# Simple backup rules, in case the small model misses an obvious fact
RULES = [  # (pattern, template, flags)
    (r"\bmy name is ([a-z][\w'-]*)", "User's name is {}", re.I),
    (r"\b(?i:i am|i'm|im) ([A-Z][\w'-]+)\b", "User's name is {}", 0),      # only a Capitalised word, e.g. "I'm Drak"
    (r"\bi (?:study|am studying|'m studying|major in) ([\w &-]+?)(?:[.,!?]| and |$)", "User studies {}", re.I),
    (r"\bi (?:like|love|enjoy) ([\w &-]+?)(?:[.,!?]| and |$)", "User likes {}", re.I),
    (r"\bi live in ([\w &-]+?)(?:[.,!?]| and |$)", "User lives in {}", re.I),
]


def _parse_facts(raw: str):
    """Accept {"facts": [...]}, a bare [...] list, or single-quoted lists."""
    import ast
    for candidate in (raw, *(m.group(0) for m in [re.search(r"\{.*\}", raw, re.S), re.search(r"\[.*\]", raw, re.S)] if m)):
        for loader in (json.loads, ast.literal_eval):
            try:
                data = loader(candidate)
            except Exception:
                continue
            if isinstance(data, dict):
                data = data.get("facts", [])
            if isinstance(data, list):
                return [str(f).strip() for f in data if str(f).strip()]
    return []


def _rule_facts(message: str):
    facts = []
    for pattern, template, flags in RULES:
        for m in re.finditer(pattern, message, flags):
            value = m.group(1).strip()
            if value and value.lower() not in {"a", "an", "the", "fine", "good", "here", "not", "sorry", "okay"}:
                if "name" in template:
                    value = value.capitalize()
                facts.append(template.format(value))
    return facts


def extract_and_save(llm, message: str, verbose=True):
    """Ask the LLM (in JSON mode) to pull durable facts out of the user's message, add rule-based facts,
    and store them in SQLite."""
    facts = []
    try:
        json_llm = llm.bind(format="json") if hasattr(llm, "bind") else llm
        facts = _parse_facts(json_llm.invoke(EXTRACT_PROMPT.format(msg=message)).content)
    except Exception:
        pass
    seen = {f.lower() for f in facts}
    facts += [f for f in _rule_facts(message) if f.lower() not in seen]
    saved = [f for f in facts if save_memory(f)]
    if verbose:
        if saved:
            print("\n[NEW MEMORIES DETECTED]")
            for f in saved:
                print(f"[SAVED] {f}")
        else:
            print("\n[MEMORY] No new information to save.")
    return saved
