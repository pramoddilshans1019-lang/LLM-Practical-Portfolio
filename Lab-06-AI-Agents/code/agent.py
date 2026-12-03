"""Lab 6 Part A + Exercise: a tool-using desktop agent (Ollama llama3.2:3b + LangChain).

Tools: calculator (opens Windows Calculator), date/time, Notepad writer, file search, file creation, system info.
Run:  python agent.py
"""
import datetime
import fnmatch
import os
import platform
import subprocess
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from agent_core import IS_WINDOWS, calculator, focus_window, get_llm, run_agent


@tool
def get_current_datetime() -> str:
    """Get the current date, day of the week and time."""
    now = datetime.datetime.now()
    return now.strftime("Today is %A, %d %B %Y. The time is %I:%M %p.")


@tool
def open_notepad_and_write(text: str) -> str:
    """Open Windows Notepad and type the given text into it."""
    if not IS_WINDOWS:
        return "Notepad is only available on Windows."
    import pyautogui
    subprocess.Popen("notepad.exe")
    time.sleep(2)
    focus_window("Notepad")
    pyautogui.hotkey("ctrl", "n")   # new blank tab/document, so existing notes are never changed
    time.sleep(1)
    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: {text}"


@tool
def search_files(directory: str, pattern: str) -> str:
    """Find files in a directory (and its subfolders) by name or extension. pattern examples: '*.pdf', 'pdf', 'report'."""
    if not os.path.isdir(directory):
        return f"Directory not found: {directory}"
    p = pattern.strip()
    if "*" not in p and "?" not in p:
        p = f"*.{p.lstrip('.')}" if len(p) <= 5 and p.replace(".", "").isalnum() else f"*{p}*"
    matches = []
    for root, _dirs, files in os.walk(directory):
        for f in files:
            if fnmatch.fnmatch(f.lower(), p.lower()):
                matches.append(os.path.join(root, f))
                if len(matches) >= 50:
                    break
    if not matches:
        return f"No files matching '{p}' in {directory}"
    return f"Found {len(matches)} file(s) matching '{p}':\n" + "\n".join(matches)


@tool
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Create a new text file with the given content in a directory. Will not overwrite an existing file."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    if os.path.exists(path):
        return f"File already exists, not overwritten: {path}"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return f"Created {path} with content: {content}"


@tool
def get_system_info() -> str:
    """Get this computer's specifications: operating system, processor, CPU cores and memory (RAM)."""
    info = [f"Operating system: {platform.system()} {platform.release()} ({platform.version()})",
            f"Machine: {platform.machine()}",
            f"Processor: {platform.processor() or 'unknown'}"]
    try:
        import psutil
        vm = psutil.virtual_memory()
        info += [f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical",
                 f"Memory: {vm.total / 1024**3:.1f} GB total, {vm.available / 1024**3:.1f} GB available"]
    except ImportError:
        info.append("Memory: install psutil to see RAM details")
    return "\n".join(info)


TOOLS = [calculator, get_current_datetime, open_notepad_and_write, search_files, create_text_file, get_system_info]

SYSTEM = SystemMessage(content=(
    "You are a helpful desktop assistant running on the user's Windows computer. "
    "You have tools for: calculations, the current date and time, writing text in Notepad, searching for files, "
    "creating text files, and showing computer specifications. "
    "Use the matching tool whenever the user asks for one of these things; never guess a calculation, date or file list. "
    "After a tool runs, reply with a short, clear answer based on the tool result."))


def main():
    llm = get_llm().bind_tools(TOOLS)
    print("=" * 40 + "\n TOOL-USING AI AGENT (type 'exit' to quit)\n" + "=" * 40)
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        answer = run_agent(llm, TOOLS, [SYSTEM, HumanMessage(content=q)])
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    main()
