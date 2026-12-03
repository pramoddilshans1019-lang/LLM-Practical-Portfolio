"""Shared pieces for the Lab 6 agents: the LLM, a safe calculator tool and the tool-calling loop."""
import ast
import operator
import platform
import re
import subprocess
import time

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

LLM_MODEL = "llama3.2:3b"
IS_WINDOWS = platform.system() == "Windows"


def get_llm():
    return ChatOllama(model=LLM_MODEL, temperature=0)


# ---------- safe maths (no eval) ----------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Only numbers and + - * / % ** ( ) are allowed")


def clean_expression(expression: str) -> str:
    expr = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expr)       # 25 x 4 -> 25*4
    return re.sub(r"[^0-9+\-*/%().\s]", "", expr).strip()


def safe_eval(expression: str):
    result = _eval_node(ast.parse(clean_expression(expression), mode="eval").body)
    return int(result) if isinstance(result, float) and result.is_integer() else result


def focus_window(title_part: str):
    """Bring a window to the front (Windows only). Returns True if found."""
    try:
        import pygetwindow as gw
        wins = [w for w in gw.getAllWindows() if title_part.lower() in w.title.lower()]
        if wins:
            try:
                wins[0].activate()
            except Exception:
                wins[0].minimize(); wins[0].restore()
            time.sleep(0.5)
            return True
    except Exception:
        pass
    return False


def show_in_windows_calculator(expr: str) -> bool:
    """Open Windows Calculator and type the expression so the result appears on screen."""
    if not IS_WINDOWS or "**" in expr:
        return False
    try:
        import pyautogui
        subprocess.Popen("calc.exe")
        time.sleep(2.5)
        focus_window("Calculator")
        pyautogui.write(expr.replace(" ", ""), interval=0.08)
        pyautogui.press("enter")
        return True
    except Exception as e:
        print(f"[WARNING] Could not drive Windows Calculator: {e}")
        return False


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression, for example '25*4' or '(120+30)/5'. Opens Windows Calculator and shows the result."""
    expr = clean_expression(expression)
    try:
        result = safe_eval(expr)
    except Exception as e:
        return f"Could not calculate '{expression}': {e}"
    opened = show_in_windows_calculator(expr)
    return f"{expr} = {result}" + (" (also shown in Windows Calculator)" if opened else "")


# ---------- the agent loop ----------
def run_agent(llm_with_tools, tools, messages, max_steps=5, verbose=True):
    """Ask the LLM; if it requests tools, run them, return the results and ask again. Returns the final text."""
    tools_by_name = {t.name: t for t in tools}
    for _ in range(max_steps):
        ai = llm_with_tools.invoke(messages)
        messages.append(ai)
        if not getattr(ai, "tool_calls", None):
            return ai.content
        for call in ai.tool_calls:
            name, args = call["name"], call.get("args", {}) or {}
            # Small models sometimes wrap the real arguments, e.g. {'type': 'function', 'parameters': {...}}
            for key in ("parameters", "arguments", "args", "properties"):
                if isinstance(args.get(key), dict):
                    args = args[key]
                    break
            if verbose:
                print(f"\n[TOOL SELECTED] {name}\n[TOOL ARGUMENTS] {args}")
            if name not in tools_by_name:
                result = f"Unknown tool: {name}"
            else:
                try:
                    result = tools_by_name[name].invoke(args)
                except Exception as e:
                    result = (f"TOOL FAILED: {str(e).splitlines()[0]}. The action did NOT happen. "
                              "Tell the user it failed; do not claim it worked.")
            if verbose:
                text = str(result)
                print(f"[TOOL RESULT] {text[:500]}{'...' if len(text) > 500 else ''}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=name))
    return messages[-1].content if hasattr(messages[-1], "content") else "Stopped after too many steps."
