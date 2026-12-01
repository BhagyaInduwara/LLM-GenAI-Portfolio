"""Shared pieces for the Lab 06 agents (Parts B, C and D): the LLM, a safe
calculator tool, SQLite memory, and the agent execution loop.

Notebook 01 builds all of these step by step; this module keeps one copy of
them so the later notebooks don't repeat the same code.
"""
import ast
import json
import operator
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

LLM_MODEL = "llama3.2:3b"


def get_llm():
    # temperature=0: tool choice and arguments should be consistent, not creative.
    return ChatOllama(model=LLM_MODEL, temperature=0)


# --- Calculator -------------------------------------------------------------

_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def evaluate_expression(expression):
    """Evaluate +, -, *, /, **, % and brackets safely.

    eval() would run any Python code the LLM produced; walking the syntax tree
    and allowing only arithmetic nodes means nothing else can execute.
    """
    expression = expression.replace("×", "*").replace("÷", "/").replace("^", "**")

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](walk(node.operand))
        raise ValueError(f"Unsupported expression: {expression!r}")

    result = walk(ast.parse(expression, mode="eval"))
    return int(result) if isinstance(result, float) and result.is_integer() else result


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression, e.g. '25 * 4' or '(5 * 3) * 50'.
    Write percentages as division: 15% of 1500 is '15 / 100 * 1500'."""
    return str(evaluate_expression(expression))


# --- Memory (SQLite) --------------------------------------------------------

class Memory:
    """Long-term memory: every user message is stored in a SQLite table, and
    the agent can search it later with the memory_search tool."""

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS memory ("
                "id INTEGER PRIMARY KEY, created_at TEXT, content TEXT)"
            )

    def save(self, content):
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "INSERT INTO memory (created_at, content) VALUES (?, ?)",
                (datetime.now().isoformat(timespec="seconds"), content),
            )

    def search(self, query, limit=5):
        """Return stored messages containing any word of the query (newest first).

        If nothing matches, fall back to the most recent memories: a small model
        often searches with a vague word ("user", "me"), and returning nothing
        would make it conclude it knows nothing about the user.
        """
        words = [w.strip("?.,!").lower() for w in query.split()]
        words = [w for w in words if len(w) >= 3] or [query.lower()]
        where = " OR ".join("LOWER(content) LIKE ?" for _ in words)
        with sqlite3.connect(self.db_path) as db:
            rows = db.execute(
                f"SELECT created_at, content FROM memory WHERE {where} "
                "ORDER BY id DESC LIMIT ?",
                [f"%{w}%" for w in words] + [limit],
            ).fetchall()
            if not rows:
                rows = db.execute(
                    "SELECT created_at, content FROM memory ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        return rows

    def clear(self):
        with sqlite3.connect(self.db_path) as db:
            db.execute("DELETE FROM memory")


def make_memory_search_tool(memory):
    @tool
    def memory_search(query: str) -> str:
        """Search what the user told you in earlier conversations, e.g. their
        name, preferences, or details about them. Use a short keyword query."""
        rows = memory.search(query)
        if not rows:
            return "Memory is empty: the user has not told you anything yet."
        return "\n".join(f"[{created_at}] User said: {content}" for created_at, content in rows)

    return memory_search


def is_worth_remembering(message):
    """Store statements ("My name is Alex."), not questions ("What is my name?").

    Questions contain the same keywords as the facts they ask about, so storing
    them fills search results with noise that confuses a small model.
    """
    return not message.strip().endswith("?")


# --- Agent execution loop ---------------------------------------------------

def parse_raw_tool_call(text, tool_names):
    """Recover a tool call that the model wrote as (often malformed) JSON text.

    llama3.2:3b sometimes answers with text like
    {"name":"rag_search",""parameters":{"query":"..."}} instead of making a real
    tool call. The JSON is broken, but the tool name and arguments are readable.
    Returns {"name", "args"} or None.
    """
    text = text.strip()
    if not text.startswith("{"):
        return None
    name = re.search(r'"name"\s*:\s*"(\w+)"', text)
    params = re.search(r'"parameters"\s*:\s*(\{.*?\})', text, re.DOTALL)
    if not name or name.group(1) not in tool_names:
        return None
    try:
        args = json.loads(params.group(1)) if params else {}
    except json.JSONDecodeError:
        return None
    return {"name": name.group(1), "args": args}

def run_agent(llm, tools, user_message, system_prompt, history=None, max_steps=6, verbose=True,
              on_tool_call=None):
    """Reason -> act -> observe loop (ReAct).

    The LLM either answers directly or asks for one or more tool calls. Each
    requested tool is run and its result sent back as a ToolMessage, and the
    LLM is called again with the result, until it gives a final answer.
    on_tool_call(name, args, result), if given, is called after every tool run
    (the demo app uses it to show the agent's steps).
    """
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)
    messages = [SystemMessage(system_prompt), *(history or []), HumanMessage(user_message)]

    for step in range(max_steps):
        reply = llm_with_tools.invoke(messages)
        if not reply.tool_calls:
            recovered = parse_raw_tool_call(reply.content, tools_by_name)
            if recovered is None:
                return reply.content
            if verbose:
                print(f"  [recovered] tool call written as text: {reply.content[:100]}")
            reply = AIMessage(content="", tool_calls=[{**recovered, "id": f"recovered-{step}"}])
        messages.append(reply)

        for call in reply.tool_calls:
            selected = tools_by_name.get(call["name"])
            try:
                result = selected.invoke(call["args"]) if selected else f"Unknown tool: {call['name']}"
            except Exception as error:  # report tool errors back to the LLM instead of crashing
                result = f"Tool error: {error}"
            if verbose:
                print(f"  [tool] {call['name']}({call['args']}) -> {str(result)[:200]}")
            if on_tool_call:
                on_tool_call(call["name"], call["args"], str(result))
            messages.append(ToolMessage(str(result), tool_call_id=call["id"]))

    return "Stopped: the agent did not finish within the step limit."
