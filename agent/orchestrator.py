"""
ReAct agent orchestrator.

Implements a Thought -> Action -> Observation loop:
  1. LLM receives the user question + MCP tool schemas from MCPHub.
  2. LLM outputs a structured JSON action (tool name + args) or a final answer.
  3. The orchestrator dispatches the action via MCPHub.call_tool().
  4. The result (Observation) is fed back to the LLM.
  5. Loop continues until LLM outputs final_answer or max_steps is reached.

All tool calls go through MCPHub, which routes them to the appropriate
in-process FastMCP server.  No MCP tool functions are imported directly.
"""
from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from typing import Any

from .dial_client import LLMClient
from .mcp_hub import MCPHub


# ---------------------------------------------------------------------------
# ReAct step types
# ---------------------------------------------------------------------------

@dataclass
class Step:
    kind: str          # "thought" | "action" | "observation" | "answer" | "error"
    content: str
    tool_name: str = ""
    tool_args: dict = field(default_factory=dict)
    tool_result: Any = None


@dataclass
class RunResult:
    answer: str
    steps: list[Step]


# ---------------------------------------------------------------------------
# System prompt template
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = textwrap.dedent("""\
    You are a helpful assistant with access to real-time weather and news tools via MCP.

    Today's date: {today}

    Available MCP tools:
    {tool_schemas}

    Instructions:
    - To call a tool, respond with ONLY a JSON object:
      {{"thought": "<your reasoning>", "action": "<tool_name>", "args": {{...}}}}
    - When you have enough information, respond with ONLY:
      {{"thought": "<your reasoning>", "final_answer": "<complete answer>"}}
    - Never mix JSON with prose. Every response must be valid JSON.
    - Use tools whenever the question requires current data (weather, news).
    - For locations in Switzerland, prefer meteoswiss* tools over get_current_weather.
    - Keep answers concise and factual.
    - When constructing date arguments for tools, use today's date as the reference point.
    - Always mention specific dates, numbers, or values from tool results in your final answer.
""")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run(question: str, client: LLMClient, hub: MCPHub, max_steps: int = 6) -> RunResult:
    """
    Execute the ReAct loop for a user question.

    Args:
        question:  User's question.
        client:    LLMClient instance (OpenAI or DIAL).
        hub:       MCPHub providing access to weather and news MCP servers.
        max_steps: Maximum number of Thought-Action-Observation cycles.

    Returns:
        RunResult with the final answer and the full step trace.
    """
    from datetime import date
    today = date.today().isoformat()
    tools_json = json.dumps(hub.list_tools(), indent=2)
    system = _SYSTEM_PROMPT.format(tool_schemas=tools_json, today=today)

    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    steps: list[Step] = [Step(kind="system", content=system)]

    for _ in range(max_steps):
        raw = client.chat(messages, temperature=0.0, max_tokens=1024)

        try:
            parsed = _parse_json(raw)
        except ValueError as exc:
            steps.append(Step(kind="error", content=f"JSON parse error: {exc}\nRaw: {raw}"))
            break

        thought = parsed.get("thought", "")

        # Final answer branch
        if "final_answer" in parsed:
            if thought:
                steps.append(Step(kind="thought", content=thought))
            steps.append(Step(kind="answer", content=parsed["final_answer"]))
            return RunResult(answer=parsed["final_answer"], steps=steps)

        # Action branch
        action = parsed.get("action", "")
        args = parsed.get("args", {})

        if not action:
            # LLM emitted JSON without a valid action - treat as a thinking step and retry
            if thought:
                steps.append(Step(kind="thought", content=thought))
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "Please respond with a valid JSON action or final_answer."})
            continue

        if thought:
            steps.append(Step(kind="thought", content=thought))
        steps.append(Step(
            kind="action",
            content=f"{action}({_args_repr(args)})",
            tool_name=action,
            tool_args=args,
        ))

        try:
            result = hub.call_tool(action, args)
            obs = json.dumps(result, indent=2)
            steps.append(Step(
                kind="observation",
                content=obs,
                tool_name=action,
                tool_result=result,
            ))
        except Exception as exc:
            obs = f"Tool error: {exc}"
            steps.append(Step(kind="error", content=obs))

        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": f"Observation:\n{obs}"})

    fallback = "I was unable to produce a complete answer within the allowed steps."
    steps.append(Step(kind="answer", content=fallback))
    return RunResult(answer=fallback, steps=steps)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_json(text: str) -> dict:
    """Extract and parse the first JSON object from LLM output."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in response")
    return json.loads(text[start : end + 1])


def _args_repr(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())
