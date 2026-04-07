"""
Evaluation module: two metrics assessed by LLM-as-judge.

Metrics:
  1. Answer Relevancy (0.0-1.0)
     Does the answer actually address the question and use real data?
     Rubric: 1.0=complete, 0.7=mostly relevant, 0.5=partial, 0.0=off-topic.

  2. Tool Selection Accuracy (0 or 1)
     Did the agent invoke the expected_tool category (weather vs news)?
     Binary: 1 if any action step used the correct tool family, 0 otherwise.

Both mirror the LLM-as-judge pattern from module-3.2-rag evaluation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .dial_client import LLMClient
from .orchestrator import RunResult


@dataclass
class EvalScore:
    question_id: str
    question: str
    answer: str
    relevancy: float         # 0.0-1.0
    tool_accuracy: float     # 0.0-1.0 (F1 over exact tool names)
    expected_tool: list[str]
    tools_used: list[str]
    judge_prompt: str        # full prompt sent to judge LLM
    judge_response: str      # raw response from judge LLM
    judge_reason: str        # parsed rationale sentence
    react_steps: list[dict]  # [{kind, tool_name, content}, ...]

    @property
    def average(self) -> float:
        return (self.relevancy + self.tool_accuracy) / 2

    def as_dict(self) -> dict:
        return {
            "id": self.question_id,
            "question": self.question,
            "answer": self.answer,
            "relevancy": round(self.relevancy, 3),
            "tool_accuracy": round(self.tool_accuracy, 3),
            "average": round(self.average, 3),
            "expected_tool": self.expected_tool,
            "tools_used": self.tools_used,
        }


# ---------------------------------------------------------------------------
# LLM-as-judge prompt
# ---------------------------------------------------------------------------

_RELEVANCY_PROMPT = """\
You are evaluating whether an AI assistant's answer adequately addresses a user question.

Question: {question}

Answer: {answer}

Scoring criteria (0.0 to 1.0):
- 1.0 = Answer fully addresses the question with specific data retrieved from tools (dates, numbers, names).
- 0.7 = Answer mostly addresses the question but misses some detail or is slightly incomplete.
- 0.5 = Answer is partially relevant or too vague to be useful.
- 0.3 = Answer barely addresses the question.
- 0.0 = Answer is completely off-topic, fabricated without tool data, or refuses to answer.

Do NOT penalize for missing explicit confirmation of data freshness - presence of specific
numbers or dates in the answer is sufficient evidence that real tool data was used.

Return ONLY a JSON object with this exact format:
{{"score": <float 0.0-1.0>, "reason": "<one sentence>"}}

No markdown, no explanation outside the JSON."""


def _score_relevancy(
    question: str, answer: str, client: LLMClient
) -> tuple[float, str, str, str]:
    """Returns (score, reason, prompt_sent, raw_response)."""
    prompt = _RELEVANCY_PROMPT.format(question=question, answer=answer)
    raw = client.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=256,
    )
    try:
        start = raw.find("{")
        end = raw.rfind("}")
        parsed = json.loads(raw[start : end + 1])
        return float(parsed.get("score", 0.0)), str(parsed.get("reason", "")), prompt, raw
    except Exception:
        return 0.0, f"Parse error: {raw[:100]}", prompt, raw


def _tools_used(result: RunResult) -> list[str]:
    """Extract tool names from action steps in the ReAct trace."""
    return [s.tool_name for s in result.steps if s.kind == "action" and s.tool_name]


def _tool_accuracy(used: list[str], expected: list[str]) -> float:
    """
    F1 score over exact tool names.

    - precision = matched / len(used)     penalizes extra (unnecessary) tools
    - recall    = matched / len(expected) penalizes missing tools
    - F1        = harmonic mean of both

    Examples:
      expected=[A, B], used=[A, B]    -> 1.0  (perfect)
      expected=[A, B], used=[A]       -> 0.67 (missing B)
      expected=[A, B], used=[A, B, C] -> 0.80 (extra C)
      expected=[A, B], used=[C]       -> 0.0  (completely wrong)
      expected=[A],    used=[]        -> 0.0  (nothing called)
    """
    if not expected and not used:
        return 1.0
    if not expected or not used:
        return 0.0
    expected_set = set(expected)
    used_set = set(used)
    matched = len(expected_set & used_set)
    precision = matched / len(used_set)
    recall = matched / len(expected_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate(
    question_id: str,
    question: str,
    expected_tool: list[str],
    result: RunResult,
    client: LLMClient,
) -> EvalScore:
    """Score a single question's RunResult on both metrics."""
    used = _tools_used(result)
    relevancy, reason, judge_prompt, judge_response = _score_relevancy(
        question, result.answer, client
    )
    accuracy = _tool_accuracy(used, expected_tool)
    react_steps = [
        {"kind": s.kind, "tool_name": s.tool_name or "", "content": s.content}
        for s in result.steps
    ]
    return EvalScore(
        question_id=question_id,
        question=question,
        answer=result.answer,
        relevancy=relevancy,
        tool_accuracy=accuracy,
        expected_tool=expected_tool,
        tools_used=used,
        judge_prompt=judge_prompt,
        judge_response=judge_response,
        judge_reason=reason,
        react_steps=react_steps,
    )


def summary(scores: list[EvalScore]) -> dict:
    """Aggregate metrics across all evaluated questions."""
    if not scores:
        return {}
    n = len(scores)
    return {
        "n": n,
        "avg_relevancy": round(sum(s.relevancy for s in scores) / n, 3),
        "avg_tool_accuracy": round(sum(s.tool_accuracy for s in scores) / n, 3),  # avg F1
        "avg_overall": round(sum(s.average for s in scores) / n, 3),
    }
