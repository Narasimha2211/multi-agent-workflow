"""Agents that follow a script instead of calling a model. Everything else, including the tools, is real.

Whatever the goal, they compare two hosting plans, save a report (which needs approval), and write a summary
that the reviewer sends back once. Each answer depends only on the request, so any worker can continue a run.
"""

from __future__ import annotations

import json
import re
import time
from uuid import uuid4

from pydantic import JsonValue

from maw.llm.base import LLMRequest, LLMResponse, Message, ToolCall, Usage
from maw.llm.metering import ModelHandle
from maw.runtime.runner import Agents
from maw.settings import Settings
from maw.tools.builtin import create_registry

GOAL = "Compare the yearly cost of the Basic and Pro hosting plans, and save a short report"
PLAN_SUMMARY = "Scripted demo: compare two hosting plans, save a report, and summarize it"
REPORT_PATH = "reports/hosting.md"

COMPARE = "Work out what each hosting plan costs per year."
SAVE = f"Save the comparison to {REPORT_PATH}."
SUMMARIZE = "Summarize the comparison and recommend a plan."

BASIC = "12 * 29 + 90"
PRO = "12 * 35"

PLAN: dict[str, JsonValue] = {
    "summary": PLAN_SUMMARY,
    "tasks": [
        {
            "id": "compare_costs",
            "objective": COMPARE,
            "worker": "research",
            "depends_on": [],
            "acceptance_criteria": ["Gives the yearly cost of both plans"],
        },
        {
            "id": "save_report",
            "objective": SAVE,
            "worker": "research",
            "depends_on": ["compare_costs"],
            "acceptance_criteria": ["Says whether the report was saved"],
        },
        {
            "id": "summarize",
            "objective": SUMMARIZE,
            "worker": "writer",
            "depends_on": ["compare_costs", "save_report"],
            "acceptance_criteria": ["Recommends one plan and says why"],
        },
    ],
}
MEMORY: dict[str, JsonValue] = {
    "kind": "fact",
    "text": "The Pro hosting plan is cheaper per year than Basic, because Basic has a setup fee",
    "confidence": 0.9,
}


class DemoLLM:
    """Implements ``LLMClient``."""

    def __init__(self, delay_s: float = 0.4) -> None:
        self._delay_s = delay_s  # so that a person can follow the run

    def complete(self, request: LLMRequest) -> LLMResponse:
        time.sleep(self._delay_s)
        message = _reply(request)
        characters = sum(len(m.content) for m in request.messages)
        usage = Usage(input_tokens=characters // 4, output_tokens=len(message.model_dump_json()) // 4)
        return LLMResponse(message=message, usage=usage, model="scripted-demo")


def demo_agents(settings: Settings) -> Agents:
    model = ModelHandle(DemoLLM(), "scripted-demo")
    return Agents(planner=model, worker=model, reviewer=model, tools=create_registry(settings))


def _reply(request: LLMRequest) -> Message:
    prompt = request.messages[1].content
    match request.require_tool:
        case "submit_plan":
            return _call("submit_plan", PLAN)
        case "submit_review":
            return _review(prompt)
        case "save_memories":
            return _call("save_memories", {"memories": [MEMORY]})
    if f"Your task:\n{COMPARE}\n" in prompt:
        return _compare(request)
    if f"Your task:\n{SAVE}\n" in prompt:
        return _save(request, prompt)
    revised = any(message.role == "user" for message in request.messages[2:])
    return _summarize(prompt, revised=revised)


def _compare(request: LLMRequest) -> Message:
    results = [
        match[1]
        for message in request.messages
        if message.role == "tool" and (match := re.search(r'"result": ([\d.]+)', message.content))
    ]
    match results:
        case []:
            return _call("calculator", {"expression": BASIC})
        case [_]:
            return _call("calculator", {"expression": PRO})
    basic, pro, *_ = results
    return _say(
        "| Plan | Price | Cost per year |\n"
        "|---|---|---|\n"
        f"| Basic | $29 a month + $90 setup | ${basic} |\n"
        f"| Pro | $35 a month | ${pro} |"
    )


def _save(request: LLMRequest, prompt: str) -> Message:
    answers = [message.content for message in request.messages if message.role == "tool"]
    if not answers:
        table = "\n".join(line for line in prompt.splitlines() if line.startswith("|"))
        report = f"# Hosting plans\n\n{table}\n"
        return _call("write_file", {"path": REPORT_PATH, "content": report, "overwrite": True})
    if "bytes_written" in answers[-1]:
        return _say(f"The report was saved to {REPORT_PATH}.")
    return _say("The report was not saved.")


def _summarize(prompt: str, *, revised: bool) -> Message:
    if not revised:
        return _say("Both plans were compared.")  # misses the point, so that the reviewer has work to do
    costs = re.findall(r"^\| (?:Basic|Pro) \|.*\| (\$[\d.]+) \|$", prompt, re.MULTILINE)
    basic, pro = costs[:2]
    report = (
        f"The full table is in `{REPORT_PATH}`."
        if "The report was saved" in prompt
        else "The report was not saved."
    )
    return _say(
        f"**Recommendation: Pro.** It costs {pro} a year and Basic costs {basic}, "
        f"because Basic adds a setup fee.\n\n{report}"
    )


def _review(prompt: str) -> Message:
    _, _, result = prompt.rpartition("Result to review:\n")
    passed = "Both plans were compared." not in result
    return _call(
        "submit_review",
        {
            "criteria": [
                {
                    "criterion": 1,
                    "passed": passed,
                    "evidence": "Stated in the result" if passed else "No plan is recommended",
                }
            ],
            "confidence": 0.95,
            "feedback": "Meets the criterion." if passed else "Recommend one plan, with both costs.",
        },
    )


def _say(content: str) -> Message:
    return Message(role="assistant", content=content)


def _call(name: str, arguments: dict[str, JsonValue]) -> Message:
    call = ToolCall(id=f"call_{uuid4().hex}", name=name, arguments_json=json.dumps(arguments))
    return Message(role="assistant", tool_calls=(call,))
