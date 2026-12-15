"""Run the proposer search through the GitHub Copilot CLI (`copilot -p`) instead of an LLM API.

Each turn is one stateless, tool-less CLI call in an empty temporary directory, so the model sees
only the prompt built here (public evidence, completed evaluations, status) and no files.
"""

import json
import re
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from controller.progress import logger
from controller.proposer import SYSTEM_PROMPT
from controller.search import ProposalRejected, SearchController

PROVIDER = "copilot-cli"
TURN_TIMEOUT_S = 300

ACTION_FORMAT = """Reply with exactly one JSON object and nothing else (no prose, no code fence):
{"action": "evaluate_hypothesis", "hypothesis": {"kind": "homogeneous"}, "reason": "..."}
{"action": "evaluate_hypothesis", "hypothesis": {"kind": "band", "orientation": "vertical" | "horizontal", "center_fraction": 0.4, "width_fraction": 0.2}, "reason": "..."}
{"action": "finish_search", "outcome": "adequate" | "inadequate" | "uncertain", "reason": "..."}"""  # noqa: E501


def run_copilot_search(search: SearchController, model: str) -> None:
    """Evaluate the baseline, then run bounded Copilot CLI turns until the search is frozen."""
    cli_model = model.removeprefix(f"{PROVIDER}:").strip() or "auto"
    search.evaluate({"kind": "homogeneous"}, "Predeclared initial homogeneous hypothesis")
    directory = search.output / "proposer"
    directory.mkdir(exist_ok=False)
    evidence = search.public_evidence()
    feedback = ""
    stop_reason, stop_detail = "finished", "Model froze the search decision"
    with (directory / "messages.jsonl").open("x", encoding="utf-8") as transcript:
        while not search.snapshot()["closed"]:
            if search.snapshot()["remaining_model_calls"] <= 0:
                stop_reason, stop_detail = (
                    "request_limit",
                    "Proposer reached its model-request limit",
                )
                break
            snapshot = search.snapshot()
            prompt = _prompt(evidence, snapshot, feedback)
            call_id = "mc_" + uuid4().hex
            search.record_model_call(call_id=call_id, provider=PROVIDER, model=cli_model)
            reply = _ask_copilot(prompt, cli_model)
            _record(transcript, call_id, prompt, reply)
            feedback = _apply(search, reply)
        if not search.snapshot()["closed"]:
            search.finish("uncertain", "Host stopped at its model-request limit")
    if stop_reason != "finished":
        logger.warning("Proposer stopped: %s", stop_detail)


def _prompt(evidence: dict[str, object], snapshot: dict[str, object], feedback: str) -> str:
    status = {key: value for key, value in snapshot.items() if key != "evaluations"}
    parts = [
        SYSTEM_PROMPT,
        ACTION_FORMAT,
        "Public evidence:\n" + json.dumps(evidence, allow_nan=False),
        "Completed evaluations:\n" + json.dumps(snapshot["evaluations"], allow_nan=False),
        "Current search status:\n" + json.dumps(status, allow_nan=False),
    ]
    if feedback:
        parts.append("Your previous reply was rejected: " + feedback)
    parts.append(
        "Choose one action and explain why. Truth and protected final evaluation remain unavailable."
    )
    return "\n\n".join(parts)


def _ask_copilot(prompt: str, model: str) -> str:
    with tempfile.TemporaryDirectory() as empty_directory:
        result = subprocess.run(
            [
                "copilot",
                "-p",
                prompt,
                "--silent",
                "--model",
                model,
                "--available-tools",  # no values: the model gets no tools at all
                "--no-custom-instructions",
                "--disable-builtin-mcps",
                "--no-ask-user",
            ],
            cwd=Path(empty_directory),
            capture_output=True,
            text=True,
            timeout=TURN_TIMEOUT_S,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"copilot CLI failed (exit {result.returncode}): {result.stderr[:300]}")
    return result.stdout


def _apply(search: SearchController, reply: str) -> str:
    """Execute the reply's action; return correction feedback for the next turn, or ''."""
    action = _parse_action(reply)
    if action is None:
        return "No valid JSON object found. " + ACTION_FORMAT
    reason = action.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return "reason must be a non-empty string."
    try:
        if action.get("action") == "evaluate_hypothesis":
            search.evaluate(action.get("hypothesis"), reason)
        elif action.get("action") == "finish_search":
            search.finish(str(action.get("outcome")), reason)
        else:
            return "action must be evaluate_hypothesis or finish_search."
    except (ProposalRejected, ValueError) as error:
        return str(error)
    return ""


def _parse_action(reply: str) -> dict[str, object] | None:
    text = re.sub(r"```(?:json)?", "", reply)
    start = text.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _record(transcript, call_id: str, prompt: str, reply: str) -> None:
    transcript.write(
        json.dumps({"event": "turn", "model_call_id": call_id, "prompt": prompt, "reply": reply})
        + "\n"
    )
    transcript.flush()
