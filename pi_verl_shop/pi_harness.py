"""Launch Pi (@earendil-works/pi-coding-agent) as a JSONL subprocess for ShopSimulator.

Supports both:
- mode="single_turn": shop_extension.ts (shop_reset, shop_act)
- mode="multi_turn_user": shop_multiturn_extension.ts (shop_reset, ask_shopper, shop_act)
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from .common import MULTI_TURN_SYSTEM_PROMPT, SINGLE_TURN_SYSTEM_PROMPT


class InfrastructureError(RuntimeError):
    """The harness could not produce a trustworthy rollout."""

    def __init__(self, message: str, *, result: "PiRunResult | None" = None) -> None:
        super().__init__(message)
        self.result = result


@dataclass
class PiRunResult:
    exit_code: int
    done: bool = False
    over: bool = False
    reward: float = 0.0
    env_idx: int | None = None
    reward_detail: dict[str, float] = field(default_factory=dict)
    purchase_asin: str | None = None
    goal_asin: str | None = None
    tool_calls: int = 0
    shopper_calls: int = 0
    shop_act_calls: int = 0
    error: str | None = None
    error_kind: str | None = None
    tool_errors: list[dict[str, str]] = field(default_factory=list)
    events: list[dict] = field(default_factory=list, repr=False)
    context_traces: list[dict] = field(default_factory=list, repr=False)


SINGLE_TURN_EXTENSION = Path(__file__).with_name("shop_extension.ts")
MULTI_TURN_EXTENSION = Path(__file__).with_name("shop_multiturn_extension.ts")
INFRASTRUCTURE_ERROR_PREFIX = "[shop_infrastructure]"
AGENT_ERROR_PREFIX = "[shop_agent]"

MINIMAL_PI_SETTINGS = {
    "compaction": {"enabled": False},
    "packages": [],
    "extensions": [],
    "skills": [],
    "prompts": [],
    "themes": [],
    "enableSkillCommands": False,
    "enableInstallTelemetry": False,
    "quietStartup": True,
}


def _event_details(event: dict) -> tuple[str | None, dict]:
    tool_name = event.get("toolName") or event.get("tool_name")
    result = event.get("result") or {}
    details = result.get("details") if isinstance(result, dict) else {}
    return tool_name, details if isinstance(details, dict) else {}


def _event_error_text(event: dict, tool_name: str | None) -> str:
    event_result = event.get("result") or {}
    content = event_result.get("content") if isinstance(event_result, dict) else None
    if isinstance(content, list):
        texts = [
            str(block.get("text"))
            for block in content
            if isinstance(block, dict) and block.get("text")
        ]
        if texts:
            return "\n".join(texts)
    return f"{tool_name or 'tool'} failed"


def _classify_tool_error(message: str) -> tuple[str, str]:
    if message.startswith(INFRASTRUCTURE_ERROR_PREFIX):
        return "infrastructure_error", message.removeprefix(INFRASTRUCTURE_ERROR_PREFIX).strip()
    if message.startswith(AGENT_ERROR_PREFIX):
        message = message.removeprefix(AGENT_ERROR_PREFIX).strip()
    return "agent_tool_error", message


def _is_terminal(result: PiRunResult) -> bool:
    return result.done or result.over


def parse_pi_event(result: PiRunResult, event: dict) -> None:
    event_type = event.get("type")
    if event_type == "tool_execution_end":
        result.tool_calls += 1
        tool_name, details = _event_details(event)
        if tool_name == "ask_shopper":
            result.shopper_calls += 1
        elif tool_name == "shop_act":
            result.shop_act_calls += 1
        if isinstance(details.get("env_idx"), int):
            result.env_idx = details["env_idx"]
        if tool_name == "shop_act":
            event_done = bool(details.get("done", False))
            event_over = bool(details.get("over", False))
            result.done = result.done or event_done
            result.over = result.over or event_over
            if event_done:
                result.reward = float(details.get("reward", 0.0) or 0.0)
                detail = details.get("reward_detail")
                if isinstance(detail, dict):
                    result.reward_detail = {
                        key: float(value)
                        for key, value in detail.items()
                        if isinstance(value, (int, float, bool))
                    }
                for attribute in ("purchase_asin", "goal_asin"):
                    value = details.get(attribute)
                    if isinstance(value, str) and value:
                        setattr(result, attribute, value)
        if event.get("isError"):
            kind, message = _classify_tool_error(_event_error_text(event, tool_name))
            result.tool_errors.append({
                "tool_name": tool_name or "tool",
                "kind": kind,
                "message": message,
            })
            if kind == "infrastructure_error" and not _is_terminal(result):
                result.error = message
                result.error_kind = kind
        if _is_terminal(result):
            result.error = None
            result.error_kind = None
    elif event_type == "message_end":
        message = event.get("message") or {}
        stop_reason = event.get("stopReason") or (message.get("stopReason") if isinstance(message, dict) else None)
        if stop_reason in {"error", "aborted"} and not _is_terminal(result):
            result.error = f"pi message ended with {stop_reason}"
            result.error_kind = "model_or_process_error"
    elif event_type == "agent_settled" and event.get("error") and not _is_terminal(result):
        result.error = str(event["error"])
        result.error_kind = "model_or_process_error"


async def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except asyncio.TimeoutError:
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass
        await proc.wait()


async def run_pi(
    *,
    session_id: str,
    task_id: int,
    adapter_url: str,
    env_url: str,
    prompt: str,
    timeout_sec: float,
    mode: str = "single_turn",
    shopper_url: str | None = None,
    if_persona: bool = False,
    keep_act_results: int = 0,
    max_obs_chars: int = 0,
    max_shopper_turns: int = 10,
    pi_bin: str = "pi",
    extension: str | Path | None = None,
    system_prompt: str | None = None,
    provider_id: str = "verl-adapter",
    model_id: str = "qwen3.5-2b",
    model_name: str = "Qwen3.5-2B (veRL/SGLang)",
    model_base_url: str | None = None,
    model_api_key: str | None = None,
    context_window: int = 32768,
    max_tokens: int = 2048,
    capture_events: bool = False,
    capture_event_types: set[str] | None = None,
    max_tool_calls: int | None = None,
) -> PiRunResult:
    if mode not in {"single_turn", "multi_turn_user"}:
        raise ValueError(f"unsupported mode: {mode}")

    if extension is None:
        extension = MULTI_TURN_EXTENSION if mode == "multi_turn_user" else SINGLE_TURN_EXTENSION
    if system_prompt is None:
        system_prompt = MULTI_TURN_SYSTEM_PROMPT if mode == "multi_turn_user" else SINGLE_TURN_SYSTEM_PROMPT
    tools_csv = "shop_reset,ask_shopper,shop_act" if mode == "multi_turn_user" else "shop_reset,shop_act"

    env = os.environ.copy()
    env.update({
        "SHOP_ENV_URL": env_url,
        "SHOP_TASK_ID": str(task_id),
        "SHOP_ROLLOUT_SESSION_ID": session_id,
        "SHOP_CONTEXT_KEEP_ACT_RESULTS": str(keep_act_results),
        "SHOP_MAX_OBS_CHARS": str(max_obs_chars),
        "SHOP_MAX_SHOPPER_TURNS": str(max_shopper_turns),
        "SHOP_IF_PERSONA": "1" if if_persona else "0",
    })
    if shopper_url:
        env["SHOPPER_URL"] = shopper_url

    agent_dir = tempfile.mkdtemp(prefix="shop-pi-verl-")
    context_trace_path = Path(agent_dir, "context-trace.jsonl")
    env["SHOP_CONTEXT_TRACE_PATH"] = str(context_trace_path)
    base_url = model_base_url or f"{adapter_url.rstrip('/')}/v1"
    api_key = model_api_key or "overridden-by-cli"
    models = {
        "providers": {
            provider_id: {
                "name": provider_id,
                "baseUrl": base_url,
                "apiKey": api_key,
                "api": "openai-completions",
                "compat": {
                    "supportsDeveloperRole": False,
                    "supportsReasoningEffort": False,
                    "supportsStore": False,
                    "maxTokensField": "max_tokens",
                },
                "models": [{
                    "id": model_id,
                    "name": model_name,
                    "reasoning": False,
                    "input": ["text"],
                    "contextWindow": context_window,
                    "maxTokens": max_tokens,
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                }],
            }
        }
    }
    Path(agent_dir, "models.json").write_text(json.dumps(models), encoding="utf-8")
    Path(agent_dir, "settings.json").write_text(json.dumps(MINIMAL_PI_SETTINGS), encoding="utf-8")
    env["PI_CODING_AGENT_DIR"] = agent_dir
    env["PI_OFFLINE"] = "1"
    env["PI_SKIP_VERSION_CHECK"] = "1"
    env["PI_TELEMETRY"] = "0"

    local_hosts = {"127.0.0.1", "localhost"}
    for url in (adapter_url, env_url, shopper_url or ""):
        if not url:
            continue
        try:
            if host := urlparse(url).hostname:
                local_hosts.add(host)
        except ValueError:
            pass
    existing = env.get("NO_PROXY") or env.get("no_proxy") or ""
    env["NO_PROXY"] = env["no_proxy"] = ",".join(sorted(local_hosts | {v for v in existing.split(",") if v}))

    command = [
        pi_bin,
        "--mode", "json",
        "-p", prompt,
        "--no-session",
        "--offline",
        "--no-approve",
        "--no-builtin-tools",
        "--no-extensions",
        "--extension", str(extension),
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--tools", tools_csv,
        "--system-prompt", system_prompt,
        "--model", f"{provider_id}/{model_id}",
    ]
    if model_api_key is None:
        command.extend(["--api-key", session_id])
    command.extend(["--thinking", "off"])

    try:
        proc = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=True,
            limit=16 * 1024 * 1024,
        )
    except (OSError, ValueError) as exc:
        shutil.rmtree(agent_dir, ignore_errors=True)
        raise InfrastructureError(f"cannot start pi: {exc}") from exc

    parsed = PiRunResult(exit_code=-1)
    terminal_event = asyncio.Event()

    async def consume_stdout() -> None:
        assert proc.stdout is not None
        async for raw_line in proc.stdout:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                if capture_events and (capture_event_types is None or event.get("type") in capture_event_types):
                    parsed.events.append(event)
                parse_pi_event(parsed, event)
                if _is_terminal(parsed):
                    terminal_event.set()
                elif max_tool_calls is not None and parsed.tool_calls >= max_tool_calls:
                    parsed.error = f"pi reached max tool calls ({max_tool_calls})"
                    parsed.error_kind = "model_or_process_error"
                    terminal_event.set()

    stdout_task = asyncio.create_task(consume_stdout())
    assert proc.stderr is not None
    stderr_task = asyncio.create_task(proc.stderr.read())
    proc_wait_task = asyncio.create_task(proc.wait())
    done_wait_task = asyncio.create_task(terminal_event.wait())
    stderr_bytes = b""
    try:
        finished, _ = await asyncio.wait(
            {proc_wait_task, done_wait_task},
            timeout=timeout_sec,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not finished:
            raise asyncio.TimeoutError
        if done_wait_task in finished and proc.returncode is None:
            await _terminate_process_group(proc)
        else:
            await proc_wait_task
        await stdout_task
        stderr_bytes = await stderr_task
    except asyncio.TimeoutError as exc:
        stdout_task.cancel()
        await _terminate_process_group(proc)
        await asyncio.gather(stdout_task, return_exceptions=True)
        stderr_bytes = await stderr_task
        parsed.error = f"pi exceeded wall-clock timeout ({timeout_sec}s)"
        parsed.error_kind = "infrastructure_error"
        raise InfrastructureError(parsed.error, result=parsed) from exc
    finally:
        if context_trace_path.exists():
            try:
                parsed.context_traces = [
                    json.loads(line)
                    for line in context_trace_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except (OSError, json.JSONDecodeError) as exc:
                if not _is_terminal(parsed):
                    parsed.error = parsed.error or f"invalid context trace: {exc}"
                    parsed.error_kind = parsed.error_kind or "infrastructure_error"
        for task in (proc_wait_task, done_wait_task):
            if not task.done():
                task.cancel()
        shutil.rmtree(agent_dir, ignore_errors=True)

    parsed.exit_code = 0 if _is_terminal(parsed) else int(proc.returncode or 0)
    stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
    if parsed.exit_code != 0 and not _is_terminal(parsed):
        parsed.error = parsed.error or f"pi exited {parsed.exit_code}: {stderr[-500:]}"
        parsed.error_kind = parsed.error_kind or "model_or_process_error"
    return parsed
