#!/usr/bin/env python3
"""Parallel, resumable teacher-data collector for Multi-Turn User-Interactive ShopSimulator.

Three-party interaction:
  Teacher Agent (via Pi + shop_multiturn_extension.ts)
    <-> ShopperServer (port 5001, holds hidden full instruction + goal_options)
    <-> ShopSimulator (port 5000, strips leaked Instruction header from shop_act obs)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .common import MULTI_TURN_SYSTEM_PROMPT, MULTI_TURN_USER_PROMPT
from .pi_harness import InfrastructureError, run_pi

AUTHORITATIVE_EVENT_TYPES = {
    "session", "agent_start", "agent_end", "turn_start", "turn_end",
    "message_end", "tool_execution_start", "tool_execution_end",
}


def read_tasks(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = int((row.get("metadata") or {})["task_id"])
        if tid in seen:
            continue
        seen.add(tid)
        rows.append(row)
    return rows


def authoritative_messages(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for event in events:
        if event.get("type") != "message_end":
            continue
        msg = event.get("message")
        if not isinstance(msg, dict) or not msg.get("role"):
            continue
        cleaned = json.loads(json.dumps(msg, ensure_ascii=False))
        if cleaned.get("role") == "assistant" and isinstance(cleaned.get("content"), list):
            cleaned["content"] = [
                part for part in cleaned["content"]
                if not isinstance(part, dict) or part.get("type") != "thinking"
            ]
        messages.append(cleaned)
    return messages


def evaluate_multiturn_candidate(candidate: dict[str, Any], min_reward: float) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if candidate.get("error"):
        reasons.append("runtime_error")
    if not candidate.get("done"):
        reasons.append("not_done")
    if float(candidate.get("reward", 0.0) or 0.0) < min_reward:
        reasons.append("reward_below_threshold")

    tool_names: list[str] = []
    for event in candidate.get("events") or []:
        if event.get("type") == "tool_execution_end":
            name = event.get("toolName") or event.get("tool_name")
            tool_names.append(str(name or ""))
            if event.get("isError"):
                reasons.append("tool_error")
            if name not in {"shop_reset", "ask_shopper", "shop_act"}:
                reasons.append("illegal_tool")

    if tool_names.count("shop_reset") != 1:
        reasons.append("reset_count")
    if tool_names and tool_names[0] != "shop_reset":
        reasons.append("reset_not_first")
    if tool_names.count("ask_shopper") < 1:
        reasons.append("no_shopper_interaction")
    if tool_names.count("shop_act") < 1:
        reasons.append("no_shop_act")
    return not reasons, sorted(set(reasons))


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


async def collect_one(
    *,
    row: dict[str, Any],
    sample_id: int,
    args: argparse.Namespace,
    api_key: str,
) -> dict[str, Any]:
    task_id = int(row["metadata"]["task_id"])
    trajectory_id = f"mt-sft-{task_id:06d}-{sample_id:03d}"
    dest = args.output_dir / "raw" / f"{task_id:06d}" / f"{sample_id:03d}.json"
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    sid = f"mt-collect-{trajectory_id}-{random.getrandbits(32):08x}"
    try:
        result = await run_pi(
            session_id=sid,
            task_id=task_id,
            adapter_url="http://127.0.0.1:1",
            env_url=args.env_url,
            shopper_url=args.shopper_url,
            mode="multi_turn_user",
            if_persona=args.if_persona,
            keep_act_results=0,
            max_obs_chars=args.max_obs_chars,
            max_shopper_turns=args.max_shopper_turns,
            pi_bin=os.environ.get("PI_BIN", "pi"),
            prompt=MULTI_TURN_USER_PROMPT,
            system_prompt=MULTI_TURN_SYSTEM_PROMPT,
            timeout_sec=args.timeout,
            provider_id="teacher",
            model_id=args.model,
            model_name=args.model,
            model_base_url=args.base_url,
            model_api_key=api_key,
            context_window=128000,
            max_tokens=2048,
            capture_events=True,
            capture_event_types=AUTHORITATIVE_EVENT_TYPES,
            max_tool_calls=args.max_turns,
        )
        final = {
            "exit_code": result.exit_code,
            "done": result.done,
            "over": result.over,
            "reward": result.reward,
            "reward_detail": result.reward_detail,
            "purchase_asin": result.purchase_asin,
            "goal_asin": result.goal_asin,
            "tool_calls": result.tool_calls,
            "shopper_calls": result.shopper_calls,
            "shop_act_calls": result.shop_act_calls,
            "error": result.error,
            "events": result.events,
        }
    except InfrastructureError as exc:
        r = exc.result
        final = {
            "exit_code": r.exit_code if r else -1,
            "done": r.done if r else False,
            "over": r.over if r else False,
            "reward": r.reward if r else 0.0,
            "reward_detail": r.reward_detail if r else {},
            "purchase_asin": r.purchase_asin if r else None,
            "goal_asin": r.goal_asin if r else None,
            "tool_calls": r.tool_calls if r else 0,
            "shopper_calls": r.shopper_calls if r else 0,
            "shop_act_calls": r.shop_act_calls if r else 0,
            "error": str(exc),
            "events": r.events if r else [],
        }

    messages = [{"role": "system", "content": MULTI_TURN_SYSTEM_PROMPT}] + authoritative_messages(final["events"])
    candidate = {
        "schema_version": 1,
        "mode": "multi_turn_user",
        "trajectory_id": trajectory_id,
        "task_id": task_id,
        "sample_id": sample_id,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "messages": messages,
        **final,
    }
    accepted, reasons = evaluate_multiturn_candidate(candidate, args.min_reward)
    candidate["accepted"] = accepted
    candidate["rejection_reasons"] = reasons
    await asyncio.to_thread(atomic_write_json, dest, candidate)
    print(
        f"[collect_multiturn] task={task_id} done={candidate['done']} reward={candidate['reward']:.3f} "
        f"shopper_calls={candidate['shopper_calls']} shop_act={candidate['shop_act_calls']} "
        f"accepted={accepted} reasons={reasons}",
        flush=True,
    )
    return candidate


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_tasks(args.tasks)[args.task_offset :]
    if args.task_limit > 0:
        rows = rows[: args.task_limit]

    api_key = args.api_key
    if not api_key and args.api_key_file and args.api_key_file.exists():
        api_key = args.api_key_file.read_text(encoding="utf-8").splitlines()[0].strip()
    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Teacher API key missing (pass --api-key, --api-key-file, or OPENAI_API_KEY)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)

    async def guarded(row: dict[str, Any], sample_id: int) -> dict[str, Any]:
        async with sem:
            return await collect_one(row=row, sample_id=sample_id, args=args, api_key=api_key)

    await asyncio.gather(*(guarded(row, sid) for row in rows for sid in range(args.samples_per_task)))
    candidates = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((args.output_dir / "raw").rglob("*.json"))
    ]
    accepted = [c for c in candidates if c.get("accepted")]
    with (args.output_dir / "accepted.jsonl").open("w", encoding="utf-8") as fh:
        for c in accepted:
            fh.write(json.dumps({
                "messages": c["messages"],
                "metadata": {
                    "trajectory_id": c["trajectory_id"],
                    "task_id": c["task_id"],
                    "mode": "multi_turn_user",
                    "reward": c["reward"],
                    "shopper_calls": c["shopper_calls"],
                    "shop_act_calls": c["shop_act_calls"],
                },
            }, ensure_ascii=False) + "\n")

    summary = {
        "mode": "multi_turn_user",
        "teacher_model": args.model,
        "candidates": len(candidates),
        "accepted": len(accepted),
        "acceptance_rate": round(len(accepted) / len(candidates), 4) if candidates else 0.0,
        "mean_reward_all": round(sum(float(c.get("reward", 0.0) or 0.0) for c in candidates) / max(1, len(candidates)), 4),
        "mean_reward_accepted": round(sum(float(c.get("reward", 0.0) or 0.0) for c in accepted) / max(1, len(accepted)), 4),
        "mean_shopper_calls_accepted": round(sum(int(c.get("shopper_calls", 0)) for c in accepted) / max(1, len(accepted)), 2),
        "rejection_reasons": dict(Counter(r for c in candidates for r in c.get("rejection_reasons", []))),
    }
    atomic_write_json(args.output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect multi-turn user-interactive SFT teacher trajectories")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://fast.smartaipro.cn/v1"))
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-file", type=Path, default=None)
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-6.1-terra"))
    parser.add_argument("--env-url", default="http://127.0.0.1:5000/api/shop_agent")
    parser.add_argument("--shopper-url", default="http://127.0.0.1:5001/api/shopper")
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--task-limit", type=int, default=32)
    parser.add_argument("--samples-per-task", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--max-shopper-turns", type=int, default=8)
    parser.add_argument("--max-obs-chars", type=int, default=1800)
    parser.add_argument("--min-reward", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--if-persona", action="store_true")
    args = parser.parse_args()
    if not args.base_url.rstrip("/").endswith("/v1"):
        args.base_url = args.base_url.rstrip("/") + "/v1"
    summary = asyncio.run(async_main(args))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
