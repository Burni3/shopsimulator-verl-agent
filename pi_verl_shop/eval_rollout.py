#!/usr/bin/env python3
"""Standalone Pi + ShopSimulator evaluator against any OpenAI-compatible model endpoint (e.g. SGLang)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from .common import MULTI_TURN_SYSTEM_PROMPT, MULTI_TURN_USER_PROMPT, SINGLE_TURN_SYSTEM_PROMPT, SINGLE_TURN_USER_PROMPT, official_metrics
from .pi_harness import InfrastructureError, run_pi


async def eval_one(
    *,
    task_id: int,
    args: argparse.Namespace,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    async with sem:
        sid = f"eval-{args.mode}-{task_id}-{secrets.token_hex(4)}"
        t0 = time.monotonic()
        prompt = MULTI_TURN_USER_PROMPT if args.mode == "multi_turn_user" else SINGLE_TURN_USER_PROMPT
        sys_prompt = MULTI_TURN_SYSTEM_PROMPT if args.mode == "multi_turn_user" else SINGLE_TURN_SYSTEM_PROMPT
        try:
            r = await run_pi(
                session_id=sid,
                task_id=task_id,
                adapter_url="http://127.0.0.1:1",
                env_url=args.env_url,
                shopper_url=args.shopper_url if args.mode == "multi_turn_user" else None,
                mode=args.mode,
                keep_act_results=args.keep_act_results,
                max_obs_chars=args.max_obs_chars,
                max_shopper_turns=args.max_shopper_turns,
                pi_bin=os.environ.get("PI_BIN", "pi"),
                prompt=prompt,
                system_prompt=sys_prompt,
                timeout_sec=args.timeout,
                provider_id="eval-sglang",
                model_id=args.model_id,
                model_name=args.model_id,
                model_base_url=args.model_base_url,
                model_api_key=args.api_key,
                context_window=args.context_window,
                max_tokens=args.max_tokens,
                max_tool_calls=args.max_turns,
            )
            row = {
                "task_id": task_id,
                "done": r.done,
                "over": r.over,
                "reward": r.reward if r.done else 0.0,
                "reward_detail": r.reward_detail,
                "purchase_asin": r.purchase_asin,
                "goal_asin": r.goal_asin,
                "tool_calls": r.tool_calls,
                "shopper_calls": r.shopper_calls,
                "shop_act_calls": r.shop_act_calls,
                "error": r.error,
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
        except InfrastructureError as exc:
            r = exc.result
            row = {
                "task_id": task_id,
                "done": False,
                "over": False,
                "reward": 0.0,
                "reward_detail": {},
                "purchase_asin": None,
                "goal_asin": None,
                "tool_calls": r.tool_calls if r else 0,
                "shopper_calls": r.shopper_calls if r else 0,
                "shop_act_calls": r.shop_act_calls if r else 0,
                "error": str(exc),
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
        print(
            f"[eval:{args.mode}] task={task_id} done={row['done']} reward={row['reward']:.3f} "
            f"shopper={row['shopper_calls']} act={row['shop_act_calls']} err={row['error']}",
            flush=True,
        )
        return row


async def async_main(args: argparse.Namespace) -> None:
    task_ids = [
        int(json.loads(line)["metadata"]["task_id"])
        for line in args.tasks.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        task_ids = task_ids[: args.limit]
    sem = asyncio.Semaphore(args.concurrency)
    results = await asyncio.gather(*(eval_one(task_id=tid, args=args, sem=sem) for tid in task_ids))
    summary = {
        "mode": args.mode,
        "model_id": args.model_id,
        "tasks": len(task_ids),
        "metrics": official_metrics(results),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ShopSimulator model via Pi")
    parser.add_argument("--mode", choices=("single_turn", "multi_turn_user"), required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model-id", default="default")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--env-url", default="http://127.0.0.1:5000/api/shop_agent")
    parser.add_argument("--shopper-url", default="http://127.0.0.1:5001/api/shopper")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-shopper-turns", type=int, default=8)
    parser.add_argument("--keep-act-results", type=int, default=0)
    parser.add_argument("--max-obs-chars", type=int, default=0)
    parser.add_argument("--context-window", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=240.0)
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
