#!/usr/bin/env python3
"""Convert ShopSimulator teacher trajectories & task splits into veRL Parquet datasets.

Supports two subcommands:
1. `sft`: Converts `accepted.jsonl` (single_turn or multi_turn_user) into veRL
   MultiTurnSFTDataset-compatible `train.parquet` and `val.parquet`.
2. `rl`: Converts task JSONL (`rl_500.jsonl`, `official_test_200.jsonl`) into veRL
   RLHFDataset + AgentLoopManager-compatible `train.parquet` / `val.parquet`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from .common import (
    MULTI_TURN_SYSTEM_PROMPT,
    MULTI_TURN_TOOLS,
    MULTI_TURN_USER_PROMPT,
    SINGLE_TURN_SYSTEM_PROMPT,
    SINGLE_TURN_TOOLS,
    SINGLE_TURN_USER_PROMPT,
)


def _text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    return "".join(
        str(part.get("text", ""))
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
    )


def _to_verl_messages(raw_messages: list[dict[str, Any]], *, system_prompt: str, max_obs_chars: int = 0) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in raw_messages:
        role = msg.get("role")
        if role == "system":
            converted.append({"role": "system", "content": _text_content(msg.get("content")) or system_prompt})
        elif role == "user":
            converted.append({"role": "user", "content": _text_content(msg.get("content"))})
        elif role == "toolResult":
            text = _text_content(msg.get("content"))
            if max_obs_chars > 0 and msg.get("toolName") == "shop_act" and len(text) > max_obs_chars:
                text = text[:max_obs_chars] + "\n...[观察内容过长已截断]"
            converted.append({
                "role": "tool",
                "content": text,
                "tool_call_id": str(msg.get("toolCallId", "")),
            })
        elif role == "tool":
            text = _text_content(msg.get("content"))
            if max_obs_chars > 0 and len(text) > max_obs_chars:
                text = text[:max_obs_chars] + "\n...[观察内容过长已截断]"
            converted.append({
                "role": "tool",
                "content": text,
                "tool_call_id": str(msg.get("tool_call_id", "")),
            })
        elif role == "assistant":
            parts = msg.get("content")
            text = _text_content(parts)
            calls = []
            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict) and part.get("type") == "toolCall":
                        args = part.get("arguments") or {}
                        calls.append({
                            "id": str(part.get("id", "")),
                            "type": "function",
                            "function": {
                                "name": str(part["name"]),
                                "arguments": args if isinstance(args, dict) else json.loads(str(args)),
                            },
                        })
            elif isinstance(msg.get("tool_calls"), list):
                for call in msg["tool_calls"]:
                    fn = call.get("function") or {}
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {"_raw": args}
                    calls.append({
                        "id": str(call.get("id", "")),
                        "type": "function",
                        "function": {"name": str(fn["name"]), "arguments": args},
                    })
            entry: dict[str, Any] = {"role": "assistant", "content": text}
            if calls:
                entry["tool_calls"] = calls
            converted.append(entry)
    if not converted or converted[0].get("role") != "system":
        converted.insert(0, {"role": "system", "content": system_prompt})
    return converted


def _encode_messages_for_parquet(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep tool_calls arguments as JSON strings so PyArrow never sees heterogeneous struct schemas."""
    out: list[dict[str, Any]] = []
    for m in messages:
        row: dict[str, Any] = {"role": m["role"], "content": m.get("content", "")}
        if "tool_call_id" in m:
            row["tool_call_id"] = m["tool_call_id"]
        if "tool_calls" in m:
            row["tool_calls"] = [
                {
                    "id": tc.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": (
                            json.dumps(tc["function"]["arguments"], ensure_ascii=False)
                            if not isinstance(tc["function"]["arguments"], str)
                            else tc["function"]["arguments"]
                        ),
                    },
                }
                for tc in m["tool_calls"]
            ]
        out.append(row)
    return out


def prepare_sft(args: argparse.Namespace) -> None:
    mode = args.mode
    tools = MULTI_TURN_TOOLS if mode == "multi_turn_user" else SINGLE_TURN_TOOLS
    sys_prompt = MULTI_TURN_SYSTEM_PROMPT if mode == "multi_turn_user" else SINGLE_TURN_SYSTEM_PROMPT

    rows_in = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_trajectories > 0:
        rows_in = rows_in[: args.max_trajectories]

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    records: list[dict[str, Any]] = []
    skipped_too_long = 0
    for idx, row in enumerate(rows_in):
        msgs = _to_verl_messages(row["messages"], system_prompt=sys_prompt, max_obs_chars=args.max_obs_chars)
        # Drop any trailing non-assistant message so the last trainable message is assistant
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        if not any(m["role"] == "assistant" for m in msgs):
            continue

        token_len = None
        if tokenizer is not None:
            try:
                enc = tokenizer.apply_chat_template(
                    msgs, tools=tools, tokenize=True, add_generation_prompt=False, enable_thinking=False
                )
            except TypeError:
                enc = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=False)
            ids = enc["input_ids"] if isinstance(enc, dict) else (enc.input_ids if hasattr(enc, "input_ids") else enc)
            token_len = len(ids)
            if args.max_tokens > 0 and token_len > args.max_tokens:
                skipped_too_long += 1
                continue

        meta = row.get("metadata") or {}
        records.append({
            "messages": _encode_messages_for_parquet(msgs),
            "tools": json.dumps(tools, ensure_ascii=False),
            "enable_thinking": False,
            "extra_info": {
                "trajectory_id": str(meta.get("trajectory_id", f"{mode}-{idx}")),
                "task_id": int(meta.get("task_id", idx)),
                "mode": mode,
                "reward": float(meta.get("reward", 0.0) or 0.0),
                "token_len": int(token_len or 0),
            },
        })

    if not records:
        raise SystemExit("No valid SFT records produced!")

    rng = random.Random(args.seed)
    rng.shuffle(records)
    val_n = max(args.min_val_rows, int(round(len(records) * args.val_ratio))) if len(records) > args.min_val_rows else 1
    val_n = min(val_n, max(1, len(records) // 2))
    val_records = records[:val_n]
    train_records = records[val_n:] if len(records) > val_n else records

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(train_records).to_parquet(args.output_dir / "train.parquet", index=False)
    pd.DataFrame(val_records).to_parquet(args.output_dir / "val.parquet", index=False)

    summary = {
        "mode": mode,
        "input_trajectories": len(rows_in),
        "kept_records": len(records),
        "skipped_too_long": skipped_too_long,
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "max_tokens": args.max_tokens,
        "max_obs_chars": args.max_obs_chars,
    }
    (args.output_dir / "sft_prepare_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def prepare_rl(args: argparse.Namespace) -> None:
    mode = args.mode
    agent_name = "pi_shop_multi_turn_user" if mode == "multi_turn_user" else "pi_shop_single_turn"
    data_source = f"shopsimulator_{mode}"
    default_user_prompt = MULTI_TURN_USER_PROMPT if mode == "multi_turn_user" else SINGLE_TURN_USER_PROMPT

    rows_in = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        rows_in = rows_in[: args.limit]

    records: list[dict[str, Any]] = []
    for row in rows_in:
        meta = row.get("metadata") or {}
        task_id = int(meta["task_id"])
        records.append({
            "data_source": data_source,
            "prompt": [{"role": "user", "content": default_user_prompt}],
            "ability": "shopping_agent",
            "agent_name": agent_name,
            "reward_model": {
                "style": "rule",
                "ground_truth": {"task_id": task_id},
            },
            "extra_info": {
                "task_id": task_id,
                "split": str(meta.get("split", args.split_name)),
                "mode": mode,
                "category": str(meta.get("category", "")),
            },
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(args.output, index=False)
    print(json.dumps({
        "mode": mode,
        "agent_name": agent_name,
        "rows": len(records),
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare veRL Parquet datasets for ShopSimulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sft = sub.add_parser("sft", help="Convert accepted.jsonl trajectories to veRL SFT parquet")
    p_sft.add_argument("--mode", choices=("single_turn", "multi_turn_user"), required=True)
    p_sft.add_argument("--input", type=Path, required=True)
    p_sft.add_argument("--output-dir", type=Path, required=True)
    p_sft.add_argument("--tokenizer", default="")
    p_sft.add_argument("--max-tokens", type=int, default=8192)
    p_sft.add_argument("--max-obs-chars", type=int, default=1800)
    p_sft.add_argument("--max-trajectories", type=int, default=0)
    p_sft.add_argument("--val-ratio", type=float, default=0.1)
    p_sft.add_argument("--min-val-rows", type=int, default=4, help="Ensure val_rows >= batch_size to avoid empty val loader NaN")
    p_sft.add_argument("--seed", type=int, default=42)

    p_rl = sub.add_parser("rl", help="Convert task JSONL to veRL RL parquet")
    p_rl.add_argument("--mode", choices=("single_turn", "multi_turn_user"), required=True)
    p_rl.add_argument("--input", type=Path, required=True)
    p_rl.add_argument("--output", type=Path, required=True)
    p_rl.add_argument("--limit", type=int, default=0)
    p_rl.add_argument("--split-name", default="rl")

    args = parser.parse_args()
    if args.cmd == "sft":
        prepare_sft(args)
    else:
        prepare_rl(args)


if __name__ == "__main__":
    main()
