"""Shared helpers, tool schemas, and official ShopSimulator evaluation metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

SUB_SCORES = ("r_type", "r_att", "r_option", "r_price")

SINGLE_TURN_SYSTEM_PROMPT = (
    "你是购物 Agent。先调用一次 shop_reset 获取任务，然后只使用 shop_act，"
    "以 ShopSimulator 原生动作 DSL 与环境交互，直到任务结束。"
)

SINGLE_TURN_USER_PROMPT = (
    "完成给定的购物任务。先调用 shop_reset，然后只使用 shop_act 与环境交互。"
)

MULTI_TURN_SYSTEM_PROMPT = (
    "你是一个智能购物助手 Agent，需要通过与模拟购物者（Shopper）多轮对话和与购物环境（ShopEnv）交互，"
    "最终帮用户买到完全符合需求的商品。\n"
    "工具使用规范：\n"
    "1. 先调用一次 shop_reset 开始任务，获取用户的初始模糊需求（注意：用户不会一开始说出全部属性要求）。\n"
    "2. 调用 ask_shopper 向用户提问，逐步收集商品类型、品牌/型号、核心属性、预算范围和规格偏好；"
    "在下单前也可以向用户确认候选商品的关键信息。若用户表示结束或拒绝继续，请直接挑选最符合需求的商品下单。\n"
    "3. 调用 shop_act 执行 ShopSimulator 原生动作：在搜索功能可用时用 search[关键词]，"
    "点击按钮用 click[按钮值]（按钮值必须来自当前可点击按钮列表），购买前需先选好对应商品规格，最后执行 click[buy now] 完成购买。\n"
    "4. 务必在轮数用尽前完成 click[buy now]，否则任务得分为 0。"
)

MULTI_TURN_USER_PROMPT = (
    "协助当前购物者完成购买任务。先调用 shop_reset 获取用户的初始需求，"
    "再合理交替使用 ask_shopper（向用户追问或确认）与 shop_act（搜索、浏览并下单）直到完成购买。"
)

SINGLE_TURN_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "shop_reset",
            "description": "Start the assigned shopping task. Call exactly once before shop_act.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shop_act",
            "description": "Send one native ShopSimulator action, for example search[...] or click[...].",
            "parameters": {
                "type": "object",
                "properties": {"action": {"type": "string"}},
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
]

MULTI_TURN_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "shop_reset",
            "description": "Start the shopping task and get the shopper's initial vague request. Call exactly once first.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_shopper",
            "description": "Ask the shopper a question to clarify requirements, budget, attributes, or confirm a product.",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shop_act",
            "description": "Send one native ShopSimulator action, for example search[...] or click[...].",
            "parameters": {
                "type": "object",
                "properties": {"action": {"type": "string"}},
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
]


def prompt_text(prompt: str | list[dict[str, Any]]) -> str:
    """Flatten a dataset prompt into the string passed to Pi."""
    if isinstance(prompt, str):
        return prompt
    parts: list[str] = []
    for message in prompt or []:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
    text = "\n".join(part for part in parts if part)
    if not text:
        raise ValueError("prompt has no user text")
    return text


def strip_leaked_instruction(observation: str) -> str:
    """Mirror ShopSimulator multi_eval/agent.py:process_observation.

    ShopSimulator's text environment embeds the full ground-truth goal inside
    `Instruction: [SEP] <full goal> [SEP] <page body>`. In multi-turn user-interactive
    mode, the agent must learn requirements by asking the shopper, so we strip the
    leaked instruction header from `shop_act` observations.
    """
    prefix = "Instruction: [SEP]"
    sep = "[SEP]"
    first = observation.find(prefix)
    if first == -1:
        return observation
    second = observation.find(sep, first + len(prefix))
    if second == -1:
        return observation
    return sep + observation[second + len(sep) :]


def _candidate_outcome(row: dict[str, Any]) -> dict[str, Any]:
    detail = row.get("reward_detail") or {}
    scored = bool(detail)
    values = {
        name: float(detail.get(name, 1.0 if name == "r_option" else 0.0)) if scored else 0.0
        for name in SUB_SCORES
    }
    hard_reward = 1.0
    for value in values.values():
        hard_reward *= value
    purchase, goal = row.get("purchase_asin"), row.get("goal_asin")
    return {
        "task_id": row.get("task_id"),
        "done": 1 if scored else 0,
        "r_loose": float(row.get("reward", 0.0) or 0.0),
        "r_hard": hard_reward,
        "r_success": 1 if scored and all(value == 1 for value in values.values()) else 0,
        "right_product": 1 if scored and purchase is not None and purchase == goal else 0,
        "shopper_calls": int(row.get("shopper_calls", 0) or 0),
        "shop_act_calls": int(row.get("shop_act_calls", 0) or 0),
        "sub_scores": values,
    }


def official_metrics(candidates: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean@k-style averages and per-task pass@k statistics."""
    outcomes = [_candidate_outcome(row) for row in candidates]
    if not outcomes:
        return {"samples": 0}

    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 6)

    metrics: dict[str, Any] = {
        "samples": len(outcomes),
        "done_rate": mean([outcome["done"] for outcome in outcomes]),
        "r_loose": mean([outcome["r_loose"] for outcome in outcomes]),
        "r_hard": mean([outcome["r_hard"] for outcome in outcomes]),
        "r_success": mean([outcome["r_success"] for outcome in outcomes]),
        "right_product_rate": mean([outcome["right_product"] for outcome in outcomes]),
        "avg_shopper_calls": mean([outcome["shopper_calls"] for outcome in outcomes]),
        "avg_shop_act_calls": mean([outcome["shop_act_calls"] for outcome in outcomes]),
        **{
            name: mean([outcome["sub_scores"][name] for outcome in outcomes])
            for name in SUB_SCORES
        },
    }
    if any(outcome["task_id"] is None for outcome in outcomes):
        metrics["pass_at_k"] = None
        return metrics

    by_task: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for outcome in outcomes:
        by_task[outcome["task_id"]].append(outcome)
    counts = {len(group) for group in by_task.values()}
    metrics["pass_at_k"] = {
        "tasks": len(by_task),
        "samples_per_task": (
            min(counts) if len(counts) == 1 else {"min": min(counts), "max": max(counts)}
        ),
        "reward_variance_task_fraction": mean(
            [
                1 if max(item["r_loose"] for item in group) != min(item["r_loose"] for item in group) else 0
                for group in by_task.values()
            ]
        ),
        "all_zero_reward_task_fraction": mean(
            [
                1 if max(item["r_loose"] for item in group) == 0 else 0
                for group in by_task.values()
            ]
        ),
        "pass_success": mean(
            [1 if any(item["r_success"] for item in group) else 0 for group in by_task.values()]
        ),
        "pass_positive_reward": mean(
            [1 if any(item["r_loose"] > 0 for item in group) else 0 for group in by_task.values()]
        ),
        "pass_done": mean(
            [1 if any(item["done"] for item in group) else 0 for group in by_task.values()]
        ),
        "pass_right_product": mean(
            [1 if any(item["right_product"] for item in group) else 0 for group in by_task.values()]
        ),
    }
    return metrics
