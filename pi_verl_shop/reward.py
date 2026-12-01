"""Custom reward function for veRL PPO/GRPO with ShopSimulator.

When `AgentLoopOutput.reward_score` is already populated by `PiShop*AgentLoop`,
veRL uses it directly; this fallback reward function ensures compatibility with
NaiveRewardManager / RewardLoopManager in case a reward manager invokes
`compute_score` explicitly.
"""

from __future__ import annotations

from typing import Any


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> float:
    del data_source, solution_str, ground_truth, kwargs
    if isinstance(extra_info, dict):
        if "shop_reward" in extra_info:
            return float(extra_info["shop_reward"] or 0.0)
        if "reward_score" in extra_info:
            return float(extra_info["reward_score"] or 0.0)
    return 0.0
