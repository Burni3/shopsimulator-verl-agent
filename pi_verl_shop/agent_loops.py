"""veRL AgentLoopBase implementations for Pi + ShopSimulator.

Provides two registered AgentLoops:
1. `PiShopSingleTurnAgentLoop` (`pi_shop_single_turn`)
   Migrated from pi-slime-shopsimulator: Pi invokes `shop_reset` + `shop_act`.
2. `PiShopMultiTurnUserAgentLoop` (`pi_shop_multi_turn_user`)
   Three-party protocol from ShopSimulator multi_eval: Pi invokes `shop_reset` +
   `ask_shopper` + `shop_act`, talking concurrently to both ShopSimulator and
   ShopperServer while stripping leaked hidden goals from ShopEnv observations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from typing import Any

import aiohttp

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
    register,
)

from .common import MULTI_TURN_USER_PROMPT, SINGLE_TURN_USER_PROMPT, prompt_text
from .credit_assignment import extract_turn_phase_spans
from .pi_harness import InfrastructureError, PiRunResult, run_pi
from .verl_openai_adapter import VerlOpenAIAdapter

logger = logging.getLogger(__name__)

# Per-worker singleton adapter keyed by id(server_manager)
_ADAPTERS: dict[int, VerlOpenAIAdapter] = {}
# Serialize the first Pi launch per mode in each worker so jiti compiles
# shop_extension.ts / shop_multiturn_extension.ts once without a cold-cache race.
_PI_WARMUP_LOCK = asyncio.Lock()
_PI_WARMED_MODES: set[str] = set()
# Bound concurrent active ShopSimulator environments below the 20-slot pool cap
# (critical when batch_size * rollout_n > 20, e.g. 4 * 8 = 32).
_ROLLOUT_SEM: asyncio.Semaphore | None = None


def _get_rollout_sem() -> asyncio.Semaphore:
    global _ROLLOUT_SEM
    if _ROLLOUT_SEM is None:
        cap = max(1, int(os.environ.get("SHOP_MAX_CONCURRENT_ROLLOUTS", "18")))
        _ROLLOUT_SEM = asyncio.Semaphore(cap)
    return _ROLLOUT_SEM


def _get_or_create_adapter(tokenizer: Any, server_manager: Any) -> VerlOpenAIAdapter:
    key = id(server_manager)
    adapter = _ADAPTERS.get(key)
    if adapter is None:
        adapter = VerlOpenAIAdapter(tokenizer=tokenizer, server_manager=server_manager)
        _ADAPTERS[key] = adapter
    return adapter


async def _release_env(env_url: str, env_idx: int, session_id: str) -> None:
    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as client:
            async with client.post(
                env_url,
                json={"action": "release_one", "env_idx": env_idx, "rollout_session_id": session_id},
            ) as resp:
                await resp.read()
    except Exception as exc:
        logger.warning("Failed to release ShopSimulator env_idx=%s sid=%s: %s", env_idx, session_id, exc)


async def _release_shopper(shopper_url: str, session_id: str) -> None:
    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as client:
            async with client.post(
                shopper_url,
                json={"action": "release_one", "rollout_session_id": session_id},
            ) as resp:
                await resp.read()
    except Exception as exc:
        logger.warning("Failed to release Shopper sid=%s: %s", session_id, exc)


class _BasePiShopAgentLoop(AgentLoopBase):
    mode: str = "single_turn"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.prompt_length = int(self.config.actor_rollout_ref.rollout.prompt_length)
        self.response_length = int(self.config.actor_rollout_ref.rollout.response_length)
        self.max_model_len = self.prompt_length + self.response_length
        self.max_turns = int(os.environ.get("SHOP_MAX_TURNS", "24"))
        self.timeout_sec = float(os.environ.get("SHOP_ROLLOUT_TIMEOUT_SEC", "300"))
        self.env_url = os.environ.get("SHOP_ENV_URL", "http://127.0.0.1:5000/api/shop_agent")
        self.shopper_url = os.environ.get("SHOPPER_URL", "http://127.0.0.1:5001/api/shopper")
        self.pi_bin = os.environ.get("PI_BIN", "pi")
        self.max_obs_chars = int(os.environ.get("SHOP_MAX_OBS_CHARS", "1800"))
        self.max_shopper_turns = int(os.environ.get("SHOP_MAX_SHOPPER_TURNS", "8"))
        self.if_persona = os.environ.get("SHOP_IF_PERSONA", "0") in {"1", "true", "True"}
        self.adapter = _get_or_create_adapter(self.tokenizer, self.server_manager)

    def _extract_task_id(self, kwargs: dict[str, Any]) -> int:
        for container_key in ("extra_info", "reward_model", "metadata"):
            container = kwargs.get(container_key)
            if isinstance(container, dict) and "task_id" in container:
                return int(container["task_id"])
            if isinstance(container, dict) and isinstance(container.get("ground_truth"), dict):
                gt = container["ground_truth"]
                if "task_id" in gt:
                    return int(gt["task_id"])
        if "task_id" in kwargs:
            return int(kwargs["task_id"])
        raise ValueError(f"Missing task_id in AgentLoop kwargs keys={sorted(kwargs.keys())}")

    def _extract_prompt(self, kwargs: dict[str, Any]) -> str:
        raw_prompt = kwargs.get("raw_prompt")
        if raw_prompt:
            try:
                return prompt_text(raw_prompt)
            except ValueError:
                pass
        return MULTI_TURN_USER_PROMPT if self.mode == "multi_turn_user" else SINGLE_TURN_USER_PROMPT

    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> AgentLoopOutput:
        adapter_url = await self.adapter.ensure_started()
        task_id = self._extract_task_id(kwargs)
        user_prompt = self._extract_prompt(kwargs)
        session_id = f"verl-{self.mode}-{task_id}-{secrets.token_hex(6)}"

        sess = self.adapter.open_session(
            session_id,
            sampling_params=sampling_params,
            max_turns=self.max_turns,
            max_response_len=self.response_length,
            max_model_len=self.max_model_len,
            request_id_prefix=session_id,
            enable_thinking=False,
        )

        result: PiRunResult | None = None
        async def _exec_pi() -> PiRunResult:
            return await run_pi(
                session_id=session_id,
                task_id=task_id,
                adapter_url=adapter_url,
                env_url=self.env_url,
                shopper_url=self.shopper_url if self.mode == "multi_turn_user" else None,
                if_persona=self.if_persona,
                mode=self.mode,
                # Keep retroactive pruning off (0) for exact veRL TITO prefix monotonicity!
                keep_act_results=0,
                max_obs_chars=self.max_obs_chars,
                max_shopper_turns=self.max_shopper_turns,
                pi_bin=self.pi_bin,
                prompt=user_prompt,
                timeout_sec=self.timeout_sec,
                context_window=self.max_model_len,
                max_tokens=min(1024, self.response_length),
                max_tool_calls=self.max_turns,
            )

        async with _get_rollout_sem():
            try:
                if self.mode not in _PI_WARMED_MODES:
                    async with _PI_WARMUP_LOCK:
                        if self.mode not in _PI_WARMED_MODES:
                            result = await _exec_pi()
                            _PI_WARMED_MODES.add(self.mode)
                        else:
                            result = await _exec_pi()
                else:
                    result = await _exec_pi()
            except InfrastructureError as exc:
                logger.warning("[%s] Pi InfrastructureError task=%s: %s", self.mode, task_id, exc)
                result = exc.result or PiRunResult(exit_code=-1, error=str(exc), error_kind="infrastructure_error")
            except Exception as exc:
                logger.exception("[%s] Unexpected rollout error task=%s", self.mode, task_id)
                result = PiRunResult(exit_code=-1, error=str(exc), error_kind="infrastructure_error")
            finally:
                await self.adapter.close_and_wait_session(session_id, timeout=120.0)
                if result is not None and result.env_idx is not None and not (result.done or result.over):
                    await _release_env(self.env_url, result.env_idx, session_id)
                if self.mode == "multi_turn_user":
                    await _release_shopper(self.shopper_url, session_id)

        assert result is not None
        reward = float(result.reward) if result.done else 0.0

        prompt_ids = sess.prompt_ids
        response_ids = sess.response_ids
        response_mask = sess.response_mask
        response_logprobs = sess.response_logprobs

        # Guarantee valid non-empty tensors for veRL even if Pi failed before Turn 1
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        eos_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else pad_id
        if not prompt_ids:
            prompt_ids = self.tokenizer.encode(user_prompt, add_special_tokens=True) or [eos_id]
        if not response_ids:
            response_ids = [eos_id]
            response_mask = [0]
            response_logprobs = [0.0]

        # Enforce strict response_length bound
        if len(response_ids) > self.response_length:
            response_ids = response_ids[: self.response_length]
            response_mask = response_mask[: self.response_length]
            response_logprobs = response_logprobs[: self.response_length]

        turn_phase_spans = extract_turn_phase_spans(response_ids, response_mask, self.tokenizer)

        metrics = AgentLoopMetrics(
            generate_sequences=sess.generate_time_sec,
            tool_calls=sess.tool_time_sec,
        )
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            reward_score=reward,
            num_turns=max(1, sess.turns),
            metrics=metrics,
            extra_fields={
                "min_global_steps": sess.min_global_steps if sess.min_global_steps is not None else 0,
                "max_global_steps": sess.max_global_steps if sess.max_global_steps is not None else 0,
                "task_id": task_id,
                "mode": self.mode,
                "env_done": bool(result.done),
                "env_over": bool(result.over),
                "shop_reward": reward,
                "reward_detail": result.reward_detail,
                "purchase_asin": result.purchase_asin or "",
                "goal_asin": result.goal_asin or "",
                "turn_phase_spans": json.dumps(turn_phase_spans, separators=(",", ":")),
                "tool_calls": result.tool_calls,
                "shopper_calls": result.shopper_calls,
                "shop_act_calls": result.shop_act_calls,
                "termination_reason": (
                    "environment_done" if result.done
                    else "environment_over" if result.over
                    else sess.termination_reason or result.error_kind or "agent_stop"
                ),
            },
        )


@register("pi_shop_single_turn")
class PiShopSingleTurnAgentLoop(_BasePiShopAgentLoop):
    mode = "single_turn"


@register("pi_shop_multi_turn_user")
class PiShopMultiTurnUserAgentLoop(_BasePiShopAgentLoop):
    mode = "multi_turn_user"
