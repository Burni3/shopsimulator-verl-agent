"""Zero-invasive veRL PPO/CISPO entrypoint with Phase-Decomposed + GiGPO Credit Assignment.

Uses veRL's official `run_ppo(config, task_runner_class=...)` recipe hook to plug
`compute_gigpo_credit_advantages_from_extra_fields` directly into the v1 TransferQueue
trainer's `_compute_advantage` step without modifying upstream `volcengine/verl`.
"""

from __future__ import annotations

import logging
import os
import types
from pathlib import Path
from pprint import pprint

import hydra
import numpy as np
import ray
import torch
import verl.trainer
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from verl.protocol import DataProto
from verl.trainer.main_ppo import (
    auto_set_device,
    configure_verl_logging,
    need_critic,
    need_reference_policy,
    run_ppo,
    validate_config,
)
from verl.utils.import_utils import load_class_from_fqn

from .credit_assignment import compute_gigpo_credit_advantages_from_extra_fields

logger = logging.getLogger(__name__)
VERL_CONFIG_PATH = str(Path(verl.trainer.__file__).resolve().parent / "config")


def _make_gigpo_compute_advantage():
    import transfer_queue as tq
    from verl.trainer.ppo.v1 import trainer_base as _tb

    apply_kl_penalty = _tb.apply_kl_penalty
    compute_rollout_correction_and_add_to_batch = _tb.compute_rollout_correction_and_add_to_batch
    response_to_nested = _tb.response_to_nested

    phase_blend = float(os.environ.get("SHOP_CREDIT_PHASE_BLEND", "0.70"))
    use_std = os.environ.get("SHOP_CREDIT_USE_STD", "0") not in {"0", "false", "False"}

    def _compute_advantage_gigpo(self, batch, metrics: dict):
        fields = [
            "uid",
            "response_mask",
            "rm_scores",
            "rollout_log_probs",
            "old_log_probs",
            "ref_log_prob",
            "extra_fields",
        ]
        if self.use_critic:
            fields.append("values")
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

        extra_fields_raw = data.pop("extra_fields", None)
        extra_fields_list = extra_fields_raw.tolist() if extra_fields_raw is not None else [{}] * len(batch)

        response_mask = data["response_mask"]
        data = DataProto(batch=data.to_padded_tensor())
        data.batch["token_level_scores"] = data.batch["rm_scores"]
        uids_list = data.batch.pop("uid").tolist()
        data.non_tensor_batch["uid"] = np.array(uids_list, dtype=object)

        # 1. apply kl penalty to rewards (if enabled)
        if self.config.algorithm.use_kl_in_reward:
            data, kl_metrics = apply_kl_penalty(
                data, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
            )
            metrics.update(kl_metrics)
        else:
            data.batch["token_level_rewards"] = data.batch["token_level_scores"]

        # 2. Compute rollout correction (if configured)
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        rollout_correction = (
            rollout_corr_config is not None and "rollout_log_probs" in data.batch and not bypass_recomputing_logprobs
        )
        if rollout_correction:
            data, is_metrics = compute_rollout_correction_and_add_to_batch(data, rollout_corr_config)
            metrics.update(is_metrics)

        # 3. Phase-Decomposed + GiGPO Same-ASIN Turn-Level Credit Assignment
        advantages, returns, stats = compute_gigpo_credit_advantages_from_extra_fields(
            uids=uids_list,
            response_mask=data.batch["response_mask"],
            extra_fields_list=extra_fields_list,
            phase_blend=phase_blend,
            use_std=use_std,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns

        metrics.update({
            "gigpo/groups": float(stats["groups"]),
            "gigpo/nonzero_var_groups": float(stats["nonzero_var"]),
            "gigpo/active_subgroups": float(stats["gigpo_subgroups"]),
            "gigpo/turns_p1": float(stats["turns_p1"]),
            "gigpo/turns_p2": float(stats["turns_p2"]),
            "gigpo/turns_ep": float(stats["turns_ep"]),
            "gigpo/mean_r_ep": float(stats["mean_r_ep"]),
            "gigpo/mean_r_prod": float(stats["mean_r_prod"]),
            "gigpo/mean_r_opt": float(stats["mean_r_opt"]),
        })

        # 4. write nested advantages and returns back to TransferQueue
        out_fields = ["advantages", "returns"]
        if self.config.algorithm.use_kl_in_reward:
            out_fields.append("token_level_rewards")
        if rollout_correction:
            out_fields.append("response_mask")
            if "rollout_is_weights" in data.batch:
                out_fields.append("rollout_is_weights")

        output = {}
        for field in out_fields:
            output[field] = response_to_nested(data.batch[field], response_mask)
        output = TensorDict(output, batch_size=len(batch))

        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
        return batch

    return _compute_advantage_gigpo


@ray.remote
class GiGPOTaskRunnerV1:
    """V1 TaskRunner that binds Phase-Decomposed + GiGPO credit assignment into the trainer."""

    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

        value = str(max(1, (os.cpu_count() or 8) // 2))
        os.environ["OMP_NUM_THREADS"] = value
        torch.set_num_threads(int(value))

    def init_agent_loop_manager(self):
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ

        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            agent_loop_manager_cls = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            agent_loop_manager_cls = AgentLoopManagerTQ

        self.agent_loop_manager = agent_loop_manager_cls.create(
            config=self.config,
            llm_client=self.trainer.get_llm_client(),
            teacher_client=self.trainer.get_teacher_client(),
            reward_loop_worker_handles=self.trainer.get_reward_handles(),
        )

    def run(self, config: DictConfig):
        configure_verl_logging()
        import transfer_queue as tq
        from verl.trainer.ppo.v1 import get_trainer_cls

        trainer_cls = get_trainer_cls(config.trainer.v1.trainer_mode)
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config

        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = trainer_cls(config=config)
            self.trainer._compute_advantage = types.MethodType(
                _make_gigpo_compute_advantage(),
                self.trainer,
            )
            logger.info(
                "Bound Phase-Decomposed + GiGPO credit assignment onto %s "
                "(blend=%s, use_std=%s, policy_loss=%s)",
                trainer_cls.__name__,
                os.environ.get("SHOP_CREDIT_PHASE_BLEND", "0.70"),
                os.environ.get("SHOP_CREDIT_USE_STD", "0"),
                config.actor_rollout_ref.actor.policy_loss.loss_mode,
            )
            self.trainer.init()
            self.init_agent_loop_manager()
            self.trainer.fit(self.agent_loop_manager)
            succeeded = True
        finally:
            try:
                if self.trainer is not None:
                    self.trainer.close_dataloaders()
            finally:
                try:
                    tracking = getattr(self.trainer, "logger", None)
                    if tracking is not None:
                        tracking.finish(exit_code=0 if succeeded else 1)
                finally:
                    tq.close()


@hydra.main(config_path=VERL_CONFIG_PATH, config_name="ppo_trainer", version_base=None)
def main(config: DictConfig) -> None:
    auto_set_device(config)
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )
    run_ppo(config, task_runner_class=GiGPOTaskRunnerV1)


if __name__ == "__main__":
    main()
