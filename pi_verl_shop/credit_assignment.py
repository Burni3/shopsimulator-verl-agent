"""Phase-Decomposed + GiGPO Same-ASIN Turn-Level Credit Assignment for veRL.

Exact 1-to-1 reproduction of Slime R2 (`cispo_v2_credit_g8_vocab49k` in
`request-demo/colab_experiments/shop_innovations.py`), designed for strict
framework-only comparison between THUDM/Slime (Megatron) and volcengine/veRL (FSDP).
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import defaultdict
from typing import Any, Sequence

from .common import SUB_SCORES

logger = logging.getLogger(__name__)

_ACTION_PARAM_RE = re.compile(r"<parameter=action>\s*(.*?)\s*</parameter>", re.DOTALL)
_ACTION_INLINE_RE = re.compile(r"(search\[[^\]]*\]|click\[[^\]]*\])", re.IGNORECASE)

PHASE_TO_CODE = {"phase1": 1, "phase2": 2, "episode": 3}
CODE_TO_PHASE = {1: "phase1", 2: "phase2", 3: "episode"}


def classify_turn_phase(turn_text: str) -> str:
    """Classify one decoded assistant turn into Phase-1 (retrieval/product) vs Phase-2 (option/checkout).

    Matches `_classify_turn_phase` in Slime `shop_innovations.py` verbatim.
    """
    if "<function=shop_reset>" in turn_text or "shop_reset" in turn_text:
        return "phase1"
    m = _ACTION_PARAM_RE.search(turn_text)
    action = m.group(1).strip() if m else ""
    if not action:
        m2 = _ACTION_INLINE_RE.search(turn_text)
        action = m2.group(1).strip() if m2 else ""
    if not action:
        return "episode"
    low = action.lower()
    if low.startswith("search["):
        return "phase1"
    if low.startswith("click[") and low.endswith("]"):
        btn = action[6:-1].strip()
        bl = btn.lower()
        if bl in {"back to search", "< prev", "next >"}:
            return "phase1"
        if btn.isdigit() and len(btn) >= 8:
            return "phase1"
        # Option buttons, description/features/reviews, and buy now all belong to Phase-2 (product page)
        return "phase2"
    return "episode"


def compute_phase_rewards(
    *,
    env_done: bool,
    r_loose: float,
    reward_detail: dict[str, Any] | None,
    purchase_asin: str | None,
    goal_asin: str | None,
) -> tuple[float, float, float]:
    """Return (r_ep, r_prod, r_opt) verifiable sub-rewards for one ShopSimulator trajectory.

    Matches `_compute_phase_rewards` in Slime `shop_innovations.py` verbatim.
    """
    r_loose_f = float(r_loose or 0.0)
    if not env_done:
        return -0.30, -0.30, -0.30
    if r_loose_f <= 1e-12:
        return -0.25, -0.25, -0.25
    detail = reward_detail if isinstance(reward_detail, dict) else {}
    if not detail:
        return r_loose_f, r_loose_f, r_loose_f
    values = {
        name: float(detail.get(name, 1.0 if name == "r_option" else 0.0))
        for name in SUB_SCORES
    }
    r_type = values["r_type"]
    r_att = values["r_att"]
    r_opt_raw = values["r_option"]
    r_price = values["r_price"]
    r_hard = r_type * r_att * r_opt_raw * r_price
    r_success = 1.0 if all(v == 1.0 for v in values.values()) else 0.0
    same_asin = (
        1.0
        if (purchase_asin and goal_asin and str(purchase_asin) == str(goal_asin))
        else 0.0
    )
    r_ep = 0.30 * r_loose_f + 0.45 * r_hard + 0.35 * r_success
    # Phase-1 reward isolates search & product selection (independent of r_option!)
    r_prod = 0.50 * (r_type * r_att * r_price) + 0.50 * same_asin
    # Phase-2 reward isolates product-page SKU option selection & strict checkout
    r_opt = 0.50 * r_opt_raw + 0.50 * r_success
    return r_ep, r_prod, r_opt


def center_values(vals: Sequence[float], *, use_std: bool = False) -> list[float]:
    """Group-center values with optional sample-std normalization (matching Slime `_center_values`)."""
    if not vals:
        return []
    mean = sum(vals) / len(vals)
    centered = [float(v) - mean for v in vals]
    if use_std and len(vals) > 1:
        std = math.sqrt(sum(v * v for v in centered) / max(len(vals) - 1, 1))
        centered = [v / (std + 1e-6) for v in centered]
    return centered


def extract_turn_phase_spans(
    response_ids: Sequence[int],
    response_mask: Sequence[int],
    tokenizer: Any,
) -> list[list[int]]:
    """Scan contiguous `response_mask > 0` assistant turns and return `[[start, end, phase_code], ...]`.

    Phase codes: 1 = phase1, 2 = phase2, 3 = episode.
    """
    resp_len = min(len(response_ids), len(response_mask))
    spans: list[list[int]] = []
    t = 0
    while t < resp_len:
        if response_mask[t] <= 0:
            t += 1
            continue
        start = t
        while t < resp_len and response_mask[t] > 0:
            t += 1
        end = t
        if tokenizer is not None:
            turn_text = tokenizer.decode(list(response_ids[start:end]), skip_special_tokens=False)
            phase = classify_turn_phase(turn_text)
        else:
            phase = "episode"
        spans.append([start, end, PHASE_TO_CODE[phase]])
    return spans


def parse_turn_phase_spans(raw: Any) -> list[list[int]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    if isinstance(raw, list):
        return raw
    return []


def compute_gigpo_turn_advantages_python(
    *,
    uids: Sequence[Any],
    env_dones: Sequence[bool],
    r_looses: Sequence[float],
    reward_details: Sequence[dict[str, Any] | None],
    purchase_asins: Sequence[str],
    goal_asins: Sequence[str],
    turn_phase_spans: Sequence[Any],
    response_masks: Sequence[Sequence[int]],
    phase_blend: float = 0.70,
    use_std: bool = False,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Compute per-token Phase-Decomposed + GiGPO Same-ASIN advantages (pure Python core).

    Returns `(per_sample_adv_lists, stats_dict)`.
    """
    n = len(uids)
    triples = [
        compute_phase_rewards(
            env_done=bool(env_dones[i]),
            r_loose=float(r_looses[i] or 0.0),
            reward_detail=reward_details[i],
            purchase_asin=str(purchase_asins[i] or ""),
            goal_asin=str(goal_asins[i] or ""),
        )
        for i in range(n)
    ]

    grouped: dict[Any, list[int]] = defaultdict(list)
    for idx, uid in enumerate(uids):
        grouped[uid].append(idx)

    nonzero_variance_groups = 0
    gigpo_active_subgroups = 0
    total_counts = {"phase1": 0, "phase2": 0, "episode": 0}
    out_advs: list[list[float]] = [[] for _ in range(n)]

    for _uid, idxs in grouped.items():
        ep_vals = [triples[i][0] for i in idxs]
        prod_vals = [triples[i][1] for i in idxs]
        opt_vals = [triples[i][2] for i in idxs]

        if (
            max(ep_vals) != min(ep_vals)
            or max(prod_vals) != min(prod_vals)
            or max(opt_vals) != min(opt_vals)
        ):
            nonzero_variance_groups += 1

        a_ep_list = center_values(ep_vals, use_std=use_std)
        a_prod_list = center_values(prod_vals, use_std=use_std)
        a_opt_global = center_values(opt_vals, use_std=use_std)

        # GiGPO same-ASIN local sub-group advantage for Phase-2 (option/checkout turns)
        asin_buckets: dict[str, list[int]] = defaultdict(list)
        for local_k, sample_idx in enumerate(idxs):
            asin = str(purchase_asins[sample_idx] or "") if bool(env_dones[sample_idx]) else ""
            if asin:
                asin_buckets[asin].append(local_k)

        a_opt_list = list(a_opt_global)
        for _asin, bucket_ks in asin_buckets.items():
            if len(bucket_ks) >= 2:
                sub_opts = [opt_vals[k] for k in bucket_ks]
                if max(sub_opts) > min(sub_opts) + 1e-9:
                    gigpo_active_subgroups += 1
                    sub_advs = center_values(sub_opts, use_std=False)
                    for k, adv_val in zip(bucket_ks, sub_advs, strict=True):
                        a_opt_list[k] = adv_val

        for local_k, sample_idx in enumerate(idxs):
            mask = response_masks[sample_idx]
            resp_len = len(mask)
            adv_vec = [0.0] * resp_len
            a_ep = a_ep_list[local_k]
            a_prod = a_prod_list[local_k]
            a_opt = a_opt_list[local_k]
            a_p1 = phase_blend * a_prod + (1.0 - phase_blend) * a_ep
            a_p2 = phase_blend * a_opt + (1.0 - phase_blend) * a_ep

            spans = parse_turn_phase_spans(turn_phase_spans[sample_idx])
            if spans:
                for span in spans:
                    start, end, phase_code = int(span[0]), int(span[1]), int(span[2])
                    phase_name = CODE_TO_PHASE.get(phase_code, "episode")
                    total_counts[phase_name] += 1
                    val = a_p1 if phase_code == 1 else (a_p2 if phase_code == 2 else a_ep)
                    hi = min(end, resp_len)
                    for pos in range(max(0, start), hi):
                        if mask[pos] > 0:
                            adv_vec[pos] = float(val)
            else:
                # Fallback: assign episode advantage on all active response tokens
                for pos in range(resp_len):
                    if mask[pos] > 0:
                        adv_vec[pos] = float(a_ep)
                total_counts["episode"] += 1

            out_advs[sample_idx] = adv_vec

    stats = {
        "groups": len(grouped),
        "nonzero_var": nonzero_variance_groups,
        "gigpo_subgroups": gigpo_active_subgroups,
        "turns_p1": total_counts["phase1"],
        "turns_p2": total_counts["phase2"],
        "turns_ep": total_counts["episode"],
        "mean_r_ep": sum(t[0] for t in triples) / max(n, 1),
        "mean_r_prod": sum(t[1] for t in triples) / max(n, 1),
        "mean_r_opt": sum(t[2] for t in triples) / max(n, 1),
        "use_std": use_std,
        "phase_blend": phase_blend,
    }
    return out_advs, stats


def compute_gigpo_credit_advantages_from_extra_fields(
    *,
    uids: Sequence[Any],
    response_mask: Any,
    extra_fields_list: Sequence[dict[str, Any] | None],
    phase_blend: float = 0.70,
    use_std: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compute `(advantages, returns, stats)` tensors from TransferQueue `extra_fields` dicts."""
    import torch

    bsz, seq_len = response_mask.shape
    if len(uids) != bsz or len(extra_fields_list) != bsz:
        raise RuntimeError(
            f"GiGPO batch size mismatch: mask={bsz}, uids={len(uids)}, extra_fields={len(extra_fields_list)}"
        )

    env_dones: list[bool] = []
    r_looses: list[float] = []
    reward_details: list[dict[str, Any] | None] = []
    purchase_asins: list[str] = []
    goal_asins: list[str] = []
    turn_phase_spans: list[Any] = []

    for ef in extra_fields_list:
        d = ef if isinstance(ef, dict) else {}
        env_dones.append(bool(d.get("env_done", False)))
        r_looses.append(float(d.get("shop_reward", 0.0) or 0.0))
        reward_details.append(d.get("reward_detail") if isinstance(d.get("reward_detail"), dict) else {})
        purchase_asins.append(str(d.get("purchase_asin") or ""))
        goal_asins.append(str(d.get("goal_asin") or ""))
        turn_phase_spans.append(d.get("turn_phase_spans", "[]"))

    mask_lists = response_mask.detach().to("cpu").tolist()
    adv_lists, stats = compute_gigpo_turn_advantages_python(
        uids=uids,
        env_dones=env_dones,
        r_looses=r_looses,
        reward_details=reward_details,
        purchase_asins=purchase_asins,
        goal_asins=goal_asins,
        turn_phase_spans=turn_phase_spans,
        response_masks=mask_lists,
        phase_blend=phase_blend,
        use_std=use_std,
    )

    advantages = torch.tensor(adv_lists, dtype=torch.float32, device=response_mask.device)
    if advantages.shape != (bsz, seq_len):
        raise RuntimeError(f"GiGPO advantage shape mismatch: {tuple(advantages.shape)} vs {(bsz, seq_len)}")
    advantages = advantages * response_mask.to(dtype=torch.float32)
    returns = advantages.clone()

    logger.info(
        "[veRL-GiGPO-Credit] groups=%d nonzero_var=%d gigpo_subgroups=%d "
        "turns(p1=%d, p2=%d, ep=%d) r_ep=%.4f r_prod=%.4f r_opt=%.4f blend=%.2f use_std=%s",
        stats["groups"],
        stats["nonzero_var"],
        stats["gigpo_subgroups"],
        stats["turns_p1"],
        stats["turns_p2"],
        stats["turns_ep"],
        stats["mean_r_ep"],
        stats["mean_r_prod"],
        stats["mean_r_opt"],
        phase_blend,
        use_std,
    )
    return advantages, returns, stats


def compute_gigpo_credit_advantages_batch(
    data: Any,
    *,
    phase_blend: float = 0.70,
    use_std: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compute `(advantages, returns, stats)` tensors from a veRL `DataProto` batch.

    Reads per-trajectory ShopSimulator metadata populated in `AgentLoopOutput.extra_fields`
    (which veRL stores in `data.non_tensor_batch`).
    """
    import torch

    response_mask = data.batch["response_mask"]
    bsz, seq_len = response_mask.shape
    ntb = data.non_tensor_batch

    uids = list(ntb["uid"]) if "uid" in ntb else list(range(bsz))

    def _col(key: str, default: Any) -> list[Any]:
        if key in ntb:
            return list(ntb[key])
        return [default] * bsz

    env_dones = [bool(x) for x in _col("env_done", False)]
    r_looses = [float(x or 0.0) for x in _col("shop_reward", 0.0)]
    reward_details = _col("reward_detail", {})
    purchase_asins = [str(x or "") for x in _col("purchase_asin", "")]
    goal_asins = [str(x or "") for x in _col("goal_asin", "")]
    turn_phase_spans = _col("turn_phase_spans", "[]")

    mask_cpu = response_mask.detach().to("cpu")
    mask_lists = mask_cpu.tolist()

    adv_lists, stats = compute_gigpo_turn_advantages_python(
        uids=uids,
        env_dones=env_dones,
        r_looses=r_looses,
        reward_details=reward_details,
        purchase_asins=purchase_asins,
        goal_asins=goal_asins,
        turn_phase_spans=turn_phase_spans,
        response_masks=mask_lists,
        phase_blend=phase_blend,
        use_std=use_std,
    )

    advantages = torch.tensor(adv_lists, dtype=torch.float32, device=response_mask.device)
    if advantages.shape != (bsz, seq_len):
        raise RuntimeError(f"GiGPO advantage shape mismatch: {tuple(advantages.shape)} vs {(bsz, seq_len)}")
    advantages = advantages * response_mask.to(dtype=torch.float32)
    returns = advantages.clone()

    logger.info(
        "[veRL-GiGPO-Credit] groups=%d nonzero_var=%d gigpo_subgroups=%d "
        "turns(p1=%d, p2=%d, ep=%d) r_ep=%.4f r_prod=%.4f r_opt=%.4f blend=%.2f use_std=%s",
        stats["groups"],
        stats["nonzero_var"],
        stats["gigpo_subgroups"],
        stats["turns_p1"],
        stats["turns_p2"],
        stats["turns_ep"],
        stats["mean_r_ep"],
        stats["mean_r_prod"],
        stats["mean_r_opt"],
        phase_blend,
        use_std,
    )
    return advantages, returns, stats
