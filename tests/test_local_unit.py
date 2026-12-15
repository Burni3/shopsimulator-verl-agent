"""Offline unit tests for shopsimulator-verl-agent components."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from pi_verl_shop.common import (
    MULTI_TURN_TOOLS,
    SINGLE_TURN_TOOLS,
    official_metrics,
    strip_leaked_instruction,
)
from pi_verl_shop.credit_assignment import (
    classify_turn_phase,
    compute_gigpo_turn_advantages_python,
    compute_phase_rewards,
    extract_turn_phase_spans,
)
from pi_verl_shop.shopper_server import ShopperBackend, ShopperServerApp
from pi_verl_shop.verl_openai_adapter import parse_qwen_tool_calls


def test_strip_leaked_instruction() -> None:
    raw = (
        "Instruction: [SEP] 帮我找一款法国进口涂抹式面膜，预算550元 [SEP] "
        "Back to Search [SEP] Page 1 (Total results: 150) [SEP] 934304082661 [SEP] 科兰黎小金珠"
    )
    cleaned = strip_leaked_instruction(raw)
    assert "法国进口涂抹式面膜" not in cleaned
    assert "934304082661" in cleaned
    assert cleaned.startswith("[SEP]")


def test_parse_qwen_tool_calls_xml_and_json() -> None:
    xml_out = (
        "<think>\n先问一下用户预算\n</think>\n"
        "<tool_call>\n<function=ask_shopper>\n<parameter=message>请问您的预算范围是多少？</parameter>\n</function>\n</tool_call>"
    )
    text, calls = parse_qwen_tool_calls(xml_out, MULTI_TURN_TOOLS)
    assert text == ""
    assert len(calls) == 1
    assert calls[0]["name"] == "ask_shopper"
    assert calls[0]["arguments"] == {"message": "请问您的预算范围是多少？"}

    json_out = '<tool_call>\n{"name": "shop_act", "arguments": {"action": "search[法国 面膜]"}}\n</tool_call>'
    text2, calls2 = parse_qwen_tool_calls(json_out, SINGLE_TURN_TOOLS)
    assert text2 == ""
    assert len(calls2) == 1
    assert calls2[0]["name"] == "shop_act"
    assert calls2[0]["arguments"] == {"action": "search[法国 面膜]"}


def test_shopper_server_rule_lifecycle() -> None:
    async def _run() -> None:
        backend = ShopperBackend(
            backend="rule",
            base_url="",
            api_key="",
            model="rule",
            max_concurrency=4,
            timeout_sec=5.0,
            max_retries=1,
            temperature=0.0,
            max_tokens=128,
            fallback_to_rule=True,
        )
        srv_app = ShopperServerApp(backend)
        async with TestClient(TestServer(srv_app.app)) as client:
            resp = await client.post("/api/shopper", json={
                "action": "init",
                "rollout_session_id": "sess-1",
                "task_id": 42,
                "instruction": "帮我买一款法国进口小金珠面膜。预算550元以内。需要一盒12粒装。",
                "goal_options": ["12粒 | 盒"],
            })
            data = await resp.json()
            assert "reply" in data["result"]
            assert data["result"]["turn"] == 1

            resp2 = await client.post("/api/shopper", json={
                "action": "step",
                "rollout_session_id": "sess-1",
                "message": "请问您的预算范围和规格要求是什么？",
            })
            data2 = await resp2.json()
            assert "550" in data2["result"]["reply"]
            assert data2["result"]["turn"] == 2

            resp3 = await client.post("/api/shopper", json={
                "action": "release_one",
                "rollout_session_id": "sess-1",
            })
            data3 = await resp3.json()
            assert data3["result"]["released"] is True

    asyncio.run(_run())


def test_official_metrics() -> None:
    rows = [
        {
            "task_id": 1,
            "reward": 1.0,
            "reward_detail": {"r_type": 1.0, "r_att": 1.0, "r_option": 1.0, "r_price": 1.0},
            "purchase_asin": "A1",
            "goal_asin": "A1",
            "shopper_calls": 2,
            "shop_act_calls": 5,
        },
        {
            "task_id": 2,
            "reward": 0.5,
            "reward_detail": {"r_type": 1.0, "r_att": 0.5, "r_option": 0.0, "r_price": 1.0},
            "purchase_asin": "B2",
            "goal_asin": "B1",
            "shopper_calls": 1,
            "shop_act_calls": 4,
        },
    ]
    m = official_metrics(rows)
    assert m["done_rate"] == 1.0
    assert m["r_loose"] == 0.75
    assert m["r_hard"] == 0.5
    assert m["r_success"] == 0.5
    assert m["avg_shopper_calls"] == 1.5


def test_gigpo_credit_assignment_matches_slime() -> None:
    # 1. Phase classification parity with Slime shop_innovations.py
    assert classify_turn_phase("<tool_call><function=shop_reset></function></tool_call>") == "phase1"
    assert classify_turn_phase("<tool_call><function=shop_act><parameter=action>search[法国 面膜]</parameter></function></tool_call>") == "phase1"
    assert classify_turn_phase("<parameter=action>click[934304082661]</parameter>") == "phase1"
    assert classify_turn_phase("<parameter=action>click[Back to Search]</parameter>") == "phase1"
    assert classify_turn_phase("<parameter=action>click[12粒装]</parameter>") == "phase2"
    assert classify_turn_phase("<parameter=action>click[Buy Now]</parameter>") == "phase2"
    assert classify_turn_phase("好的，我已为您完成购买。") == "episode"

    # 2. Phase rewards parity
    assert compute_phase_rewards(
        env_done=False, r_loose=0.0, reward_detail={}, purchase_asin="", goal_asin="12345678"
    ) == (-0.30, -0.30, -0.30)
    assert compute_phase_rewards(
        env_done=True, r_loose=0.0, reward_detail={}, purchase_asin="99999999", goal_asin="12345678"
    ) == (-0.25, -0.25, -0.25)

    r_ep_ok, r_prod_ok, r_opt_ok = compute_phase_rewards(
        env_done=True,
        r_loose=1.0,
        reward_detail={"r_type": 1.0, "r_att": 1.0, "r_option": 1.0, "r_price": 1.0},
        purchase_asin="934304082661",
        goal_asin="934304082661",
    )
    assert abs(r_ep_ok - 1.10) < 1e-9
    assert abs(r_prod_ok - 1.00) < 1e-9
    assert abs(r_opt_ok - 1.00) < 1e-9

    # Same ASIN, wrong option -> r_prod still 1.0, r_opt = 0.0!
    r_ep_wopt, r_prod_wopt, r_opt_wopt = compute_phase_rewards(
        env_done=True,
        r_loose=0.75,
        reward_detail={"r_type": 1.0, "r_att": 1.0, "r_option": 0.0, "r_price": 1.0},
        purchase_asin="934304082661",
        goal_asin="934304082661",
    )
    assert abs(r_ep_wopt - (0.30 * 0.75)) < 1e-9
    assert abs(r_prod_wopt - 1.00) < 1e-9
    assert abs(r_opt_wopt - 0.00) < 1e-9

    # 3. GiGPO same-ASIN local sub-group advantage + per-token assignment
    class _DummyTok:
        def __init__(self, mapping: dict[int, str]) -> None:
            self.mapping = mapping

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(self.mapping[i] for i in ids)

    tok = _DummyTok({
        1: "<parameter=action>search[mask]</parameter>",
        2: "<parameter=action>click[12粒装]</parameter>",
        3: "tool_obs",
    })
    spans0 = extract_turn_phase_spans([1, 1, 3, 2, 2], [1, 1, 0, 1, 1], tok)
    assert spans0 == [[0, 2, 1], [3, 5, 2]]

    # Group of 3 trajectories:
    # - sample 0: ASIN A, r_opt=1.0 (full success)
    # - sample 1: ASIN A, r_opt=0.0 (right product, wrong option -> triggers GiGPO same-ASIN subgroup!)
    # - sample 2: not done (r_ep=r_prod=r_opt=-0.30)
    advs, stats = compute_gigpo_turn_advantages_python(
        uids=["g0", "g0", "g0"],
        env_dones=[True, True, False],
        r_looses=[1.0, 0.75, 0.0],
        reward_details=[
            {"r_type": 1.0, "r_att": 1.0, "r_option": 1.0, "r_price": 1.0},
            {"r_type": 1.0, "r_att": 1.0, "r_option": 0.0, "r_price": 1.0},
            {},
        ],
        purchase_asins=["934304082661", "934304082661", ""],
        goal_asins=["934304082661", "934304082661", "934304082661"],
        turn_phase_spans=[json.dumps(spans0), json.dumps(spans0), json.dumps(spans0)],
        response_masks=[[1, 1, 0, 1, 1], [1, 1, 0, 1, 1], [1, 1, 0, 1, 1]],
        phase_blend=0.70,
        use_std=False,
    )
    assert stats["groups"] == 1
    assert stats["nonzero_var"] == 1
    assert stats["gigpo_subgroups"] == 1
    assert stats["turns_p1"] == 3 and stats["turns_p2"] == 3

    # For sample 0 & 1 (same ASIN A): GiGPO local sub-group centers [1.0, 0.0] -> [+0.5, -0.5]
    mean_ep = (1.10 + 0.225 - 0.30) / 3.0
    a_ep_0 = 1.10 - mean_ep
    a_ep_1 = 0.225 - mean_ep
    mean_prod = (1.0 + 1.0 - 0.30) / 3.0
    a_prod_1 = 1.0 - mean_prod  # > 0! Phase-1 of sample 1 is rewarded for finding the right product!
    expected_s1_p1 = 0.70 * a_prod_1 + 0.30 * a_ep_1
    expected_s1_p2 = 0.70 * (-0.5) + 0.30 * a_ep_1
    assert abs(advs[1][0] - expected_s1_p1) < 1e-9
    assert advs[1][2] == 0.0  # tool obs masked out
    assert abs(advs[1][3] - expected_s1_p2) < 1e-9
    assert advs[1][0] > 0.0 and advs[1][3] < 0.0  # Phase-1 positive, Phase-2 negative!


if __name__ == "__main__":
    test_strip_leaked_instruction()
    test_parse_qwen_tool_calls_xml_and_json()
    test_shopper_server_rule_lifecycle()
    test_official_metrics()
    test_gigpo_credit_assignment_matches_slime()
    print("ALL_LOCAL_UNIT_TESTS_PASSED")
