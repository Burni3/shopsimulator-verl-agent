"""Offline unit tests for pi-verl-shopsimulator components."""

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


if __name__ == "__main__":
    test_strip_leaked_instruction()
    test_parse_qwen_tool_calls_xml_and_json()
    test_shopper_server_rule_lifecycle()
    test_official_metrics()
    print("ALL_LOCAL_UNIT_TESTS_PASSED")
