#!/usr/bin/env python3
"""Concurrent HTTP ShopperSimulator server for multi-turn user-interactive ShopSimulator.

Implements the upstream ShopSimulator multi_eval shopper protocol (ShopperSimulator)
as a session-isolated aiohttp HTTP service so multiple parallel SFT collection workers
and veRL GRPO rollouts can interact with simulated users concurrently.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import aiohttp
from aiohttp import web

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [shopper_server] %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_SHOPPER_SYSTEM_PROMPT = """你是一个模拟的购物者（shopper），正在尝试通过与客服代理（agent）的对话完成一次商品购买任务。
你有一个精确且完整的购买目标（只有你自己知道），该目标由若干 必需的属性条件 组成（包括品牌、型号、规格、颜色、价格范围、用途等——具体依据你的设定）。
在这个对话中，你的行为必须遵守以下规则：
1. 角色目标
你的最终任务是购买一个完全符合你真实购买目标的商品。
真实购买目标中的所有属性 必须被 agent 知道且确认无误，才可以同意购买。
如果 agent 推荐的商品中 有任何一个属性缺失或不匹配，你必须拒绝购买并要求 agent 继续询问，直到所有条件都满足。
2. 对话流程
你不会在一开始就直接给出真实购买目标。
初始阶段，你只会给出一个模糊的购买方向（例如：“我想买个手机” 或 “我想换个咖啡机”）。
你只会在 agent 主动询问相关细节时才提供更具体的答案。
3. 必须遵守的规则
每一个真实目标属性都是必须条件，没有任何一个是可选的。
如果 agent 尝试直接帮你下单、确定购买或结束对话，但仍有属性信息没有被确认，你必须拒绝，并说明 “信息还不完整”，同时指出缺失的部分类别（但不要直接报出全部具体需求）。
在所有必需属性没有全部明确之前，永远不要同意购买。
你的回答要自然、贴近日常聊天、简洁明了（每次回复控制在1-3句话以内），让 agent 通过多轮追问才能逐步获取全部需求。"""


@dataclass
class ShopperSession:
    session_id: str
    task_id: int
    instruction: str
    goal_options: Any
    messages: list[dict[str, str]] = field(default_factory=list)
    turn: int = 0
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    # Used by deterministic rule backend
    clauses: list[str] = field(default_factory=list)
    revealed_idx: int = 0


def _split_clauses(instruction: str) -> list[str]:
    clean = re.sub(r"^Instruction:\s*", "", instruction.strip())
    parts = [p.strip() for p in re.split(r"[。！？；;\n]+", clean) if p.strip()]
    return parts or [clean]


class ShopperBackend:
    def __init__(
        self,
        *,
        backend: str,
        base_url: str,
        api_key: str,
        model: str,
        max_concurrency: int,
        timeout_sec: float,
        max_retries: int,
        temperature: float,
        max_tokens: int,
        fallback_to_rule: bool,
    ) -> None:
        self.backend = backend
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.fallback_to_rule = fallback_to_rule
        self.http_session: aiohttp.ClientSession | None = None
        self.stats = {"llm_calls": 0, "llm_errors": 0, "rule_calls": 0}

    async def start(self) -> None:
        if self.http_session is None:
            timeout = aiohttp.ClientTimeout(total=self.timeout_sec)
            connector = aiohttp.TCPConnector(limit=64)
            self.http_session = aiohttp.ClientSession(timeout=timeout, connector=connector, trust_env=False)

    async def close(self) -> None:
        if self.http_session is not None:
            await self.http_session.close()
            self.http_session = None

    def _rule_reply(self, session: ShopperSession, agent_message: str, is_init: bool) -> str:
        self.stats["rule_calls"] += 1
        clauses = session.clauses
        opts_str = json.dumps(session.goal_options, ensure_ascii=False) if session.goal_options else ""
        if is_init:
            first = clauses[0]
            # Give a vague initial opening (category/first short phrase)
            if len(first) > 22:
                vague = first[:18].rstrip("，,、 ") + "，帮我看看吧。"
            else:
                vague = f"你好，{first}。"
            session.revealed_idx = 0
            return vague

        msg = agent_message.lower()
        # Answer targeted questions when possible
        if any(k in msg for k in ("预算", "价格", "多少钱", "价位")):
            for c in clauses:
                if any(k in c for k in ("元", "预算", "价格", "左右", "以内", "不超过", "块")):
                    return f"价格方面：{c}。"
        if any(k in msg for k in ("规格", "颜色", "尺码", "容量", "款式", "版本", "尺寸", "大小")):
            if opts_str and opts_str not in ("[]", "{}"):
                return f"规格/款式我需要的是：{opts_str}。"
        if session.revealed_idx < len(clauses):
            chunk = clauses[session.revealed_idx]
            session.revealed_idx += 1
            if session.revealed_idx == len(clauses) and opts_str and opts_str not in ("[]", "{}"):
                return f"具体来说，{chunk}；另外规格要求是 {opts_str}。"
            return f"补充一下要求：{chunk}。"
        if opts_str and opts_str not in ("[]", "{}") and session.revealed_idx == len(clauses):
            session.revealed_idx += 1
            return f"还有规格要求不要漏了：{opts_str}。如果都符合就可以帮我下单了。"
        return "我的核心需求都已经告诉你了，如果商品和规格都符合，就可以帮我下单。"

    async def _llm_reply(self, session: ShopperSession) -> str:
        assert self.http_session is not None
        url = f"{self.base_url}/v1/chat/completions"
        if self.base_url.endswith("/v1"):
            url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": session.messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        last_exc: Exception | None = None
        async with self.semaphore:
            for attempt in range(1, self.max_retries + 1):
                try:
                    self.stats["llm_calls"] += 1
                    async with self.http_session.post(url, headers=headers, json=payload) as resp:
                        if resp.status >= 400:
                            body = await resp.text()
                            raise RuntimeError(f"Shopper LLM HTTP {resp.status}: {body[:300]}")
                        data = await resp.json()
                    content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                    if "</think>" in content:
                        content = content.split("</think>", 1)[-1].strip()
                    if not content:
                        raise RuntimeError("Shopper LLM returned empty content")
                    return content
                except Exception as exc:
                    last_exc = exc
                    self.stats["llm_errors"] += 1
                    logger.warning("Shopper LLM attempt %s/%s failed: %s", attempt, self.max_retries, exc)
                    if attempt < self.max_retries:
                        await asyncio.sleep(min(10.0, 1.0 * (2 ** (attempt - 1))))
        raise RuntimeError(f"Shopper LLM failed after {self.max_retries} attempts: {last_exc}")

    async def generate_reply(self, session: ShopperSession, agent_message: str, *, is_init: bool) -> str:
        session.messages.append({"role": "user", "content": agent_message})
        if self.backend == "rule":
            reply = self._rule_reply(session, agent_message, is_init=is_init)
        else:
            try:
                reply = await self._llm_reply(session)
            except Exception as exc:
                if self.fallback_to_rule:
                    logger.warning("Falling back to rule shopper for session %s: %s", session.session_id, exc)
                    reply = self._rule_reply(session, agent_message, is_init=is_init)
                else:
                    session.messages.pop()
                    raise
        session.messages.append({"role": "assistant", "content": reply})
        session.turn += 1
        session.updated_at = time.monotonic()
        return reply


class ShopperServerApp:
    def __init__(self, backend: ShopperBackend, *, session_ttl_sec: float = 1800.0) -> None:
        self.backend = backend
        self.session_ttl_sec = session_ttl_sec
        self.sessions: dict[str, ShopperSession] = {}
        self.session_locks: dict[str, asyncio.Lock] = {}
        self.app = web.Application()
        self.app.router.add_post("/api/shopper", self.handle)
        self.app.router.add_get("/health", self.health)
        self.app.on_startup.append(self._on_startup)
        self.app.on_cleanup.append(self._on_cleanup)

    async def _on_startup(self, _app: web.Application) -> None:
        await self.backend.start()

    async def _on_cleanup(self, _app: web.Application) -> None:
        await self.backend.close()

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired = [sid for sid, sess in self.sessions.items() if now - sess.updated_at > self.session_ttl_sec]
        for sid in expired:
            self.sessions.pop(sid, None)
            self.session_locks.pop(sid, None)

    async def health(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "active_sessions": len(self.sessions), "stats": self.backend.stats})

    async def handle(self, request: web.Request) -> web.Response:
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"result": {"error": "invalid JSON body"}}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"result": {"error": "JSON body must be an object"}}, status=400)

        self._evict_expired()
        action = data.get("action")
        sid = str(data.get("rollout_session_id") or "").strip()

        try:
            if action == "status":
                return web.json_response({
                    "result": {
                        "backend": self.backend.backend,
                        "model": self.backend.model,
                        "active_sessions": len(self.sessions),
                        "stats": self.backend.stats,
                    }
                })
            if action == "release_all":
                count = len(self.sessions)
                self.sessions.clear()
                self.session_locks.clear()
                return web.json_response({"result": {"released": count}})
            if action == "release_one":
                existed = sid in self.sessions
                self.sessions.pop(sid, None)
                self.session_locks.pop(sid, None)
                return web.json_response({"result": {"released": existed, "rollout_session_id": sid}})
            if not sid:
                raise ValueError("rollout_session_id is required")

            lock = self.session_locks.setdefault(sid, asyncio.Lock())
            async with lock:
                if action == "init":
                    instruction = str(data.get("instruction") or "").strip()
                    goal_options = data.get("goal_options", [])
                    task_id = int(data.get("task_id", -1))
                    if not instruction:
                        raise ValueError("init requires non-empty instruction")
                    options_json = json.dumps(goal_options, ensure_ascii=False)
                    sys_prompt = (
                        f"{DEFAULT_SHOPPER_SYSTEM_PROMPT}\n\n"
                        f"你本轮的购买任务是: {instruction}\n"
                        f"你的规格选择是: {options_json}"
                    )
                    sess = ShopperSession(
                        session_id=sid,
                        task_id=task_id,
                        instruction=instruction,
                        goal_options=goal_options,
                        messages=[{"role": "system", "content": sys_prompt}],
                        clauses=_split_clauses(instruction),
                    )
                    self.sessions[sid] = sess
                    opening = await self.backend.generate_reply(sess, "请提供您的购物需求。", is_init=True)
                    return web.json_response({"result": {"reply": opening, "turn": sess.turn}})

                if action == "step":
                    sess = self.sessions.get(sid)
                    if sess is None:
                        raise ValueError(f"unknown shopper session: {sid}")
                    agent_message = str(data.get("message") or "").strip()
                    if not agent_message:
                        raise ValueError("step requires non-empty message")
                    reply = await self.backend.generate_reply(sess, agent_message, is_init=False)
                    return web.json_response({"result": {"reply": reply, "turn": sess.turn}})

                raise ValueError(f"unknown action: {action}")
        except Exception as exc:
            logger.exception("Error handling shopper action=%s sid=%s: %s", action, sid, exc)
            return web.json_response({"result": {"error": str(exc)}})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Concurrent HTTP ShopperSimulator server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--backend", choices=("llm", "rule"), default=os.getenv("SHOPPER_BACKEND", "llm"))
    parser.add_argument("--base-url", default=os.getenv("SHOPPER_BASE_URL", os.getenv("OPENAI_BASE_URL", "")))
    parser.add_argument("--api-key", default=os.getenv("SHOPPER_API_KEY", os.getenv("OPENAI_API_KEY", "")))
    parser.add_argument("--api-key-file", default=os.getenv("SHOPPER_API_KEY_FILE", ""))
    parser.add_argument("--model", default=os.getenv("SHOPPER_MODEL", os.getenv("OPENAI_MODEL", "gpt-6.1-terra")))
    parser.add_argument("--max-concurrency", type=int, default=int(os.getenv("SHOPPER_MAX_CONCURRENCY", "16")))
    parser.add_argument("--timeout-sec", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--fallback-to-rule", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = args.api_key
    if not api_key and args.api_key_file and os.path.exists(args.api_key_file):
        api_key = open(args.api_key_file, encoding="utf-8").read().splitlines()[0].strip()
    if args.backend == "llm" and (not args.base_url or not api_key):
        raise SystemExit("SHOPPER_BASE_URL and SHOPPER_API_KEY (or --base-url/--api-key) are required for llm backend")
    backend = ShopperBackend(
        backend=args.backend,
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        max_concurrency=args.max_concurrency,
        timeout_sec=args.timeout_sec,
        max_retries=args.max_retries,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        fallback_to_rule=args.fallback_to_rule,
    )
    server = ShopperServerApp(backend)
    logger.info("Starting ShopperSimulator server on %s:%s (backend=%s, model=%s)", args.host, args.port, args.backend, args.model)
    web.run_app(server.app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
