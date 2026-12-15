"""Lightweight Token-In-Token-Out (TITO) OpenAI adapter bridging Pi CLI to veRL AsyncLLMServerManager.

Why this exists:
- Pi speaks OpenAI `/v1/chat/completions` over HTTP.
- veRL's `AgentLoopBase` exposes `server_manager.generate(request_id, prompt_ids, sampling_params)`
  and requires a single prefix-consistent `(prompt_ids, response_ids, response_mask, response_logprobs)`
  sequence in `AgentLoopOutput`.
- This adapter runs an in-process aiohttp HTTP server (bound to an ephemeral port on 127.0.0.1)
  inside each veRL AgentLoopWorker. On turn 1 it tokenizes `[system, user]` + tools; on turn k>1
  it tokenizes ONLY the newly appended tool response delta and appends directly onto the exact
  token stream (`running_ids`), guaranteeing 0 re-tokenization drift and 100% KV-cache prefix reuse.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import re
import secrets
import time
from typing import Any

from aiohttp import web

logger = logging.getLogger(__name__)


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            btype = block.get("type")
            if btype in {"text", "input_text", "output_text"}:
                parts.append(str(block.get("text", "")))
            elif "content" in block:
                parts.append(_flatten_content(block.get("content")))
            elif "text" in block:
                parts.append(str(block.get("text") or ""))
    return "\n".join(p for p in parts if p)


def _arguments_as_dict(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else {"_raw_arguments": arguments}
        except json.JSONDecodeError:
            return {"_raw_arguments": arguments}
    return {"_raw_arguments": str(arguments)}


def _normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") and tool.get("type") != "function":
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not name:
            continue
        normalized.append({
            "type": "function",
            "function": {
                "name": name,
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            },
        })
    return normalized or None


def _translate_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    translated: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "developer":
            role = "system"
        if role in {"system", "user", "tool"}:
            translated.append({"role": role, "content": _flatten_content(msg.get("content"))})
        elif role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": _flatten_content(msg.get("content"))}
            calls = []
            for call in msg.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") or {}
                name = fn.get("name") or call.get("name") or "tool"
                args = fn.get("arguments") if "arguments" in fn else call.get("arguments", {})
                calls.append({"type": "function", "function": {"name": name, "arguments": _arguments_as_dict(args)}})
            if calls:
                entry["tool_calls"] = calls
            translated.append(entry)
    return translated


def _apply_chat_template_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools is not None:
        kwargs["tools"] = tools
    try:
        enc = tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        enc = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(enc, "input_ids"):
        return list(enc.input_ids)
    if isinstance(enc, dict) and "input_ids" in enc:
        return list(enc["input_ids"])
    return list(enc)


def parse_qwen_tool_calls(
    raw_output: str,
    tools_schema: list[dict[str, Any]] | None,
) -> tuple[str, list[dict[str, Any]]]:
    """Parse Qwen3 / Qwen3.5 XML or JSON tool calls from decoded model text."""
    body = raw_output
    if "</think>" in body:
        body = body.split("</think>", 1)[-1]
    body = body.strip()
    if not tools_schema:
        return body, []

    valid_tools = {t.get("function", {}).get("name") for t in tools_schema}
    tool_uses: list[dict[str, Any]] = []

    # 1. Qwen3.5 / qwen3_coder XML style: <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>
    xml_pattern = re.compile(
        r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>",
        flags=re.DOTALL,
    )
    cleaned_parts: list[str] = []
    last = 0
    for m in xml_pattern.finditer(body):
        name, inner = m.group(1).strip(), m.group(2)
        if name in valid_tools:
            args: dict[str, Any] = {}
            for p in re.finditer(r"<parameter=([^>\s]+)>(.*?)</parameter>", inner, flags=re.DOTALL):
                key = p.group(1).strip()
                val = p.group(2).strip()
                args[key] = val
            tool_uses.append({"name": name, "arguments": args})
            cleaned_parts.append(body[last : m.start()])
            last = m.end()
    if tool_uses:
        cleaned_parts.append(body[last:])
        return "".join(cleaned_parts).strip(), tool_uses

    # 2. JSON style: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    json_pattern = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.DOTALL)
    cleaned_parts = []
    last = 0
    for m in json_pattern.finditer(body):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        if name in valid_tools:
            args = _arguments_as_dict(obj.get("arguments"))
            tool_uses.append({"name": name, "arguments": args})
            cleaned_parts.append(body[last : m.start()])
            last = m.end()
    if tool_uses:
        cleaned_parts.append(body[last:])
        return "".join(cleaned_parts).strip(), tool_uses

    return body, []


@dataclasses.dataclass
class VerlAdapterSession:
    session_id: str
    sampling_params: dict[str, Any]
    max_turns: int
    max_response_len: int
    max_model_len: int
    request_id_prefix: str
    enable_thinking: bool = False
    prompt_ids: list[int] = dataclasses.field(default_factory=list)
    running_ids: list[int] = dataclasses.field(default_factory=list)
    response_ids: list[int] = dataclasses.field(default_factory=list)
    response_mask: list[int] = dataclasses.field(default_factory=list)
    response_logprobs: list[float] = dataclasses.field(default_factory=list)
    turns: int = 0
    seen_message_count: int = 0
    termination_reason: str | None = None
    generate_time_sec: float = 0.0
    tool_time_sec: float = 0.0
    last_turn_end_time: float | None = None
    min_global_steps: int | None = None
    max_global_steps: int | None = None
    closed: bool = False
    in_flight: int = 0
    idle_event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.idle_event.set()


class VerlOpenAIAdapter:
    """In-process OpenAI-compatible HTTP server forwarding Pi turns to veRL's AsyncLLMServerManager."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        server_manager: Any,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.tokenizer = tokenizer
        self.server_manager = server_manager
        self.host = host
        self.requested_port = port
        self.sessions: dict[str, VerlAdapterSession] = {}
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.port: int | None = None
        self.base_url: str = ""
        self._start_lock = asyncio.Lock()

        # Pre-compute dummy prefix length for delta-tokenizing tool responses cleanly.
        dummy_prefix = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        self._dummy_prefix = dummy_prefix
        self._dummy_prefix_ids = _apply_chat_template_ids(
            tokenizer, dummy_prefix, add_generation_prompt=False, enable_thinking=False
        )
        self._generate_sig = inspect.signature(server_manager.generate)

    async def ensure_started(self) -> str:
        # Double-checked locking MUST guard on `self.base_url` (assigned last, after
        # `site.start()` completes), NOT on `self._site`, otherwise concurrent coroutines
        # observing `self._site != None` during `await site.start()` receive `base_url=""`.
        if self.base_url:
            return self.base_url
        async with self._start_lock:
            if self.base_url:
                return self.base_url
            app = web.Application(client_max_size=64 * 1024 * 1024)
            app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
            app.router.add_get("/health", self._handle_health)
            self._runner = web.AppRunner(app, access_log=None)
            await self._runner.setup()
            site = web.TCPSite(self._runner, host=self.host, port=self.requested_port)
            await site.start()
            sockets = site._server.sockets  # type: ignore[union-attr]
            self.port = int(sockets[0].getsockname()[1])
            self._site = site
            self.base_url = f"http://{self.host}:{self.port}"
            logger.info("VerlOpenAIAdapter listening on %s", self.base_url)
            return self.base_url

    def open_session(
        self,
        session_id: str,
        *,
        sampling_params: dict[str, Any],
        max_turns: int,
        max_response_len: int,
        max_model_len: int,
        request_id_prefix: str,
        enable_thinking: bool = False,
    ) -> VerlAdapterSession:
        sess = VerlAdapterSession(
            session_id=session_id,
            sampling_params=dict(sampling_params),
            max_turns=max_turns,
            max_response_len=max_response_len,
            max_model_len=max_model_len,
            request_id_prefix=request_id_prefix,
            enable_thinking=enable_thinking,
        )
        self.sessions[session_id] = sess
        return sess

    def get_session(self, session_id: str) -> VerlAdapterSession | None:
        return self.sessions.get(session_id)

    def drop_session(self, session_id: str) -> VerlAdapterSession | None:
        sess = self.sessions.pop(session_id, None)
        if sess is not None:
            sess.closed = True
        return sess

    async def close_and_wait_session(self, session_id: str, timeout: float = 120.0) -> VerlAdapterSession | None:
        """Reject any new generate requests for `session_id` and drain in-flight SGLang calls.

        Prevents `SGLangHttpServer.sleep()` (`release_memory_occupation`) from firing while an
        orphaned Pi HTTP request still has an active `server_manager.generate(...)` call.
        """
        sess = self.sessions.get(session_id)
        if sess is None:
            return None
        sess.closed = True
        if sess.in_flight > 0:
            logger.warning(
                "Waiting for %d in-flight SGLang request(s) to drain for session %s",
                sess.in_flight,
                session_id,
            )
            try:
                await asyncio.wait_for(sess.idle_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                logger.error("Timed out draining in-flight SGLang request for session %s", session_id)
        return self.sessions.pop(session_id, None)

    def _tokenize_delta(self, new_messages: list[dict[str, Any]], enable_thinking: bool) -> list[int]:
        combined = self._dummy_prefix + new_messages
        full_ids = _apply_chat_template_ids(
            self.tokenizer,
            combined,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prefix_len = len(self._dummy_prefix_ids)
        if full_ids[:prefix_len] == self._dummy_prefix_ids:
            return full_ids[prefix_len:]
        # Fallback if special tokens merged at boundary
        lcp = 0
        for a, b in zip(full_ids, self._dummy_prefix_ids):
            if a != b:
                break
            lcp += 1
        return full_ids[lcp:]

    async def _call_server_manager(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
    ) -> tuple[list[int], list[float], dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "request_id": request_id,
            "prompt_ids": prompt_ids,
            "sampling_params": sampling_params,
        }
        if "image_data" in self._generate_sig.parameters:
            kwargs["image_data"] = None
        output = await self.server_manager.generate(**kwargs)
        token_ids = list(output.token_ids)
        if getattr(output, "log_probs", None) is not None:
            log_probs = [float(x) for x in output.log_probs]
        else:
            log_probs = [0.0] * len(token_ids)
        extra_fields = dict(getattr(output, "extra_fields", None) or {})
        return token_ids, log_probs, extra_fields

    async def _handle_health(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "sessions": len(self.sessions)})

    async def _handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        auth = request.headers.get("Authorization", "")
        sid = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
        sess = self.sessions.get(sid)
        if sess is None or sess.closed:
            return web.json_response({"error": {"message": f"unknown or closed session id: {sid}"}}, status=401)

        body = await request.json()
        messages = _translate_messages(body.get("messages") or [])
        tools_schema = _normalize_tools(body.get("tools"))
        stream = bool(body.get("stream", False))

        if sess.last_turn_end_time is not None:
            sess.tool_time_sec += max(0.0, time.perf_counter() - sess.last_turn_end_time)

        if sess.turns >= sess.max_turns:
            sess.termination_reason = "turn_limit"
            return web.json_response(
                {"error": {"message": f"turn limit reached ({sess.max_turns})"}},
                status=429,
            )

        # Build exact TITO token stream
        if sess.turns == 0:
            prompt_ids = _apply_chat_template_ids(
                self.tokenizer,
                messages,
                tools=tools_schema,
                add_generation_prompt=True,
                enable_thinking=sess.enable_thinking,
            )
            sess.prompt_ids = list(prompt_ids)
            sess.running_ids = list(prompt_ids)
            sess.seen_message_count = len(messages)
        else:
            new_msgs = messages[sess.seen_message_count :]
            if new_msgs:
                delta_ids = self._tokenize_delta(new_msgs, enable_thinking=sess.enable_thinking)
                if len(sess.response_ids) + len(delta_ids) >= sess.max_response_len:
                    sess.termination_reason = "response_length_limit"
                    return web.json_response(
                        {"error": {"message": "response_length limit reached"}},
                        status=429,
                    )
                sess.running_ids.extend(delta_ids)
                sess.response_ids.extend(delta_ids)
                sess.response_mask.extend([0] * len(delta_ids))
                sess.response_logprobs.extend([0.0] * len(delta_ids))
            sess.seen_message_count = len(messages)

        remaining_resp = sess.max_response_len - len(sess.response_ids)
        remaining_ctx = sess.max_model_len - len(sess.running_ids)
        max_new = min(remaining_resp, remaining_ctx)
        if max_new <= 8:
            sess.termination_reason = "context_length_limit"
            return web.json_response(
                {"error": {"message": "context or response budget exhausted"}},
                status=429,
            )

        sp = dict(sess.sampling_params)
        req_max = body.get("max_tokens") or body.get("max_completion_tokens")
        if isinstance(req_max, int) and req_max > 0:
            max_new = min(max_new, req_max)
        sp["max_tokens"] = max_new

        if sess.closed:
            return web.json_response({"error": {"message": "session closed"}}, status=499)

        t0 = time.perf_counter()
        req_id = f"{sess.request_id_prefix}-t{sess.turns}-{secrets.token_hex(3)}"
        sess.in_flight += 1
        sess.idle_event.clear()
        try:
            out_ids, out_lps, out_extra = await self._call_server_manager(
                request_id=req_id,
                prompt_ids=sess.running_ids,
                sampling_params=sp,
            )
        finally:
            sess.in_flight -= 1
            if sess.in_flight <= 0:
                sess.in_flight = 0
                sess.idle_event.set()
        sess.generate_time_sec += max(0.0, time.perf_counter() - t0)
        for step_key in ("min_global_steps", "global_steps"):
            if out_extra.get(step_key) is not None:
                gs = int(out_extra[step_key])
                sess.min_global_steps = gs if sess.min_global_steps is None else min(sess.min_global_steps, gs)
                sess.max_global_steps = gs if sess.max_global_steps is None else max(sess.max_global_steps, gs)
                break
        if out_extra.get("max_global_steps") is not None:
            gs_max = int(out_extra["max_global_steps"])
            sess.max_global_steps = gs_max if sess.max_global_steps is None else max(sess.max_global_steps, gs_max)

        # Clip to response_len budget if engine returned slightly more (e.g. eos)
        if len(sess.response_ids) + len(out_ids) > sess.max_response_len:
            keep = max(0, sess.max_response_len - len(sess.response_ids))
            out_ids = out_ids[:keep]
            out_lps = out_lps[:keep]

        sess.running_ids.extend(out_ids)
        sess.response_ids.extend(out_ids)
        sess.response_mask.extend([1] * len(out_ids))
        sess.response_logprobs.extend(out_lps)
        sess.turns += 1
        # Assistant message will be echoed back by Pi on the next turn
        sess.seen_message_count += 1
        sess.last_turn_end_time = time.perf_counter()

        decoded = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        visible_text, tool_uses = parse_qwen_tool_calls(decoded, tools_schema)
        wire_msg: dict[str, Any] = {"role": "assistant", "content": visible_text or None}
        finish_reason = "stop"
        if tool_uses:
            finish_reason = "tool_calls"
            wire_msg["tool_calls"] = [
                {
                    "id": f"call_{secrets.token_hex(8)}",
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                    },
                }
                for tc in tool_uses
            ]

        model_name = body.get("model", "qwen3.5-2b")
        in_tok = len(sess.running_ids) - len(out_ids)
        out_tok = len(out_ids)

        if not stream:
            return web.json_response({
                "id": f"chatcmpl-{req_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "message": wire_msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
            })

        # OpenAI SSE streaming response for Pi's openai-completions client
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        try:
            await resp.prepare(request)
            cid = f"chatcmpl-{req_id}"
            created = int(time.time())

            async def send_chunk(delta: dict[str, Any], fin: str | None = None, usage: dict[str, int] | None = None) -> None:
                chunk: dict[str, Any] = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
                }
                if usage is not None:
                    chunk["usage"] = usage
                await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))

            role_delta: dict[str, Any] = {"role": "assistant"}
            if visible_text:
                role_delta["content"] = visible_text
            await send_chunk(role_delta)

            if tool_uses:
                for idx, tc in enumerate(wire_msg["tool_calls"]):
                    await send_chunk({
                        "tool_calls": [{
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"],
                            },
                        }]
                    })

            await send_chunk(
                {},
                fin=finish_reason,
                usage={
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        except (ConnectionResetError, RuntimeError):
            pass
        return resp
