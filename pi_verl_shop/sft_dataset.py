"""Custom veRL MultiTurnSFTDataset subclass for ShopSimulator & Qwen3.5 tool calls.

Solves two concrete incompatibilities between veRL 0.10's default MultiTurnSFTDataset,
PyArrow Parquet, and Qwen3.5's Jinja chat template:

1. Heterogeneous tool schemas & Parquet:
   - PyArrow cannot serialize empty dicts (`shop_reset` has `arguments={}`) or
     heterogeneous argument schemas (`shop_act` vs `ask_shopper`) without failing
     or injecting phantom `None` keys.
   - Qwen3.5's Jinja template requires `tool_calls[].function.arguments` to be a
     Python `dict` (raises `TypeError` on JSON strings).
   - We store `arguments` and `tools` as JSON strings in Parquet and decode them
     back to exact Python dicts here.

2. Qwen3.5 Jinja template constraints vs veRL's per-message tokenization:
   - Default `MultiTurnSFTDataset` calls `apply_chat_template([system_msg])` one
     message at a time, which triggers Qwen3.5's `TemplateError: No user query
     found in messages`, and veRL's dummy-user fallback then triggers
     `TemplateError: System message must be at the beginning`.
   - Instead, we tokenize the complete conversation once with `apply_chat_template`
     and build an exact assistant-only `loss_mask` by locating every
     `<|im_start|>assistant\\n ... <|im_end|>` span (and masking out any template-
     injected empty `<think>\\n\\n</think>\\n\\n` prefix).
"""

from __future__ import annotations

import json
from typing import Any

import torch

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset


def _find_subseq(seq: list[int], sub: list[int], start: int = 0) -> int:
    n, m = len(seq), len(sub)
    if m == 0 or start + m > n:
        return -1
    first = sub[0]
    i = start
    limit = n - m + 1
    while i < limit:
        try:
            i = seq.index(first, i, limit)
        except ValueError:
            return -1
        if seq[i : i + m] == sub:
            return i
        i += 1
    return -1


class ShopMultiTurnSFTDataset(MultiTurnSFTDataset):
    """MultiTurnSFTDataset with JSON-string decoding and whole-conversation Qwen3.5 masking."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if getattr(self, "tools", None) is not None:
            self.tools = [json.loads(item) if isinstance(item, str) else item for item in self.tools]
        self._asst_header_ids = self.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self._empty_think_ids = self.tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
        self._im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def _build_messages(self, example: dict[str, Any]) -> list[dict[str, Any]]:
        messages = super()._build_messages(example)
        cleaned: list[dict[str, Any]] = []
        for msg in messages:
            entry = dict(msg)
            for k in list(entry.keys()):
                if entry[k] is None:
                    del entry[k]
            if "tool_calls" in entry and entry["tool_calls"]:
                fixed_calls = []
                for tc in entry["tool_calls"]:
                    tc_copy = dict(tc)
                    fn = dict(tc_copy.get("function") or {})
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    elif args is None:
                        args = {}
                    fn["arguments"] = args
                    tc_copy["function"] = fn
                    fixed_calls.append(tc_copy)
                entry["tool_calls"] = fixed_calls
            cleaned.append(entry)
        return cleaned

    def _tokenize_with_assistant_mask(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        enable_thinking: bool | None,
    ) -> tuple[list[int], list[int]]:
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": False,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        try:
            enc = self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            enc = self.tokenizer.apply_chat_template(messages, **kwargs)
        if hasattr(enc, "input_ids"):
            ids = list(enc.input_ids)
        elif isinstance(enc, dict) and "input_ids" in enc:
            ids = list(enc["input_ids"])
        else:
            ids = list(enc)

        mask = [0] * len(ids)
        pos = 0
        header = self._asst_header_ids
        empty_think = self._empty_think_ids
        im_end = self._im_end_id
        while True:
            idx = _find_subseq(ids, header, pos)
            if idx == -1:
                break
            start = idx + len(header)
            if empty_think and ids[start : start + len(empty_think)] == empty_think:
                start += len(empty_think)
            try:
                end = ids.index(im_end, start)
            except ValueError:
                end = len(ids) - 1
            for j in range(start, end + 1):
                mask[j] = 1
            pos = end + 1
        return ids, mask

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        row_dict: dict[str, Any] = self.dataframe.iloc[item].to_dict()
        messages = self._build_messages(row_dict)
        tools = self.tools[item] if self.tools is not None else None
        enable_thinking = (
            self.enable_thinking[item] if self.enable_thinking is not None else self.enable_thinking_default
        )
        if enable_thinking is not None:
            enable_thinking = bool(enable_thinking)

        ids, mask = self._tokenize_with_assistant_mask(messages, tools, enable_thinking)
        input_ids = torch.tensor(ids, dtype=torch.long)
        loss_mask = torch.tensor(mask, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        position_ids = torch.arange(input_ids.shape[0], dtype=torch.long)

        seq_len = input_ids.shape[0]
        if self.pad_mode == DatasetPadMode.NO_PADDING:
            if seq_len > self.max_length:
                if self.truncation == "error":
                    raise ValueError(f"{seq_len=} > {self.max_length=}")
                input_ids = input_ids[: self.max_length]
                loss_mask = loss_mask[: self.max_length]
                position_ids = position_ids[: self.max_length]
            return {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "loss_mask": loss_mask,
            }

        if seq_len < self.max_length:
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            pad_len = self.max_length - seq_len
            input_ids = torch.cat((input_ids, torch.full((pad_len,), pad_id, dtype=torch.long)))
            attention_mask = torch.cat((attention_mask, torch.zeros((pad_len,), dtype=torch.long)))
            loss_mask = torch.cat((loss_mask, torch.zeros((pad_len,), dtype=torch.long)))
            position_ids = torch.cat((position_ids, torch.zeros((pad_len,), dtype=torch.long)))
        elif seq_len > self.max_length:
            if self.truncation == "left":
                input_ids = input_ids[-self.max_length :]
                attention_mask = attention_mask[-self.max_length :]
                loss_mask = loss_mask[-self.max_length :]
                position_ids = position_ids[-self.max_length :]
            else:
                input_ids = input_ids[: self.max_length]
                attention_mask = attention_mask[: self.max_length]
                loss_mask = loss_mask[: self.max_length]
                position_ids = position_ids[: self.max_length]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "loss_mask": loss_mask,
        }
