"""Standalone vLLM V1 NoRepeatNGramLogitsProcessor for MinerU2.5-Pro.

Adapted from opendatalab/mineru-vl-utils (Apache-2.0) with stdlib logging so it
runs directly inside LocalAI's vLLM backend virtualenv without modifying any
installed packages or risking torch/vllm/protobuf version conflicts.

Improvements over naive incremental state:
- Rebuilds full n-gram history when a request is added with pre-existing tokens
  (e.g. after vLLM preemption & resume) or when output tokens are truncated.
- Idempotent across repeated `apply()` calls at the same output length.
- Correctly handles `no_repeat_ngram_size == 1` (bans every previously emitted token).
- Uses `set[int]` per n-gram prefix to avoid duplicate entries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.config import VllmConfig

try:
    from vllm.v1.sample.logits_processor.interface import (
        BatchUpdate,
        LogitsProcessor,
        MoveDirectionality,
    )
except ImportError as exc:
    raise ImportError("MinerUNoRepeatNGramLogitsProcessor requires vLLM V1 (vllm>=0.19.1).") from exc

logger = logging.getLogger(__name__)


def _get_int_value(extra_args: dict[str, Any] | None, key: str) -> int | None:
    if isinstance(extra_args, dict):
        arg_value = extra_args.get(key)
        if arg_value is not None:
            try:
                return int(arg_value)
            except (TypeError, ValueError):
                pass
    return None


@dataclass
class _ReqState:
    ngram_size: int
    output_tok_ids: list[int]
    processed_len: int = 0
    cached_ngrams: dict[tuple[int, ...], set[int]] = field(default_factory=dict)

    def rebuild_cache(self) -> None:
        self.cached_ngrams.clear()
        self.processed_len = 0
        self.sync_cache()

    def sync_cache(self) -> None:
        n = self.ngram_size
        if n <= 0:
            self.processed_len = len(self.output_tok_ids)
            return

        cur_len = len(self.output_tok_ids)
        if cur_len < self.processed_len:
            # Output rolled back / truncated: rebuild from scratch
            self.cached_ngrams.clear()
            self.processed_len = 0

        if cur_len < n:
            self.processed_len = cur_len
            return

        start = max(n, self.processed_len + 1)
        for end in range(start, cur_len + 1):
            prefix = () if n == 1 else tuple(self.output_tok_ids[end - n : end - 1])
            last_token = self.output_tok_ids[end - 1]
            self.cached_ngrams.setdefault(prefix, set()).add(last_token)
        self.processed_len = cur_len

    def banned_tokens(self) -> set[int]:
        n = self.ngram_size
        if n <= 0:
            return set()
        if n == 1:
            return self.cached_ngrams.get((), set())
        if len(self.output_tok_ids) < n - 1:
            return set()
        current_prefix = tuple(self.output_tok_ids[-(n - 1) :])
        return self.cached_ngrams.get(current_prefix, set())


class MinerUNoRepeatNGramLogitsProcessor(LogitsProcessor):
    """Prevents repeating n-grams of length `no_repeat_ngram_size` during decoding.

    Reads `extra_args["no_repeat_ngram_size"]` from each request's SamplingParams.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device, is_pin_memory: bool) -> None:
        self.req_info: dict[int, _ReqState] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        if not batch_update:
            return

        for index in batch_update.removed:
            self.req_info.pop(index, None)

        for index, params, _, output_tok_ids in batch_update.added:
            extra_args = getattr(params, "extra_args", None)
            val = _get_int_value(extra_args, "no_repeat_ngram_size")
            ngram_size = 0 if (val is None or val < 0) else val
            if isinstance(extra_args, dict) and extra_args.get("debug"):
                logger.debug("Request %s: no_repeat_ngram_size=%s", index, ngram_size)
            state = _ReqState(ngram_size=ngram_size, output_tok_ids=output_tok_ids)
            # Rebuild immediately so preempted/resumed requests preserve prior n-gram bans
            state.rebuild_cache()
            self.req_info[index] = state

        for a_index, b_index, direct in batch_update.moved:
            a_info = self.req_info.pop(a_index, None)
            b_info = self.req_info.pop(b_index, None)
            if a_info is not None:
                self.req_info[b_index] = a_info
            if direct == MoveDirectionality.SWAP and b_info is not None:
                self.req_info[a_index] = b_info

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """Mask banned continuations with a single scatter.

        The previous version wrote one element per banned token, i.e. one kernel launch
        per token per sequence per decode step. Building flat (row, col) indices and
        scattering once keeps the whole batch at a single GPU op, which matters because
        this runs on every decode step.
        """
        vocab_size = logits.shape[-1]
        rows: list[int] = []
        cols: list[int] = []
        for index in range(len(logits)):
            state = self.req_info.get(index)
            if state is None or state.ngram_size <= 0:
                continue
            state.sync_cache()
            for token in state.banned_tokens():
                if 0 <= token < vocab_size:
                    rows.append(index)
                    cols.append(token)

        if rows:
            flat = logits.reshape(-1)
            stride = flat.numel() // logits.shape[0]
            flat_indices = [row * stride + col for row, col in zip(rows, cols)]
            index = torch.tensor(flat_indices, dtype=torch.long, device=logits.device)
            flat.index_fill_(0, index, -float("inf"))
        return logits


__all__ = ["MinerUNoRepeatNGramLogitsProcessor"]
