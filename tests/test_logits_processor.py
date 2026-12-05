from __future__ import annotations

import enum
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeTensor:
    """Tiny stand-in for a 2-D float tensor supporting the ops the processor uses."""

    def __init__(self, rows: list[list[float]]):
        self._rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)
        self.device = "cpu"

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> list[float]:
        return self._rows[idx]

    def numel(self) -> int:
        return self.shape[0] * self.shape[1]

    def reshape(self, *_shape: int) -> "_FakeTensor":
        return self

    def index_fill_(self, _dim: int, index, value: float) -> "_FakeTensor":
        width = self.shape[1]
        for flat in index:
            row, col = divmod(int(flat), width)
            self._rows[row][col] = value
        return self


class _MoveDirectionality(enum.Enum):
    UNIDIRECTIONAL = 0
    SWAP = 1


@dataclass
class _BatchUpdate:
    removed: list[int]
    added: list[tuple[int, SimpleNamespace, list[int], list[int]]]
    moved: list[tuple[int, int, _MoveDirectionality]]


def _load_processor_module(monkeypatch):
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.device = str
    fake_torch.long = "int64"
    fake_torch.tensor = lambda values, **_kwargs: list(values)

    fake_vllm = ModuleType("vllm")
    fake_vllm_cfg = ModuleType("vllm.config")
    fake_vllm_cfg.VllmConfig = object

    fake_vllm_v1 = ModuleType("vllm.v1")
    fake_vllm_sample = ModuleType("vllm.v1.sample")
    fake_vllm_lp = ModuleType("vllm.v1.sample.logits_processor")
    fake_vllm_iface = ModuleType("vllm.v1.sample.logits_processor.interface")
    fake_vllm_iface.BatchUpdate = _BatchUpdate
    fake_vllm_iface.LogitsProcessor = object
    fake_vllm_iface.MoveDirectionality = _MoveDirectionality

    for name, mod in {
        "torch": fake_torch,
        "vllm": fake_vllm,
        "vllm.config": fake_vllm_cfg,
        "vllm.v1": fake_vllm_v1,
        "vllm.v1.sample": fake_vllm_sample,
        "vllm.v1.sample.logits_processor": fake_vllm_lp,
        "vllm.v1.sample.logits_processor.interface": fake_vllm_iface,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location(
        "mineru_logits_processor",
        REPO_ROOT / "localai-backend" / "mineru_logits_processor.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "mineru_logits_processor", mod)
    spec.loader.exec_module(mod)
    return mod


def test_incremental_and_repeated_apply_idempotent(monkeypatch):
    mod = _load_processor_module(monkeypatch)
    proc = mod.MinerUNoRepeatNGramLogitsProcessor(None, "cpu", False)

    out_ids: list[int] = [1, 2, 3, 1, 2]
    params = SimpleNamespace(extra_args={"no_repeat_ngram_size": 3})
    proc.update_state(_BatchUpdate(removed=[], added=[(0, params, [], out_ids)], moved=[]))

    # Prefix (1, 2) previously followed by 3 -> token 3 must be banned
    logits1 = _FakeTensor([[0.0, 0.0, 0.0, 0.0, 0.0]])
    proc.apply(logits1)
    assert logits1[0][3] == -float("inf")
    assert logits1[0][4] == 0.0

    # Calling apply() again without new tokens must be idempotent (no duplicate cache entries)
    logits2 = _FakeTensor([[0.0, 0.0, 0.0, 0.0, 0.0]])
    proc.apply(logits2)
    assert logits2[0][3] == -float("inf")
    assert proc.req_info[0].cached_ngrams[(1, 2)] == {3}


def test_preemption_resume_rebuilds_full_history(monkeypatch):
    """Regression test for Kimi High #4: resumed request with pre-populated tokens keeps old bans."""
    mod = _load_processor_module(monkeypatch)
    proc = mod.MinerUNoRepeatNGramLogitsProcessor(None, "cpu", False)

    # Sequence already generated before preemption: [1, 2, 3, 4, 1, 2]
    # Note: (1, 2) -> 3 occurred earlier in the sequence, NOT only at the tail!
    resumed_ids = [1, 2, 3, 4, 1, 2]
    params = SimpleNamespace(extra_args={"no_repeat_ngram_size": 3})
    proc.update_state(_BatchUpdate(removed=[], added=[(0, params, [], resumed_ids)], moved=[]))

    logits = _FakeTensor([[0.0, 0.0, 0.0, 0.0, 0.0]])
    proc.apply(logits)
    assert logits[0][3] == -float("inf")


def test_truncation_rebuilds_cache_and_clears_stale_bans(monkeypatch):
    mod = _load_processor_module(monkeypatch)
    proc = mod.MinerUNoRepeatNGramLogitsProcessor(None, "cpu", False)

    out_ids = [1, 2, 3, 1, 2]
    params = SimpleNamespace(extra_args={"no_repeat_ngram_size": 3})
    proc.update_state(_BatchUpdate(removed=[], added=[(0, params, [], out_ids)], moved=[]))
    proc.apply(_FakeTensor([[0.0] * 5]))
    assert proc.req_info[0].cached_ngrams[(1, 2)] == {3}

    # Rollback output to [1, 2] (token 3 never happened)
    out_ids[:] = [1, 2]
    logits = _FakeTensor([[0.0] * 5])
    proc.apply(logits)
    assert logits[0][3] == 0.0


def test_ngram_size_one_and_zero(monkeypatch):
    """Regression test for Kimi High #4: n=1 must ban all previously emitted tokens."""
    mod = _load_processor_module(monkeypatch)
    proc = mod.MinerUNoRepeatNGramLogitsProcessor(None, "cpu", False)

    out_n1 = [1, 3]
    out_n0 = [1, 3]
    proc.update_state(
        _BatchUpdate(
            removed=[],
            added=[
                (0, SimpleNamespace(extra_args={"no_repeat_ngram_size": 1}), [], out_n1),
                (1, SimpleNamespace(extra_args={"no_repeat_ngram_size": 0}), [], out_n0),
            ],
            moved=[],
        )
    )

    logits = _FakeTensor([[0.0] * 5, [0.0] * 5])
    proc.apply(logits)
    assert logits[0][1] == -float("inf")
    assert logits[0][3] == -float("inf")
    assert logits[0][2] == 0.0
    assert logits[1] == [0.0] * 5


def test_batch_move_swap_and_remove(monkeypatch):
    mod = _load_processor_module(monkeypatch)
    proc = mod.MinerUNoRepeatNGramLogitsProcessor(None, "cpu", False)

    ids0 = [1, 2, 3, 1, 2]
    ids1 = [2, 3, 4, 2, 3]
    proc.update_state(
        _BatchUpdate(
            removed=[],
            added=[
                (0, SimpleNamespace(extra_args={"no_repeat_ngram_size": 3}), [], ids0),
                (1, SimpleNamespace(extra_args={"no_repeat_ngram_size": 3}), [], ids1),
            ],
            moved=[],
        )
    )
    # Swap slot 0 and slot 1
    proc.update_state(_BatchUpdate(removed=[], added=[], moved=[(0, 1, _MoveDirectionality.SWAP)]))
    logits = _FakeTensor([[0.0] * 5, [0.0] * 5])
    proc.apply(logits)
    assert logits[0][4] == -float("inf")
    assert logits[1][3] == -float("inf")

    # Remove slot 0 and move slot 1 -> slot 0
    proc.update_state(
        _BatchUpdate(removed=[0], added=[], moved=[(1, 0, _MoveDirectionality.UNIDIRECTIONAL)])
    )
    assert 1 not in proc.req_info
    logits2 = _FakeTensor([[0.0] * 5])
    proc.apply(logits2)
    assert logits2[0][3] == -float("inf")
