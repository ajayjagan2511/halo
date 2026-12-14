"""DataLoader-worker prefetching for Qwen4 :class:`HostNGramTable` lookups: gathers deduplicated
rows from the checkpoint's mmap'd shards in worker processes so host gathers overlap GPU compute."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
from safetensors import safe_open
from torch import nn

from halo.models.families.qwen4_exp.documents import document_ngram_ids
from halo.models.families.qwen4_exp.ngram_table import HostNGramTable

# Batch dict key carrying worker-gathered n-gram payloads. Stored as a nested dict (not a top-level
# torch.Tensor) so reference batch_digest/layout_digest stay bit-identical while DataLoader
# pin_memory and accelerate device placement still pin and transfer the inner tensors automatically.
NGRAM_PREFETCH_KEY = "_halo_ngram_prefetch"

# Per-process lazy cache of zero-copy mmap'd safetensors shard views:
# (directory, files, keys) -> (parts, part_ends, part_ends_list).
_worker_table_cache: dict[
    tuple[str, tuple[str, ...], tuple[str, ...]],
    tuple[tuple[torch.Tensor, ...], torch.Tensor, list[int]],
] = {}

# Active forward-pass prefetch context.


@dataclass(frozen=True)
class _PrefetchState:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor | None
    prefetched: Mapping[str, Mapping[str, Any]]
    allow_derived_ple: bool = False
    model_eos_token_id: int | None = None


_active_prefetch: ContextVar[_PrefetchState | None] = ContextVar("_active_prefetch", default=None)
_prefetch_stats: dict[str, int] = {"hits": 0, "misses": 0, "rejected": 0, "sync_gathers": 0}


def get_ngram_prefetch_stats() -> dict[str, int]:
    """Return a snapshot of process-local prefetch lookup hit, miss, rejected-binding, and sync-gather counts."""
    return dict(_prefetch_stats)


def reset_ngram_prefetch_stats() -> None:
    """Zero process-local prefetch lookup counters."""
    for key in _prefetch_stats:
        _prefetch_stats[key] = 0


def record_ngram_sync_gather() -> None:
    """Record a synchronous HostNGramTable gather on an uncached, unpacked forward."""
    _prefetch_stats["sync_gathers"] += 1


def _config_eos_token_id(config: Any) -> int | None:
    if config is None:
        return None
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    eos = getattr(text_config, "eos_token_id", None)
    if isinstance(eos, list):
        return int(eos[0]) if eos else None
    return int(eos) if eos is not None else None


def _same_tensor(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a is b or (a.shape == b.shape and a.device == b.device and a.data_ptr() == b.data_ptr())


@dataclass(frozen=True)
class NGramTablePrefetchSpec:
    """Lightweight, picklable metadata needed to compute n-gram IDs and gather rows in a worker process."""

    table_key: str
    directory: str
    files: tuple[str, ...]
    keys: tuple[str, ...]
    rows: int
    dim: int
    context_len: int
    eos_token_id: int
    mask_eos_token_id: int
    ngram_size: int
    heads_per_ngram: int
    layer_multipliers: torch.Tensor
    ngram_heads_vocab_sizes: torch.Tensor
    ngram_heads_offsets: torch.Tensor


def _table_key(table: HostNGramTable) -> str | None:
    if table.files is None or not table.files.keys:
        return None
    return table.files.keys[0]


def _get_worker_parts(
    spec: NGramTablePrefetchSpec,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, list[int]]:
    cache_key = (spec.directory, spec.files, spec.keys)
    cached = _worker_table_cache.get(cache_key)
    if cached is not None:
        return cached
    with ExitStack() as stack:
        handles = {
            name: stack.enter_context(safe_open(os.path.join(spec.directory, name), framework="pt", device="cpu"))
            for name in dict.fromkeys(spec.files)
        }
        parts = tuple(handles[name].get_tensor(key) for key, name in zip(spec.keys, spec.files, strict=True))
    part_ends = torch.tensor([part.shape[0] for part in parts], dtype=torch.int64).cumsum(0)
    entry = (parts, part_ends, part_ends.tolist())
    _worker_table_cache[cache_key] = entry
    return entry


def extract_ngram_prefetch_specs(model: nn.Module) -> tuple[NGramTablePrefetchSpec, ...]:
    """Collect picklable prefetch specs for every attached :class:`HostNGramTable` in ``model``."""
    specs: list[NGramTablePrefetchSpec] = []
    seen_keys: set[str] = set()
    required_attrs = (
        "context_len",
        "eos_token_id",
        "ngram_size",
        "heads_per_ngram",
        "layer_multipliers",
        "ngram_heads_vocab_sizes",
        "ngram_heads_offsets",
    )
    model_eos = _config_eos_token_id(getattr(model, "config", None))
    for module in model.modules():
        table = getattr(module, "ngram_embedding", None)
        if not isinstance(table, HostNGramTable) or not table.is_attached or table.files is None:
            continue
        key = _table_key(table)
        if key is None or key in seen_keys:
            continue
        if not all(hasattr(module, attr) for attr in required_attrs):
            continue
        seen_keys.add(key)
        embed_eos = int(module.eos_token_id)
        specs.append(
            NGramTablePrefetchSpec(
                table_key=key,
                directory=table.files.directory,
                files=table.files.files,
                keys=table.files.keys,
                rows=table.rows,
                dim=table.dim,
                context_len=int(module.context_len),
                eos_token_id=embed_eos,
                mask_eos_token_id=embed_eos if model_eos is None else model_eos,
                ngram_size=int(module.ngram_size),
                heads_per_ngram=int(module.heads_per_ngram),
                layer_multipliers=module.layer_multipliers.detach().to("cpu", torch.int64).clone(),
                ngram_heads_vocab_sizes=module.ngram_heads_vocab_sizes.detach().to("cpu", torch.int64).clone(),
                ngram_heads_offsets=module.ngram_heads_offsets.detach().to("cpu", torch.int64).clone(),
            )
        )
    return tuple(specs)


class NGramWorkerGatherer:
    """Runs inside DataLoader worker processes to gather deduplicated n-gram rows on CPU."""

    def __init__(self, specs: tuple[NGramTablePrefetchSpec, ...]):
        self.specs = specs

    def gather_for_input_ids(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> dict[str, dict[str, Any]]:
        """Compute n-gram IDs and gather deduplicated rows for uncached, unpacked ``input_ids`` (``[B, S]``)."""
        token_ids = input_ids.detach().to("cpu", torch.int64)
        mask_bool = None if attention_mask is None else attention_mask.detach().to("cpu", torch.bool)
        batch, seq_len = token_ids.shape
        payload: dict[str, dict[str, Any]] = {}
        for spec in self.specs:
            effective_ids = (
                token_ids if mask_bool is None else torch.where(mask_bool, token_ids, spec.mask_eos_token_id)
            )
            previous = effective_ids.new_full((batch, spec.context_len), spec.eos_token_id)
            history = torch.cat([previous, effective_ids], dim=-1)
            ids = document_ngram_ids(spec, history, None)[:, -seq_len:]
            num_heads = ids.shape[-1]
            flat = ids.reshape(-1)
            distinct, occurrences = flat.unique(sorted=True, return_inverse=True)
            if distinct.numel():
                first, last = int(distinct[0]), int(distinct[-1])
                if first < 0 or last >= spec.rows:
                    raise IndexError(
                        f"n-gram ids span [{first}, {last}] but the table holds {spec.rows} rows: the "
                        f"config's n-gram vocabulary does not describe the attached table."
                    )
            parts, part_ends, ends = _get_worker_parts(spec)
            owners = torch.bucketize(distinct, part_ends, right=True)
            hit, counts = owners.unique_consecutive(return_counts=True)
            gathered = torch.empty((distinct.numel(), spec.dim), dtype=parts[0].dtype)
            position = 0
            for part, count in zip(hit.tolist(), counts.tolist(), strict=True):
                group = slice(position, position + count)
                table = parts[part]
                start = ends[part] - table.shape[0]
                torch.index_select(table, 0, distinct[group] - start, out=gathered[group])
                position += count
            # Compact inverse indices to int32 when safe to halve IPC and H2D bandwidth.
            if distinct.numel() < 2**31:
                occurrences = occurrences.to(torch.int32)
            payload[spec.table_key] = {
                "gathered": gathered,
                "occurrences": occurrences,
                "num_heads": num_heads,
                "mask_eos_token_id": spec.mask_eos_token_id,
                "masked": mask_bool is not None,
            }
        return payload


@contextmanager
def active_ngram_prefetch(
    prefetched: Mapping[str, Mapping[str, Any]] | None,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> Iterator[None]:
    """Bind a worker-prefetched n-gram payload to ``(input_ids, attention_mask)`` for the duration of a forward."""
    if not prefetched:
        yield
        return
    token = _active_prefetch.set(_PrefetchState(input_ids, attention_mask, prefetched))
    try:
        yield
    finally:
        _active_prefetch.reset(token)


@contextmanager
def bind_model_ngram_prefetch(
    config: Any,
    input_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    *,
    ple_input_ids: torch.Tensor | None,
    cached: bool,
    seq_idx: torch.Tensor | None,
) -> Iterator[None]:
    """Validate and carry an active prefetch across ``Qwen4*TextModel.forward``'s ``ple_input_ids`` padding mask."""
    state = _active_prefetch.get()
    if state is None:
        yield
        return
    valid_ids = input_ids is not None and _same_tensor(input_ids, state.input_ids)
    valid_mask = (attention_mask is None and state.attention_mask is None) or (
        isinstance(attention_mask, torch.Tensor)
        and state.attention_mask is not None
        and _same_tensor(attention_mask, state.attention_mask)
    )
    if not cached and ple_input_ids is None and seq_idx is None and valid_ids and valid_mask:
        bound: _PrefetchState | None = _PrefetchState(
            state.input_ids,
            state.attention_mask,
            state.prefetched,
            allow_derived_ple=True,
            model_eos_token_id=_config_eos_token_id(config),
        )
    else:
        _prefetch_stats["rejected"] += 1
        bound = None
    token = _active_prefetch.set(bound)
    try:
        yield
    finally:
        _active_prefetch.reset(token)


def lookup_prefetched_ngram(table: HostNGramTable, input_ids: torch.Tensor) -> torch.Tensor | None:
    """Expand a worker-prefetched n-gram payload on ``input_ids.device``, or return ``None`` on a miss."""
    state = _active_prefetch.get()
    if state is None:
        return None
    key = _table_key(table)
    if key is None:
        _prefetch_stats["misses"] += 1
        return None
    entry = state.prefetched.get(key)
    if entry is None:
        _prefetch_stats["misses"] += 1
        return None
    entry_masked = bool(entry.get("masked", False))
    if state.allow_derived_ple:
        if (
            input_ids.shape != state.input_ids.shape
            or input_ids.device != state.input_ids.device
            or entry_masked != (state.attention_mask is not None)
        ):
            _prefetch_stats["misses"] += 1
            return None
        if entry_masked and entry.get("mask_eos_token_id") != state.model_eos_token_id:
            _prefetch_stats["misses"] += 1
            return None
    elif not _same_tensor(input_ids, state.input_ids) or entry_masked:
        _prefetch_stats["misses"] += 1
        return None
    gathered = entry["gathered"]
    occurrences = entry["occurrences"]
    num_heads = entry["num_heads"]
    if occurrences.numel() != input_ids.numel() * num_heads:
        _prefetch_stats["misses"] += 1
        return None
    device = input_ids.device
    if gathered.device != device:
        gathered = gathered.to(device, non_blocking=device.type == "cuda")
    if occurrences.device != device:
        occurrences = occurrences.to(device, non_blocking=device.type == "cuda")
    _prefetch_stats["hits"] += 1
    with torch.no_grad():
        rows = gathered.index_select(0, occurrences)
        return rows.view(*input_ids.shape, num_heads, table.dim).to(table.compute_dtype)
