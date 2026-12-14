"""Fused multi-tensor L2 norm-squared kernel in Triton, avoiding ``torch._foreach_norm``'s chunk-cap launch explosion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from torch import Tensor

_ROW_FIRST_BLOCK = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_OFFSET = tl.constexpr(2)
_INDEX_ROWS = 3
_MAX_TENSORS_PER_LAUNCH = 1024
_BLOCK_SIZE = 4096
_MAX_PROGRAMS = 1024
_NUM_WARPS = 8


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["num_tensors", "total_blocks", "num_programs"])
def _multi_tensor_l2_norm_sq_kernel(
    base_ptr,
    index_table,
    out_ptr,
    num_tensors,
    total_blocks,
    num_programs,
    TABLE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Persistent multi-tensor L2 norm-squared kernel: each program strides over blocks across all tensors in
    ``index_table``, accumulates ``x.float() ** 2`` in registers, and writes one fp32 partial sum."""
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    lane = tl.arange(0, BLOCK_SIZE)

    for blk in range(pid, total_blocks, num_programs):
        tensor = 0
        for level in tl.static_range(_halvings(TABLE_SIZE)):
            probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
            tensor = tl.where(tl.load(index_table + probe) <= blk, probe, tensor)
        first_blk = tl.load(index_table + tensor)
        n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
        elem_offset = tl.load(index_table + _ROW_OFFSET * num_tensors + tensor)
        offsets = (blk - first_blk) * BLOCK_SIZE + lane
        mask = offsets < n_elements
        x = tl.load(base_ptr + elem_offset + offsets, mask=mask, other=0.0).to(tl.float32)
        acc += x * x

    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


# Ring of reusable contiguous pinned host index buffers keyed by (device_index, slot) so consecutive async H2D copies
# within a step never overwrite an in-flight buffer and never trigger per-step cudaHostAlloc.
_PINNED_RING_SIZE = 16
_pinned_index_buffers: dict[tuple[int, int], Tensor] = {}
_PINNED_RING_CURSOR: int = 0


def _next_pinned_index_buffer(device: torch.device, width: int) -> Tensor:
    global _PINNED_RING_CURSOR
    slot = _PINNED_RING_CURSOR
    _PINNED_RING_CURSOR = (_PINNED_RING_CURSOR + 1) % _PINNED_RING_SIZE
    key = (device.index or 0, slot)
    needed = _INDEX_ROWS * width
    buf = _pinned_index_buffers.get(key)
    if buf is None or buf.numel() < needed:
        alloc_elems = _INDEX_ROWS * max(width, _MAX_TENSORS_PER_LAUNCH)
        buf = torch.empty((alloc_elems,), dtype=torch.int64, pin_memory=True)
        _pinned_index_buffers[key] = buf
    return buf[:needed].view(_INDEX_ROWS, width)


def _launch_chunk(tensors: Sequence[Tensor]) -> Tensor:
    base = tensors[0]
    base_ptr = base.data_ptr()
    elem_size = base.element_size()
    device = base.device
    n_tensors = len(tensors)

    first_blocks: list[int] = []
    numels: list[int] = []
    offsets: list[int] = []
    total_blocks = 0
    for t in tensors:
        n = t.numel()
        first_blocks.append(total_blocks)
        numels.append(n)
        offsets.append((t.data_ptr() - base_ptr) // elem_size)
        total_blocks += (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE

    pinned = _next_pinned_index_buffer(device, n_tensors)
    pinned.copy_(torch.tensor((first_blocks, numels, offsets), dtype=torch.int64))
    index_dev = pinned.to(device, non_blocking=True)

    num_programs = min(total_blocks, _MAX_PROGRAMS)
    partials = torch.empty((num_programs,), device=device, dtype=torch.float32)
    _multi_tensor_l2_norm_sq_kernel[(num_programs,)](
        base,
        index_dev,
        partials,
        n_tensors,
        total_blocks,
        num_programs,
        TABLE_SIZE=_MAX_TENSORS_PER_LAUNCH,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )
    return partials.sum()


def multi_tensor_l2_norm_sq(shards: Sequence[Tensor], *, device) -> Tensor:
    """Summed squared L2 norm of ``shards`` in fp32 on ``device``. Uses a persistent multi-tensor Triton kernel for
    contiguous CUDA tensors and falls back to ``torch._foreach_norm`` for CPU or non-contiguous tensors."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)

    grouped: dict[tuple[torch.device, torch.dtype], list[Tensor]] = defaultdict(list)
    fallback: list[Tensor] = []
    for t in shards:
        n = t.numel()
        if n == 0:
            continue
        if t.is_cuda and t.is_contiguous() and t.dtype in (torch.bfloat16, torch.float16, torch.float32):
            grouped[(t.device, t.dtype)].append(t)
        else:
            fallback.append(t)

    partials: list[Tensor] = []
    for (_dev, _dtype), tensors in grouped.items():
        base_ptr = tensors[0].data_ptr()
        elem_size = tensors[0].element_size()
        aligned: list[Tensor] = []
        for t in tensors:
            if (t.data_ptr() - base_ptr) % elem_size == 0:
                aligned.append(t)
            else:
                fallback.append(t)
        for start in range(0, len(aligned), _MAX_TENSORS_PER_LAUNCH):
            partials.append(_launch_chunk(aligned[start : start + _MAX_TENSORS_PER_LAUNCH]).to(device))

    if fallback:
        norms = torch._foreach_norm(fallback, dtype=torch.float32)
        partials.append(torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device))

    if not partials:
        return torch.zeros((), device=device, dtype=torch.float32)
    if len(partials) == 1:
        return partials[0]
    return torch.stack(partials).sum()
