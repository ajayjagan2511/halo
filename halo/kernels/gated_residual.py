"""Triton kernels for Flash-Next's gated residual: the per-stream RMS norm and the gated stream mix, each an autograd
function. Every row is one program's work with no atomic, so a run is repeatable, and the hidden size is a runtime
argument: one compile per stream dtype and count serves every row count."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.hyper_connection import inject_streams, require_shape

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 512
# Qwen4's stream width fits four tiles. Keep the original per-lane sum order and retain those tiles across reduction.
_RESIDENT_NORM_WIDTH = 2048
# Weight-gradient partial-reduction tiling (zero atomics, fixed split ceiling so every row count shares one compile).
_DWEIGHT_BLOCK_C = 128
_DWEIGHT_BLOCK_R = 16
_DWEIGHT_MAX_SPLITS = 16
_DWEIGHT_MIN_ROWS_PER_SPLIT = 64
_SCALED_SILU_BLOCK = 1024


def _block(hidden: int) -> int:
    if hidden >= _MAX_BLOCK:
        return _MAX_BLOCK
    return 1 << (hidden - 1).bit_length()


def _require_streams(features: int, streams: int) -> None:
    if streams < 1 or features < 1 or features % streams:
        raise ValueError(f"{features} features do not split into {streams} streams")


@triton.jit
def _norm_fwd_kernel(
    x_ptr, weight_ptr, out_ptr, rstd_ptr, streams, hidden, eps, BLOCK: tl.constexpr, RESIDENT_TILES: tl.constexpr = 0
):
    group = tl.program_id(0).to(tl.int64)
    base = group * hidden
    weight_base = (group % streams) * hidden
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    if RESIDENT_TILES:
        inputs = ()
        for tile in tl.static_range(RESIDENT_TILES):
            cols = tile * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + base + cols)
            inputs += (x,)
            x_fp32 = x.to(tl.float32)
            squares += x_fp32 * x_fp32
    else:
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
            squares += x * x
    rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
    tl.store(rstd_ptr + group, rstd)
    if RESIDENT_TILES:
        for tile in tl.static_range(RESIDENT_TILES):
            cols = tile * BLOCK + tl.arange(0, BLOCK)
            x = inputs[tile].to(tl.float32)
            weight = tl.load(weight_ptr + weight_base + cols).to(tl.float32)
            tl.store(out_ptr + base + cols, ((x * rstd) * (1.0 + weight)).to(out_ptr.dtype.element_ty))
    else:
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + weight_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + cols, ((x * rstd) * (1.0 + weight)).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _norm_bwd_kernel(
    grad_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    streams,
    hidden,
    BLOCK: tl.constexpr,
    RESIDENT_TILES: tl.constexpr = 0,
):
    # With y = r * x * (1 + w) and r = rsqrt(mean(x^2) + eps): dx = r * dy * (1 + w) - x * r^3 * mean(dy * (1 + w) * x).
    group = tl.program_id(0).to(tl.int64)
    base = group * hidden
    weight_base = (group % streams) * hidden
    rstd = tl.load(rstd_ptr + group)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    if RESIDENT_TILES:
        xs = ()
        gws = ()
        for tile in tl.static_range(RESIDENT_TILES):
            cols = tile * BLOCK + tl.arange(0, BLOCK)
            grad = tl.load(grad_ptr + base + cols).to(tl.float32)
            x = tl.load(x_ptr + base + cols)
            weight = tl.load(weight_ptr + weight_base + cols).to(tl.float32)
            gw = grad * (1.0 + weight)
            xs += (x,)
            gws += (gw,)
            dot += gw * x.to(tl.float32)
        coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
        for tile in tl.static_range(RESIDENT_TILES):
            cols = tile * BLOCK + tl.arange(0, BLOCK)
            dx = gws[tile] * rstd - xs[tile].to(tl.float32) * coefficient
            tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty))
    else:
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + weight_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dot += grad * (1.0 + weight) * x
        coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + weight_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dx = grad * (1.0 + weight) * rstd - x * coefficient
            tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col)


@triton.jit(do_not_specialize=("rows", "rows_per_split"))
def _norm_bwd_dweight_kernel(
    grad_ptr,
    x_ptr,
    rstd_ptr,
    partial_ptr,
    rows,
    streams,
    hidden,
    rows_per_split,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    stream = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2).to(tl.int64)
    cols = col_block * BLOCK_C + tl.arange(0, BLOCK_C)
    in_col = cols < hidden
    row_start = split * rows_per_split
    row_end = tl.minimum(row_start + rows_per_split, rows)
    width = streams * hidden
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r0 in range(row_start, row_end, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        in_row = r < row_end
        mask = in_row[:, None] & in_col[None, :]
        offsets = r[:, None] * width + stream * hidden + cols[None, :]
        rstd = tl.load(rstd_ptr + r * streams + stream, mask=in_row, other=0.0)
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(g * x * rstd[:, None], axis=0)
    tl.store(partial_ptr + split * width + stream * hidden + cols, acc, mask=in_col)


@triton.jit(do_not_specialize=("n_elements",))
def _scaled_silu_fwd_kernel(x_ptr, out_ptr, inv_streams, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    dtype = out_ptr.dtype.element_ty
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scaled = (x * inv_streams).to(dtype).to(tl.float32)
    out = scaled * tl.sigmoid(scaled)
    tl.store(out_ptr + offsets, out.to(dtype), mask=mask)


@triton.jit(do_not_specialize=("n_elements",))
def _scaled_silu_bwd_kernel(dact_ptr, x_ptr, dx_ptr, inv_streams, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    dtype = dx_ptr.dtype.element_ty
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    dact = tl.load(dact_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scaled = (x * inv_streams).to(dtype).to(tl.float32)
    sig = tl.sigmoid(scaled)
    dscaled = (dact * sig * (1.0 + scaled * (1.0 - sig))).to(dtype).to(tl.float32)
    tl.store(dx_ptr + offsets, (dscaled * inv_streams).to(dtype), mask=mask)


@triton.jit
def _mix_cells(streams, hidden, S_PAD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, S_PAD)
    in_col = cols < hidden
    cells = row * streams * hidden + lane[:, None] * hidden + cols[None, :]
    return row, cols, in_col, cells, (lane[:, None] < streams) & in_col[None, :]


@triton.jit
def _mix_fwd_kernel(up_ptr, normed_ptr, mixed_ptr, streams, hidden, S_PAD: tl.constexpr, BLOCK: tl.constexpr):
    row, cols, in_col, cells, in_cell = _mix_cells(streams, hidden, S_PAD, BLOCK)
    dtype = mixed_ptr.dtype.element_ty
    # The eager form rounds the gate, the product and the mean to the streams' dtype.
    gate = tl.sigmoid(tl.load(up_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)).to(dtype).to(tl.float32)
    normed = tl.load(normed_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    product = (gate * normed).to(dtype).to(tl.float32)
    tl.store(mixed_ptr + row * hidden + cols, (tl.sum(product, axis=0) / streams).to(dtype), mask=in_col)


@triton.jit
def _mix_bwd_kernel(
    up_ptr, normed_ptr, grad_ptr, dup_ptr, dnormed_ptr, streams, hidden, S_PAD: tl.constexpr, BLOCK: tl.constexpr
):
    row, cols, in_col, cells, in_cell = _mix_cells(streams, hidden, S_PAD, BLOCK)
    dtype = dup_ptr.dtype.element_ty
    gate = tl.sigmoid(tl.load(up_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)).to(dtype).to(tl.float32)
    normed = tl.load(normed_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    product_grad = (tl.load(grad_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32) / streams).to(dtype)
    product_grad = product_grad.to(tl.float32)[None, :]
    gate_grad = (product_grad * normed).to(dtype).to(tl.float32)
    tl.store(dup_ptr + cells, (gate_grad * (1.0 - gate) * gate).to(dtype), mask=in_cell)
    tl.store(dnormed_ptr + cells, (product_grad * gate).to(dtype), mask=in_cell)


class _GroupedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, streams: int) -> torch.Tensor:
        _require_streams(weight.numel(), streams)
        require_shape(x, (x.numel() // weight.numel(), weight.numel()), "x")
        x, weight = x.contiguous(), weight.contiguous()
        hidden = weight.numel() // streams
        out = torch.empty_like(x)
        rstd = torch.empty(x.shape[0] * streams, device=x.device, dtype=torch.float32)
        block = _block(hidden)
        resident_tiles = hidden // block if hidden == _RESIDENT_NORM_WIDTH else 0
        _norm_fwd_kernel[(rstd.numel(),)](
            x, weight, out, rstd, streams, hidden, eps, BLOCK=block, RESIDENT_TILES=resident_tiles
        )
        ctx.save_for_backward(x, weight, rstd)
        ctx.streams = streams
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        streams = ctx.streams
        hidden = weight.numel() // streams
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(x)
        block = _block(hidden)
        resident_tiles = hidden // block if hidden == _RESIDENT_NORM_WIDTH else 0
        _norm_bwd_kernel[(rstd.numel(),)](
            grad_out, x, weight, rstd, dx, streams, hidden, BLOCK=block, RESIDENT_TILES=resident_tiles
        )
        dweight = None
        if ctx.needs_input_grad[1]:
            rows = x.shape[0]
            splits = max(1, min(_DWEIGHT_MAX_SPLITS, triton.cdiv(rows, _DWEIGHT_MIN_ROWS_PER_SPLIT)))
            rows_per_split = triton.cdiv(rows, splits)
            partial = torch.empty((splits, weight.numel()), device=x.device, dtype=torch.float32)
            grid = (streams, triton.cdiv(hidden, _DWEIGHT_BLOCK_C), splits)
            _norm_bwd_dweight_kernel[grid](
                grad_out,
                x,
                rstd,
                partial,
                rows,
                streams,
                hidden,
                rows_per_split,
                BLOCK_R=_DWEIGHT_BLOCK_R,
                BLOCK_C=_DWEIGHT_BLOCK_C,
            )
            dweight = (partial[0] if splits == 1 else partial.sum(0)).reshape(weight.shape).to(weight.dtype)
        return dx, dweight, None, None


class _GateMix(torch.autograd.Function):
    """``mean_streams(sigmoid(up) * normed)`` for ``up = Linear(silu(down / N))``: the activation and ``up`` are
    recomputed backward, so the graph holds ``normed`` and ``down`` only."""

    @staticmethod
    def forward(ctx, normed: torch.Tensor, down: torch.Tensor, w_up: torch.Tensor, streams: int) -> torch.Tensor:
        _require_streams(w_up.shape[0], streams)
        require_shape(normed, (normed.numel() // w_up.shape[0], w_up.shape[0]), "normed")
        normed, down, w_up = normed.contiguous(), down.contiguous(), w_up.contiguous()
        hidden = w_up.shape[0] // streams
        activation = torch.empty_like(down)
        n_down = down.numel()
        _scaled_silu_fwd_kernel[(triton.cdiv(n_down, _SCALED_SILU_BLOCK),)](
            down, activation, 1.0 / streams, n_down, BLOCK=_SCALED_SILU_BLOCK
        )
        up = F.linear(activation, w_up)
        mixed = torch.empty(normed.shape[0], hidden, device=normed.device, dtype=normed.dtype)
        block = _block(hidden)
        grid = (normed.shape[0], triton.cdiv(hidden, block))
        _mix_fwd_kernel[grid](up, normed, mixed, streams, hidden, S_PAD=triton.next_power_of_2(streams), BLOCK=block)
        ctx.save_for_backward(normed, down, w_up)
        ctx.streams = streams
        return mixed

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        normed, down, w_up = ctx.saved_tensors
        streams = ctx.streams
        hidden = w_up.shape[0] // streams
        inv_streams = 1.0 / streams
        activation = torch.empty_like(down)
        n_down = down.numel()
        _scaled_silu_fwd_kernel[(triton.cdiv(n_down, _SCALED_SILU_BLOCK),)](
            down, activation, inv_streams, n_down, BLOCK=_SCALED_SILU_BLOCK
        )
        up = F.linear(activation, w_up)
        dup, dnormed = torch.empty_like(up), torch.empty_like(normed)
        block = _block(hidden)
        grid = (normed.shape[0], triton.cdiv(hidden, block))
        _mix_bwd_kernel[grid](
            up, normed, grad_out.contiguous(), dup, dnormed, streams, hidden,
            S_PAD=triton.next_power_of_2(streams), BLOCK=block,
        )  # fmt: skip
        ddown = dw_up = None
        if ctx.needs_input_grad[1]:
            dact = (dup @ w_up).contiguous()
            ddown = torch.empty_like(down)
            _scaled_silu_bwd_kernel[(triton.cdiv(n_down, _SCALED_SILU_BLOCK),)](
                dact, down, ddown, inv_streams, n_down, BLOCK=_SCALED_SILU_BLOCK
            )
        if ctx.needs_input_grad[2]:
            dw_up = dup.t() @ activation
        return dnormed, ddown, dw_up, None


def grouped_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, streams: int) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` per group of ``weight.numel() / streams`` features, for ``[rows,
    streams * hidden]`` ``x`` and a ``[streams * hidden]`` ``weight``, computed in fp32 and stored in ``x``'s dtype."""
    return _GroupedRMSNorm.apply(x, weight, eps, streams)


def gate_mix(normed: torch.Tensor, down: torch.Tensor, w_up: torch.Tensor, streams: int) -> torch.Tensor:
    """``(sigmoid(F.linear(silu(down / streams), w_up)) * normed).view(rows, streams, hidden).mean(-2)`` for ``[rows,
    streams * hidden]`` ``normed``, ``[rows, rank]`` ``down`` and a ``[streams * hidden, rank]`` ``w_up``; the roundings
    to the streams' dtype are the eager form's."""
    return _GateMix.apply(normed, down, w_up, streams)


def warm_gated_residual_kernels(
    device: torch.device,
    dtype: torch.dtype,
    norm_weight_dtype: torch.dtype,
    streams: int,
    hidden: int,
    eps: float,
    rank: int,
) -> None:
    """Compile every kernel of the gated residual and the injection for one row, forward and backward, for a norm
    ``eps`` and a mix projection of ``rank`` features. Rank-local."""
    options = {"device": device, "requires_grad": True}
    width = streams * hidden
    x = torch.zeros(1, width, dtype=dtype, **options)
    norm_weight = torch.zeros(width, dtype=norm_weight_dtype, **options)
    down = torch.zeros(1, rank, dtype=dtype, **options)
    w_up = torch.zeros(width, rank, dtype=dtype, **options)
    gate = torch.zeros(1, streams, dtype=dtype, **options)
    mixed = gate_mix(grouped_rms_norm(x, norm_weight, eps, streams), down, w_up, streams)
    out = inject_streams(mixed, x.view(1, streams, hidden), gate)
    torch.autograd.grad(out, (x, norm_weight, down, w_up, gate), torch.ones_like(out))
