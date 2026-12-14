"""Mark variable-length row arguments ``do_not_specialize`` on third-party Triton kernels so variable sequence lengths do
not trigger mid-run recompilations and cross-rank NCCL stalls."""

from __future__ import annotations

import importlib

_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "trl.kernels.logprob_entropy",
        ("_forward_kernel", "_backward_kernel"),
        (
            "logits_batch_stride",
            "index_batch_stride",
            "mask_batch_stride",
            "grad_logits_batch_stride",
            "rows_per_batch",
        ),
    ),
    (
        "liger_kernel.ops.rms_norm",
        ("_rms_norm_backward_kernel", "_block_rms_norm_forward_kernel", "_block_rms_norm_backward_kernel"),
        ("n_rows", "rows_per_program"),
    ),
    (
        "fla.modules.norm.fused_norm_gate",
        ("layer_norm_gated_bwd_kernel", "layer_norm_gated_bwd_kernel_row"),
        ("BS",),
    ),
)


def _mark_do_not_specialize(kernel, param_names: tuple[str, ...]) -> bool:
    """Set ``do_not_specialize=True`` on matching ``JITFunction`` parameters; unwraps ``Heuristics``/``Autotuner``."""
    jit_fn = kernel
    while not (params := getattr(jit_fn, "params", None)):
        jit_fn = getattr(jit_fn, "fn", None)
        if jit_fn is None:
            return False
    targets = set(param_names)
    changed = False
    for param in params:
        if param.name in targets and not param.is_constexpr and not param.do_not_specialize:
            param.do_not_specialize = True
            changed = True
    if changed:
        # Triton 3.6 stores each device's generated argument binder beside its compiled kernels.
        if hasattr(jit_fn, "device_caches"):
            jit_fn.device_caches.clear()
        elif hasattr(jit_fn, "_binder"):
            jit_fn._binder = None
    return changed


def disable_variable_row_specialization() -> None:
    """Prevent mid-run Triton specialization on variable token/row counts in TRL, Liger, and FLA kernels."""
    for module_name, kernel_names, param_names in _SPECS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for kernel_name in kernel_names:
            kernel = getattr(module, kernel_name, None)
            if kernel is not None:
                _mark_do_not_specialize(kernel, param_names)
