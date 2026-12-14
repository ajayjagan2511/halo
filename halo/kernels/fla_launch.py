"""Launch options for FLA's autotuned Triton kernels, set before a loaded model's first launch: under
``HALO_FLA_L2NORM_FIXED_NB``, the q/k L2 norm on one compiled kernel and one tuned config per feature width and
dtype; on every run, the torch gated chunk backward where fla refuses its Triton kernel."""

import ast
import sys

import torch
import torch.nn as nn
from fla import backends as fla_backends
from fla.modules import l2norm as fla_l2norm
from fla.ops.utils import cache as fla_cache
from triton.runtime.autotuner import Autotuner

from halo.env import env_flag
from halo.kernels import gated_delta_backward
from halo.kernels.gated_delta_backward import TorchGatedBackwardBackend, register_torch_gated_backward

_L2NORM_KERNELS = ("l2norm_fwd_kernel", "l2norm_bwd_kernel")
_L2NORM_LAUNCH_NB = 1
# One FLA NB bucket of rows (``cdiv(rows, 2048 * 32)``): the single tuned config is picked at a size a packed run reaches.
_L2NORM_WARM_ROWS = 2048 * 32
_L2NORM_WARM_DTYPES = (torch.bfloat16, torch.float16)


def triton_autotuner(kernel) -> Autotuner | None:
    """The ``triton.Autotuner`` under ``kernel``'s ``triton.heuristics`` wrappers, or ``None``."""
    while kernel is not None and not isinstance(kernel, Autotuner):
        kernel = getattr(kernel, "fn", None)
    return kernel


class _ConstantNB:
    """The launcher FLA's autotuner calls in place of the JIT function, with ``NB`` held constant; every other attribute
    reads through to the function, so the autotuner's disk-cache key is unchanged."""

    def __init__(self, fn):
        self.fn = fn

    def run(self, *args, **kwargs):
        if "NB" in kwargs:
            kwargs["NB"] = _L2NORM_LAUNCH_NB
        return self.fn.run(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.fn, name)


def uses_fla_l2norm_fixed_nb() -> bool:
    return env_flag("HALO_FLA_L2NORM_FIXED_NB", False)


def _reads_nb(jit_function) -> bool:
    function = next(
        (node for node in ast.walk(ast.parse(jit_function.src)) if isinstance(node, ast.FunctionDef)), None
    )
    if function is None:
        raise RuntimeError(
            f"{jit_function.__name__} has no function definition in its source here, so whether it reads NB cannot be "
            "checked; unset HALO_FLA_L2NORM_FIXED_NB or update patch_fla_l2norm_nb for this fla release"
        )
    return any(
        isinstance(node, ast.Name) and node.id == "NB" for statement in function.body for node in ast.walk(statement)
    )


def patch_fla_l2norm_nb() -> None:
    """Idempotent, on every architecture. NB leaves the tuning key of FLA's ``l2norm_fwd_kernel`` and
    ``l2norm_bwd_kernel`` and their launches get a constant one: no kernel line reads NB, yet each new value compiles and
    tunes again mid-run. A pick can change the reduction order, not the value beyond fp32 rounding. Raises where a
    kernel is not an autotuned function keyed on NB, or reads NB."""
    for name in _L2NORM_KERNELS:
        tuner = triton_autotuner(getattr(fla_l2norm, name, None))
        if tuner is not None and isinstance(tuner.fn, _ConstantNB):
            continue
        if tuner is None or "NB" not in tuner.keys:
            raise RuntimeError(
                f"{fla_l2norm.__name__}.{name} is not an autotuned FLA kernel keyed on NB here; "
                "HALO_FLA_L2NORM_FIXED_NB needs updating for this fla release, or unset it"
            )
        if _reads_nb(tuner.fn):
            raise RuntimeError(
                f"{fla_l2norm.__name__}.{name} reads NB in its body in this fla release, so a constant NB would change "
                "it: unset HALO_FLA_L2NORM_FIXED_NB"
            )
        tuner.keys = [key for key in tuner.keys if key != "NB"]
        tuner.cache = {}  # picks already made were keyed on NB
        tuner.fn = _ConstantNB(tuner.fn)


def _warm_l2norm_width(dim: int, device: torch.device) -> None:
    for dtype in _L2NORM_WARM_DTYPES:
        # Tuning depends on shape and dtype. Do not advance the RNG before training.
        x = torch.zeros(_L2NORM_WARM_ROWS, dim, device=device, dtype=dtype)
        y, rstd = fla_l2norm.l2norm_fwd(x)
        fla_l2norm.l2norm_bwd(y, rstd, x)


def warm_fla_l2norm(model: nn.Module) -> None:
    """Compile and tune the q/k L2 norm, forward and backward, at each key width and device of ``model``'s
    gated-delta-rule layers (the modules holding ``head_k_dim``), so no step does. Rank-local; a no-op without
    ``HALO_FLA_L2NORM_FIXED_NB``."""
    if not uses_fla_l2norm_fixed_nb():
        return
    layouts = set()
    for module in model.modules():
        width = getattr(module, "head_k_dim", None)
        if width is None:
            continue
        parameter = next(module.parameters(), None)
        if parameter is not None and parameter.device.type == "cuda":
            layouts.add((width, parameter.device))
    for width, device in sorted(layouts, key=str):
        _warm_l2norm_width(width, device)


def _registry_has_external_active_backend(registry) -> bool:
    """True if ``registry`` holds any available+enabled backend other than Halo's conditional torch fallback."""
    for backend in registry._backends.values():
        if not (backend.is_available() and backend.is_enabled()):
            continue
        if isinstance(backend, TorchGatedBackwardBackend):
            continue
        return True
    return False


def _extract_dispatched_target(fn):
    """If ``fn`` was produced by ``BackendRegistry.dispatch``, return ``(registry, default_fn)``; else ``None``."""
    orig = getattr(fn, "_torchdynamo_orig_callable", None)
    if orig is None:
        return None
    default_fn = getattr(orig, "__wrapped__", None)
    closure = getattr(orig, "__closure__", None)
    if default_fn is None or not closure:
        return None
    registry = None
    for cell in closure:
        val = cell.cell_contents
        if isinstance(val, fla_backends.BackendRegistry):
            registry = val
            break
    if registry is None:
        return None
    return registry, default_fn


def _unwrap_or_fastpath_dispatched(fn, attr_name: str):
    extracted = _extract_dispatched_target(fn)
    if extracted is None:
        return None
    registry, default_fn = extracted
    if _registry_has_external_active_backend(registry):
        return None
    if attr_name == "chunk_bwd_dqkwg":
        if getattr(fn, "_halo_fast_dispatch", False):
            return None

        def _fast_chunk_bwd_dqkwg(*args, **kwargs):
            if gated_delta_backward.uses_torch_gated_backward():
                return fn(*args, **kwargs)
            return default_fn(*args, **kwargs)

        _fast_chunk_bwd_dqkwg.__name__ = default_fn.__name__
        _fast_chunk_bwd_dqkwg.__wrapped__ = default_fn
        _fast_chunk_bwd_dqkwg._halo_fast_dispatch = True
        return _fast_chunk_bwd_dqkwg
    return default_fn


def bypass_noop_fla_backend_dispatch() -> None:
    """Bypass FLA's per-call ``BackendRegistry.dispatch`` + ``torch.compiler.disable`` wrapper when no non-default
    backend is active on this device, saving hundreds of Python dispatch calls per step while preserving SM90's
    conditional ``TorchGatedBackwardBackend`` fallback and any user-enabled TileLang/Gluon/Ascend backends."""
    if fla_backends._DISPATCH_DISABLED:
        return

    # 1. Patch BackendRegistry.dispatch for any fla.ops.* modules imported after this call.
    if not getattr(fla_backends.BackendRegistry.dispatch, "_halo_fast_dispatch", False):
        orig_dispatch = fla_backends.BackendRegistry.dispatch

        def _fast_dispatch(self, default_function):
            dispatched = orig_dispatch(self, default_function)
            replacement = _unwrap_or_fastpath_dispatched(dispatched, default_function.__name__)
            return replacement if replacement is not None else dispatched

        _fast_dispatch._halo_fast_dispatch = True
        fla_backends.BackendRegistry.dispatch = _fast_dispatch

    # 2. Unwrap already-imported fla.ops.* callables (and any modules that imported them by name).
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("fla."):
            continue
        mod_dict = getattr(mod, "__dict__", None)
        if not mod_dict:
            continue
        for attr_name, val in list(mod_dict.items()):
            if not callable(val):
                continue
            replacement = _unwrap_or_fastpath_dispatched(val, attr_name)
            if replacement is not None:
                setattr(mod, attr_name, replacement)


def fast_path_fla_autotuner() -> None:
    """Avoid duplicate arg-dict / ``AutotuneKey`` construction in ``CachedAutotuner.run`` on steady-state cache hits
    while preserving FLA's cache modes (``DISABLED``/``FALLBACK``/``ALWAYS``), Triton's dtype-aware keys, and
    ``config.pre_hook``."""
    tuner_cls = getattr(fla_cache, "CachedAutotuner", None)
    if tuner_cls is None or getattr(tuner_cls.run, "_halo_fast_run", False):
        return
    orig_run = tuner_cls.run
    triton_super_run = Autotuner.run
    mode_enum = getattr(fla_cache, "FlaCacheMode", None)
    always_mode = getattr(mode_enum, "ALWAYS", None)
    disabled_mode = getattr(mode_enum, "DISABLED", None)

    def _fast_run(self, *args, **kwargs):
        mode = fla_cache.FLA_CACHE_MODE
        if mode is always_mode:
            return orig_run(self, *args, **kwargs)
        n_configs = len(self.configs)
        if n_configs <= 1:
            if mode is disabled_mode:
                config = self.configs[0]
                self.best_config = config
                if config.pre_hook is not None:
                    named_args = dict(zip(self.arg_names, args, strict=False))
                    config.pre_hook({**named_args, **kwargs, **config.all_kwargs()})
                return self.fn.run(*args, **kwargs, **config.all_kwargs())
            return orig_run(self, *args, **kwargs)

        arg_names_set = getattr(self, "_halo_arg_names_set", None)
        if arg_names_set is None:
            arg_names_set = frozenset(self.arg_names)
            self._halo_arg_names_set = arg_names_set

        named_args = dict(zip(self.arg_names, args, strict=False))
        all_args = {**named_args, **kwargs}
        tracked = {k: v for k, v in all_args.items() if k in arg_names_set}
        key_list = [tracked[k] for k in self.keys if k in tracked]
        for v in tracked.values():
            if hasattr(v, "dtype"):
                key_list.append(str(v.dtype))
        key = tuple(key_list)

        config = self.cache.get(key)
        if config is None:
            if mode is disabled_mode:
                return triton_super_run(self, *args, **kwargs)
            return orig_run(self, *args, **kwargs)

        self.best_config = config
        if config.pre_hook is not None:
            config.pre_hook({**named_args, **kwargs, **config.all_kwargs()})
        return self.fn.run(*args, **kwargs, **config.all_kwargs())

    _fast_run._halo_fast_run = True
    tuner_cls.run = _fast_run


def apply_fla_launch_options() -> None:
    """Idempotent; run before a loaded model's first FLA launch: the torch gated chunk backward fla selects where it
    refuses its Triton kernel, no-op backend dispatch bypass, steady-state autotuner fast path, and the constant-NB q/k
    norm under ``HALO_FLA_L2NORM_FIXED_NB``."""
    register_torch_gated_backward()
    bypass_noop_fla_backend_dispatch()
    fast_path_fla_autotuner()
    if uses_fla_l2norm_fixed_nb():
        patch_fla_l2norm_nb()
