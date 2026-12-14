"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag
from halo.hardware import detect_gpu_model
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    candidate_policies,
    checkpointed_layer_count,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    reject_unplannable_run,
    resolve_policy,
)
from halo.models.introspection.loops import is_looped
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = self._measuring(checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    @property
    def recompute_deltas(self) -> list[int]:
        """Per-layer allocation deltas recorded during backward recompute."""
        return self._recompute

    @property
    def layer_input_bytes(self) -> int:
        """Storage size in bytes of the most recently observed checkpointed layer input."""
        return self._layer_input

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measuring(self, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, function), *args, **kwargs)

        return measuring

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = args[0].untyped_storage().nbytes()
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        self._recompute.append(self._reader.allocated() - start)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)


_ADAPTIVE_MICROBATCH_GC_ENABLED = env_flag("HALO_ADAPTIVE_GC", True)
# Fallback per-token, per-uncheckpointed-layer activation footprint multiplier in units of hidden_size * 2 bytes.
_ACTIVATION_BYTES_PER_HIDDEN_ELEMENT = 32
# Safety multiplier applied to the measured mean per-layer activation delta (uncapped so high-memory models stay safe).
_MEASURED_ACTIVATION_SAFETY_MARGIN = 1.05
_ADAPTIVE_DENSE_BUDGET_FRACTION = 0.88
_ADAPTIVE_EP_BUDGET_FRACTION = 0.85


class AdaptiveMicrobatchGC:
    """Per-microbatch activation checkpointing policy for variable-length training (e.g. Offline GRPO).

    Runs Steps 1–2 fully checkpointed (``every_n_layers=1``) so calibration captures the true post-optimizer
    steady-state footprint and measures Step 2's activation-phase peaks and mean per-layer recompute delta via
    :class:`StepMemoryProbe`, then from Step 3 onward picks the least-recompute policy from :func:`candidate_policies`
    that fits within the remaining GPU headroom across all ranks.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        ep_group_size: int,
        reader: MemoryReader | None = None,
    ) -> None:
        self._model: torch.nn.Module | None = model
        self._layers = plan_layers(model)
        self._num_layers = len(self._layers)
        self._policies = candidate_policies(self._num_layers) if self._num_layers else [1]
        self._ep_group_size = ep_group_size
        self._reader = reader
        self._calibrated = False
        self._track_peak = True
        self._base_peak_bytes = 0
        self._head_phase_peak_bytes = 0
        self._backward_peak_bytes = 0
        self._head_delta_bytes = 0
        self._max_recompute_bytes = 0
        self._calibration_tokens = 0
        self._total_device_bytes = 0
        self._active_policy: int | None = None
        self._probe: StepMemoryProbe | None = None
        self._probe_tokens = 0
        self._probe_alloc_before = 0
        self._measured_per_tok_samples: list[float] = []
        cfg = getattr(base_transformers_model(model), "config", None)
        text_cfg = getattr(cfg, "text_config", cfg)
        hidden = int(getattr(text_cfg, "hidden_size", 4096) or 4096)
        self._bytes_per_tok_per_layer = hidden * 2 * _ACTIVATION_BYTES_PER_HIDDEN_ELEMENT

    @property
    def active(self) -> bool:
        return (
            _ADAPTIVE_MICROBATCH_GC_ENABLED
            and self._num_layers > 0
            and (self._reader is not None or torch.cuda.is_available())
            and any(layer.gradient_checkpointing for layer in self._layers)
        )

    def _can_probe(self) -> bool:
        model = getattr(self, "_model", None)
        return (
            model is not None
            and self._num_layers > 0
            and all(hasattr(layer, "_gradient_checkpointing_func") for layer in self._layers)
        )

    def cleanup_probe(self) -> None:
        """Restore checkpoint wrappers and early-stop state if a calibration microbatch exited early."""
        probe = getattr(self, "_probe", None)
        if probe is not None:
            self._probe = None
            probe.close()

    def observe_peak(self) -> None:
        """Record the CUDA peak allocated bytes before end-of-step metrics callbacks reset peak stats.

        Captures both Step 1 (pre-optimizer peak) and Step 2 (post-optimizer steady-state peak), collects
        per-layer recompute deltas and phase peaks from Step 2's :class:`StepMemoryProbe`, and restores the
        probe immediately after each calibration microbatch.
        """
        reader = getattr(self, "_reader", None)
        if (
            not _ADAPTIVE_MICROBATCH_GC_ENABLED
            or not self._track_peak
            or (reader is None and not torch.cuda.is_available())
        ):
            self.cleanup_probe()
            return
        peak = reader.peak() if reader is not None else torch.cuda.max_memory_allocated()
        self._base_peak_bytes = max(self._base_peak_bytes, peak)
        probe = getattr(self, "_probe", None)
        if probe is not None:
            reading = None
            deltas: list[int] = []
            try:
                probe.mark_backward_end()
                deltas = list(probe.recompute_deltas)
            finally:
                if self._probe is probe:
                    self._probe = None
                reading = probe.close()
            if reading is not None:
                tokens = max(self._probe_tokens, 1)
                self._calibration_tokens = (
                    min(self._calibration_tokens, tokens) if self._calibration_tokens else tokens
                )
                self._head_phase_peak_bytes = max(self._head_phase_peak_bytes, reading.head_phase_peak)
                self._backward_peak_bytes = max(self._backward_peak_bytes, reading.backward_peak)
                self._head_delta_bytes = max(
                    self._head_delta_bytes, max(0, reading.head_phase_peak - self._probe_alloc_before)
                )
                self._max_recompute_bytes = max(self._max_recompute_bytes, reading.layer_recompute_bytes)
                for delta in deltas:
                    self._measured_per_tok_samples.append(max(0, delta - reading.layer_input_bytes) / tokens)

    def prepare_microbatch(self, num_tokens: int, *, global_step: int) -> int:
        """Select and apply a rank-agreed ``every_n_layers`` for this microbatch; returns the chosen policy."""
        # training_step runs once per microbatch. Only global_step advances with the optimizer.
        # Keep Steps 1–2 (global_step < 2) fully checkpointed so observe_peak() records the true post-optimizer
        # checkpointed baseline peak and Step 2's StepMemoryProbe measures real per-layer recompute deltas.
        self._track_peak = global_step < 2
        if not _ADAPTIVE_MICROBATCH_GC_ENABLED or self._num_layers == 0:
            self.cleanup_probe()
            return 1
        reader = getattr(self, "_reader", None)
        if global_step < 2:
            if global_step == 1:
                self.cleanup_probe()
                self._probe_tokens = max(int(num_tokens), 1)
                self._probe_alloc_before = reader.allocated() if reader is not None else torch.cuda.memory_allocated()
                if self._can_probe():
                    self._probe = StepMemoryProbe(self._model, reader or CUDA_MEMORY)
            return 1
        self.cleanup_probe()
        if not self._calibrated:
            if reader is None:
                device = torch.cuda.current_device()
                self._total_device_bytes = torch.cuda.get_device_properties(device).total_memory
                fallback_peak = torch.cuda.max_memory_allocated(device) if self._base_peak_bytes == 0 else 0
                current_alloc = torch.cuda.memory_allocated(device)
            else:
                if self._total_device_bytes == 0:
                    device = torch.cuda.current_device()
                    self._total_device_bytes = torch.cuda.get_device_properties(device).total_memory
                fallback_peak = reader.peak() if self._base_peak_bytes == 0 else 0
                current_alloc = reader.allocated()
            self._base_peak_bytes = max(
                self._base_peak_bytes,
                fallback_peak,
                current_alloc,
            )
            self._model = None
            measured_samples = getattr(self, "_measured_per_tok_samples", [])
            if measured_samples:
                mean_per_tok = sum(measured_samples) / len(measured_samples)
                if mean_per_tok > 0:
                    self._bytes_per_tok_per_layer = max(1, int(mean_per_tok * _MEASURED_ACTIVATION_SAFETY_MARGIN))
            self._calibrated = True
            if is_global_main_process():
                gib = 1024**3
                extra = ""
                head_peak = getattr(self, "_head_phase_peak_bytes", 0)
                if head_peak > 0:
                    extra = (
                        f", head_phase_peak={head_peak / gib:.2f} GiB"
                        f", backward_peak={self._backward_peak_bytes / gib:.2f} GiB"
                        f", head_delta={self._head_delta_bytes / gib:.2f} GiB"
                        f", cal_tokens={self._calibration_tokens}"
                        f", measured_layers={len(measured_samples)}"
                    )
                logger.info(
                    f"AdaptiveMicrobatchGC calibrated: layers={self._num_layers}, "
                    f"base_peak={self._base_peak_bytes / gib:.2f} GiB, "
                    f"total={self._total_device_bytes / gib:.2f} GiB, "
                    f"bytes_per_tok_per_layer={self._bytes_per_tok_per_layer}{extra}"
                )
        fraction = _ADAPTIVE_EP_BUDGET_FRACTION if self._ep_group_size > 1 else _ADAPTIVE_DENSE_BUDGET_FRACTION
        budget_bytes = int(self._total_device_bytes * fraction)
        current_alloc = reader.allocated() if reader is not None else torch.cuda.memory_allocated()
        head_peak = getattr(self, "_head_phase_peak_bytes", 0)
        cal_tokens = getattr(self, "_calibration_tokens", 0)
        if head_peak > 0 and cal_tokens > 0:
            scale = max(1.0, num_tokens / cal_tokens)
            head_base = max(head_peak, current_alloc + int(self._head_delta_bytes * scale))
            bwd_est = max(self._backward_peak_bytes, current_alloc) + int(
                max(self._head_delta_bytes, self._max_recompute_bytes) * (scale - 1.0)
            )
            headroom = 0 if bwd_est > budget_bytes else max(0, budget_bytes - head_base)
        else:
            headroom = max(0, budget_bytes - max(self._base_peak_bytes, current_alloc))
        local_idx = len(self._policies) - 1
        for idx, k in enumerate(self._policies):
            uncheckpointed = self._num_layers - checkpointed_layer_count(self._num_layers, k)
            if uncheckpointed * num_tokens * self._bytes_per_tok_per_layer <= headroom:
                local_idx = idx
                break
        agreed_idx = rank_max([local_idx])[0]
        policy = self._policies[agreed_idx]
        if policy != self._active_policy:
            for index, layer in enumerate(self._layers):
                layer.gradient_checkpointing = policy != CHECKPOINTING_OFF and index % policy == 0
            if is_global_main_process():
                ckpt = checkpointed_layer_count(self._num_layers, policy)
                logger.info(
                    f"AdaptiveMicrobatchGC policy -> every_n_layers={policy} "
                    f"({ckpt}/{self._num_layers} layers checkpointed, tokens={num_tokens}, "
                    f"headroom={headroom / (1024**3):.2f} GiB)"
                )
            self._active_policy = policy
        return policy
