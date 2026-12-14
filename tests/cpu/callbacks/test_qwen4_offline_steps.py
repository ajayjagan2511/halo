"""Step boundaries for adaptive checkpointing and variable router participation."""

from types import SimpleNamespace

import pytest
import torch

from halo.callbacks import gradient_checkpointing_plan as plan
from halo.callbacks.moe_metrics import MoEMetricsCallback


@pytest.mark.parametrize("accumulation", [1, 2, 4])
def test_peak_collection_spans_the_first_optimizer_update(monkeypatch, accumulation):
    layers = [SimpleNamespace(gradient_checkpointing=True) for _ in range(4)]
    monkeypatch.setattr(plan, "plan_layers", lambda _: layers)
    monkeypatch.setattr(plan, "base_transformers_model", lambda model: model)
    monkeypatch.setattr(plan, "_ADAPTIVE_MICROBATCH_GC_ENABLED", True)
    monkeypatch.setattr(plan, "rank_max", lambda values: values)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=2**30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *args: 10)
    policy = plan.AdaptiveMicrobatchGC(torch.nn.Module(), ep_group_size=2)
    for step in range(3):
        for microbatch in range(accumulation):
            peak = (step + 1) * 100 + microbatch
            monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args, value=peak: value)
            policy.prepare_microbatch(32, global_step=step)
            policy.observe_peak()
    assert policy._base_peak_bytes == 200 + accumulation - 1


@pytest.mark.parametrize("widths", [(4,), (4, 4), (4, 8)])
def test_router_payload_uses_the_current_step(widths):
    callback = MoEMetricsCallback(topk=1)
    model = torch.nn.Module()
    for step, sizes in enumerate(((4,), widths), 1):
        logits = tuple(torch.arange(width, dtype=torch.float32)[None, :] for width in sizes)
        callback._model_output_hook(model, (), SimpleNamespace(router_logits=logits))
        callback.on_step_end(None, SimpleNamespace(global_step=step), None)
        assert callback._pending


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
