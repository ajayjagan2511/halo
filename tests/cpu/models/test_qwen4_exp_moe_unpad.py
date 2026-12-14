#!/usr/bin/env python
"""CPU parity and guard tests for Qwen4 MoE-block-only unpadding (`HALO_QWEN4_MOE_UNPAD`)."""

from __future__ import annotations

import pytest
import torch

from halo.models.moe.balancing import BALANCING_BIASES_ATTR, NATIVE_BALANCING_BIAS_ADOPTED_ATTR
from tests.common.qwen4_exp import EOS_TOKEN_ID, build_tiny_qwen4_exp_checkpoint, load_host_table_model


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    directory = str(tmp_path_factory.mktemp("tiny_moe_unpad") / "qwen4_exp")
    build_tiny_qwen4_exp_checkpoint(directory)
    return load_host_table_model(directory)


def _padded_batch(batch: int = 3, length: int = 24):
    gen = torch.Generator().manual_seed(123)
    input_ids = torch.randint(8, 200, (batch, length), generator=gen)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, 14:] = 0
    attention_mask[1, :6] = 0
    attention_mask[2, 19:] = 0
    input_ids = torch.where(attention_mask.bool(), input_ids, EOS_TOKEN_ID)
    return input_ids, attention_mask


@pytest.mark.parametrize("use_checkpointing", [False, True], ids=["no_gc", "reentrant_gc"])
def test_moe_unpad_forward_and_backward_parity(tiny_model, monkeypatch, use_checkpointing):
    input_ids, attention_mask = _padded_batch()
    valid_mask = attention_mask.bool()
    # Row 0: 14 valid (right-padded), Row 1: 18 valid + 1 boundary pad token (left-padded), Row 2: 19 valid.
    expected_mlp_tokens = int(valid_mask.sum().item()) + 1

    if use_checkpointing:
        tiny_model.train()
        tiny_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    else:
        tiny_model.train()
        tiny_model.gradient_checkpointing_disable()

    # Reference pass with MoE unpadding disabled.
    monkeypatch.setenv("HALO_QWEN4_MOE_UNPAD", "0")
    tiny_model.zero_grad(set_to_none=True)
    out_ref = tiny_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    loss_ref = (out_ref[valid_mask] ** 2).mean()
    loss_ref.backward()
    grads_ref = {
        name: param.grad.detach().clone() for name, param in tiny_model.named_parameters() if param.grad is not None
    }

    # Unpadded pass with MoE unpadding enabled.
    monkeypatch.setenv("HALO_QWEN4_MOE_UNPAD", "1")
    seen_shapes: list[tuple[int, ...]] = []
    hooks = [
        layer.mlp.register_forward_pre_hook(lambda _mod, args: seen_shapes.append(tuple(args[0].shape)))
        for layer in tiny_model.model.layers
    ]
    try:
        tiny_model.zero_grad(set_to_none=True)
        out_unpad = tiny_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        loss_unpad = (out_unpad[valid_mask] ** 2).mean()
        loss_unpad.backward()
    finally:
        for hook in hooks:
            hook.remove()
        tiny_model.gradient_checkpointing_disable()

    assert seen_shapes, "expected layer.mlp to run"
    assert all(shape[:2] == (1, expected_mlp_tokens) for shape in seen_shapes), seen_shapes
    torch.testing.assert_close(out_unpad[valid_mask], out_ref[valid_mask], rtol=1e-5, atol=1e-5)

    grads_unpad = {
        name: param.grad.detach().clone() for name, param in tiny_model.named_parameters() if param.grad is not None
    }
    assert grads_unpad.keys() == grads_ref.keys()
    for name, grad_ref in grads_ref.items():
        torch.testing.assert_close(grads_unpad[name], grad_ref, rtol=1e-4, atol=1e-4, msg=f"grad mismatch on {name}")


def test_moe_unpad_guards_skip_when_disabled_or_router_logits_or_replay(tiny_model, monkeypatch):
    input_ids, attention_mask = _padded_batch()
    tiny_model.eval()
    tiny_model.gradient_checkpointing_disable()

    # output_router_logits=True must keep full [B, T] shape
    monkeypatch.setenv("HALO_QWEN4_MOE_UNPAD", "1")
    seen: list[tuple[int, ...]] = []
    hooks = [
        layer.mlp.register_forward_pre_hook(lambda _mod, args: seen.append(tuple(args[0].shape)))
        for layer in tiny_model.model.layers
    ]
    try:
        with torch.no_grad():
            tiny_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_router_logits=True,
            )
        assert all(shape[:2] == tuple(input_ids.shape) for shape in seen), seen

        # Routing replay flag on a layer must skip unpadding for that layer
        seen.clear()
        tiny_model.model.layers[0].mlp._capture_routing = True
        try:
            with torch.no_grad():
                tiny_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            delattr(tiny_model.model.layers[0].mlp, "_capture_routing")
        assert seen[0][:2] == tuple(input_ids.shape)
        assert all(shape[:2] == (1, int(attention_mask.sum().item()) + 1) for shape in seen[1:])

        # Transient or native balancing-bias state on a layer must keep dense [B, T] tokens so expert load
        # counts and bias-update sign directions stay identical to the dense path.
        for attr, value in (
            (BALANCING_BIASES_ATTR, torch.zeros(tiny_model.config.num_experts)),
            (NATIVE_BALANCING_BIAS_ADOPTED_ATTR, True),
        ):
            seen.clear()
            setattr(tiny_model.model.layers[0].mlp, attr, value)
            try:
                with torch.no_grad():
                    tiny_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            finally:
                delattr(tiny_model.model.layers[0].mlp, attr)
            assert seen[0][:2] == tuple(input_ids.shape)
            assert all(shape[:2] == (1, int(attention_mask.sum().item()) + 1) for shape in seen[1:])
    finally:
        for hook in hooks:
            hook.remove()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
