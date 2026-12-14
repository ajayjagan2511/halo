"""Offline Qwen4 scoring retains the model's padded backbone and supervised token ordering."""

from types import SimpleNamespace

import pytest
import torch

from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.trainers.grpo.objective.offline_loss import (
    clamp_negative_advantage_logps,
    offline_loss,
    offline_token_objective,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.qwen4_exp import build_tiny_qwen4_exp_checkpoint, load_host_table_model
from tests.common.tiny_models import TINY_MOE_FAMILIES


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("budget", [16, 2048])
def test_qwen4_compact_head(tmp_path, monkeypatch, checkpointed, budget):
    path = str(tmp_path / "tiny")
    build_tiny_qwen4_exp_checkpoint(
        path, family=TINY_MOE_FAMILIES["qwen4_moe_text"], overrides={"indexer_budget": budget}
    )
    model = load_host_table_model(path, dtype=torch.bfloat16).train()
    if checkpointed:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        assert install_recompute_scopes(model) > 0
    trainer = SimpleNamespace(
        _scores_full_logits=True, _adaptive_gc=None, parallelism_config=SimpleNamespace(is_cp_mode=False)
    )
    head = model.get_output_embeddings()
    for lengths in (
        [(12, 40), (40, 19), (8, 8), (30, 9)],
        [(121, 9), (4, 146), (21, 19), (55, 49)],
    ):
        prompt = max(p for p, _ in lengths)
        width = max(c for _, c in lengths)
        ids = torch.randint(
            2, model.config.vocab_size, (4, prompt + width), generator=torch.Generator().manual_seed(191)
        )
        ids[:, prompt - 2] = model.config.eos_token_id
        mask = torch.zeros_like(ids)
        for i, (p, c) in enumerate(lengths):
            mask[i, prompt - p : prompt + c] = 1
        ids[mask == 0] = 0
        supervised = mask[:, prompt:]

        def score(enabled):
            monkeypatch.setenv("HALO_QWEN4_COMPACT_SCORE", str(int(enabled)))
            model.zero_grad(set_to_none=True)
            projected = []
            handle = head.register_forward_hook(lambda m, args, out: projected.append(out.numel() // out.size(-1)))
            try:
                scores = OfflineGRPOTrainer._get_per_token_logps(trainer, model, ids, mask, width, {})
            finally:
                handle.remove()
            assert projected == [int(supervised.sum()) if enabled else 4 * (width + 1)]
            advantages = torch.tensor([1.0, -0.5, 0.5, -1.0])
            per_token, _ = offline_token_objective(
                clamp_negative_advantage_logps(scores, advantages, -0.5),
                scores,
                advantages,
                policy_gradient_formulation="prob_weighted",
            )
            loss = offline_loss(
                per_token, supervised, torch.full((4,), 4), loss_type="dapo", max_completion_length=6144
            )
            loss.backward()
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            return scores[supervised.bool()].detach(), loss.detach(), grads

        reference = score(False)
        actual = score(True)
        assert reference[2]
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
