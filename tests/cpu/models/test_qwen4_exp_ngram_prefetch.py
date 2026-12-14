#!/usr/bin/env python
"""CPU tests for DataLoader-worker HostNGramTable prefetching."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.families.qwen4_exp.ngram_prefetch import (
    NGRAM_PREFETCH_KEY,
    NGramWorkerGatherer,
    active_ngram_prefetch,
    extract_ngram_prefetch_specs,
    get_ngram_prefetch_stats,
    reset_ngram_prefetch_stats,
)
from halo.models.gradient_checkpointing import (
    RecomputeScope,
    enable_scoped_gradient_checkpointing,
    install_recompute_scopes,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from scripts.benchmarks.reference.recording import batch_digest, count_batch, layout_digest
from tests.common.models import TINY_QWEN4_EXP_CONFIG
from tests.common.offline_grpo import make_offline_tokenizer, mixed_length_groups, offline_grpo_config
from tests.common.qwen4_exp import build_tiny_qwen4_exp_checkpoint, load_host_table_model, ngram_table


def _ids(length: int = 37, batch: int = 2, seed: int = 0) -> torch.Tensor:
    return torch.randint(
        0, TINY_QWEN4_EXP_CONFIG["vocab_size"], (batch, length), generator=torch.Generator().manual_seed(seed)
    )


@pytest.fixture
def checkpoint(tmp_path) -> str:
    directory = str(tmp_path / "tiny")
    build_tiny_qwen4_exp_checkpoint(directory)
    return directory


def test_worker_prefetch_is_bit_exact_and_skips_host_gather(checkpoint, monkeypatch):
    model = load_host_table_model(checkpoint).to(torch.bfloat16).eval()
    specs = extract_ngram_prefetch_specs(model)
    assert len(specs) == 1
    gatherer = NGramWorkerGatherer(specs)

    ids = _ids(length=41, batch=3, seed=7)
    # Include mid-row EOS tokens where n-gram history resets.
    ids[:, [4, 15, 29]] = TINY_QWEN4_EXP_CONFIG["eos_token_id"]

    with torch.no_grad():
        expected = model(input_ids=ids, use_cache=False).logits

    prefetched = gatherer.gather_for_input_ids(ids)
    table = ngram_table(model)

    def _forbid_gather(_ids):
        raise AssertionError("HostNGramTable._gather should not run when prefetched rows hit")

    monkeypatch.setattr(table, "_gather", _forbid_gather)

    with torch.no_grad(), active_ngram_prefetch(prefetched, ids):
        actual = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(actual, expected)

    # Also verify torch.inference_mode() compatibility.
    with torch.inference_mode(), active_ngram_prefetch(prefetched, ids):
        actual_inf = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(actual_inf, expected)


def test_worker_prefetch_recompute_scope_reuses_cached_rows(checkpoint, monkeypatch):
    model = load_host_table_model(checkpoint).eval()
    specs = extract_ngram_prefetch_specs(model)
    gatherer = NGramWorkerGatherer(specs)
    ids = _ids(length=23, batch=2, seed=11)

    with torch.no_grad():
        expected = model(input_ids=ids, use_cache=False).logits

    prefetched = gatherer.gather_for_input_ids(ids)
    table = ngram_table(model)
    monkeypatch.setattr(table, "_gather", lambda _ids: (_ for _ in ()).throw(AssertionError("unexpected _gather")))

    scope = RecomputeScope()
    with torch.no_grad(), scope, active_ngram_prefetch(prefetched, ids):
        pass1 = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(pass1, expected)

    # During backward recompute, active_ngram_prefetch is no longer active; RecomputeScope must serve cached rows.
    with torch.no_grad(), scope:
        pass2 = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(pass2, expected)


def test_dataloader_workers_and_recording_digest_parity(checkpoint, monkeypatch):
    model = load_host_table_model(checkpoint).eval()
    specs = extract_ngram_prefetch_specs(model)
    gatherer = NGramWorkerGatherer(specs)

    vocab = TINY_QWEN4_EXP_CONFIG["vocab_size"]
    eos = TINY_QWEN4_EXP_CONFIG["eos_token_id"]
    rows = [
        {
            "prompt_input_ids": [1, 2, eos, 3 + i],
            "completion_input_ids": [(5 + i + j) % vocab for j in range(6 + i)],
            "group_id": i // 2,
            "group_size": 2,
            "advantage": 1.0 if i % 2 == 0 else -1.0,
        }
        for i in range(8)
    ]

    plain_collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    prefetch_collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0, ngram_gatherer=gatherer)

    plain_batch = plain_collator(rows[:4])
    prefetch_batch = prefetch_collator(rows[:4])
    assert NGRAM_PREFETCH_KEY in prefetch_batch
    assert not isinstance(prefetch_batch[NGRAM_PREFETCH_KEY], torch.Tensor)
    assert count_batch(prefetch_batch) == count_batch(plain_batch)
    assert batch_digest(prefetch_batch) == batch_digest(plain_batch)
    assert layout_digest(prefetch_batch) == layout_digest(plain_batch)

    # End-to-end multiprocessing DataLoader with 2 workers.
    loader = DataLoader(rows, batch_size=4, shuffle=False, num_workers=2, collate_fn=prefetch_collator)
    batches = list(loader)
    assert len(batches) == 2

    # Compute expected logits without prefetch, then verify worker batches match bit-for-bit without _gather.
    expected_logits = []
    with torch.no_grad():
        for batch in batches:
            joined = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1)
            joined_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
            expected_logits.append(model(input_ids=joined, attention_mask=joined_mask, use_cache=False).logits)

    table = ngram_table(model)
    monkeypatch.setattr(table, "_gather", lambda _ids: (_ for _ in ()).throw(AssertionError("unexpected _gather")))

    with torch.no_grad():
        for batch, expected in zip(batches, expected_logits, strict=True):
            joined = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1)
            joined_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
            with active_ngram_prefetch(batch[NGRAM_PREFETCH_KEY], joined, joined_mask):
                actual = model(input_ids=joined, attention_mask=joined_mask, use_cache=False).logits
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("pad_equals_eos", [True, False], ids=["pad_eq_eos", "pad_ne_eos"])
def test_masked_padded_forward_and_checkpoint_recompute_hit_and_reject_unrelated(
    checkpoint, monkeypatch, pad_equals_eos
):
    """Masked left+right padded batches hit prefetch through model_forward and RecomputeScope, preserve separate
    model vs embedding EOS ids, and still reject unrelated same-shaped inputs or mutated config EOS."""
    model = load_host_table_model(checkpoint).to(torch.bfloat16)
    vocab = TINY_QWEN4_EXP_CONFIG["vocab_size"]
    model_eos = TINY_QWEN4_EXP_CONFIG["eos_token_id"]
    # Give the embedding module a distinct history EOS from the model's padding-mask EOS to verify both are preserved.
    embed_eos = (model_eos + 3) % vocab
    for module in model.modules():
        if hasattr(module, "ngram_embedding") and hasattr(module, "eos_token_id"):
            module.eos_token_id = embed_eos

    pad_id = model_eos if pad_equals_eos else (model_eos + 7) % vocab
    specs = extract_ngram_prefetch_specs(model)
    assert len(specs) == 1
    assert specs[0].eos_token_id == embed_eos
    assert specs[0].mask_eos_token_id == model_eos
    gatherer = NGramWorkerGatherer(specs)

    # Variable prompt lengths (left-padded) and variable completion lengths (right-padded).
    rows = [
        {
            "prompt_input_ids": [(11 + i + j) % vocab for j in range(4 + i)],
            "completion_input_ids": [(31 + i + j) % vocab for j in range(10 - i)],
            "group_id": i // 2,
            "group_size": 2,
            "advantage": 1.0 if i % 2 == 0 else -1.0,
        }
        for i in range(4)
    ]
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=pad_id, ngram_gatherer=gatherer)
    batch = collator(rows)
    joined = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1)
    joined_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    assert not bool(joined_mask.all()), "batch must contain both left and right padding"

    # Reference forward + checkpointed backward without prefetch.
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    install_recompute_scopes(model)
    model.zero_grad(set_to_none=True)
    ref_logits = model(input_ids=joined, attention_mask=joined_mask, use_cache=False).logits
    (ref_logits[joined_mask.bool()].float() ** 2).mean().backward()
    ref_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}

    # Prefetched forward + checkpointed backward must execute 0 synchronous _gather calls.
    table = ngram_table(model)
    original_gather = table._gather
    gather_calls = 0

    def _counting_gather(ids):
        nonlocal gather_calls
        gather_calls += 1
        return original_gather(ids)

    monkeypatch.setattr(table, "_gather", _counting_gather)
    reset_ngram_prefetch_stats()
    model.zero_grad(set_to_none=True)
    with active_ngram_prefetch(batch[NGRAM_PREFETCH_KEY], joined, joined_mask):
        actual_logits = model(input_ids=joined, attention_mask=joined_mask, use_cache=False).logits
    (actual_logits[joined_mask.bool()].float() ** 2).mean().backward()
    assert gather_calls == 0, f"expected 0 synchronous _gather calls, got {gather_calls}"
    stats = get_ngram_prefetch_stats()
    assert stats["hits"] == 1 and stats["misses"] == 0
    assert torch.equal(actual_logits[joined_mask.bool()], ref_logits[joined_mask.bool()])
    for name, ref_grad in ref_grads.items():
        assert torch.equal(dict(model.named_parameters())[name].grad, ref_grad), f"grad mismatch on {name}"

    # Unrelated same-shaped tensor inside active_ngram_prefetch must NOT reuse the payload.
    other_ids = joined.clone()
    other_ids[:, -1] = (other_ids[:, -1] + 1) % vocab
    model.eval()
    model.gradient_checkpointing_disable()
    with torch.no_grad(), active_ngram_prefetch(batch[NGRAM_PREFETCH_KEY], joined, joined_mask):
        other_out = model(input_ids=other_ids, attention_mask=joined_mask, use_cache=False).logits
    assert gather_calls == 1
    with torch.no_grad():
        other_ref = model(input_ids=other_ids, attention_mask=joined_mask, use_cache=False).logits
    assert torch.equal(other_out, other_ref)

    # Mutating model.config.eos_token_id after prefetch must also reject and fall back safely.
    monkeypatch.setattr(model.config, "eos_token_id", (model_eos + 5) % vocab)
    with torch.no_grad(), active_ngram_prefetch(batch[NGRAM_PREFETCH_KEY], joined, joined_mask):
        mutated_out = model(input_ids=joined, attention_mask=joined_mask, use_cache=False).logits
    assert gather_calls == 3  # +1 for other_ref above, +1 for mutated EOS fallback
    with torch.no_grad():
        mutated_ref = model(input_ids=joined, attention_mask=joined_mask, use_cache=False).logits
    assert torch.equal(mutated_out, mutated_ref)


def test_offline_grpo_trainer_refreshes_worker_mask_eos_after_alignment(checkpoint, tmp_path, monkeypatch):
    """Real OfflineGRPOTrainer.train() lifecycle: when model.config.eos_token_id is aligned after trainer init,
    get_train_dataloader() refreshes worker specs so padded batches hit prefetch with 0 synchronous gathers."""
    vocab = TINY_QWEN4_EXP_CONFIG["vocab_size"]
    initial_eos = TINY_QWEN4_EXP_CONFIG["eos_token_id"]
    aligned_eos = (initial_eos + 2) % vocab
    tokenizer = make_offline_tokenizer()
    tokenizer.eos_token_id = aligned_eos

    def _run(prefetch_enabled: bool, out_dir: str) -> tuple[float, dict[str, int], int, int | None]:
        monkeypatch.setenv("HALO_NGRAM_DATALOADER_PREFETCH", "1" if prefetch_enabled else "0")
        model = load_host_table_model(checkpoint)
        model.config.eos_token_id = initial_eos
        args = offline_grpo_config(
            out_dir,
            steps=1,
            save_steps=1,
            seed=42,
            kl_beta=0.0,
            sequence_length=64,
            evaluate=False,
            save=False,
            per_device_train_batch_size=4,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": True},
            use_chunked_grpo_logprobs=False,
            dataloader_num_workers=2,
            use_cpu=True,
            bf16=False,
        )
        trainer = OfflineGRPOTrainer(
            model=model,
            args=args,
            train_dataset=mixed_length_groups(4),
            processing_class=tokenizer,
            parallelism_config=ParallelismConfig(),
            moe_balancing="none",
            resume_checkpoint=None,
        )
        # Real runs enable checkpointing via enable_scoped_gradient_checkpointing so RecomputeScope survives train().
        enable_scoped_gradient_checkpointing(trainer.model, gradient_checkpointing_kwargs={"use_reentrant": True})
        # Simulate transformers aligning model.config.eos_token_id to tokenizer.eos_token_id before DataLoader build.
        trainer.model.config.eos_token_id = aligned_eos
        table = ngram_table(trainer.model)
        original_gather = table._gather
        gather_calls = 0

        def _counting_gather(ids):
            nonlocal gather_calls
            gather_calls += 1
            return original_gather(ids)

        monkeypatch.setattr(table, "_gather", _counting_gather)
        reset_ngram_prefetch_stats()
        result = trainer.train()
        gatherer = trainer.data_collator.ngram_gatherer
        worker_eos = gatherer.specs[0].mask_eos_token_id if gatherer is not None and gatherer.specs else None
        return float(result.training_loss), get_ngram_prefetch_stats(), gather_calls, worker_eos

    ref_loss, _ref_stats, ref_gathers, _ = _run(False, str(tmp_path / "ref"))
    assert ref_gathers >= 1

    loss, stats, gather_calls, worker_eos = _run(True, str(tmp_path / "prefetch"))
    assert worker_eos == aligned_eos
    assert gather_calls == 0, f"expected 0 synchronous _gather calls, got {gather_calls}"
    assert stats == {"hits": 1, "misses": 0, "rejected": 0, "sync_gathers": 0}, stats
    assert loss == pytest.approx(ref_loss, rel=0, abs=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
