"""The upstream Qwen3.8-Flash-Next forwards the toolkit replaces at load, on each class set transformers builds the
family from (``qwen4_exp``, ``qwen4_moe``). Each installer checks the upstream signatures it replaces, so a
transformers release that changed one fails at load."""

from __future__ import annotations

import functools
import inspect
import logging

import torch
import torch.nn.functional as F
import transformers.models.qwen4_exp.modeling_qwen4_exp as qwen4_exp_modeling
from torch import nn
from transformers.masking_utils import create_recurrent_attention_mask
from transformers.utils import is_tracing

from halo.env import env_flag
from halo.models.external_tables import EXTERNAL_TABLES_STAMP, reject_state_dict_save
from halo.models.families.qwen4_exp.documents import (
    document_ngram_ids,
    document_ple_forward,
    reject_unmarked_documents,
)
from halo.models.families.qwen4_exp.gated_residual import (
    inject_block,
    patch_qwen4_exp_gated_residual,
    uses_gated_residual_kernels,
    warm_gated_residual,
)
from halo.models.families.qwen4_exp.ngram_prefetch import (
    bind_model_ngram_prefetch,
    lookup_prefetched_ngram,
    record_ngram_sync_gather,
)
from halo.models.families.qwen4_exp.ngram_table import HostNGramTable
from halo.models.families.qwen4_exp.releases import (
    FlashNextClasses,
    named_flash_next_classes,
    reject_quantized_flash_next,
    require_flash_next_classes,
)
from halo.models.families.qwen4_exp.sparse_attention import (
    build_full_qsa_selection,
    qsa_attention_forward,
    warm_qsa_kernels,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.introspection.config_access import get_config_field, set_config_field_run_scoped
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.moe.balancing import BALANCING_BIASES_ATTR, NATIVE_BALANCING_BIAS_ADOPTED_ATTR
from halo.models.row_documents import RowDocument, row_documents
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# A host-table build leaves these to the table attach: the hub's shards and the weight transformers fuses them into.
_NGRAM_TABLE_KEY_PATTERN = r"ngram_embedding\.(?:shard_\d+\.)?weight$"
_HOST_TABLE_ATTR = "_halo_host_ngram_table"
_DOCUMENT_FORWARDS_ATTR = "_halo_document_forwards"
# The per-layer-type mask mapping upstream's model forward builds and reads, keyed by its ``layer_types``.
_MASK_KINDS = ("indexed_attention", "linear_attention")


def apply_qwen4_exp_patches(model_config) -> None:
    """Patch the class set ``model_config`` builds and stamp it (run-scoped) so its n-gram tables build in host memory;
    a quantized config is refused first."""
    reject_quantized_flash_next(model_config)
    classes = require_flash_next_classes(model_config)
    patch_qwen4_exp_ngram_embedding(classes)
    patch_qwen4_exp_document_forwards(classes)
    patch_qwen4_exp_gated_residual(classes.gated_residual)
    register_kernel_warmup(warm_qsa_kernels)
    register_kernel_warmup(warm_gated_residual)
    set_config_field_run_scoped(model_config, EXTERNAL_TABLES_STAMP, True)


def _host_table_forward(module: nn.Module, input_ids: torch.Tensor, cache, seq_idx) -> torch.Tensor:
    """Upstream's forward over a host table: the same history, cache update and ids, the rows from its own lookup."""
    # The integer hash depends only on this checkpoint invocation's tokens and document markers.
    scope = active_recompute_scope() if cache is None else None
    slot = scope.slot(module, "ngram_ids") if scope is not None else None
    if scope is not None and scope.is_recompute and slot is not None:
        cached_rows = slot.get("prefetched_rows")
        if cached_rows is not None and cached_rows.shape[:2] == input_ids.shape[:2]:
            return cached_rows.flatten(-2)
        cached_ids = slot.get("ids")
        if cached_ids is not None and cached_ids.shape[:2] == input_ids.shape[:2]:
            return module.ngram_embedding(cached_ids).flatten(-2)

    if cache is None and seq_idx is None:
        prefetched_rows = lookup_prefetched_ngram(module.ngram_embedding, input_ids)
        if prefetched_rows is not None:
            if slot is not None:
                slot["prefetched_rows"] = prefetched_rows
            return prefetched_rows.flatten(-2)

    input_ids = input_ids.long()
    resumed = cache is not None and cache.has_previous_state(module.layer_idx, state_idx=2)
    if resumed:
        previous = cache.layers[module.layer_idx].conv_states[2].clone()
    else:
        previous = input_ids.new_full((input_ids.shape[0], module.context_len), module.eos_token_id)
    if cache is not None:
        cached = input_ids
        # The cache pads a short first chunk with zeros; the history pads with eos.
        if not resumed and input_ids.shape[1] < module.context_len:
            cached = F.pad(cached, (module.context_len - input_ids.shape[1], 0), value=module.eos_token_id)
        cache.update_conv_state(cached, module.layer_idx, state_idx=2, conv_kernel_size=module.context_len)
    history = torch.cat([previous, input_ids], dim=-1)
    ids = document_ngram_ids(module, history, seq_idx)[:, -input_ids.shape[1] :]
    if slot is not None:
        slot["ids"] = ids
    if cache is None and seq_idx is None:
        record_ngram_sync_gather()
    return module.ngram_embedding(ids).flatten(-2)


def patch_qwen4_exp_ngram_embedding(classes: FlashNextClasses) -> None:
    """A :class:`HostNGramTable` in place of the ``nn.Embedding`` under the external-tables stamp, and a
    ``save_pretrained`` refusing a model holding the table. An unstamped build keeps the stock module and forward."""
    embedding_cls = classes.ngram_embedding
    if getattr(embedding_cls.forward, _HOST_TABLE_ATTR, False):
        return
    patch = "patch_qwen4_exp_ngram_embedding"
    verify_upstream_parameters(
        embedding_cls.__init__, ("self", "config", "embedding_dim", "layer_idx", "ple_layer_index"), patch
    )
    verify_upstream_parameters(embedding_cls.forward, ("self", "input_ids", "cache", "kwargs"), patch)
    verify_upstream_parameters(embedding_cls._shift_right_ignore_eos, ("self", "token_ids", "shift", "kwargs"), patch)
    pretrained_cls = classes.pretrained
    original_init, original_forward = embedding_cls.__init__, embedding_cls.forward
    original_save = pretrained_cls.save_pretrained

    @functools.wraps(original_init)
    def __init__(self, config, embedding_dim, layer_idx, ple_layer_index=0):
        original_init(self, config, embedding_dim, layer_idx, ple_layer_index)
        if not getattr(config, EXTERNAL_TABLES_STAMP, False):
            return
        stock = self.ngram_embedding
        if not isinstance(stock, nn.Embedding):
            raise TypeError(
                f"{embedding_cls.__name__}.ngram_embedding is a {type(stock).__name__} in this transformers "
                f"release, not the nn.Embedding the host n-gram table replaces."
            )
        part_count = get_config_field(config, "split_ngram_parts")
        if part_count is None:
            raise ValueError(
                f"{type(config).__name__} sets no split_ngram_parts, the number of shards the checkpoint stores the "
                f"n-gram table in, which the host table attaches by: set it from the checkpoint's config.json."
            )
        del self.ngram_embedding
        self.ngram_embedding = HostNGramTable(
            stock.num_embeddings, stock.embedding_dim, part_count, stock.weight.dtype
        )

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(self, input_ids, cache, **kwargs):
        if not isinstance(self.ngram_embedding, HostNGramTable):
            return original_forward(self, input_ids, cache, **kwargs)
        return _host_table_forward(self, input_ids, cache, kwargs.get("seq_idx"))

    @functools.wraps(original_save)
    def save_pretrained(self, *args, **kwargs):
        reject_state_dict_save(self)
        return original_save(self, *args, **kwargs)

    setattr(forward, _HOST_TABLE_ATTR, True)
    embedding_cls.__init__ = __init__
    patch_layer_forward(embedding_cls, forward)
    pretrained_cls.save_pretrained = save_pretrained
    pretrained_cls._keys_to_ignore_on_load_unexpected = [
        *pretrained_cls._keys_to_ignore_on_load_unexpected,
        _NGRAM_TABLE_KEY_PATTERN,
    ]
    if is_global_main_process():
        logger.info("Patched %s to hold its n-gram table in host memory", embedding_cls.__name__)


def document_forwards_installed(model_cls: type[nn.Module]) -> bool:
    """Whether the Flash-Next text model class ``model_cls`` runs the toolkit's document forward."""
    return getattr(model_cls.forward, _DOCUMENT_FORWARDS_ATTR, False)


def verify_qwen4_exp_patched(model: nn.Module) -> None:
    """Raise when ``model`` holds Qwen3.8-Flash-Next modules the family patches did not shape. The patches change the
    classes and stamp the config before the model builds, so a build that skipped either (a model made from an
    unpatched config, or before the patches) keeps the stock n-gram table as a parameter and the stock forwards."""
    class_sets = {classes for _, classes in named_flash_next_classes(model)}
    if not class_sets:
        return
    stock_tables = [
        name
        for name, module in model.named_modules()
        if isinstance(module, tuple(classes.ngram_embedding for classes in class_sets))
        and not isinstance(module.ngram_embedding, HostNGramTable)
    ]
    problems = []
    if stock_tables:
        problems.append(
            f"{stock_tables} hold the n-gram table as an nn.Embedding parameter, which every wrap, optimizer and "
            f"save would carry in full and the optimizer would train, where the config's {EXTERNAL_TABLES_STAMP} "
            f"stamp builds a host table"
        )
    if not all(document_forwards_installed(classes.model) for classes in class_sets):
        problems.append(
            "the model, decoder-layer and attention forwards are transformers' own, whose QSA scores every query in "
            "a Python loop, builds a [B, 1, T, T] mask and lets packed documents leak through the per-layer embedding"
        )
    if problems:
        raise RuntimeError(
            f"{type(model).__name__} was built without the Qwen3.8-Flash-Next family patches: {'; '.join(problems)}. "
            f"apply_family_patches must run on the model's config before the "
            f"model class builds: load through a Halo loader, or call it on the config and build from that config."
        )


def _verify_upstream_mask_kinds(forward) -> None:
    source = inspect.getsource(inspect.unwrap(forward))
    missing = [kind for kind in _MASK_KINDS if f'"{kind}"' not in source]
    if missing:
        raise RuntimeError(
            f"{forward.__qualname__} does not read the {missing} entries of its mask mapping in this transformers "
            f"release, but the toolkit's document forward (patch_qwen4_exp_document_forwards) hands it "
            f"{list(_MASK_KINDS)}: re-derive it on this release's forward."
        )


def _text_position_ids(position_ids: torch.Tensor | None) -> torch.Tensor | None:
    """A ``[batch, sequence]`` tensor itself, the text row of a ``[4 | 1, batch, sequence]`` one, else none."""
    if position_ids is None or position_ids.ndim == 2:
        return position_ids
    return position_ids[0] if position_ids.shape[0] in (1, 4) else None


def document_padding_mask(config, rows: torch.Tensor, attention_mask, position_ids, seq_idx) -> torch.Tensor | None:
    """The 2-D padding mask every layer of an uncached row reads in place of upstream's mask mapping."""
    # Upstream reads position restarts as documents only without a padding mask.
    positions = _text_position_ids(position_ids) if attention_mask is None or seq_idx is not None else None
    reject_unmarked_documents(positions, seq_idx)
    return create_recurrent_attention_mask(config, rows, attention_mask)


def _document_layout(config, rows, attention_mask, position_ids, seq_idx):
    batch, length = rows.shape[:2]
    indexed = "indexed_attention" in config.layer_types
    if (
        indexed
        and seq_idx is None
        and attention_mask is not None
        and attention_mask.shape == (batch, length)
        and batch > 1
        and length > 1
        and not is_tracing(attention_mask)
    ):
        # The spans are host integers. Reuse their host mask for the all-ones decision instead of synchronizing twice.
        host_mask = attention_mask.to("cpu")
        # The recurrent helper reads only rows.shape. Its trailing slice is the entire mask here.
        host_padding = document_padding_mask(config, rows, host_mask, position_ids, seq_idx)
        padding = None if host_padding is None else attention_mask.contiguous()
        return padding, row_documents(None, host_padding, batch, length, host_mask.device)
    padding = document_padding_mask(config, rows, attention_mask, position_ids, seq_idx)
    documents = row_documents(seq_idx, padding, batch, length, rows.device) if indexed else None
    return padding, documents


def _is_document_call(hidden_states: torch.Tensor, attention_mask, cache) -> bool:
    """No cache, and the ``[batch, sequence]`` padding mask (or none) where upstream's own forward hands a layer its
    compression mask, cumulative valid-token counts one entry longer than the row."""
    return cache is None and (attention_mask is None or attention_mask.shape == hidden_states.shape[:2])


def uses_moe_unpad() -> bool:
    """Whether uncached padded ``qwen4_exp`` forwards unpad tokens across each layer's MLP/MoE block."""
    return env_flag("HALO_QWEN4_MOE_UNPAD", True)


class _GatherValidTokens(torch.autograd.Function):
    """Gather unique valid token rows; backward scatters without atomic adds since indices are unique."""

    @staticmethod
    def forward(ctx, flat_hidden: torch.Tensor, valid_indices: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(valid_indices)
        ctx.total_tokens = flat_hidden.shape[0]
        return flat_hidden.index_select(0, valid_indices)

    @staticmethod
    def backward(ctx, grad_valid: torch.Tensor):
        (valid_indices,) = ctx.saved_tensors
        grad_flat = grad_valid.new_zeros((ctx.total_tokens, grad_valid.shape[-1]))
        grad_flat.index_copy_(0, valid_indices, grad_valid)
        return grad_flat, None


class _ScatterValidTokens(torch.autograd.Function):
    """Scatter unique valid token rows into a zero tensor; backward gathers without extra clones."""

    @staticmethod
    def forward(ctx, valid_out: torch.Tensor, valid_indices: torch.Tensor, total_tokens: int) -> torch.Tensor:
        ctx.save_for_backward(valid_indices)
        out = valid_out.new_zeros((total_tokens, valid_out.shape[-1]))
        out.index_copy_(0, valid_indices, valid_out)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (valid_indices,) = ctx.saved_tensors
        return grad_out.index_select(0, valid_indices), None, None


def _moe_valid_indices(
    documents: tuple[RowDocument, ...],
    batch: int,
    length: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Flat valid-token indices built on host from ``documents`` with zero GPU-to-CPU sync; ``None`` if unpadded or
    empty."""
    total = batch * length
    # Include the leading boundary pad token (key_start - 1) on left-padded rows because causal LM loss shifts
    # logits by 1 and reads logits[key_start - 1] to predict labels[key_start].
    spans = [
        (doc.row * length + max(doc.start, doc.key_start - 1), doc.row * length + doc.key_stop)
        for doc in documents
        if doc.key_stop > doc.key_start
    ]
    n_valid = sum(stop - start for start, stop in spans)
    if n_valid == 0 or n_valid == total:
        return None
    host_idx = torch.cat([torch.arange(start, stop, dtype=torch.int64) for start, stop in spans])
    return host_idx.to(device=device, non_blocking=True)


def _unpadded_mlp_block(layer: nn.Module, hidden_states: torch.Tensor, valid_indices: torch.Tensor) -> torch.Tensor:
    batch, length, width = hidden_states.shape
    flat_valid = _GatherValidTokens.apply(hidden_states.reshape(batch * length, width), valid_indices).unsqueeze(0)
    mlp_in, hyper_input, injection_weights = layer.mlp_hyper_connection(flat_valid)
    mlp_out = layer.mlp(mlp_in)
    valid_out = inject_block(hyper_input, mlp_out, injection_weights).squeeze(0)
    return _ScatterValidTokens.apply(valid_out, valid_indices, batch * length).view(batch, length, width)


def _document_decoder_forward(
    layer: nn.Module,
    hidden_states,
    position_embeddings,
    attention_mask,
    conv_mask,
    ple_input_ids,
    moe_valid_indices: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Upstream's decoder layer for an uncached row, its PLE kept inside the ``seq_idx`` documents."""
    if layer.ple is not None:
        hidden_states = hidden_states + document_ple_forward(
            layer.ple, hidden_states, ple_input_ids, kwargs.get("seq_idx"), conv_mask
        )
    hidden_states, hyper_input, injection_weights = layer.attn_hyper_connection(hidden_states)
    if layer.layer_type == "linear_attention":
        hidden_states = layer.linear_attn(hidden_states, cache=None, attention_mask=conv_mask, **kwargs)
    else:
        hidden_states, _ = layer.self_attn(hidden_states, position_embeddings, attention_mask=attention_mask, **kwargs)
    hidden_states = inject_block(hyper_input, hidden_states, injection_weights)
    can_unpad_mlp = (
        moe_valid_indices is not None
        and getattr(layer.mlp, "_forced_topk_indices", None) is None
        and not getattr(layer.mlp, "_capture_routing", False)
        and getattr(layer.mlp, BALANCING_BIASES_ATTR, None) is None
        and not getattr(layer.mlp, NATIVE_BALANCING_BIAS_ADOPTED_ATTR, False)
    )
    if can_unpad_mlp:
        return _unpadded_mlp_block(layer, hidden_states, moe_valid_indices)
    hidden_states, hyper_input, injection_weights = layer.mlp_hyper_connection(hidden_states)
    hidden_states = layer.mlp(hidden_states)
    return inject_block(hyper_input, hidden_states, injection_weights)


def patch_qwen4_exp_document_forwards(classes: FlashNextClasses) -> None:
    """Run every uncached forward per ``seq_idx`` document with memory linear in the row length, handing layers the 2-D
    padding mask in place of upstream's ``[B, 1, T, T]`` masks. A cache, a ``use_cache`` request or a caller-built 4-D
    or per-layer-type mask keeps upstream's forwards."""
    model_cls, layer_cls, attention_cls = classes.model, classes.layer, classes.attention
    if getattr(model_cls.forward, _DOCUMENT_FORWARDS_ATTR, False):
        return
    patch = "patch_qwen4_exp_document_forwards"
    verify_upstream_parameters(
        model_cls.forward,
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "use_cache",
            "ple_input_ids",
            "kwargs",
        ),
        patch,
    )
    _verify_upstream_mask_kinds(model_cls.forward)
    verify_upstream_parameters(
        layer_cls.forward,
        (
            "self",
            "hidden_states",
            "position_embeddings",
            "attention_mask",
            "conv_mask",
            "cache",
            "ple_input_ids",
            "kwargs",
        ),
        patch,
    )
    verify_upstream_parameters(
        classes.ple.forward,
        ("self", "hidden_states", "input_ids", "cache", "conv_mask", "kwargs"),
        patch,
    )
    verify_upstream_parameters(classes.ple._short_conv, ("self", "hidden_states", "cache", "kwargs"), patch)
    verify_upstream_parameters(classes.gated_residual.forward, ("self", "hyper_input"), patch)
    verify_upstream_parameters(
        create_recurrent_attention_mask,
        ("config", "inputs_embeds", "attention_mask", "cache", "past_key_values", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        attention_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        classes.indexer.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(qwen4_exp_modeling.select_topk_indices, ("scores", "budget", "deterministic"), patch)
    original_model, original_layer, original_attention = model_cls.forward, layer_cls.forward, attention_cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_model)
    def model_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        ple_input_ids=None,
        **kwargs,
    ):
        cached = cache is not None or bool(use_cache)
        raw_attention_mask = attention_mask
        seq_idx = kwargs.get("seq_idx")
        if not (
            cached or isinstance(attention_mask, dict) or (attention_mask is not None and attention_mask.ndim != 2)
        ):
            rows = input_ids if input_ids is not None else inputs_embeds
            padding, documents = _document_layout(self.config, rows, attention_mask, position_ids, seq_idx)
            if documents is not None:
                kwargs["qsa_documents"] = documents
                kwargs["qsa_full_selection"] = build_full_qsa_selection(
                    documents,
                    rows.shape[:2],
                    self.config.indexer_compress_ratio,
                    self.config.indexer_budget,
                    rows.device,
                )
                output_router_logits = bool(
                    kwargs.get("output_router_logits") or getattr(self.config, "output_router_logits", False)
                )
                if padding is not None and uses_moe_unpad() and not output_router_logits and not is_tracing(rows):
                    valid_indices = _moe_valid_indices(documents, rows.shape[0], rows.shape[1], rows.device)
                    if valid_indices is not None:
                        kwargs["moe_valid_indices"] = valid_indices
            attention_mask = dict.fromkeys(_MASK_KINDS, padding)
            use_cache = False
        with bind_model_ngram_prefetch(
            self.config,
            input_ids,
            raw_attention_mask,
            ple_input_ids=ple_input_ids,
            cached=cached,
            seq_idx=seq_idx,
        ):
            return original_model(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                ple_input_ids=ple_input_ids,
                **kwargs,
            )

    @takes_legacy_cache_names
    @functools.wraps(original_layer)
    def layer_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        conv_mask=None,
        cache=None,
        ple_input_ids=None,
        *,
        qsa_documents=None,
        qsa_full_selection=None,
        moe_valid_indices=None,
        **kwargs,
    ):
        if self.layer_type == "indexed_attention" and qsa_documents is not None:
            kwargs["qsa_documents"] = qsa_documents
            kwargs["qsa_full_selection"] = qsa_full_selection
        # A layer without PLE keeps upstream's body unless the kernels or MoE unpadding take it.
        if (
            self.ple is None and not uses_gated_residual_kernels() and moe_valid_indices is None
        ) or not _is_document_call(hidden_states, attention_mask, cache):
            return original_layer(
                self,
                hidden_states,
                position_embeddings,
                attention_mask=attention_mask,
                conv_mask=conv_mask,
                cache=cache,
                ple_input_ids=ple_input_ids,
                **kwargs,
            )
        return _document_decoder_forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            conv_mask,
            ple_input_ids,
            moe_valid_indices=moe_valid_indices,
            **kwargs,
        )

    @takes_legacy_cache_names
    @functools.wraps(original_attention)
    def attention_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if not _is_document_call(hidden_states, attention_mask, cache):
            return original_attention(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        return qsa_attention_forward(self, hidden_states, position_embeddings, attention_mask, **kwargs)

    setattr(model_forward, _DOCUMENT_FORWARDS_ATTR, True)
    patch_layer_forward(model_cls, model_forward)
    patch_layer_forward(layer_cls, layer_forward)
    patch_layer_forward(attention_cls, attention_forward)
    if is_global_main_process():
        logger.info(
            "Patched the %s model, decoder layer and attention forwards for per-document rows", model_cls.__name__
        )
