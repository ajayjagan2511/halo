"""Experimental Qwen4 full-logit scoring for offline, single-forward training."""

import torch
from trl.trainer.utils import selective_log_softmax


def compact_score(model, ids: torch.Tensor, mask: torch.Tensor, width: int) -> torch.Tensor | None:
    """Project only supervised positions, retaining the padded backbone and the model's own logit transform."""
    if not 0 < width < ids.size(1) or mask.shape != ids.shape:
        return None
    head = model.get_output_embeddings()
    if head is None:
        return None
    keep = mask[:, -width:].flatten().nonzero().flatten()
    if not keep.numel():
        return None
    # Each original row includes an extra hidden state after its last prediction.
    source = keep + keep // width

    def select(_module, args):
        (hidden,) = args
        if hidden.shape[:2] != (ids.size(0), width + 1):
            raise RuntimeError("Unexpected Qwen4 language head input shape")
        return (hidden.flatten(0, 1).index_select(0, source).unsqueeze(0),)

    handle = head.register_forward_pre_hook(select)
    try:
        logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=width + 1).logits
    finally:
        handle.remove()
    if logits.shape[:2] != (1, keep.numel()):
        raise RuntimeError("Qwen4 forward did not project the selected positions")
    targets = ids[:, -width:].reshape(-1).index_select(0, keep)
    values = selective_log_softmax(logits, targets.unsqueeze(0)).flatten()
    scores = values.new_zeros(ids.size(0) * width).index_copy(0, keep, values)
    return scores.view(-1, width)
