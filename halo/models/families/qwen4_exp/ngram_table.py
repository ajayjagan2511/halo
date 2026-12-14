"""Qwen3.8-Flash-Next's hashed n-gram table in host memory: rows gathered on the CPU from page-cache views of its
checkpoint shards and copied to the device per lookup."""

from __future__ import annotations

import torch

from halo.models.external_tables import ExternalTable
from halo.models.gradient_checkpointing import active_recompute_scope


class HostNGramTable(ExternalTable):
    """``compute_dtype`` is the dtype the stock weight would hold, following module-wide casts. A checkpointed layer's
    recompute reads its first pass's rows back rather than gathering them again."""

    part_key_format = "shard_{index}.weight"

    def __init__(self, rows: int, dim: int, part_count: int, compute_dtype: torch.dtype):
        super().__init__(rows, dim, part_count)
        self.compute_dtype = compute_dtype
        self._pinned_gathered: torch.Tensor | None = None
        self._pinned_occurrences: torch.Tensor | None = None
        self._pinned_rows: torch.Tensor | None = None
        self._copy_event: torch.cuda.Event | None = None

    def _apply(self, fn, recurse=True):
        self.compute_dtype = fn(torch.empty(0, dtype=self.compute_dtype)).dtype
        return super()._apply(fn, recurse)

    @torch.no_grad()
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        scope = active_recompute_scope()
        cache = scope.slot(self, "rows") if scope is not None else {}
        if "rows" not in cache:
            cache["rows"] = self._gather(ids)
        return cache["rows"]

    def _staging_2d(self, attr: str, rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
        buf = getattr(self, attr)
        if buf is None or buf.dtype != dtype or buf.shape[1] != cols or buf.shape[0] < rows:
            cap = max(rows, (buf.shape[0] * 3) // 2 if buf is not None else rows)
            with torch.inference_mode(False):
                buf = torch.empty((cap, cols), dtype=dtype, pin_memory=True)
            setattr(self, attr, buf)
        return buf[:rows]

    def _staging_1d(self, attr: str, length: int, dtype: torch.dtype) -> torch.Tensor:
        buf = getattr(self, attr)
        if buf is None or buf.dtype != dtype or buf.shape[0] < length:
            cap = max(length, (buf.shape[0] * 3) // 2 if buf is not None else length)
            with torch.inference_mode(False):
                buf = torch.empty((cap,), dtype=dtype, pin_memory=True)
            setattr(self, attr, buf)
        return buf[:length]

    def _gather(self, ids: torch.Tensor) -> torch.Tensor:
        if not self.is_attached:
            raise RuntimeError(
                f"{type(self).__name__} has no table attached: the model was built for a host n-gram table but "
                f"never passed through finalize_loaded_model, which attaches it from the checkpoint."
            )
        flat = ids.reshape(-1).to("cpu", torch.int64)
        distinct, occurrences = flat.unique(sorted=True, return_inverse=True)
        if distinct.numel():
            first, last = int(distinct[0]), int(distinct[-1])
            if first < 0 or last >= self.rows:
                raise IndexError(
                    f"n-gram ids span [{first}, {last}] but the table holds {self.rows} rows: the "
                    f"config's n-gram vocabulary does not describe the attached table."
                )
        pinned = ids.device.type == "cuda"
        owners = torch.bucketize(distinct, self.part_ends, right=True)
        hit, counts = owners.unique_consecutive(return_counts=True)
        dtype = self.parts[0].dtype
        row_bytes = self.dim * self.parts[0].element_size()
        saved_bytes = (flat.numel() - distinct.numel()) * row_bytes
        expand_on_device = pinned and saved_bytes > occurrences.numel() * occurrences.element_size()
        if pinned and self._copy_event is not None:
            self._copy_event.synchronize()
        if expand_on_device:
            gathered = self._staging_2d("_pinned_gathered", distinct.numel(), self.dim, dtype)
        else:
            gathered = torch.empty((distinct.numel(), self.dim), dtype=dtype)
        ends = self.part_ends.tolist()
        position = 0
        for part, count in zip(hit.tolist(), counts.tolist(), strict=True):
            group = slice(position, position + count)
            table = self.parts[part]
            start = ends[part] - table.shape[0]
            torch.index_select(table, 0, distinct[group] - start, out=gathered[group])
            position += count
        if expand_on_device:
            # Padding and common n-grams repeat enough to send the distinct rows and restore their order on CUDA.
            occ_pinned = self._staging_1d("_pinned_occurrences", occurrences.numel(), occurrences.dtype)
            occ_pinned.copy_(occurrences)
            gathered_dev = gathered.to(ids.device, non_blocking=True)
            occ_dev = occ_pinned.to(ids.device, non_blocking=True)
            if self._copy_event is None:
                self._copy_event = torch.cuda.Event()
            self._copy_event.record(torch.cuda.current_stream(ids.device))
            rows = gathered_dev.index_select(0, occ_dev)
        else:
            if pinned:
                rows_host = self._staging_2d("_pinned_rows", flat.numel(), self.dim, dtype)
            else:
                rows_host = torch.empty((flat.numel(), self.dim), dtype=dtype)
            torch.index_select(gathered, 0, occurrences, out=rows_host)
            rows = rows_host.to(ids.device, non_blocking=pinned)
            if pinned:
                if self._copy_event is None:
                    self._copy_event = torch.cuda.Event()
                self._copy_event.record(torch.cuda.current_stream(ids.device))
        return rows.view(*ids.shape, self.dim).to(self.compute_dtype)
