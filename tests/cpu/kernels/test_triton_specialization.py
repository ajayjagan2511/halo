"""Variable-row specialization reaches the JIT function beneath Triton's wrappers."""

from types import SimpleNamespace

import pytest

from halo.kernels.triton_specialization import _mark_do_not_specialize


def test_nested_wrappers_invalidate_only_changed_row_specializations():
    runtime = SimpleNamespace(name="BS", is_constexpr=False, do_not_specialize=False)
    constexpr = SimpleNamespace(name="D", is_constexpr=True, do_not_specialize=False)
    untouched = SimpleNamespace(name="W", is_constexpr=False, do_not_specialize=False)
    jit_fn = SimpleNamespace(params=[runtime, constexpr, untouched], device_caches={0: "old binder"})
    kernel = SimpleNamespace(fn=SimpleNamespace(fn=jit_fn))

    assert _mark_do_not_specialize(kernel, ("BS", "D"))
    assert runtime.do_not_specialize
    assert not constexpr.do_not_specialize
    assert not untouched.do_not_specialize
    assert not jit_fn.device_caches

    jit_fn.device_caches[0] = "new binder"
    assert not _mark_do_not_specialize(kernel, ("BS", "D"))
    assert jit_fn.device_caches == {0: "new binder"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
