# Matched Qwen4 measurements

[Live article](https://huggingface.co/spaces/ajayjagan2511/halo-qwen4-offline-grpo) · [Archived article](space/index.html) · [Launch table](launches.csv) · [Step distribution](distribution.csv) · [Paired steps](matched-steps.csv) · [All updates](steps.csv) · [Startup and memory](operations.md) · [Operational measurements](paired-operations.csv)

We ran a custom offline GRPO point on one pair of NVIDIA B200 GPUs using Halo 1.3.1. There is no Qwen4 row in the reference kit at this base. These are our measurements. White Circle measures the submitted code separately.

| Launch | Samples/s/GPU | Timed window (s) | Full command (s) | Peak allocated (GiB) | Evidence |
|---|---:|---:|---:|---:|---|
| 1-head | 8.689547 | 6.9048 | 288.25 | 136.02 | [record](1-head.json) · [steps](1-head.log) |
| 1-base | 5.723946 | 10.4823 | 191.18 | 135.91 | [record](1-base.json) · [steps](1-base.log) |
| 2-base | 5.930606 | 10.1170 | 94.99 | 135.91 | [record](2-base.json) · [steps](2-base.log) |
| 2-head | 7.990523 | 7.5089 | 92.13 | 136.02 | [record](2-head.json) · [steps](2-head.log) |
| 3-head | 8.773250 | 6.8390 | 89.69 | 136.02 | [record](3-head.json) · [steps](3-head.log) |
| 3-base | 5.883407 | 10.1982 | 90.40 | 135.91 | [record](3-base.json) · [steps](3-base.log) |

The first candidate launch included the public model download. Later launches reused the downloaded files. Scratch and compilation caches were separate per revision. The first four commands took 666.5 seconds and all six took 846.6 seconds. The [launch ledger](launches.json) binds the code revisions to these timings. Git archives omit the Git directory, so the recorder's commit field is empty. The [provenance record](provenance.json) gives Git tree IDs and checksums. All training and benchmark code is identical to the measured candidate. The test-only registry snapshot is tracked separately from the measured code.

## Calculation

The same command from [the manifest](../submission.yaml) runs from each root without installing dependencies. Use the [pinned base](https://github.com/whitecircle/halo/commit/f46dfdbb0bd1217101ed308fd449485d0602d01e) and this branch. The [recipe](../qwen4.yaml) mirrors the embedded configuration before the command inserts the generated dataset path. DAPO uses scored groups from UltraFeedback. The first 2,048 valid groups rendered to SHA-256 `41fa6a12783ba30cac5276b7bb7eaa9315932d2f5ab6157a51f372f50841f5b5`.

Every run performed 20 optimizer updates. Updates 6–20 covered 120 examples, 58,522 attended tokens and 43,896 unmasked completion targets. Each rate equals 120 divided by two GPUs and by the sum of the 15 synchronized step times. Padding contributes no examples or attended tokens. The ratio of the two median rates is 1.476958×. The Halo helper estimated a noise margin of 7.35%.

## Training checks

The records agree on batch and layout digests, token counts, software versions and optimizer steps. Step-one, per-step and mean-loss checks passed. Mean losses for steps 2–20 were -0.108088465 and -0.108096313. The absolute difference was 0.000007849 against 0.000540442 allowed. The median first-step gradient norms were 0.772553 and 0.791308. This check does not establish long-run convergence or bitwise GPU equivalence.

Each candidate rank reported 20 prefetch hits and zero misses, rejections or synchronous gathers in each launch. Step logs retain the trainer's logged loss, gradient norm, learning rate, epoch, parallel layout, cumulative completion count and candidate rank counters. Machine-specific paths, progress bars and unrelated diagnostic output are omitted. The JSON recordings retain the underlying full-precision measurements.

## Operational tradeoffs

Values are medians except for the worst step. The stricter internal check failed because the first step took longer and memory peaks rose. Reserved memory includes unused space held by the allocator.

| Measure | Halo | Candidate | Change |
|---|---:|---:|---:|
| Time to first step (s) | 61.9222 | 62.0143 | +0.0922 |
| Time to timed window (s) | 65.2133 | 64.5281 | -0.6852 |
| Slowest timed step (s) | 0.8376 | 0.5733 | -0.2643 |
| Peak allocated (GiB) | 135.9120 | 136.0192 | +0.1072 |
| Peak reserved (GiB) | 144.8125 | 152.5488 | +7.7363 |

The [comparison](comparison.json) separates the selected Halo checks from this internal check. To recalculate the custom point from the checkout root in the Halo environment, run

```bash
python - <<'PY'
import json
from pathlib import Path
from scripts.benchmarks.reference.judging import Point, judge_point

root = Path("competition/qualification")
def rows(side):
    return [json.loads((root / f"{k}-{side}.json").read_text()) for k in (1, 2, 3)]

checks = ["batch_digests", "step1_loss", "loss_band", "loss_mean"]
result = judge_point(Point(6656, 4), rows("base"), rows("head"), checks, "samples")
print(json.dumps(result, indent=2))
PY
```

## Additional validation

The [single-B200 test results](gpu-checks.json) come from a separate job on the same source revision and Blackwell image. Each entry used one torchrun process with the path under `tests/gpu/` and the arguments recorded in the JSON. The job returned a failure.

| Suite | Result | Interpretation |
|---|---|---|
| Block sparse attention, Qwen4 shapes | 21 checks passed | One document, packed, left padding, right padding and warm-up coverage |
| FLA L2 normalization, fixed NB | 3 passed, 1 failed | Comparing the option off and on gave a relative error of 0.545177 on one FP32 row with tolerance 0.000001. The assertion does not distinguish forward from backward. |
| General block sparse attention | Timed out | The job reached its time allowance before the suite emitted a verdict. |

Both sides of this first FLA check used the candidate revision. The FLA suite sets `HALO_FLA_L2NORM_FIXED_NB` explicitly. The training command does not request that option and the code defaults to off. The runtime environment value was not recorded. The first job timed out before the residual, permutation, grouped matrix multiplication and AdamW tests. The full multi-GPU suite was outside this check.

The 16 changed CPU test files on Linux ARM yielded 426 passed, seven skipped and five failed. Two packed-attention gradient checks exceeded tolerance by the same amounts on both revisions. Three cases required uncached Ling or Ring model configs on both. The seven skips also needed remote fixtures. This local run used CPU Torch and a compatible NumPy 2.3.5 overlay. The wider local conventions run also had dependency, fixture and numerical failures, including a GPT-OSS gradient check reproduced on stock.

The Liger registry snapshot was stale on the candidate. Regenerating the test fixture with Halo's registry generator updated only the deliberate Qwen3.5 MoE and two Qwen4 family settings. The focused registry, Liger and native normalization rerun against the regenerated fixture passed 161 tests and skipped seven remote fixtures. No training implementation, threshold or benchmark inputs were changed during this validation.

## Follow-up on one B200

The separate single-B200 comparison found the fixed-NB flag unset and effectively false on both revisions at entry. The test explicitly enables it. The measured command leaves the option off by default. Its historical worker did not record the inherited setting.

- [Stock suite](checks/fla-base.json) passed. [Release suite](checks/fla-release.json) passed three of four checks. The strict test fails on the one-row FP32 backward result with relative error 0.389717, reference norm 2.136e-7 and absolute L2 difference 8.323e-8. A further diagnostic found another relative mismatch at 65,536 rows. The prior job had already flagged the one-row check.
- [Launch replays](checks/fla-release-diagnostics.json) reproduced both paths bit-for-bit. The one-row forward output and a separate independent-gradient backward comparison were identical. With the same chosen launch settings, changing NB alone gave identical results. With different launch settings, the test gradient can change even on [official Halo](checks/fla-base-diagnostics.json). The test sets the upstream gradient equal to the normalized input's source. This leaves a near-zero true gradient, which makes the relative check highly sensitive to rounding.
- The official assertion and threshold are unchanged. All Qwen4 sparse checks and [four Qwen4 residual checks](checks/residual-qwen4.json) passed. The focused registry, Liger and normalization CPU rerun passed 161 with seven skipped. The broader CPU issues are documented in the timing evidence. The [general sparse suite](checks/sparse-core.json) passed 53 of 54 checks. The FSDP2 case stopped during model copying, before testing numerical parity.

All completed commands from the follow-up appear below.

| Test | Exit | Time (s) | Result |
|---|---:|---:|---|
| [fla-base](checks/fla-base.json) | 0 | 204.7 | pass |
| [fla-release](checks/fla-release.json) | 1 | 200.7 | fail |
| [residual-qwen4](checks/residual-qwen4.json) | 0 | 18.6 | pass |
| [sparse-core](checks/sparse-core.json) | 1 | 128.6 | fail |
| [moe-permute](checks/moe-permute.json) | 0 | 13.9 | pass |
| [grouped-mm](checks/grouped-mm.json) | 0 | 18.4 | pass |
| [adamw](checks/adamw.json) | 0 | 145.6 | pass |
| [residual-core](checks/residual-core.json) | 1 | 102.4 | fail |

## Copying a model after a CUDA forward

The [general residual suite](checks/residual-core.json) passed 16 of 18 checks. Its LoRA and FSDP2 cases and the general sparse FSDP2 case all tried to copy a model after a CUDA forward. The host n-gram table retains a CUDA event for transfer synchronization. Python cannot deep-copy that event. This is a limitation of the submitted implementation. The measured EP2 command does not exercise this operation.

An experimental change gave each clone fresh transfer buffers and an independent event. With that change the general sparse suite passed 54 of 54 checks on one B200. The spending guard stopped the subsequent residual rerun before it returned a result. The change is outside this submission and its six training measurements.
