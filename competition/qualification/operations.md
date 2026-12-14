# What the six runs say about latency and memory

The merged code wins the measured training window. It does have small startup and larger allocator reservation costs. Neither should be hidden by the median score.

| Paired comparison | Time to first completed step, Halo → combined | Time to timed window | Full command |
|---|---:|---:|---:|
| 1, model downloaded on combined | 157.43 → 252.40 s | 160.56 → 254.64 s | 191.18 → 288.25 s |
| 2, cached on both | 61.92 → 62.01 s | 65.21 → 64.53 s | 94.99 → 92.13 s |
| 3, cached on both | 59.11 → 60.64 s | 62.17 → 63.14 s | 90.40 → 89.69 s |

The cold model fetch on the first combined run took about 99 seconds. All subsequent fetches used the same cache. The cold pre-training times cannot be compared as an implementation benchmark. In both warm pairs the candidate completed the first step later and the entire command earlier. The first-step delay was 92 ms in pair 2 and 1.53 s in pair 3. The average full-command saving over the two warm pairs was 1.78 s. With only two warm pairs, these data do not isolate a particular initialization operation.

## Memory

| Peak, maximum over ranks then median over three launches | Allocated | Reserved |
|---|---:|---:|
| Official Halo | 135.912 GiB | 144.813 GiB |
| Earlier #16 comparison, separate job | 141.644 GiB | 150.076 GiB |
| Merged revision | 136.019 GiB | 152.549 GiB |

Across the two experiments the inputs, layout digests and software versions match. Peak allocated memory is 5.625 GiB lower than in the earlier candidate. Peak reserved memory is 2.473 GiB higher. Those changes occurred across revisions and jobs, so they cannot be assigned to a single optimization. The within-job comparison to official Halo is +0.107 GiB allocated and +7.736 GiB reserved. That extra reservation can matter on a busy GPU. The worker reported 178.36 GiB of device memory at calibration. Other software and CUDA allocations can consume memory outside PyTorch's allocator.

The two peaks may occur on different ranks and at different steps. Subtracting them cannot give an exact count of unused bytes or fragmentation. Six commands completed, with no out-of-memory error or relaunch. The adaptive checkpoint planner compares its budget to allocated bytes. It does not impose a limit on reserved memory. More caching, varying shapes and retained activations are plausible contributors. No allocator trace was captured to distinguish them.

## Decision

Keep the measured code, loader, checkpoint settings and published recipe unchanged during verification. The official point runs on a dedicated node. Both warm end-to-end runs improved, while the measured tradeoffs remain in the entry. For future private profiling, sample each rank's allocated, active, reserved and inactive-split bytes, allocation retries and free device memory at first optimizer update and policy transitions. Only consider a targeted change after identifying the source. A runtime change would need a new matched qualification.
