# Startup, training time and memory

Training 120 examples in the timed window took a median of 13.592 seconds on Halo and 8.244 seconds with our changes. The two warm pairs saved 6.26 and 6.17 seconds end to end. The first step took 0.401 seconds longer at the median across all three launches.

| Pair | Time to first completed step, Halo → candidate | Start of timed window | Full command |
|---|---:|---:|---:|
| 1, model downloaded on candidate | 203.06 → 460.27 s | 207.74 → 463.22 s | 244.87 → 502.93 s |
| 2, cached on both | 72.68 → 72.28 s | 76.88 → 75.25 s | 110.88 → 104.62 s |
| 3, cached on both | 73.61 → 74.01 s | 78.04 → 76.78 s | 113.17 → 106.99 s |

The candidate ran first. Its 502.93 seconds included about 236 seconds to download the public model. We allow nine minutes for a cold command. All other launches reused that download. Each revision had its own compilation and dataset caches. The first four commands took 16 minutes 3 seconds in total. All six took 19 minutes 43 seconds. On warm starts, the candidate finished the first step 0.39 seconds earlier in pair 2 and 0.40 seconds later in pair 3. The two warm observations do not establish a systematic startup difference. [Full measurements](paired-operations.csv)

## Trading memory for less work

Activation checkpointing drops intermediate values during the forward pass. Backward then recomputes them. Keeping some of those values instead saves work at the cost of GPU memory. The first two updates checkpoint every layer. During the second, the planner measures the output phase and the backward peak separately and samples allocation changes during layer recomputation. It adds 5% to the measured mean cost per token and layer. Each microbatch uses the most conservative policy requested across ranks. Larger inputs can bring checkpointing back.

Each candidate launch reported 110.03 GiB for the output phase and 135.52 GiB for the backward peak during calibration. The planner estimated 187,573 bytes per token per layer after the margin. Across 40 layers, the logged policy changes after calibration selected 0, 10, 0, 5 and 0 checkpointed layers in order. A policy can persist for several updates.

| Median peak per GPU | Allocated | Reserved |
|---|---:|---:|
| Halo | 135.912 GiB | 144.813 GiB |
| Candidate | 143.995 GiB | 154.760 GiB |
| Change | +8.083 GiB | +9.947 GiB |

The peaks are maxima over ranks for each launch, then medians over the three launches. The worker reported 178.36 GiB per device. All six commands completed without out-of-memory errors or relaunches. Both versions emitted nonfatal NCCL transport warnings. The memory and first-step increases fail our internal no-regression check. The [selected Halo training checks](comparison.json) passed.

Reserved memory includes cached blocks. The two peaks can occur on different ranks or steps, so their difference cannot measure fragmentation. The planner budgets allocated bytes. A busier node or a different length distribution may leave less headroom.
