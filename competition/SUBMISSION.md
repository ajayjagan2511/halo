# Qwen4 offline GRPO on two B200s

## Track

- Track: opt-hf
- Model: Qwen/Qwen4-35B-A3B
- Category: other
- Reference row: custom text-only offline GRPO
- Best-use tracks: modal
- Team lead: @ajayjagan2511
- Branch of the public fork that holds the final code: qwen4-opt-hf

## What changed and why

DataLoader workers gather frozen n-gram rows while the GPUs train on earlier batches. The decoder skips padding in eligible expert blocks, and the output head projects only positions that predict attended completions. We restore the padded score layout for the original loss. We also reuse attention metadata and batch gradient and optimizer operations.

## Result

**5.8834 → 8.6895 samples/s/GPU (+47.69%)** on the one measured point. We used EP2, four examples per GPU, prompt and completion caps of 512 and 6,144, and seed 42. Each rate is the median of three launches covering updates 6–20 of 20. [All launches and training checks](qualification/README.md) · [Live article](https://huggingface.co/spaces/ajayjagan2511/halo-qwen4-offline-grpo) · [Archived article](qualification/space/index.html).

## How to reproduce

Use the public Halo Blackwell 1.3.1 image on one two-B200 node. Allow 5 minutes for the cold command. Save the command once from the submitted checkout. Run the second line from both checkout roots, following the six-launch order in the qualification report.

```bash
python -c 'import pathlib,yaml; print(yaml.safe_load(pathlib.Path("competition/submission.yaml").read_text())["run"]["command"])' > /tmp/qwen4-run.sh
bash /tmp/qwen4-run.sh
```

## Reuse and limitations

We built on White Circle Halo and used Qwen4 and UltraFeedback. Only text offline GRPO was measured. Median peak allocated memory changed by +0.11 GiB and reserved by +7.74 GiB. Median first-step gradient norm changed by +2.43%. Time to the first step increased by 0.092 s. Long-run convergence and bitwise GPU equivalence are unverified. The opt-in fixed-NB FLA check failed an FP32 backward comparison. Three general LoRA or FSDP2 checks stopped when copying a model after a CUDA forward. [Test coverage](qualification/README.md#additional-validation).

## Acknowledgment

- Rules read and accepted by: @ajayjagan2511, 2026-12-06
- Rules read and accepted by: @Adex1927, 2026-12-06
