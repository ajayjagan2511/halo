# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen4-35B-A3B
- Category (optimization tracks): other
- Reference row (optimization tracks): None (custom offline GRPO)
- Best-use tracks: modal
- Team lead: @ajayjagan2511
- Branch of the public fork that holds the final code: qwen4-opt-hf

## What changed and why

DataLoader workers prefetch frozen n-grams during training. Eligible experts skip padding. The output head scores only completion targets and restores the padded loss layout. Batched optimizer operations reduce launches.

## Result

- EP2, 2 B200s, batch 4/GPU, 512-token prompt cap, 6,144-token completion cap, seed 42. Median of three launches per revision (steps 6–20) improved from **5.8834 to 8.6895 samples/s/GPU (+47.69%)**. [Evidence](qualification/README.md) · [Article](https://huggingface.co/spaces/ajayjagan2511/halo-qwen4-offline-grpo)

## How to reproduce

Run from each checkout root on two B200s in Halo Blackwell 1.3.1. Allow 5 minutes per launch.

<details>
<summary>Measured command</summary>

```bash
python - <<'PYTHON'
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import yaml
os.environ.update(PYTHONPATH=str(Path.cwd()), PYTHONDONTWRITEBYTECODE="1",
                  HALO_QWEN4_COMPACT_SCORE="1", CUDA_DEVICE_MAX_CONNECTIONS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
from scripts.benchmarks.reference import rollouts

root = Path(tempfile.mkdtemp(prefix="halo-qwen4-"))
source = yaml.safe_load(Path("scripts/benchmarks/reference/rows.yaml").read_text())["ultrafeedback_rollouts"]
groups = rollouts.select_groups(rollouts.read_source(source), 2048)
data = root / "ultrafeedback.jsonl"
data.write_bytes(b"".join(map(rollouts.encode_group, groups)))
if hashlib.sha256(data.read_bytes()).hexdigest() != "41fa6a12783ba30cac5276b7bb7eaa9315932d2f5ab6157a51f372f50841f5b5":
    raise ValueError("Unexpected UltraFeedback rollout digest")
config = yaml.safe_load('''
model_name_or_path: Qwen/Qwen4-35B-A3B
text_only_model: true
tokenizer_subfolder: tokenizer-compat
attn_implementation: sdpa
moe_balancing: none
expert_parallel_size: 2
fp32_router: true
test_size: 0.05
loss_type: dapo
initial_min_log_prob: -0.5
per_device_eval_batch_size: 1
num_train_epochs: 1.0
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
learning_rate: 5.0e-06
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 10
max_prompt_length: 512
max_completion_length: 6144
logging_steps: 1
logging_first_step: true
dataloader_num_workers: 2
remove_unused_columns: false
dataloader_drop_last: true
use_peft: false
per_device_train_batch_size: 4
gradient_accumulation_steps: 1
max_steps: 20
save_strategy: 'no'
eval_strategy: 'no'
report_to: none
model_revision: c93e56b88723044caa5fb44d752795e41f7a0cc8
seed: 42
data_seed: 42
''')
config["dataset"] = [str(data)]
recipe = root / "config.yaml"
recipe.write_text(yaml.safe_dump(config, sort_keys=False))
record = root / "recording.json"
os.environ["REF_OUT"] = str(record)
print("Run directory", root, flush=True)
subprocess.run([sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                "scripts/benchmarks/reference/recording.py", "scripts/training/grpo/offline.py",
                str(recipe), "--output_dir=" + str(root / "trainer")], check=True)
result = json.loads(record.read_text())
if result["num_steps"] != 20 or result["samples_per_step_list"] != [8] * 20 or result["measured_from_step"] != 6:
    raise ValueError("Unexpected workload")
print(json.dumps({key: result[key] for key in ("samples_per_second_per_gpu", "tokens_per_second_per_gpu",
    "steady_wall_s", "peak_mem_allocated_gib", "peak_mem_reserved_gib", "time_to_window_s")}))
PYTHON
```

</details>

## What it builds on

Nothing beyond [Halo](https://github.com/whitecircle/halo/tree/f46dfdbb0bd1217101ed308fd449485d0602d01e), [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) and [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback/tree/40b436560ca83a8dba36114c22ab3c66e43f6d5e).

## Limits

Text only. Peak memory rose 0.11 GiB allocated and 7.74 GiB reserved. First step slowed by 0.092 s. Long-run convergence remains unverified. [Validation](qualification/README.md#additional-validation) found optional fixed-NB and model-copy failures.

## Acknowledgment

- Rules read and accepted by: @ajayjagan2511, 2026-12-06
- Rules read and accepted by: @Adex1927, 2026-12-06
