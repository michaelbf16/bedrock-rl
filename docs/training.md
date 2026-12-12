# Launch training

Training consumes a task and generated data. It does not redefine the world
or its reward.

Generate the requested split first, then create a training manifest. The
examples call it `train.yaml`, but `bedrock train` accepts any YAML path and
does not register or infer configs by filename:

```bash
uv run bedrock generate path/to/dataset-plan.yaml train
```

```yaml
trainer: rl
task: objective.yaml
model: qwen3-vl-2b
steps: 40
algorithm: rloo

train_bs: 8
rollout_n: 4
micro_bs: 4
model_len: 32768
save_freq: 10
```

Inspect the resolved command before allocating a GPU:

```bash
uv run bedrock train path/to/learner.yaml --dry-run
```

For local training, use Docker on an x86-64 Linux host with NVIDIA GPU support.
The training workload runs in the GPU image with the pinned verl/vLLM stack.

```bash
uv run bedrock train path/to/learner.yaml
```

Use `--set steps=2` for a short smoke run. To see every accepted setting for
a trainer, run `uv run bedrock train --knobs rl` and replace `rl` with `sft`,
`sdft`, `sdpo`, `opd`, or `mopd`.

## Choose a method

| `trainer` | Use it for |
| --- | --- |
| `rl` | verl-backed GRPO, RLOO, REINFORCE++, ReMax, or GSPO loss |
| `sft` | supervised training on successful interactions |
| `sdft` | on-policy self-distillation from demonstrations |
| `sdpo` | self-distillation with static or per-turn private guidance |
| `opd` | on-policy distillation from one separate teacher |
| `mopd` | routed on-policy distillation from several teachers |

The exact losses and method-specific constraints are in [Training
methods](trainers.md).

ReMax and REINFORCE++ use the outcome of the whole episode, including when
the last token belongs to a tool result. The patched verl estimators pass that
reward back across observations and train only on eligible assistant tokens.
If you maintain your own GPU image or verl checkout, include
`patches/verl/0004-multiturn-outcome-returns.diff` before using these methods.

With a bounded image history, multi-turn SFT expands each full conversation
into one causal prefix per assistant action. Each prefix uses the images
available before that action and applies loss only to its final response.
Rows already marked `loss_last_assistant_only: true` keep their chosen target.
Self-distillation harvests use the same prefixes: `kept` and `yield` count
accepted episodes, while `examples` counts supervised actions. The launcher
requires a fresh receipt from that harvest before starting SFT; an empty run
preserves the previous successful dataset. Each successful invocation retains
its own `accepted.parquet`. The conventional dataset filename points to the
latest successful harvest, while SFT reads the immutable invocation file.

Hub-backed LoRA checkpoints and exported verl adapters record the base model's
repository and exact revision, including when training loaded a local Hub
cache snapshot. Moving the adapter to another host reloads that same commit.
An adapter trained on custom local weights still names those local weights;
move the base checkpoint too and update its reference when relocating it.
The standalone vLLM sampler defaults to spawned workers so processor or model
setup can initialize CUDA before the rollout engine starts.

## GPUs and clusters

Local Docker jobs use the devices in the host's `CUDA_VISIBLE_DEVICES`
allocation. If it is unset, Docker exposes all GPUs. To select devices
explicitly, use `--job-gpu device=0,1`. Device numbers inside the container
are local. For example, if the host exposes cards 3 and 5, leave
`cuda_visible_devices` unset or use `0,1` in the YAML or `--set`.
Explicitly passing `CUDA_VISIBLE_DEVICES`
with `--env` or `--forward-env` also overrides automatic selection.

Training with the stock Docker image inherits `RAY_ADDRESS`, `NNODES` and
`GPUS_PER_NODE` from the host. Explicit `--env` and `--forward-env` settings
take precedence. For a custom image, pass the settings you need explicitly.

To run the same workload in a Modal container, use `--backend modal`. For
multi-node training or a durable checkpoint volume, the dedicated `--modal`
launcher packages the manifest and referenced project files from the
Bedrock-RL checkout.

```bash
uv sync --extra modal
modal setup
uv run bedrock train path/to/learner.yaml --backend modal
uv run bedrock train path/to/learner.yaml --modal --nodes 2 --gpu H100
```

Give a long run a stable output identity with `--modal-run RUN_ID`. Repeating
the same command with that ID reuses its durable output directory and asks SFT
or verl to resume from any complete checkpoint already there. The launcher
commits checkpoints and metrics on trainer failure before propagating the
error; a resume can only continue from checkpoints the trainer had actually
written.

Visual verl rollouts create private frame scratch space automatically and
require one rendered observation after every computer turn. Set
`brl_frames_root` only when that scratch location must live on a specific
filesystem; leaving it unset does not disable per-turn pixels.

The image is locked to CUDA 13.0, PyTorch 2.10.0 and vLLM 0.17.1.
It requires an NVIDIA driver supporting CUDA 13 (580 or newer).
The compatible FlashAttention wheel is built for that same Torch/CUDA ABI.
Transformers remains on 4.57.6 for vLLM compatibility; setup and Docker apply
the upstream CVE-2026-9856 template-path checks, and standalone processor
loads enable the same save validation. Re-run setup after reinstalling the
training environment.

The launcher rejects `B300` and the
ambiguous `B200+` selector because those may require a CUDA 13.1 runtime;
request `B200` explicitly when that family is intended.

Require `--modal-smoke` to pass in your workspace before treating the Modal
multi-node path as supported; it checks CUDA, cross-node NCCL, and Ray without
training. For a non-Modal multi-node verl job, start one Ray cluster, make the
engine and weights available at the same paths on every node, and set
`RAY_ADDRESS`, `NNODES`, and `GPUS_PER_NODE`.

## Metrics and evaluation

Every trainer writes JSONL metrics. The shared reporter sends the same
step-by-step metrics to W&B, while verl trainers can also write native
TensorBoard events:

```yaml
wandb: true
wandb_project: minecraft-agents
tensorboard: true
tensorboard_dir: outputs/tensorboard
```

### Evaluate full-weight verl checkpoints

By default, verl saves sharded training state for resume. In a full
fine-tuning manifest, enable `save_hf_model` to also save weights that
`bedrock eval trials` can load directly.

```yaml
out: checkpoints
save_freq: 10
save_hf_model: true
```

Each save writes a full copy to
`checkpoints/global_step_N/actor/huggingface` beside the training manifest.
Allow extra disk space per saved step and enough host memory to gather the
weights on rank zero. With LoRA, leave `save_hf_model` off and use the
adapter exported to the final checkpoint's `global_step_N/merged` directory.

For `path/to/learner.yaml`, evaluate step 10 on frozen dev rows from the
same workspace. Pass the original model as `--tokenizer` for a consistent
processor and chat template across comparisons.

```bash
uv run bedrock eval trials path/to/objective.yaml \
  --data path/to/dev_prompts.parquet \
  --model path/to/checkpoints/global_step_10/actor/huggingface -n 256 \
  -- --tokenizer qwen3-vl-2b --temp 0 --records-out outputs/dev_step10.records.json
```

### Compare policies

Each checkpoint evaluation shard runs up to eight Minecraft engines at
once, sharing its model across them. Use `--n-concurrent 2` to reduce host
memory use. With `--dp 4` that limit permits eight active games across four
shards. Bedrock restores input order before writing results and checks that
each planned row and sample appears exactly once in merged records.

New prompt rows carry the resolved task definition and its digest. Evaluation
checks that binding before opening an episode; `--task` must match its content,
even when the original file was edited in place. Records fingerprint the task,
hint text, selected prompt/image rows, rendered initial prompt, processor,
runtime, engine binary, patch/asset manifests, and restored snapshot.
Protocol v3 also fingerprints custom success, failure, and shaping code in
the configured import package and the implementing callable's package.
For a custom check, declare its additional scoring inputs in the task YAML:

```yaml
verifier_dependencies:
  modules: [world_score_helpers, scoring_package]
  files: [rules/scoring_table.json]
```

Evaluation hashes declared module files, Python and extension code inside
declared packages, and the bytes of each declared file relative to the task
YAML. The declaration belongs to the task and is independent of the check's
constructor arguments. Use `verifier_dependencies: {}` for a self-contained
check. Include out-of-package helpers, transitive scoring dependencies, and
local resources that affect the result. Newly generated rows record the
declared files' content digests. To move a task and those files, pass the
new YAML path to `bedrock eval trials`. The evaluator verifies those bytes
and opens the episode with the relocated task. Older rows without the
declared file digests need regeneration before relocating those files. Leave the declaration absent when a mutable external service
cannot be versioned. The records then carry an unverified verifier status,
which requires `--allow-legacy-protocol` for a descriptive comparison.

Regenerate older prompt files when possible. To deliberately evaluate rows
without a recorded task digest, pass `-- --allow-legacy-inputs`; the new records
retain an unverified frozen-task status. Pass `--allow-legacy-protocol` to
`bedrock eval summarize` for these inputs or historical records, including v2
records that predate verifier fingerprints. The JSON, CLI output, and plots identify the weaker
provenance. Historical and content-verified protocols cannot be mixed in one
paired comparison; opting in does not add fingerprints to old evidence.

Select checkpoints on dev. Run the sealed test set only after selection, and
compare it with the base model on the same cases. A successful launch or a
falling loss is not evidence that the Minecraft policy improved.
