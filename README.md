# bedrock-rl

Build and train AI agents in Minecraft.

![A blocky soldier rests beneath a snowy stone arch while a lantern glows toward a distant violet castle](docs/assets/header.png)

Powered by [Netherite](https://github.com/Infatoshi/netherite) for deterministic
C/CUDA Minecraft simulation and [verl](https://github.com/volcengine/verl) for
distributed reinforcement learning.

Define a world and its reward once, generate reproducible train/dev/test
episodes, then use your own harness or a shipped SFT, SDFT, SDPO, OPD/MOPD,
or verl-backed RL trainer.

The Minecraft environment is the product. Tools, context policy, hints, state
capture, reward, model, and trainer are replaceable components.

Choose the pixels per task. The strip below compares the semantic view,
deterministic redistributable textures, and official textures extracted
locally from a Minecraft client jar you own:

![Example Minecraft observations in semantic, Netherite procedural, and Minecraft official views](docs/assets/views.png)

## Quick start

Use Python 3.11 or newer for the CLI. Start Docker for local workloads.

```bash
git clone https://github.com/michaelbf16/bedrock-rl bedrock-rl
cd bedrock-rl
uv sync
```

Inspect an included generation and training recipe on the host.

```bash
uv run bedrock generate examples/equip_pickaxe_grpo/data.yaml --check
uv run bedrock train examples/equip_pickaxe_grpo/train.yaml --dry-run
```

Run eight scripted Minecraft episodes with the CPU runtime.

```bash
uv run bedrock smoke examples/equip_pickaxe_grpo/task.yaml
```

Workloads run in local Docker containers by default. Install the Modal extra,
run `modal setup`, and add `--backend modal` to run the same workload in your
Modal workspace. Commands invoked inside the Bedrock-RL workload image run
there directly. [Container backends](docs/architecture.md#container-backends)

## Bring your own task or dataset

For a live Minecraft task, write a YAML file with the initial world, the
instruction, and a success check. The built-in checks cover objectives such as
gaining an item, placing a block, or selecting a hotbar slot. Bedrock owns the
game loop. Use that same file in an [agent run](docs/custom-agents.md),
data generation or training. Add a Python component when you need a new
check, policy, or game runtime. [Task authoring guide](docs/tasks.md)

A recorded GUI dataset can be scored directly with the built-in vision
policy. Set `OPENAI_API_KEY` for your endpoint and put the replay in your
workspace.

```bash
uv run bedrock eval run --mode recorded --parquet replays.parquet --model YOUR_MODEL
```

Each row supplies a prompt, screenshots, and labeled clicks. The scorer
compares the model's clicks with the labels. Live GUI evaluation also needs a
runtime that can apply a click, render the next frame, and check success.
Bedrock starts one sandbox per model, case, and repetition. [Replay schema and live GUI interface](docs/architecture.md#gui-evaluation)

For training, pass a task and a generation or training manifest. Frozen RL
prompts include the task definition and initial state information needed to
recreate the episode. SFT uses demonstrations of the actions the model should
learn. The examples use `task.yaml`, `data.yaml`, and `train.yaml` by convention.
You can pass your own filenames. [Training guide](docs/training.md)

## Examples

| Example | What it demonstrates |
| --- | --- |
| [Equip a pickaxe](examples/equip_pickaxe_grpo) | Define a one-turn hotbar task, generate balanced splits, train with GRPO, and evaluate held-out worlds. The example includes the measured training curve and raw results. |
| [Farm one log](examples/farm_one_log_sdg) | Generate verified demonstrations in natural worlds, warm-start with SFT, and continue with RL. |
| [GUI crafting](examples/gui_crafting_test) | Use the original Java crafting interface in a per-episode sandbox, or score recorded next-click labels. The Java bridge and private game bundle reproduce this benchmark's behavior. |

![A verified farm-one-log trajectory replayed in three Minecraft views](docs/assets/farm_one_log.views.gif)

## Documentation

| Goal | Guide |
| --- | --- |
| Understand package boundaries and extension points | [Architecture](docs/architecture.md) |
| Make a Minecraft task and reward | [Tasks](docs/tasks.md) |
| Generate prompts or demonstrations and write a policy | [Synthetic data](docs/synthetic-data.md) |
| Launch locally, multi-node, or on Modal | [Training](docs/training.md) |
| Use or add a VLM family | [Models](docs/models.md) |
| Add tools, context management, guidance, or a harness | [Custom agents](docs/custom-agents.md) |
| Compare the implemented learning methods | [Training methods](docs/trainers.md) |

Start at the [documentation index](docs/README.md) for the complete short
path. Components such as tools, context policies, hints, probes, rewards,
generators, and harnesses are replaceable by `package.module:object` import
paths.

## Install only what you need

```bash
uv sync                         # task framework and CLI
uv sync --extra netherite      # Minecraft environment and rendering
uv sync --extra data           # dataset generation
uv sync --extra train          # local Hugging Face trainers and LoRA
uv sync --extra plot           # Matplotlib result charts
uv sync --extra modal          # submit jobs to Modal
```

These commands build and check the runtime in a host or cluster checkout.

```bash
uv run bedrock setup --runtime-only
uv run bedrock doctor --runtime-only
```

Full `bedrock setup` also installs the pinned training environment. The
container images include those dependencies.

The CPU Docker target covers task/data generation and remote-API
`bedrock trial` runs. The GPU target adds local vLLM evaluation and verl
training:

```bash
NETHERITE_SHA="$(cat patches/netherite/PINNED_SHA)"
docker build --target cpu --build-arg NETHERITE_SHA="$NETHERITE_SHA" \
  -t bedrock-rl:cpu .
docker run --rm bedrock-rl:cpu
```

The default CPU image uses deterministic procedural textures. To build a local
comparison image with Minecraft textures, use the owned-jar asset target; do
not publish that Docker image:

```bash
docker build --target cpu --build-arg NETHERITE_SHA="$NETHERITE_SHA" \
  --build-arg ASSETS=jar -t bedrock-rl:minecraft-official .
```

For a local resource pack, build a dedicated engine checkout:

```bash
uv run bedrock setup --runtime-only \
  --netherite-home /opt/netherite-faithful \
  --mc-jar /path/to/1.11.2.jar --texture-pack /path/to/faithful.zip
export NETHERITE_HOME_JAR=/opt/netherite-faithful
```

To run a training job on Modal, select the backend on the command line.
For multi-node training and persistent checkpoints, use the dedicated trainer launcher.

```bash
uv sync --extra modal
modal setup
uv run bedrock train examples/equip_pickaxe_grpo/train.yaml \
  --backend modal
# The experimental multi-node path requests two full 8-GPU H100 hosts here.
uv run bedrock train examples/equip_pickaxe_grpo/train.yaml \
  --modal --nodes 2 --gpu H100 --secret huggingface
```

For a resumable long run, add a stable ID such as
`--modal-run equip-pickaxe-01` and reuse it on relaunch. Completed checkpoints
and metrics are committed to the same durable run directory even when the
trainer exits with an error.

Modal multi-node support is experimental until `--modal-smoke` passes in your
workspace. The adapter normalizes `CUDA_VISIBLE_DEVICES`, brings up Ray on
every node, and uses CUDA, cross-node NCCL, and Ray probes before training.
Successful runs persist checkpoints, metrics, and trajectories in the
`bedrock-rl-runs` Modal Volume by default. Add `--rdma` only in a Modal
workspace with RDMA enabled; the portable default needs no workspace feature.

## License

This project is MIT licensed. Patched upstream dependencies retain their own
terms; see [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES). Minecraft is a
trademark of Mojang. bedrock-rl ships no client jar or extracted texture
atlas; the example gameplay capture was rendered in-game.
