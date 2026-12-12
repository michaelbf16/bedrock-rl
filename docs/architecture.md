# Architecture

bedrock-rl separates reusable agent contracts, the Minecraft runtime adapter,
synthetic-data generation, and training. Imports point from general contracts
toward concrete workflows:

```text
core                         dependency-light agent and trajectory contracts
  └── env                    task loading, episodes, observations, reward
      └── adapters/netherite Minecraft computer tool and engine integration
          └── sdg            generation runtime and scripted experts

adapters/verl                verl integration over core + env + Netherite
train                        standalone trainers over those runtime layers
eval                         paired evaluation and reporting
cli + launch                 user and infrastructure front ends
```

`core` does not import the environment, adapters, SDG, or trainers. `env` does
not import adapters, SDG, or trainers. Adapters do not import product workflows.
SDG may use `core`, `env`, and adapters, but not the CLI, launchers, evaluation,
or trainers. Architecture tests enforce those directions.

## Package ownership

| Path | Sole responsibility |
| --- | --- |
| `bedrock_rl/core/` | Generic messages, tools, context, guidance, state, reward, task, run, harness, and trajectory contracts. |
| `bedrock_rl/env/` | The patched Minecraft engine lifecycle, task schema, snapshots, observations, perception, and world data. |
| `bedrock_rl/adapters/netherite/` | Translation between the generic contracts and Netherite's computer tool, chat format, probes, and live environment. It contains no data-generation policy. |
| `bedrock_rl/adapters/verl/` | verl agent-loop, token-segment, console, and distillation integration. |
| `bedrock_rl/sdg/` | Samplers, executors, rejection accounting, writers, privileged guidance, replay media, and the Netherite demonstration pipeline. |
| `bedrock_rl/sdg/policy/` | Scripted Minecraft expert behavior. `execution/` advances certified plans; `progression/` composes longer objectives. |
| `bedrock_rl/train/` | SFT, SDFT, SDPO, self-distillation, rollout, PEFT, and export implementations. `sft_data.py` is trainer-owned input validation and lazy encoding. |
| `bedrock_rl/eval/` | GUI rollouts and checkpoints, trial execution, paired summaries, clustered confidence intervals, and plots. |
| `bedrock_rl/config/` | Training configuration, overrides, and path resolution shared by front ends. |
| `bedrock_rl/cli/` | Implementations of user-facing `bedrock` commands. |
| `bedrock_rl/launch/` | Local/cluster and Modal launch adapters; it may use config but not CLI internals. |
| `bedrock_rl/templates/` | Shipped chat, DeepSpeed, and verl configuration data. |

The modules directly under `bedrock_rl/` are intentionally small shared
facades rather than an unowned utility directory: `data.py` handles common
serialization, `lora.py` owns adapter metadata, `models.py` owns the model
registry, `reporting.py` owns metrics presentation, and `resources.py` resolves
checkout and wheel resources.

## Repository ownership

| Path | Contents |
| --- | --- |
| `.github/workflows/` | CI only. |
| `THIRD_PARTY_LICENSES/` | Notices for vendored or patched dependencies. |
| `bin/` | Shell launchers for setup and GPU training environments. Python product commands belong in `cli/`; Python build utilities belong in `tools/`. |
| `docs/` | Maintained user and contributor guides; `docs/assets/` contains only media referenced by those guides. |
| `examples/` | Complete runnable workflows, each owning its task, generation, training, and evidence files. |
| `patches/` | Ordered, pinned upstream Netherite and verl changes consumed identically by setup, Docker, and CI. |
| `requirements/` | The separately pinned accelerator environment. |
| `tests/` | Behavioral and architecture-contract tests. They remain flat because CI and cross-test fixtures use their stable module names; group by product prefix, not cosmetic directories. |
| `tools/` | Repository/build maintenance utilities that are not user-facing commands. |

Generated datasets, snapshots, checkpoints, logs, and run outputs stay outside
the package and Git history. Writers replace final outputs atomically. Accepted
rows retain world and decision seeds plus component provenance so executor
parallelism does not change reproducibility.

## Extension points

Generation YAML selects a sampler, generator, executor, and writer by
`package.module:object` import path. A custom project can replace any one of
those components. Task YAML remains declarative and owns the episode's world,
budgets, failure conditions, and reward checks; generation code must not weaken
those checks to fill a dataset.

The checked-in examples use conventional filenames—`task.yaml`, `data.yaml`,
and `train.yaml`—but commands accept explicit YAML paths with any name.

## Container backends

Generation, training, trials, evaluation summaries, model checks, engine
smoke tests, rendering, and snapshot creation run in local Docker containers
by default. Setup, inspection, manifest checks and dry runs use the host by
default. An explicit backend can run setup or inspection in a container.
Commands launched inside the Bedrock-RL workload image execute there directly.

```bash
bedrock generate examples/equip_pickaxe_grpo/data.yaml dev
bedrock generate examples/equip_pickaxe_grpo/data.yaml dev --backend modal
```

Set `--workspace DIR` to the project directory containing your manifests,
inputs, custom Python components and outputs. Docker mounts the workspace.
Modal uploads the workspace and copies new or updated files back after the
command finishes, including checkpoints written before an ordinary failure.
Use `--image IMAGE` for custom dependencies and repeat `--forward-env NAME`
for individual environment variables your job needs. Use `--job-cpus`,
`--job-memory-mb`, `--job-gpu`, or `--job-timeout` to request resources.
Training and vLLM checkpoint evaluation select the GPU runtime automatically.
Custom Modal job images need Python 3.11 or later and the `sleep` command.

Choose a workspace that contains every output, including paths specified in
generation YAML and `--set` overrides. Relative generation paths start at the
manifest directory. For the included examples, run from the checkout root so
the manifests and their shared `data/` directory stay in the same workspace.

For GPU training and evaluation, Docker uses the host's
`CUDA_VISIBLE_DEVICES` allocation by default. Docker exposes those devices
to the container, where CUDA numbers them from zero. Use `--job-gpu device=1,3`
to select host GPUs explicitly. An explicit `--env CUDA_VISIBLE_DEVICES=...`
or `--forward-env CUDA_VISIBLE_DEVICES` sets the mask inside the container.
Stock Docker training also inherits `RAY_ADDRESS`, `NNODES`, and
`GPUS_PER_NODE` when set.

Docker jobs handle SIGTERM through the same cleanup path as Ctrl+C. The
stock image also runs the command under GNU `timeout` with the time left
after the build, so its deadline survives a coordinator crash. Custom job
images run the command directly and rely on the coordinator for timeouts.

To run a batch of independent commands, put one argument list per entry in
`jobs.yaml`. Docker mounts the same writable project directory in every
container. Give each job its own output paths. Bedrock checks trial outputs
declared locally before launch. Trials can append to the same `.jsonl` file
when `--n-concurrent 1` runs them in sequence.

```yaml
- [trial, run-a.yaml, --output, results/a.json]
- [trial, run-b.yaml, --output, results/b.json]
```

`bedrock batch jobs.yaml --n-concurrent 2` runs up to two job containers at
once. Add `--backend modal` to run them on Modal. Concurrent Modal jobs can
return the same seed snapshot when its contents and permissions match.
On a conflicting edit, Bedrock preserves the local file and prints the
location of the downloaded result archive.

In Python, a `ContainerJob` defines the command, image and workspace.

```python
from pathlib import Path
from bedrock_rl.launch import ContainerJob, get_backend

job = ContainerJob(
    command=("python", "-m", "my_project.generate"),
    image="python:3.12-slim",
    workspace=Path("my-experiment"),
)
backend = get_backend("docker")
exit_code = backend.run(job)
```

`get_backend("modal")` selects Modal. `backend.run_many(jobs, max_concurrent=2)`
returns each command's exit code in input order.
For HTTP runtimes, `backend.prepare_service(spec)` returns a context-manager
factory. Each `with factory() as (url, headers)` provisions one service and
releases it on exit. A project can supply its own backend factory by Python
import path to `get_backend` or `--backend`.

### GUI evaluation

For a recorded next-click evaluation, give Bedrock a local replay and a model.
Run this from the directory containing the shard, with credentials for the
model endpoint available in the environment.

```bash
bedrock eval run --mode recorded --parquet replays.parquet --model YOUR_MODEL
```

Each Parquet row has four fields.

| Field | Value |
| --- | --- |
| `trajectory_id` | An identifier for the recorded episode. |
| `prompt` | Plain text or a list containing one user message with text content. |
| `images` | A list of structs with encoded image `bytes`, one frame before each action plus the final frame. |
| `actions` | A list of reference clicks. Each has an `action` of `left_click` or `right_click` and an integer `coordinate` pair in the range 0–1000. |

The scorer reports per-click agreement and the fraction of trajectories
whose clicks all match. A manifest can select a custom policy. If a benchmark
provides a default shard through `recorded_parquet()`, the caller can omit
`--parquet`.

For a live evaluation, `bedrock eval run` reads benchmark and policy components through the same
`ComponentSpec` import mechanism as generation. For a light-panel task with a
custom visual policy, an evaluation manifest can select both from an installed
Python package.

```yaml
benchmark: my_project.light_panel:LightPanelBenchmark
policy:
  type: my_project.light_panel:PixelPolicy
  config:
    color: amber
```

```bash
bedrock eval run eval.yaml --model pixel-policy --dataset-dir ./panels \
  --n-concurrent 4 --output-dir ./panel-results
```

The benchmark's `load_cases(directory, seed)` supplies an ordered list of cases.
Each has a unique `trajectory_id`, a `case_index`, a `prompt`, and a nonnegative
`max_moves`. IDs may be nonempty strings or integers. The evaluator treats
`42` and `"42"` as the same ID. A panel task could allow three clicks on one panel and five on
another. Its `verify_runtime(worker, all_cases)` can inspect a service-specific
endpoint to check the layout and return the runtime release identifier.
The benchmark supplies a `metric` label. It can declare additional settings
that affect checkpoint compatibility in a `checkpoint_settings` dictionary.

The service accepts `POST /start` with a case index and `POST /step` with the
previous state and an action. Each response contains `ok`, `solved`,
`frame_b64` (a base64-encoded PNG), and a JSON `state` containing the matching
`case_index`. The evaluator decodes each frame before committing the step.
A step reconstructs the supplied state so a restarted evaluator can apply a
saved action. The runtime determines success. The evaluator enforces each
case's move cap and reports solve rates for cases completed by every model.
`summary.json` identifies the source and split digest. For a benchmark that
declares a pinned revision, default downloads also record that revision.

The evaluator creates one policy per model, passing the model ID and the
constructor settings from the manifest. Its
`predict(prompt, image_bytes, *, transcript)` method returns an ordered
`actions` list and a list of `transcript_delta` entries. The evaluator checks
the goal and move budget after each call. An empty list ends the episode.
Policies that return a single `action` are also supported.
A policy can expose its API name as `api` and release resources in `close()`.
Omitting the policy selects the built-in OpenAI SDK vision policy. The
[light-panel integration test](../tests/test_gui_benchmark_cli.py) exercises a
custom benchmark and pixel-reading policy against an HTTP test service.

For live evaluation, the benchmark's `service_spec(bundle)` returns an
`HTTPServiceSpec` describing the runtime's image, command, resource limits
and mounted files. Use `--bundle PATH` when the service needs an asset
archive outside its default location. The evaluator starts a container for
each model, case, and repetition, verifies the runtime, and removes the
container at the end of the episode. Docker runs the containers locally by
default. Its service image must include GNU `timeout` (part of coreutils)
to enforce the container lifetime if the evaluator exits. `--backend modal`
uses the same service definition in Modal.
`--n-concurrent` limits the number of simultaneous episode containers.
