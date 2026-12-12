# Live Minecraft crafting worker

This worker executes one normalized left or right click against the Minecraft Java Edition 1.11.2 crafting GUI. Each live episode runs in its own CPU container. The coordinator keeps the inventory, grid, cursor, and crafted-item counts between actions. The model receives the task, its conversation history, and the current native RGB screenshot.

Setup and worker startup verify the bundled copy of ForgeGradle’s original game JAR against Mojang’s published 1.11.2 client checksum. Java runs the derived ForgeGradle development client with Forge 13.20.1.2588 and Netherite’s bridge. The client opens a survival inventory or workbench, applies the game’s `Container.slotClick(..., ClickType.PICKUP, ...)` logic and renders an 854×480 PNG through the game’s OpenGL framebuffer. Mesa llvmpipe permits CPU-only execution. The task starts when its GUI is open. [Mojang’s release manifest](https://piston-meta.mojang.com/v1/packages/fa3f6d94a9fad648ff97d18fd710997261a421e8/1.11.2.json)

## Prepare the game bundle

Build the archive once with Docker, a licensed copy of Minecraft Java Edition, and a Hugging Face account with access to the private test set. Run these commands from the Bedrock-RL checkout. The host downloads the case file. Inside Docker, the builder checks out Netherite’s pinned 1.11.2 client, adds the Bedrock-RL bridge, and runs ForgeGradle with JDK 8. The first build downloads game assets and mappings from the upstream services. [Netherite bootstrap documentation](https://github.com/Infatoshi/netherite/blob/e78272703f38c823db917ea5e66ce336101499ae/docs/BOOTSTRAP.md)

```bash
WORKER_STATE="$PWD/.native-crafting/worker"
DATASET_REVISION=$(python -c 'from bedrock_rl.benchmarks.gui_crafting import DATASET_REVISION; print(DATASET_REVISION)')
hf download afterquery-research/gui-computer-use-crafting eval/native-cases.json \
  --repo-type dataset --revision "$DATASET_REVISION" --local-dir "$WORKER_STATE"
docker build -t bedrock-crafting-bundle-builder examples/gui_crafting_test/runtime
docker run --rm --user "$(id -u):$(id -g)" \
  --volume "$WORKER_STATE:/output" bedrock-crafting-bundle-builder
```

The build starts a temporary game client to capture its classpath and writes `.native-crafting/worker/native-crafting.tgz`. The archive contains the official client JAR, Java dependencies, game assets, and private test inventories. Keep it private. If you run the evaluator on a different machine, copy the archive there and use `--bundle PATH` to point to it.

## Run the game containers

Follow the full evaluation command for local Docker or add `--backend modal` to run on Modal CPUs. Each container starts one Java client, requests two CPU cores and 4 GiB of memory, and unpacks the archive into its own writable directory. The evaluator checks the worker’s game version and official JAR verification before sending model actions. `--n-concurrent` sets the maximum number of episode containers. Model and Hugging Face credentials stay on the evaluator. [Run the full evaluation](../README.md#run-the-full-evaluation) · [Modal setup](../README.md#run-the-game-on-modal-cpus)

## Episode API

| Request | Payload | Response |
| --- | --- | --- |
| `GET /health` | None | Release ID, game version, verified client, case count and ordered dataset-ID checksum |
| `POST /start` | `{"case_index":0}` | Initial `frame_b64`, opaque `state`, and `solved` |
| `POST /step` | `{"state":<prior state>,"action":{"action":"left_click","coordinate":[410,687]}}` | Updated `frame_b64`, `state`, and `solved` |

The evaluator supplies the container's authentication headers on all three requests and uses JSON for POST. Decode `frame_b64` as standard base64 PNG data. Coordinates are integers from 0 to 1000 relative to the whole screenshot. The native GUI determines the slot under the pointer. Repeating a request with its original input state retries that transition. The coordinator enforces the per-case budget.

Success requires picking up the matching item from the crafting-result slot and placing the required crafted quantity into the hotbar. Any of its nine positions counts. The worker tracks credit through stacks and ingredient consumption, including recipes that start with a pre-existing copy of the desired item. Closing the GUI is unnecessary.

The evaluator checks a SHA-256 digest of all 633 case definitions in the bundle against the pinned dataset. Each worker repeats the check on its extracted cases before starting Java. This covers the materialized inventories, grid sizes, target items and required quantities. The evaluator keeps these fields out of the model input. The dataset includes instructions for regenerating each case’s minimum click sequence and move cap. [Reproduce the move limits](https://huggingface.co/datasets/afterquery-research/gui-computer-use-crafting/blob/main/tools/minimum_moves/README.md)

Runs created before Bedrock recorded the case digest remain readable. Start a new output directory to score episodes with verified case definitions.
