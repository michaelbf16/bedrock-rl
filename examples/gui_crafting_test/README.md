# Evaluate a vision model on GUI crafting

The live test covers 633 starting inventories across 211 recipe-and-grid combinations in Minecraft Java Edition 1.11.2. A solve requires moving the requested quantity of freshly crafted output into the hotbar within twice the minimum click count. [Test questions](https://huggingface.co/datasets/afterquery-research/gui-computer-use-crafting/viewer/questions/test) · [Move limits](https://huggingface.co/datasets/afterquery-research/gui-computer-use-crafting/blob/main/tools/minimum_moves/README.md)

## Run the full evaluation

From the checkout, use Python 3.11+ and sign in with a Hugging Face account that has access to the dataset.

```bash
python -m pip install -e '.[data]'
hf auth login
```

Build the private game bundle once using your licensed Minecraft files. Its default location is `.native-crafting/worker/native-crafting.tgz`. Pass `--bundle PATH` to use another location. [Build instructions](runtime/README.md#prepare-the-game-bundle)

Start Docker. Set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `MODEL` for a vision model that supports function tools. Omit `--reasoning-effort high` to use the provider’s default.

```bash
bedrock eval run examples/gui_crafting_test/eval.yaml --model "$MODEL" --reasoning-effort high \
  --n-concurrent 2 --repetitions 3 --output-dir results/full-eval
```

Each episode gets a fresh game container, with up to two running at once. The coordinator sends the task, conversation history and latest screenshot to the model. It executes `computer` calls in response order, charging one move per attempted left or right click. An empty tool-call response ends the attempt. Use `--api responses` or `--api chat-completions` to override automatic API selection. [GUI evaluator](../../docs/architecture.md#gui-evaluation)

The command runs all 633 cases three times per model. In `results/full-eval/summary.json`, a complete single-model run has 1,899 `completed_episodes` and 633 paired cases. Read `paired_solve_rate` for the success rate. With multiple models, it covers cases completed by every model in all repetitions. Rerun the same command and output directory to resume. Per-turn actions, request IDs, and token usage are in `episodes.sqlite`.

The evaluator downloads pinned questions and move limits. Use `--dataset-dir PATH` for a local checkout, `--limit N` for a subset, or repeat `--model` to compare models on the same cases. The preset `bedrock eval gui-crafting` selects the same manifest.

## Run the game on Modal CPUs

Use the same bundle and model settings. The game runs on Modal and the coordinator makes the model calls.

```bash
python -m pip install -e '.[data,modal]'
modal setup
bedrock eval run examples/gui_crafting_test/eval.yaml --model "$MODEL" --reasoning-effort high \
  --backend modal --n-concurrent 2 --repetitions 3 --output-dir results/full-eval-modal
```

## Score clicks on recorded screenshots

Recorded scoring compares button and coordinates against all 6,340 reference clicks in 633 trajectories. A batch of clicks is compared in order, then the scorer shows the next recorded screenshot. Ending early leaves the remaining references uncredited.

```bash
bedrock eval gui-crafting --mode recorded --model "$MODEL"
```

The preset downloads the labeled test shard from the pinned dataset. The default Docker job uses your Hugging Face login and model credentials. Set `HF_TOKEN` for a private download with a custom image or cloud recorded job.

To score a local replay file, set `DATASET_DIR` to the absolute path of the dataset checkout. Use that directory as the job workspace so the container can read the file.

```bash
REPLAY="$DATASET_DIR/replays/test-00000-of-00001.parquet"
bedrock eval run --mode recorded --model "$MODEL" --workspace "$DATASET_DIR" --parquet "$REPLAY"
```

The Python example accepts a local `predict(prompt, image)` function that returns a click or list of clicks. It also reads the separate question-only Parquet.

```bash
python examples/gui_crafting_test/evaluate.py --parquet "$REPLAY" --policy constant_click:predict
python examples/gui_crafting_test/evaluate.py --parquet "$DATASET_DIR/questions/test.parquet" --list-questions
```
