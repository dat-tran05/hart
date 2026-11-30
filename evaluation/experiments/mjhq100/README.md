# Reproduce the 100-prompt M3 Max run

The [published results](../../../docs/results/mjhq100/README.md) use the [fixed manifest](../../prompts/mjhq-eval100.jsonl), FP16, batch size 1, CFG 4.5, and the stored checkpoint weights. The runner alternates which model goes first across ten-prompt blocks. Each process warms twice and saves the timing, peak sampled Metal allocation, and PNG after each measured image. CLIP and generation FID run on CPU after all 200 images are available.

From the repository root, use the same Python environment and checkpoints described in the [evaluation guide](../../README.md). Place the 100 matching official MJHQ reference JPEGs in one directory, named by image ID. The run that produced the published results used dataset revision `15b0a659e066e763d0e9a6cd8f00e25f8af5e084`.

```bash
export MJHQ_REFERENCE_DIR=/path/to/100-matching-reference-jpegs
export HART_BLOCK_OUTPUT=evaluation-results/mjhq100-reproduction
mkdir -p "$HART_BLOCK_OUTPUT"
caffeinate -i .venv/bin/python -u evaluation/experiments/mjhq100/run_blocks.py >> "$HART_BLOCK_OUTPUT/progress.log" 2>&1 &&
  .venv/bin/python evaluation/experiments/mjhq100/summarize.py
```

Use a new output directory for a new measurement. To resume an interrupted run, use the same directory, checkpoints, prompts, and reference images. Run one process per output directory. The supervisor requires AC power and waits for nominal thermal state and normal memory pressure before starting a block. It checks the Mac every five seconds during inference and scoring. A fair thermal reading or sustained memory warning triggers a cooldown. AC loss, critical pressure, or a serious thermal reading ends the run.

The digest, `trials.csv`, and `summary.json` appear in the output directory. Pixel comparisons cover the complete set of 100 prompt pairs. The summarizer also checks earlier local baseline images when available.
