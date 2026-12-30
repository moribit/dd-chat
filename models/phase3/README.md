# Phase3 research references

Existing single-layer GRU128, character vocabulary49, unchanged ZNR1/INT8 PTQ. These two checkpoints are the CE-only short-question curriculum controls, selected on validation metrics for each training seed. They improve some FP32 style/ending measures but **do not meet conversational success criteria**. They frequently produce generic negatives/uncertainty and are not new production defaults.

The original model files/defaults remain unchanged. Constant-context prototypes remain FP32-only because the benefit did not justify new Zinn operators or a format extension. These files are compatible with the existing Zig/C runtime; no new inference engine is included.

Models inherit the DailyDialog-derived pretraining/research conditions: **CC BY-NC-SA4.0**, attribution to Li et al.(2017), DailyDialog, IJCNLP pp.986–995, and dd-chat research modifications(2026). See [source/terms](../../datasets/phase2/README.md). The new authored96-record grounding exercises are CC0, but that does not make pretrained model weights commercially cleared. Original CC0 pilot weights remain separate.

`manifest.json` records exact model bytes/hashes. [Native-output audit](../../research/phase3/native-check.json) shows only58%/76% exact FP32-vs-INT8 greedy sentence agreement over50 fixed cases. Do **not** transfer FP32 semantic ratings to INT8 without new review. All integer engines still match exactly on fixed numerical traces.

```sh
zig build run -Doptimize=fast -- --model models/phase3/ce-gru128-s42.zinn --temperature 0
```

All native and FP32 successes/failures are retained in the [study](../../research/phase3/README.md). Model checkpoints under `runs/phase3` are local/regenerable and ignored by Git.
