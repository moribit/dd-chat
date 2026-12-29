# Phase 2 INT8 research references

These are existing-PTQ exports of the fixed-seed 42 FP32 GRU64/128/256 experiments. They demonstrate format/runtime compatibility, **not successful conversation**. No new quantization scheme or Zinn operation was added. The three original `models/gru*.zinn` files remain unchanged and remain the CLI default.

Trained with DailyDialog-derived research data: distribute/use these references under **CC BY-NC-SA4.0**, with attribution to Li et al.(2017), *DailyDialog*, IJCNLP pp.986–995, and dd-chat preprocessing/training contributions(2026). Original source: https://aclanthology.org/I17-1099/ ; pinned mirror and terms in [dataset documentation](../../datasets/phase2/README.md) and [license notice](../../datasets/phase2/LICENSE). These are not cleared for commercial Mo-Bus deployment. This does not change the CC0 license of the original pilot weights.

`manifest.json` records exact bytes, SHA256 and source runs. Local FP32 checkpoints remain under ignored `runs/phase2/`; regenerate using the committed data script/configs. Checkpoints are not silently replaced by the INT8 references. All full FP32 generations and scoped model-based review ratings are in [Phase2 results](../../research/phase2/README.md).

```sh
zig build run -Doptimize=fast -- --model models/phase2/gru128-s42.zinn --temperature 0
SANITIZE=1 python3 scripts/verify.py --model models/phase2/gru128-s42.zinn
```
