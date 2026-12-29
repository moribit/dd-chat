# Reproduce training and export

Verified host: Apple M2, macOS arm64, Python 3.15, torch 2.16.0, numpy 2.6.0, Zig 0.17.0. CPU is the tested baseline; MPS and auto device selection are implemented but unverified. Different framework/device versions may change numerical results. Train/export are development operations, separate from the offline native runtime.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r training/requirements.txt
.venv/bin/python -m training.dataset
for h in 32 64 128; do
  .venv/bin/python -m training.train --config configs/gru${h}.json
  .venv/bin/python -m training.export runs/gru${h}/best.pt models/gru${h}.zinn
done
zig build -Doptimize=fast
for h in 32 64 128; do
  .venv/bin/python -m training.evaluate --name gru${h}
done
```

Each config records architecture, hidden size, seed, epoch cap, patience, batch size and LR. Seeds cover Python, NumPy and Torch. CPU uses one thread and deterministic algorithms. Fixed group-level split uses seed 42 and SHA256 sorting; reports record corpus SHA256 and exact IDs per split. No evaluation data calibrates quantization. Loss weights are assistant-response 1.0, nonresponse 0.15, padding 0; the report's weighted CE is not the same metric as response-only perplexity. AdamW weight decay .01, gradient clipping 1, LR .004, batch 32, max 500 epochs, patience 60. A validation improvement of .0001 selects a new best checkpoint; evaluation uses that checkpoint, never a test-selected epoch. Curve JSON records every epoch, including failed later epochs; larger models overfit earlier.

Checkpoint stores state dict, config and report. Export accepts weight-only Torch checkpoints with a narrowly allowed legacy TorchVersion object (early pilot checkpoint metadata); new checkpoints store plain version strings. Never load arbitrary external pickle checkpoints. Exporter's Python quantizer uses per-row max-abs symmetric [-127,127], rounds scales to Q20 and biases to Q12, and rejects coefficients beyond Zinn's bounds. There is no QAT or recurrent INT4 exporter yet.

`runs/` and `*.pt` are ignored; distributed small INT8 model files, authored corpus, configs, curves and metrics are committed. To train an LSTM FP32 baseline, set architecture `lstm`; exporter rejects it explicitly. MPS can be requested with `--device mps`, CPU is default. Smoke test uses `configs/smoke.json` and a distinct `runs/smoke` directory so it does not overwrite research models.

Environment issue observed: Torch import aborts with `Xbyak::Error` under the restricted execution sandbox. Training/tests were run with authorized local process execution outside that sandbox; this is not an inference network requirement. The native CLI and C verification run in the restricted environment.
