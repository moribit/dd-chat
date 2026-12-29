# dd-chat

**dot dash chat** — tiny, fully local autoregressive chat research on [Zinn](https://github.com/moribit/zinn).

Research goal: **Small model. Small device. Real conversation.**

The first executable pipeline trains a character GRU, exports INT8 weights and generates characters through Zinn on an offline Pure Zig CLI. **Current pilot models do not produce reliable, meaningful conversation.** They are numerical/integration baselines, not a finished chat product. There are no hardcoded replies, inference APIs or cloud models. Mo-Bus is a future integration target; dd-chat is independent of its firmware.

## Quick start

Zig **0.17.0** is the verified version. Setup downloads public Zinn once at the pinned published revision; the executable itself requires no network.

```sh
sh scripts/setup-zinn.sh
zig build test
zig build run -Doptimize=fast -- --model models/gru64.zinn
```

Interactive commands: `/reset`, `/quit`; Ctrl-C terminates generation. Example options:

```sh
zig build run -Doptimize=fast -- --model models/gru64.zinn   --prompt HELLO --temperature 0 --top-k 8 --top-p 1   --repetition-penalty 1 --max-length 64 --seed 42
zig build run -Doptimize=fast -- --info
zig build run -Doptimize=fast -- --benchmark
```

An actual GRU64 greedy output, showing the present quality failure:

```text
> HELLO
THAT IS A LIKE THE SOMETHING TO SOMETHING TOUND.
```

The same bad output occurs in FP32; INT8 is not the main limitation. All96 fixed-probe outputs are retained in [benchmarks](benchmarks/). Unknown answers and multi-turn context are not reliable yet.

## Initial models

Single-layer reset-after GRU,49-character/control vocabulary, one-hot input, linear head, INT8 row-scaled weights. Measured on Apple M2, Zig 0.17.0 `fast`; throughput excludes sampling/I/O. State is included in workspace.

| Model | Parameters | Full model | Workspace | Host steps/s | Test PPL FP32 / INT8 |
|---|---:|---:|---:|---:|---:|
| GRU32 | 9,585 | 11,304 B | 128 B | 561,180 | 6.493 / 6.465 |
| GRU64 | 25,265 | 28,328 B | 256 B | 195,392 | 5.900 / 5.875 |
| GRU128 | 75,057 | 80,808 B | 512 B | 54,727 | 5.909 / 5.903 |

[Results](docs/results.md) include runtime/LUT/tokenizer sizes, RAM limits, training curves, quantization comparisons, all generation dumps and unmeasured items. These are desktop results, **not ESP32-S3 performance claims**. Host workspace reservation is currently 1024B; stack high-water and total MCU RAM are unmeasured. See [model manifest](models/manifest.json) for checksums.

## Training and export

Python/PyTorch training is separate from inference. CPU was tested on Apple Silicon; MPS selection is available but unverified.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r training/requirements.txt
.venv/bin/python -m training.train --config configs/gru64.json
.venv/bin/python -m training.export runs/gru64/best.pt models/gru64.zinn
zig build -Doptimize=fast
.venv/bin/python -m training.evaluate --name gru64
```

The pilot contains 175 explicitly authored conversations, with semantic families split into 131/22/22 records. It is deliberately small and insufficient for the quality goal. [Dataset provenance/license](datasets/README.md), [training reproduction](docs/training.md) and [evaluation protocol](docs/evaluation.md) document seeds, splits, early stopping and failed experiments. Large checkpoints and regenerable runs are ignored.

## Zinn and embedding

[Research](docs/research.md) audits pinned current Zinn and [pico-chat](https://github.com/VMelville/pico-chat) sources. pico-chat inspired the size question; its code/weights were not transplanted and its unpublished training details are not assumed.

Generic GRU, model loading, integer math, LUTs and state are implemented in Zinn and published on its main branch. Existing Dense/CNN/checkpoint formats remain unchanged. The setup script pins [Zinn commit `759525e`](https://github.com/moribit/zinn/commit/759525e4ebb18d5b664ac73d4193b6e04e10e6e3). [The original patch](patches/zinn-recurrent.patch) remains as a record of the initial extension. [Model format](docs/model-format.md) links the authoritative specification in Zinn.

The [portable C example](examples/portable-c/) wraps the optional Zinn C backend; its greedy outputs match Zig for ASCII probes. [ESP-IDF sample](examples/esp-idf/) embeds immutable weights in Flash. ESP-IDF and ESP32-S3 hardware were unavailable, so target compilation,30 tokens/s,200 ms latency and power targets remain unverified. [Integration guide](docs/integration.md) covers memory ownership, cancellation and Deep Sleep state/history strategies. No Mo-Bus integration or pet growth system is included.

## Tests

```sh
zig build test
zig build -Doptimize=fast
SANITIZE=1 python3 scripts/verify.py
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
zig build --build-file deps/zinn/build.zig test
```

Zig/C/Python 64-step traces match every logit and state byte on all three models; parser/rounding/state/input/seed/bounds checks and small training smoke pass locally. Linux/macOS GitHub Actions is configured but has not run remotely. [Architecture](docs/architecture.md) explains current decoding and session policies.

## Limits and next work

Improve the corpus and FP32 conversation quality first. LSTM/projection comparisons, larger diverse datasets, recurrent INT4/QAT, model classes 8–512KiB, full C sampling parity, blinded quality scoring and real-device memory/power studies remain open. The Python model definition accepts LSTM baselines, but current Zinn export/runtime supports GRU only. This is an initial research implementation, not completion of every planned phase.

## License

Code: [MIT](LICENSE). Authored pilot data and distributed pilot weights: CC0-1.0. Zinn and its dependencies retain separate notices. See [models](models/README.md) and [dataset](datasets/README.md).
