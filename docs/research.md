# Phase 0 — public-source audit

Audited 2026-12-30 (JST), before selecting the first recurrent extension.

## Pinned sources

- [Zinn](https://github.com/moribit/zinn/tree/6e9a53fb314ff2bf6ff8b4e3860255fcd7003307), main at acquisition: `6e9a53fb314ff2bf6ff8b4e3860255fcd7003307`.
- [pico-chat](https://github.com/VMelville/pico-chat/tree/cb4b6db50885ae7da22d8e74c4bf4cbf03fc3dd2): `cb4b6db50885ae7da22d8e74c4bf4cbf03fc3dd2`.
- [Zinn MNIST Web](https://github.com/moribit/zinn-mnist-web): integration reference only; its manifest pins an older Zinn revision.

## Zinn findings

`src/` holds compile-time models, integer inference, training, export, data, host and RL modules. `src/kernels/` contains dense kernels; `build_support/` exposes consumer build integration. `examples/` includes XOR, MNIST MLP/CNN, desktop UI, integration and CartPole. `tests/` includes shell integration and compile-fail cases, `tools/` host tools, `vendor/` board support, `docs/` APIs and measured reports.

The manifest requires Zig >=0.17.0; README and CI use 0.17.0. This project pins 0.17.0 for verification (system default is 0.17.1).

`Definition`, `ImageDefinition`, `Dense`, `Sequential`, Conv2D and AveragePool2D use compile-time dimensions and read-only parameter arrays. `infer.zig` is the minimal integer-only entry. `Workspace` is caller-owned; MCU inference requires no heap or runtime graph interpreter. Training/host tools are separate. Export emits specialized Zig source referencing Zinn operations. The existing `.zinn` file is **FP32 training checkpoint v1**, magic `ZINNf32\x01`, fixed 32-byte header, float parameters, trailing checksum, schema checks (`src/train.zig`). It is not a generic recurrent inference container. Keep this checkpoint format unchanged and introduce a distinct magic for recurrent inference.

INT8 inputs/activations and signed INT8 or packed two's-complement INT4 weights are implemented. INT4 packs low nibble first; odd final high nibble is zero. Dense/Conv accumulation is i32, with compile-time overflow bounds. Requantization uses i64 multiplier/shift, nearest/ties-away rounding and saturation. Zero points/scales are explicit. ReLU is available for integer inference. Training has float operations; integer recurrent sigmoid/tanh/softmax are absent. Existing fixed-point contract is in `docs/quantization.md`. No recurrent cells, embedding lookup, projection-with-recurrent-state API, or runtime recurrent model loader were found.

Dense is output-major and Conv HWC; model accessors expose weights/biases. Existing code is portable scalar Zig with compiler optimization; no explicit SIMD recurrent kernel exists. RV32EC board/build support and final ELF memory checks are target-specific and separated from inference. No portable C inference backend or supported C ABI exists in this revision. Existing Web demo demonstrates Zig/Wasm integration, not ESP-IDF support.

`zig build test` covers unit/golden tests, training, data, CNN, RL, protocol and compile-fail dimensions/overflow/quantization cases. E2E and project-specific integration scripts cover export/reference identity and deployment capacity. Benchmarks distinguish host measurements from unverified hardware claims. We must rerun these tests and preserve the old APIs.

## pico-chat findings and limits

README states projected LSTM, cell size 40, projection 18, 4,761 parameters, INT8 weights plus one byte scale per row: 4,761 + 204 = 4,965 bytes. `pico.wasm` is 5,504 bytes, including executable/model, not solely weights. Vocabulary has 16 IDs: ID 0 start/end; newline, Japanese punctuation, long vowel and the limited hiragana in `index.html`'s `letters`. The displayed space at index 0 is the sentinel, not a normal output space.

Browser code calls `step(0)`, consumes each input character plus newline, then feeds each returned ID back until ID 0 or 60 characters. `step` returns one token ID; JS has no temperature/top-k/top-p logic. Hidden-state/reset semantics, selection method inside Wasm, exact gate order, projection equation, scale encoding, activation approximation, rounding, memory layout and binary shrinking techniques **cannot be established from the published source**. We do not infer these from file size or assume standard LSTM equations. No training code, original training data, seeds or export source is published in the checked revision. License is MIT (2026 Melville). No implementation or model weights are copied into dd-chat.

## Decision and required additions

Start with one-hot, single-layer PyTorch-compatible GRU (r,z,n reset-after). Compare hidden 32/64/128, then LSTM/projection only if evidence warrants them. One-hot lookup avoids an extra embedding table and retains small vocab portability. Add generic recurrent model validation/loading, caller-owned state/workspace, INT8 row-scaled matvec, Q15 state, Q12 gates/logits and sigmoid/tanh LUT to **Zinn**, on `feat/recurrent-inference`. No chat vocabulary or response logic belongs there. Add a new documented `ZNR1` inference profile alongside unchanged checkpoint v1. Portable C backend follows the same specification and test vectors if completed. LSTM, embedding, INT4 recurrent, QAT and architecture D are follow-up experiments, not silently implemented substitutes.

The initial corpus is deliberately a small authored pilot. It does not satisfy the later 1k–100k dataset scale studies. Held-out semantic families and unselected generation dumps will expose quality limits before expanding it.
