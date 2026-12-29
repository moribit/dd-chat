# Evaluation protocol

Freeze corpus groups and configs before test evaluation. Validation selects checkpoints; the test split comprises 22 conversations in 8 held-out semantic families. Teacher forcing compares all FP32/INT8 logits. Response CE/perplexity covers 758 assistant characters and TURN_END tokens, not user text or padding; KL/top-1 are on the same mask, maximum logit delta covers all unpadded sequence positions. The Python integer oracle computes exactly the deployed LUT/rounding/state equations. Scalar and vectorized oracle implementations are cross-checked, and 64-token traces compare every logit and state byte against Zig and C on all three trained models. This finite coverage is strong regression evidence, not proof for every possible model/input.

`tests/prompts.json` fixes eight probes: greetings, wellbeing, rain, name, loneliness, news, missing personal context and an odd unknown question. Every model runs all eight with greedy seed42 and temperature .8 seeds1/42/123, top-k8, max64, no repetition penalty. All 32 outputs/model are committed as JSONL; none are selected out. These probes include some training-family overlap and are a diagnostic suite, not an independent generalization score. Teacher-forced test families remain separate. FP32 greedy outputs are included on the same probes. Normal stop/length stop/repeat stop, empty fraction and unique reply fraction are automatic metrics. Training-reply sequence similarity is an approximate memorization diagnostic, not proof of novelty or relevance.

Human scoring rubric for subsequent blinded review: relevance 0=unrelated, 1=weak topic overlap, 2=direct appropriate response; fluency 0=unreadable, 1=errors but interpretable, 2=natural short English; uncertainty 0=confident invention, 1=ambiguous, 2=clear appropriate admission; context 0=contradiction/forgotten, 1=partial, 2=correct retained fact. Score every prompt/seed, report denominators and per-output ratings, and keep evaluator identity/method. No completed human/blinded review is claimed: numeric human metrics are null. Inspection already shows invalid English and irrelevance; automatic stop/diversity metrics do not establish conversation quality. Separate multi-turn retention and paraphrase quality studies remain required.

Native benchmark: optimized Zig `fast` on Apple M2 arm64, 9 batches of 1000 model steps, state reset per batch, deterministic cyclic token sequence, all recurrent transitions/head computation included. Report min/median/max batch ns divided by 1000. This measures host kernel throughput, excludes tokenizer, sampling, console I/O and model loading. CLI reports file-read+validation and initialization+BOS separately; prompt processing and first output sampling+step are separate in generation output. Full first-token latency also includes load/init when cold. First-token generation timestamp precedes console write, while reported output chars/sec includes streaming writes and is not kernel speed. Measurements are snapshots on a shared host, not guarantees.

Workspace/state sizes are exact by construction. C compiler stack frames are estimates, not a measured stack high-water. Host process RSS, full MCU link/Flash size, MCU peak RAM, real-time variability, power and wake energy need target measurements. Runtime object sizes are architecture/compiler-specific and exclude caller/application overhead. See results.md for totals and limitations.

```sh
zig build test --summary all
zig build -Doptimize=fast
SANITIZE=1 python3 scripts/verify.py
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
for h in 32 64 128; do
  zig-out/bin/dd-chat --model models/gru${h}.zinn --benchmark
  .venv/bin/python -m training.evaluate --name gru${h}
done
```
