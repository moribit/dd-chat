# Phase 2 — Conversational Quality Research

The initial models and metrics are preserved at Git tag `phase1-baseline` (`6c9228f`); their model SHA256 values are fixed in [baseline.json](baseline.json). The old model files, pilot dataset and benchmark results have not been replaced. Zinn remains unchanged at `759525e`.

**Outcome: stronger character prediction and some improved grammatical short phrases, but the conversational success criteria are NOT met.** Neither PPL nor a few fluent generic responses establish conversation. All failures are retained. This is a completed bounded research study, not a successful companion release.

## Data and holdouts

DailyDialog (Li et al.2017), fixed roskoN mirror revision `5214b2a66405abf87fd229e5c1007985501ffe3e`, is used under **CC BY-NC-SA4.0**; it is separate from the original CC0 pilot. [Dataset documentation](../../datasets/phase2/README.md), [source/normalization statistics](../../datasets/phase2/statistics.json), [full word/character/length distributions](../../datasets/phase2/distributions.json), [per-size distributions](../../datasets/phase2/subset-statistics.json) and [license notice](../../datasets/phase2/LICENSE) record provenance and terms. No external text-generation service generated this corpus. It consists of existing human-human conversations, not a curated pet persona.

The resulting train pool is **7,901 non-overlapping2/4-utterance conversation windows from 4,764 source dialogues**, with 572 validation and572 test windows. These are window counts, not7,901 independent original dialogues. Nested1,000/5,000/7,901 subsets are compared. The requested10,000 size is **not achieved** after the fixed filters; no template expansion, duplicate padding or relaxed holdout is used to claim it.

All operational semantic categories in the precommitted16-case quality suite are conservatively screened from entire source dialogues, including greetings, identity/name, rain/weather, thanks, astronomy, temperature, color/pet memory, trees, loneliness, apples, farewell and leisure. The screen is keyword-based and can both miss semantics and overexclude unrelated material. It creates a difficult lexical/category transfer test; it does not claim perfect semantic separation. Exact/near evaluation text is additionally screened. Original pilot models predate this holdout and can contain matching categories/questions; their quality scores are contextual baselines, not uncontaminated held-out-category measurements.

Canonical duplicate parents removed:660 train,86 validation,122 test (global parent comparison includes earlier splits). Duplicate windows removed:222/41/59. Cross-split word-trigram Jaccard>=.8 removes15 validation and24 test windows. Within-training near duplicates are retained and reported:137 pairs involving273/7,901 records (3.46%); validation has 2 pairs/4 records and test 1 pair/2 records. These are operational text-near rates, not guarantees of semantic uniqueness. Training vocabulary has 9,390 word types, and the full frequency/utterance-length histograms are committed. Conservative leakage filters, rather than corpus size, take priority.

## Fixed evaluation and scoring

[Protocol](protocol.md), [immutable prompts/criteria](evaluation-set.json), [scoring conditions](scoring.md) and [review plan](scoring-plan.json) document the procedure. The evaluation suite and its hash were committed **before** new training. Validation response CE selects checkpoints; fixed quality cases are never used for training or early stopping. User-supplied history in the two memory tests is the only history supplied at inference. No response lookup, grammar repair or canned fallback is used.

There are **27 evaluated runs**, including3 preserved baselines and24 newly trained experiments, each with 16 cases × (greedy + temperature0.8/top-k8 seeds 1/42/123) =64 responses: **1728 complete saved generations**. All 448 responses from the 6 capacity runs and baseline GRU64 were inspected and rated individually in [reviews](reviews/). Ratings are **assistant/model-based, non-blinded textual review**, not human scores and not an external grading API. Each rating is bound to the exact reply SHA256. The other1280 outputs remain semantically **unscored**, with null fields.

Relevance:0 unrelated/contradictory/fabricated-unknown/memory failure;1 partial relevance or ambiguous uncertainty;2 directly appropriate. Fluency:0 malformed/unintelligible sequence;1 interpretable wording with errors;2 natural grammatical short English. Grammatical generic replies can score2 fluency and0 relevance. Uncertainty admission with incoherent continuation receives at most partial relevance. No blinded human study, formal grammar audit or statistical confidence interval is claimed.

Success thresholds: relevance mean>=1.5, fluency mean>=1.5, relevance0<=10%, reproducible across training seeds. Each capacity below contains128 scored outputs,64 per training seed 42/123. The model-based review is evidence of failure, not an independent human-quality certification.

| Model | FP32 PPL, seed 42 /123 | Relevance /2 | Fluency /2 | Unrelated | Normal model stop, seed 42 /123 |
|---|---:|---:|---:|---:|---:|
| GRU64 | 4.275 / 4.249 | 0.039 | 0.406 | 96.1% | 82.8% / 57.8% |
| GRU128 | 3.675 / 3.742 | 0.039 | 0.633 | 96.9% | 79.7% / 84.4% |
| GRU256 | 3.536 / 3.515 | 0.117 | 1.008 | 90.6% | 84.4% / 82.8% |

All three fail the success thresholds, and no capacity consistently greets, recalls the supplied color/name, or answers simple unseen questions appropriately. An occasional correct uncertainty response or short leisure reply does not offset the failures. Unknown facts are not reliably handled; many responses are simply unrelated. Paraphrase variants usually fail along with their primary questions. Greedy first-token variation and conditional diagnostics show limited prompt use, despite improved word prediction.

PPL in this table uses the same256 held-out DailyDialog test records, assistant-only targets, fixed full-context view and256-token cap for every model. It is not comparable to the old README's pilot-test PPL. On this common corpus original GRU32/64/128 PPL is23.90/28.00/13.64. The corpus is stronger language exposure, but domain/style differs from the companion goal. Every teacher-forced mask and input truncation count is reported.

## Model size, compute and training

Main models retain one-hot V49, one reset-after GRU layer, linear head and the existing tokenizer/session schema. No Zinn operator or binary version changes. Training seeds 42 and123; each main run has 24-epoch cap, patience 6, AdamW lr.004/weight decay.01, weighted user loss.15, assistant weight1, no dropout, clip1, sequence cap256, batch64. Validation/test each use 256 fixed records and response-only loss; all baseline/ablation validation targets share this view.

| Model | Parameters | FP32 parameter bytes | Actual INT8 `.zinn` bytes | Recurrent+head MAC/step | Train seconds, seed 42 /123 |
|---|---:|---:|---:|---:|---:|
| GRU64 | 25,265 | 101,060 | 28,328 | 15,424 | 120.2 / 121.1 |
| GRU128 | 75,057 | 300,228 | 80,808 | 55,424 | 308.2 / 219.5 |
| GRU256 | 248,369 | 993,476 | 259,496 | 209,152 | 326.1 / 313.7 |

MAC counts are theoretical recurrent+head operations, excluding one-hot lookup, gates and sampling. FP32 parameter bytes exclude checkpoint metadata/optimizer state; `.pt` sizes are not called model deployment sizes. INT8 includes header/scales/biases/weights. Most main runs reached the epoch budget rather than demonstrating full convergence. GRU256 seed 42 stopped early after 23 epochs, selecting epoch17; every executed/best epoch is retained in the run table and curves. Timings are actual per-run wall time on Apple M2 CPU, Torch2.16.0, NumPy2.6.0, one Torch thread and deterministic algorithms. Independent runs sometimes ran concurrently on the same host, so these are research costs under shared load, **not controlled throughput comparisons**. MPS, Linux execution, MCU speed/RAM/power and hardware timing were not measured in this phase.

## GRU64 ablations before larger architectures

The initial9 experiments use the same1,000-window subset, seed 42 and30-epoch budget. Each change is relative to assistant-only except weighted control; all raw curves and generations are saved. This is a single-seed bounded screen, not proof of asymptotic superiority.

| Experiment | Validation response CE | Common-test PPL | Interpretation |
|---|---:|---:|---|
| p2-control | 1.7936 | 5.989 | weighted0.15, multi-turn, baseline lr.004 |
| p2-assistant | 1.8106 | 6.081 | assistant-only did not improve this budget |
| p2-single | 1.8882 | 6.575 | last pair only; also reduces supervised target count |
| p2-lr | 2.0172 | 7.458 | lr.002 underfits more within 30 epochs |
| p2-scheduler | 1.8106 | 6.081 | identical curve: plateau scheduler never activated |
| p2-clip-off | 1.8106 | 6.081 | identical curve: clip1 was never reached |
| p2-dropout | 1.8857 | 6.524 | input/output dropout.15; not inter-layer recurrent dropout |
| p2-seq128 | 1.8241 | 6.189 | less context and fewer retained training targets |
| p2-embedding16 | 1.7290 | 5.640 | 19,713 train parameters; best small-screen validation CE |

A matched-target follow-up (`p2-history-matched`) retains earlier turns as context but supervises only the final response; this removes the original multi-turn screen's extra-target confound. Its PPL is6.320 versus6.575 for single-turn, but fixed-suite meaning is unscored and no robust memory success follows. Initial full multi-turn weighted condition remained the capacity-comparison reference, rather than selecting an architecture from test scores.

GRU64 size comparison under the same24-epoch cap:1,000 windows PPL 6.464;5,000 PPL 4.465;7,901 PPL 4.275 (seed 42). Extra data also increases optimization steps/total tokens, so this is a fixed-epoch practical comparison, not an equal-compute causal estimate. Effective token counts and source-parent counts are recorded.

Early stopping is actually exercised: embedding16/assistant-only with patience 2 stops after 52 epochs(best 50), versus patience 8 after 72(best 64); their PPL is5.334 vs5.273. A longer plateau run reduces LR to.002 and stops after 78(best 70), PPL 5.270. These tiny validation/PPL differences do not establish improved dialogue. The small30-epoch scheduler/clipping rows alone would not have tested active scheduling/clipping.

Embedding16 can be folded into GRU input weights (`W_ih @ E.T`) before existing ZNR1 export. Float equivalence is tested. It lowers training parameter count but does **not** shrink the folded deployed model. On7,901 records it gives PPL 4.364 vs4.275 for one-hot and lower normal-stop rate; no Zinn embedding operation was justified.

A naturally short-response cohort selects5,000 records from 5,266 whose source assistant utterances are all<=64 characters, without clipping or rewriting replies. GRU128 reaches PPL 4.059, model-stop87.5%. It changes data population and amount and is not a clean causal comparison with the 7,901-record main cohort. Optional FP32 LSTM128 reaches PPL 3.808 with 97,969 parameters and a24-epoch cap, worse than GRU128 under this budget; it has one training seed and is semantically unscored. It is deliberately not exported: Zinn remains GRU-only. No evidence justified an LSTM runtime extension.

## Conditioning and memorization diagnostics

[Per-run conditioning reports](results/) compare the original vs deterministically shuffled user input while retaining the same final assistant targets,256 common test examples, single-response view and no target truncation. Seed42 CE increases only0.0036/0.0074/0.0097 for H64/128/256. Greedy H64 emits one identical reply for 14/16 prompts; H128 has 6 distinct replies and H256 has 12. Larger state changes output distribution more, but rarely makes it appropriate. This supports weak prompt conditioning; it does not prove one unique cause.

Matched-view train/test response CE for H256 is1.027/1.251, versus H64 1.409/1.439; larger capacity shows more fitting of training responses. Exact training-reply matches in generation are reported and can be common short phrases, not necessarily evidence of harmful memorization. Approximate nearest-reply similarity searches a64-candidate word-overlap shortlist, so it is not a global exact nearest-neighbor certificate. Within-corpus duplicates and exposure bias remain confounds. No n-gram lookup or data retrieval is used to generate replies.

## All fixed greedy outputs of the size upper-bound model

These are all 16 prompts, fixed GRU256 seed 42, not selected successes. Sampled and seed 123 responses are saved alongside them in JSONL.

| Case | Actual greedy output |
|---|---|
| greeting-plain | IS THAT THE REST. |
| greeting-paraphrase | I WILL TAKE IT. |
| identity | NO, I DON'T KNOW. |
| rain | NO, I DON'T KNOW. |
| rain-paraphrase | WELL, I HAVE TO SEE THE TIME. |
| thanks | I HAVE A COMPUTER. |
| unknown-space | I HAVE NO IDEA. |
| unknown-room | I WILL TAKE IT. |
| memory-color | I CAN'T BELIEVE IT. |
| memory-name | I WAS IN THE MARKET. |
| trees | I HAVE NO IDEA. |
| lonely | AT THE STREET. |
| lonely-paraphrase | OH, I DON'T KNOW. I CAN'T SEE THE TIME. |
| apple | THAT'S A GOOD IDEA. |
| night | I HAVE A COMPUTER. |
| play | I WOULD LIKE TO HAVE A BIT OF THE STREET. |

## Compatibility and artifacts

The old three models are byte-identical to the baseline manifest. New [INT8 references](../../models/phase2/README.md) use **the existing PTQ**, fixed seed 42 for each capacity; these are compatibility artifacts after FP32 evaluation, not new quantization research or quality recommendations. On a separate32-record/2,923-response-token check, FP32/INT8 top-1 agreement is approximately97.8–98.0%, with small distribution changes; see [quantization.json](quantization.json). Those PPL numbers use a smaller population than the main table.

Zig/C/scalar Python64-step traces match every logit/state byte for old models, fixtures and all three new references, including H256. ASan/UBSan parser/state/chat checks pass. Python tests cover original defaults, masks/padding, immutable suite/model checksums, corpus splits/categories and embedding-fold export. Native Zig tests pass. The model format, tokenizer ordering, Zinn source and C runtime are unchanged. No INT4/QAT, new inference engine or externally generated reply was added. The baseline native CLI still uses original model defaults.

[comparison.json](comparison.json) / [comparison.csv](comparison.csv) contain every evaluated run. Each directory in [results](results/) contains full curve/config/training metrics and all generations. [reviews](reviews/) and [quality-summary.json](quality-summary.json) retain per-output ratings and denominators. Every prompt/seed reply and stop reason replayed identically across all 27 runs; [generation-replay.json](generation-replay.json) binds the complete text snapshots. Raw normalized corpus and FP32 checkpoints are local/regenerable and ignored by Git; small provenance/distribution/ID manifests and INT8 research references are committed. DailyDialog-derived data/model terms do not change the code MIT license or original pilot CC0 license. No new ESP-IDF/hardware validation is claimed.

## Reproduction

```sh
sh scripts/setup-zinn.sh
python3 -m venv .venv
.venv/bin/python -m pip install -r training/requirements.txt
.venv/bin/python -m training.phase2.data --download
# Nine initial controlled GRU64 runs, then scale/capacity cohorts:
.venv/bin/python -m training.phase2.run --resume research/phase2/configs/p2-control.json research/phase2/configs/p2-assistant.json
.venv/bin/python -m training.phase2.run --resume research/phase2/configs/p2-gru64-n1000-s42.json research/phase2/configs/p2-gru64-n5000-s42.json research/phase2/configs/p2-gru64-n7901-s42.json research/phase2/configs/p2-gru64-n7901-s123.json
for h in 128 256; do
  for seed in 42 123; do
    .venv/bin/python -m training.phase2.run --resume research/phase2/configs/p2-gru${h}-n7901-s${seed}.json
  done
done
# Offline FP32 interactive research CLI:
.venv/bin/python -m training.phase2.chat runs/phase2/p2-gru128-n7901-s42/best.pt --temperature 0
# Existing native and research compatibility checks:
zig build test
zig build -Doptimize=fast
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
SANITIZE=1 python3 scripts/verify.py --model models/phase2/gru128-s42.zinn
python3 -m training.phase2.summarize
```

The config directory enumerates all 24 new training experiments; `sh research/phase2/run-all.sh` executes them sequentially with completion checks. Run them explicitly to reproduce the remaining ablations. `--resume` skips completed runs; it is not optimizer/mid-epoch resume. Each checkpoint is saved when validation improves. No large training occurs automatically in CI. The summary script validates reply hashes and refuses stale reviews; retraining with another framework/device can change outputs, in which case remove stale review claims and obtain new ratings rather than copying them. The local restricted sandbox aborts Torch import with Xbyak, so training ran in authorized local processes outside that sandbox; native inference remains offline.

## Recommendation for the next phase

Use GRU128 as the next **research reference**, retaining the 80,808-byte INT8 size and 75,057 parameters. GRU256 is a useful quality/capacity upper bound, but roughly 3.3× the parameters and 259,496 model bytes do not solve relevance or memory. Neither is ready for companion deployment. Keep the original models and dataset as regression fixtures.

Next prioritize a commercially usable, independently authored short-dialogue corpus with genuine input→response relations, a controlled vocabulary/persona, diverse paraphrases and actual memory/copy examples. Keep fixed held-out categories and an additional independently held-out in-domain diagnostic set; distinguish lexical/category OOD failure from inability to condition on familiar questions. Consider response-level conditioning objectives, contrastive correct-vs-shuffled contexts or explicitly separated prompt/response state training **in FP32 first**, then repeat the full multi-seed suite and independent human review. Do not insert answers to the current tests or tune sampling to hide the failures. LSTM/stacking/new Zinn operations, deployment optimization and commercial Mo-Bus integration remain unjustified until a meaningful FP32 conversational baseline exists.
