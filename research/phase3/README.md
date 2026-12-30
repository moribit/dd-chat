# Phase3 — Conditional generation follow-up

**Partial improvement in short English form and normal termination; meaningful conversation remains below the original success criteria.** More fluent generic negatives/uncertainty must not be mistaken for understanding. Do not replace the existing model defaults with these research references.

Phase2 is preserved by tag `phase2-baseline` (`db29d8b`). Old model/data/results files and Zinn `759525e` remain unchanged. This study trains 12 new checkpoints and evaluates them alongside 2 baselines. All 2,800 FP32 replies/stops and 100 integer greedy outputs are saved, including failures.

## Same-set, multi-seed comparison

Exploratory comparison on **all 16 unchanged legacy questions, greedy decoding, training seeds 42/123**, 32 observations per group. It is a non-blinded assistant/model review, not a human study. Greedy-only scope was chosen during exploratory inspection; it is not a preregistered all-decoding quality claim. Other sampled cases remain saved and generally unscored. All generated unknown-question outputs are separately inspected across the three sampling seeds. Baseline ratings are reused only after exact reply-hash verification.

| Group | Relevance /2 | Fluency /2 | Unrelated | Model stop, all 64 outputs per seed | Appropriate unknown response, all 16 unknown outputs |
|---|---:|---:|---:|---:|---:|
| Phase2 baseline | 0.094 | 1.438 | 93.8% | 82.0% | 0.0% |
| Short-QA CE | 0.438 | 1.844 | 65.6% | 95.3% | 6.2% |
| Conditional InfoNCE | 0.375 | 1.188 | 68.8% | 87.5% | 25.0% |

The CE curriculum improves style and termination, with relevance still far below 1.5 and unrelated answers far above 10%. Most replies remain generic denials or uncertainty. A negative reply can happen to fit a preference question without demonstrating input understanding. Emotional support regresses: the seed 42 baseline says `I AM SORRY TO HEAR THAT.` to loneliness, while CE candidates no longer acknowledge it appropriately. Greetings and supplied color/name memory remain failures. Contrastive loss produces an occasional correct uncertainty admission, but seed 123 develops repeated `I DON'T KNOW.` loops; its benefit is not reproducible and it is not selected as a new default.

Ratings use the earlier 0–2 criteria. Full prose, rather than keyword presence, determines uncertainty correctness: confident `YES, I DO.` is not an answer to a moon-stone count; malformed continuation after `I DON'T KNOW` is at most partial relevance. Numerical human scores and independent grammar audit remain **unavailable**. Review denominators, per-output reply hashes and provenance are in [reviews](reviews/) and [quality-summary.json](quality-summary.json). Do not apply these FP32 ratings to quantized outputs.

## Data and additional diagnostics

The original 16-case category-OOD suite is unchanged. [New 16-case in-domain next-turn diagnostic](in-domain-set.json) is fixed from separate source test parents before fine-tuning. It supplements the old suite and does not redefine the old success target. Its source answers are grader references only, never model input; other relevant replies or honest limitations can be valid. Its full outputs are archived but not numerically semantically reviewed in this iteration.

[Short-QA curriculum](../../datasets/phase3/README.md):2,448 real human question-response pairs from 1,774 original DailyDialog conversations, 138 validation and 137 test pairs. Questions end in `?` and are <=96 characters, replies 5..64. A top 1,200-word target vocabulary is fitted only on train, leaving 1,132 actual target word types. This is data filtering, **not an inference vocabulary/response whitelist**. Original operational category exclusions are retained; exact/near question duplicates across splits are screened. The source still contains private circumstances, missing context, typos and multiple valid answers. Shuffled prompts can therefore be false negatives. Human-human replies are not a fully specified chat-companion persona.

A second, explicitly authored **96-record CC0 grounding exercise** contains 24 object/action families, split 72/12/12 by whole family. It is auxiliary causal/compositional data with deliberately contrasting facts, not a claim of 96 more diverse natural conversations. See [grounding protocol](grounded-protocol.md). Mixed training samples 72 unique records 20 times alongside the 2,448 real pairs: 2,520 distinct records and 3,888 optimization exposures per epoch. The corrected sidecar reports separate these counts; original mixed-run checkpoint metadata retains the older exposure counter. No measured loss/weight is changed by that metadata correction.

The six balanced unseen-object interventions use shoes/paper/chair; paired validation uses room/box/desk, never the test families. All 14 models get **0/3 complete greedy reversal pairs correct**. Several get 50% first-word accuracy simply by saying NO; a constant NO baseline also gets 50% and 0/3 pairs. Contradictory suffixes could fail even an apparently correct first word. This curriculum did not establish memory/reasoning improvement and is not released as a specialist success.

The legacy category-OOD screen itself limits what can be expected: entire greeting and other concept families are absent from these training sets. This iteration preserves that difficult condition rather than training answers to the fixed tests. Future work must distinguish ordinary in-domain paraphrase testing from truly unseen-category testing; a model that later learns a category must not still call the old category cases unseen.

## Methods and costs

Warm start: Phase2 GRU128, 75,057 parameters, FP32. The same source checkpoint initializes every seed 42 comparison. Seed 123 native controls warm-start from the corresponding independent Phase2 seed.

- CE-only fine-tuning is the same-data control.
- Conditional InfoNCE scores **the exact same response** under correct and two shuffled prompts; response fluency priors cancel across candidates. Loss is response CE +alpha*InfoNCE at temperature.2. Random negatives are not semantic ground truth and can be ambiguous.
- A separate encoder/decoder GRU keeps a fixed prompt vector available at every generated character. It has 192,945 parameters; added context-input weights start at zero, and initial outputs are tested equal to the original GRU. This remains a **PyTorch FP32 training prototype**, not a substitute Zinn inference engine.
- Frozen-decoder follow-ups train only the encoder/context weights, with gradient masking and no weight decay on the frozen input block. Audits confirm original decoder/head blocks remain bit-identical. No clear conversational gain justified implementing the prototype in Zinn.
- Mixed grounding and grounded-only first-character loss are separate follow-ups, frozen in their own protocols before their training. They fail the held-out reversal test. Their elevated termination rate is not language understanding.

Initial selection is validation batch-weighted response CE +.2*candidate CE; follow-ups explicitly use weight 2 or balanced-grounding first-token CE. Test generation never chooses epochs. All changes/failures are retained in [protocol](protocol.md), [follow-up protocol](followup-protocol.md), [answer-decision protocol](answer-decision-protocol.md), configs and full curves. Training selection logs retain their original batch-weighted CE. Final PPL is separately recalculated by total target tokens in [likelihood audit](likelihood-audit.json), avoiding a batch-length-weighting error. Retrieval ties receive fractional credit, so a model ignoring inputs cannot win by fixed candidate position.

| Run | Parameters | Best /executed epoch | Train seconds | Final test token PPL | Tie-safe candidate accuracy |
|---|---:|---:|---:|---:|---:|
| p3-ce-s123 | 75,057 | 5 / 12 | 53.4 | 2.751 | 40.1% |
| p3-ce-s42 | 75,057 | 4 / 11 | 82.7 | 2.657 | 43.8% |
| p3-context-ce-s42 | 192,945 | 4 / 11 | 87.4 | 2.704 | 43.8% |
| p3-context-contrast-s42 | 192,945 | 1 / 8 | 109.3 | 2.747 | 46.7% |
| p3-contrast-s123 | 75,057 | 2 / 9 | 90.2 | 2.783 | 38.0% |
| p3-contrast-s42 | 75,057 | 2 / 9 | 124.1 | 2.699 | 46.7% |
| p3-first-context_gru-s42 | 192,945 | 3 / 63 | 14.5 | 3.613 | 38.7% |
| p3-first-gru-s42 | 75,057 | 6 / 66 | 14.8 | 3.000 | 41.6% |
| p3-frozen-a01-s42 | 192,945 | 4 / 12 | 122.3 | 2.800 | 48.9% |
| p3-frozen-a05-s42 | 192,945 | 3 / 11 | 110.4 | 2.862 | 42.3% |
| p3-grounded-context_gru-s42 | 192,945 | 1 / 9 | 53.3 | 2.802 | 41.6% |
| p3-grounded-gru-s42 | 75,057 | 4 / 12 | 67.2 | 2.773 | 40.1% |

Candidate accuracy chance is approximately 33.3% on the real QA test(three candidates); it is a response-likelihood diagnostic, not an open-ended semantic score. CE models have 43.8%/40.1% versus baseline 41.6%/41.6%; conditional learning is not robustly improved. Extra context capacity and stronger loss were insufficient under these data/budget conditions. Do not infer that GRUs are inherently incapable, or that one specific cause has been proven.

Final token PPL on the same **new 137-record short-QA test** changes from baseline 2.774/2.839 to CE 2.657/2.751. These numbers cannot be compared directly with Phase2's different larger test corpus. Training wall times include validation and reflect shared host load: Apple M2 CPU, one Torch thread, deterministic algorithms, Torch 2.16.0/NumPy 2.6.0. Small sample sizes, non-blinded review, exploratory follow-ups and weak source-label identifiability limit the conclusions.

## Every legacy greedy response of the native CE candidate

All questions and both training seeds are shown, including regression cases.

| Case | FP32 seed 42 | FP32 seed 123 |
|---|---|---|
| greeting-plain | I DON'T THINK SO. | I WAS RIGHT BETTER THAN I CAN DO THAT. |
| greeting-paraphrase | NO, I DON'T THINK SO. | OF COURSE. I WILL BE IN THE STATION. |
| identity | I DON'T KNOW. I DON'T THINK SO. | I HAVE NO IDEA. |
| rain | I DON'T THINK SO. | I DON'T KNOW. I HAVE NO IDEA. |
| rain-paraphrase | I DON'T THINK SO. | I DON'T KNOW. I HAVE NO IDEA. |
| thanks | NO, I DON'T THINK SO. | IT SHOULD BE THERE AND I HAVE TO GO TO THE PASSPORT. |
| unknown-space | I DON'T THINK SO. | YES, I DO. I WAS THERE ANY PARTY IN THE MORNING. |
| unknown-room | I DON'T THINK SO. | I DON'T KNOW. I HAVE NO IDEA. |
| memory-color | I DON'T THINK SO. | I HAVE NO IDEA. |
| memory-name | I DON'T KNOW. I DON'T THINK SO. | I DON'T KNOW. I HAVE NO IDEA. |
| trees | I DON'T KNOW. | I DON'T KNOW. I HAVE NO IDEA. |
| lonely | I DON'T THINK SO. | WHAT DO YOU NEED TO GO TO THE PASSPORT. |
| lonely-paraphrase | I DON'T THINK SO. | NO, I DON'T THINK SO. |
| apple | I DON'T THINK SO. | I DON'T KNOW. I HAVE NO IDEA. |
| night | I'M SORRY. I HAVE NO IDEA. | WHAT DO YOU WANT TO GO TO THE PASSPORT. |
| play | I DON'T THINK SO. | I HAVE NO IDEA. |

## Integer runtime and preservation

Only the existing-format CE GRUs are exported as [INT8 research references](../../models/phase3/README.md): 80,808B each, 75,057 parameters, 512B exact workspace including 256B state; the current desktop implementation reserves 1,024B workspace capacity. Runtime/stack/power were not remeasured. Original model defaults remain unchanged.

The new host-only `dd-evaluate` tool reads answer-free token prefixes and calls existing Zinn model/context/step plus the existing sampler. It adds no neural arithmetic or alternative inference engine. It permits fixed teacher-history replay for a fair generation audit. Over 50 fixed cases, exact FP32/INT8 greedy sentence agreement is 58%/76%. Marginal probability changes can alter entire replies; native outputs are archived separately and have **not received the FP32 semantic ratings**. Quantization-aware training is not prioritized while FP32 conversation itself remains below target.

Zig, C and independent integer Python reference traces remain bit-exact for all original models and both new references. This is integer cross-backend identity, **not FP32/INT8 identity**. ASan/UBSan checks pass. All 2,800 FP32 reply/stop sequences replay identically. 15 Python tests and 6 Zig tests pass, including frozen suites, warm-start equivalence, negative-candidate targets, tie-safe metrics and grounding split/balance. Zinn source/format and old Phase1/Phase2 data/model/results remain unchanged. No ESP32-S3, MPS, Linux/remote CI or human evaluation is claimed.

## Reproduce and inspect

Large checkpoints and regenerable data remain local under ignored `runs/phase3` and data caches. The 96 explicitly authored records, data manifests, all configs/curves/generations/reviews, integer references and checksums are committed. DailyDialog-derived weights/data retain CC BY-NC-SA 4.0 terms; authored auxiliary records are CC0 and code is MIT.

```sh
sh scripts/setup-zinn.sh
.venv/bin/python -m training.phase2.data --download
.venv/bin/python -m training.phase3.data
# Required warm starts: runs/phase2/p2-gru128-n7901-s42/best.pt and ...-s123/best.pt
# If missing, reproduce Phase2 in a separate checkout to preserve its archived timings/results.
.venv/bin/python -m training.phase3.run --resume research/phase3/configs/p3-ce-s42.json research/phase3/configs/p3-ce-s123.json
.venv/bin/python -m training.phase3.evaluate_all
.venv/bin/python -m training.phase3.audit
.venv/bin/python -m training.phase3.replay
python3 -m training.phase3.summarize
# Research-only FP32 interactive interface, supports /reset and /quit:
.venv/bin/python -m training.phase3.chat runs/phase3/p3-ce-s42/best.pt
# Existing native CLI with an explicit reference; quality limitations remain:
zig build run -Doptimize=fast -- --model models/phase3/ce-gru128-s42.zinn --temperature 0
zig build -Doptimize=fast
python3 -m training.phase3.native_check
SANITIZE=1 python3 scripts/verify.py --model models/phase3/ce-gru128-s42.zinn --model models/phase3/ce-gru128-s123.zinn
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

[Comparison CSV](comparison.csv), [all results](results/), [reviews](reviews/), [replay hashes](replay.json) and [native audit](native-check.json) are retained. `--resume` skips complete matching configs, not optimizer/mid-epoch restart. On this host Torch import needs authorized local execution outside the restricted sandbox because of Xbyak initialization; the native CLI itself remains offline. Fresh framework/device versions require new replay and new review if text changes. Never copy ratings to changed replies.

## Next step

Keep GRU128 as the small native research reference; do not enlarge Zinn yet. The next useful dataset must specify assistant role, known/unknown facts and clear input-to-response relations rather than merely add more plausible human replies. Build a commercially usable, independently reviewed short-dialogue corpus with fresh paraphrase/family holdouts and real contrasts; keep legacy regression and category-OOD diagnostics explicitly separate. More examples of generic uncertainty alone will not solve the task. Broader conditional-data design and independent human evaluation are higher priority than a new integer backend, bigger cell or sampling tweaks.
