# Phase3 conditional-learning material

Two distinct sources are retained; they are never conflated into a larger natural-conversation count.

## Narrow DailyDialog QA

`python -m training.phase3.data` recreates ignored train/validation/test JSONL from the pinned Phase2 corpus. It keeps questions ending in `?` up to96 characters and replies5..64 characters. A top1200 response-word vocabulary is fitted on training candidates only. Exact question duplicates and cross-split near questions are removed. Parent source-dialogue splits remain intact; all material inherits the old operational reserved-category exclusions.

Result:2448 training pairs from 1774 original dialogues,138 validation pairs and137 test pairs. Actual retained training responses contain1132 word types. Statistics, source checksums and fitted vocabulary are committed. Vocabulary restriction is **training data selection**, not an inference word whitelist. This source remains CC BY-NC-SA4.0: see [Phase2 attribution/license](../phase2/README.md). The underlying text is human-human conversation, with private/unstated circumstances and sometimes multiple valid answers. It is not a curated assistant persona corpus.

A separate16-case in-domain diagnostic is fixed from distinct test parents before training. It supplements the unchanged category-OOD suite; its scores must not replace or be compared as if they were the old holdout. Source responses are references only and never input to generation. Uncertainty is acceptable for genuinely unobserved facts. Declared speaker histories are supplied exactly as benchmark input.

## Explicit grounding exercises

`grounded-cc0.jsonl` contains96 individually written mini-dialogues in24 object/action families. Author: the Codex assistant for dd-chat(2026), dedicated under CC0-1.0. They are causal/compositional exercises with intentional opposing facts, not independently human-authored natural-conversation expansion. There is no Cartesian generation script. Related surface/predicate forms are intentional and must not be advertised as wholly unseen semantic-task generalization.

Whole-family hash split:72 train,12 validation,12 test. Additional balanced validation interventions use only room/box/desk families; test interventions use shoes/paper/chair families. The model sees user-provided facts/history and must generate answers neurally. No state/keyword lookup or answer string table exists at inference. Oversampled mixed runs report unique records separately from exposures;72 records sampled20 times are still72 records.

These exercises did not yield successful pairwise grounding. A constantNO baseline obtains50% first-word accuracy on the balanced test and0% both-case-pair accuracy. Full replies must also be checked for contradictory suffixes; first-word proxy metrics alone are insufficient.

The new exercises are CC0; models warm-started from DailyDialog-derived weights still have separate noncommercial/share-alike research terms. This does not turn the pretrained weights into commercially cleared models. Large regenerated data and checkpoints are ignored; the 96 explicitly authored records are committed.
