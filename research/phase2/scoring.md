# Scoring conditions

The immutable16-case suite contains greetings, short questions, unknown facts, paraphrases and two history recall probes. Reserved operational semantic categories were removed from all new training/validation/test source dialogues before learning. Original175-conversation models predate this holdout and may contain matching categories/questions: their outputs are contextual baselines, not clean held-out-category scores.

All runs save greedy and temperature0.8/top-k8 responses for seeds 1/42/123. Each case starts at BOS with only its supplied history. No output lookup, response replacement, grammar correction or external model/API is used. Stop is EOS/TURN_END or64 characters; no repeat filter hides failure in FP32 evaluation.

Human scores are **not available**. If provided, assistant review is a separate explicitly model-based, non-blinded textual inspection using the precommitted0–2 rubric. The evaluator can see prompt/history/criterion/output, not a chosen reference answer. Any manually inspected subset must be identified exhaustively by run/case/decoding/seed; do not generalize its mean to unreviewed outputs. An unscored response has null quality ratings. Automatic seen-word and repeated-trigram metrics measure neither grammar nor relevance.

Successful conversation requires mean relevance>=1.5, mean fluency>=1.5, relevance0<=10%, reproducibility over training seeds and normal stops. A small cherry-picked sample or fluent generic replies alone cannot pass. Report uncertainty handling, memory and paraphrase results separately; do not add matched training answers after observing them.
