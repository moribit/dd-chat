# Follow-up, before additional training

Initial four runs improve short-sentence shape but frequently collapse to generic uncertainty. Preserve those results. Do not change either test suite or train the reference answers.

Test fixed decoder/head with trainable encoder and new context-input weights, alpha.1/.5. The original decoder input/recurrent/bias/output weights must remain byte-identical; mask the original input block gradients and disable its weight decay. Selection weight2 puts more weight on validation correct-context discrimination than the initial.2 criterion. This is a separately labeled follow-up, not a retuned score for initial checkpoints. Fixed test generations do not choose epochs. Report language CE and context accuracy together and do not equate candidate selection with conversational success.
