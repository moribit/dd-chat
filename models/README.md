# Pilot models

The committed GRU32/64/128 files are actual trained neural models, not canned response tables. They were trained solely on the CC0 authored pilot. Model weights are dedicated to the public domain under CC0-1.0 on the same terms as [the dataset dedication](../datasets/LICENSE). They are poor conversational models; no release-quality recommendation is made.

`manifest.json` records file SHA256, tokenizer schema, architecture dimensions and exact model sizes. Check before distribution. Generic format/header semantics belong to Zinn. FP32 training checkpoints remain local under `runs/`; regenerate them with the committed configs and pinned training environment. Do not replace tokenizer ordering while retaining these model files.
