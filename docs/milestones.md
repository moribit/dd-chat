# First milestone status

| Requirement | Current evidence |
|---|---|
| Investigate Zinn and pico-chat | Completed source audit, pinned revisions; unpublished details remain unknown |
| Independent English dataset | Authored175-record pilot, provenance/license/groups; scale/diversity target remains open |
| Train small LSTM or GRU | Three GRUs trained on CPU; generic Python definition also accepts LSTM |
| Convert trained models to Zinn | Three committed ZNR1 INT8 files and reproducible exporter |
| Generate using Zinn integers | Verified native neural autoregression, full trace parity |
| Offline CLI | Streaming CLI with settings/reset/info/benchmark, no inference network calls |
| Compare at least three configurations | H32/H64/H128, same vocab/data/training seed |
| Record size, quality and performance | Tables/raw metrics/full generation dumps; quality fails; human scoring not completed |
| Preserve Zinn behavior |61 unit tests +18 compile-fail cases, selected XOR/MNIST/CartPole integrations pass; entire upstream CI/hardware suite not rerun |
| ESP32-S3 integration direction | Optional C backend and source sample; ESP-IDF build and physical measurements unavailable |

The128KiB file goal is met for all three models. The requirement for meaningful short conversation is not met, so this is not a declaration of first-milestone product success. Micro/Standard/Extended class studies, full architecture comparisons, INT4/QAT, larger diverse datasets and real-device studies remain open. See results.md for failures and reproduction.
