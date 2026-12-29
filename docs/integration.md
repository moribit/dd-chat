# Portable C, ESP-IDF and sleep lifecycle

This project does not modify Mo-Bus firmware. Optional inference backend source lives in Zinn (`deps/zinn/portable-c`). dd-chat's `examples/portable-c/dd_chat.{h,c}` adds only ASCII tokenization, roles, context policy and greedy generation. Weights are immutable and shared; model/context/workspace/logits are caller-owned. No inference-time malloc, threads or global mutable state exist in either library. The host demo uses a static 512KiB input buffer only to read a file; do not carry that file-loading buffer into MCU firmware.

```sh
cc -std=c99 -Os -Ideps/zinn/portable-c -Iexamples/portable-c   examples/portable-c/main.c examples/portable-c/dd_chat.c   deps/zinn/portable-c/zinn_recurrent.c -o /tmp/dd-chat-c
/tmp/dd-chat-c models/gru64.zinn HELLO
```

C greedy output for ASCII HELLO matches Zig greedy on all three models. The C wrapper currently lacks Zig's temperature/top-k/top-p/repetition settings and repeat-block stop; it has model stop, max length, input rejection and callback cancellation. Sampling parity remains follow-up work. Return from callback with nonzero to interrupt at a token boundary. Runtime generic state operations preserve state bit-exactly.

## ESP-IDF sample

```sh
sh scripts/setup-zinn.sh
cd examples/esp-idf
idf.py set-target esp32s3
idf.py build
# Flashing is a separate, explicit action on your own board.
```

`main/CMakeLists.txt` embeds the exported GRU64 file as read-only Flash bytes and compiles the optional C backend. The sample initializes once, generates at most 64 characters to serial and returns, without a background loop. It prints load, init+BOS, combined input/generation time and free internal heap. Add per-character timers to separate first-token latency and output throughput on hardware; the current example does not claim those measurements. UART printing and ESP-IDF initialization allocate independently of the inference library. The example reserves 1024 bytes workspace (capacity H256), though GRU64 needs only 256; reduce the array to 2H after selecting a final model. Actual ESP-IDF .map, stack, available internal RAM and Flash partition budget must be measured alongside the rest of the product.

ESP-IDF is not installed and no ESP32-S3 is connected in the verification environment. This sample is source-reviewed and its shared C code is host-tested; ESP-IDF compilation, linker embedding, OLED/input integration, PSRAM behavior, target timing and power remain unverified. No claims of 30 tokens/sec or 200ms first-token latency on ESP32-S3 are made.

## Deep Sleep

Initialize only when conversation is requested. Weights stay in Flash; no whole-model PSRAM copy is required. Stop between tokens; the callback can cancel before entering the product's sleep flow. The standalone sample never calls deep sleep itself.

State snapshots occupy 2H bytes (64/128/256 bytes for pilot models), excluding output logits (49*4=196 bytes). Store exact model SHA256, tokenizer/session version and dialogue metadata with snapshots. The generic state restore checks size only; application must reject different model identities. To resume pending next-token generation, save logits too or replay from a preceding state. Do not feed a token twice after restoring its post-step state. For resuming at a new user-turn boundary, begin(USER...) overwrites logits normally.

An alternative is replaying normalized conversation tokens from BOS. A transcript costs roughly 1 byte/token plus turn boundaries/metadata, preserves visible history and can be replayed with a new model, but incurs one inference step per saved token. A hidden snapshot has fixed 2H size and avoids replay, but is meaningful only for that exact model and numerical contract. RTC retention, flash persistence wear, measured wake time and energy depend on hardware/application policy. Compare both on the ESP32-S3 before selecting. No unmeasured energy estimate is presented. Model state and transcript policy remain independent from future pet personality or memory features.
