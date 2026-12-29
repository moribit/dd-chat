# Model format

The authoritative [Zinn specification](../deps/zinn/docs/recurrent-format.md) is delivered on Zinn's feature branch and in [the dependency patch](../patches/zinn-recurrent.patch). Run `sh scripts/setup-zinn.sh` if the local checkout is absent. dd-chat does not define a second generic inference format.

The existing FP32 Zinn checkpoint v1 is preserved unchanged. Current exported inference files use the `ZNR1` magic, version 1, architecture 1 (single-layer one-hot reset-after GRU), weight precision 8. The 32-byte header is followed by row-major input/recurrent/output matrices with per-row scale/bias. All integers are little endian; loader validates exact length, reserved bytes, dimensions and coefficient bounds. Immutable input bytes can reside in Flash. No checksum is built into this first profile; release SHA256 manifests detect accidental artifact changes when explicitly verified. Neither structural validation nor the manifest is an authenticity mechanism.

Tokenizer/session schema is fixed by dd-chat v0.1 and not embedded in Zinn. A model with the same V but different character ordering would load numerically but be semantically wrong; distribute it with matching dd-chat/tokenizer version and manifest. Future model packaging needs an explicit tokenizer sidecar identity before broader third-party distribution.
