#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
revision=759525e4ebb18d5b664ac73d4193b6e04e10e6e3
if [ -d deps/zinn/.git ]; then
    printf '%s\n' 'Zinn checkout already exists; preserving local changes.'
    test -f deps/zinn/src/recurrent.zig || { printf '%s\n' "Checkout Zinn revision $revision in deps/zinn."; exit 1; }
    exit 0
fi
mkdir -p deps
git clone --no-checkout https://github.com/moribit/zinn.git deps/zinn
git -C deps/zinn checkout --detach "$revision"
printf '%s\n' 'Checked out the pinned published Zinn revision.'
