#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
base=6e9a53fb314ff2bf6ff8b4e3860255fcd7003307
if [ -d deps/zinn/.git ]; then
    printf '%s\n' 'Zinn checkout already exists; preserving local changes.'
    test -f deps/zinn/src/recurrent.zig || { printf '%s\n' 'Apply patches/zinn-recurrent.patch on a branch based on the documented revision.'; exit 1; }
    exit 0
fi
mkdir -p deps
git clone https://github.com/moribit/zinn.git deps/zinn
git -C deps/zinn switch -c feat/recurrent-inference "$base"
git -C deps/zinn apply ../../patches/zinn-recurrent.patch
printf '%s\n' 'Applied the local Zinn extension. No remote branches changed.'
