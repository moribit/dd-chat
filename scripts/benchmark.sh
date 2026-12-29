#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
zig build -Doptimize=fast
for h in 32 64 128; do
  zig-out/bin/dd-chat --model "models/gru${h}.zinn" --benchmark > "benchmarks/gru${h}-native.txt"
done
mkdir -p .research
zig build-obj --dep zinn -Osmall -fstrip -Mroot=src/runtime_size.zig -Osmall -Mzinn=deps/zinn/src/infer.zig -femit-bin=.research/zinn-zig-kernel.o
cc -std=c99 -Os -fstack-usage -Ideps/zinn/portable-c -c deps/zinn/portable-c/zinn_recurrent.c -o .research/zinn-c-kernel.o
# Mach-O size report; use `size -A`/llvm-size on ELF hosts instead.
case "$(uname -s)" in
  Darwin) size -m .research/zinn-zig-kernel.o .research/zinn-c-kernel.o > benchmarks/runtime-size.txt ;;
  *) size -A .research/zinn-zig-kernel.o .research/zinn-c-kernel.o > benchmarks/runtime-size.txt ;;
esac
cp .research/zinn-c-kernel.su benchmarks/c-stack-estimates.txt
