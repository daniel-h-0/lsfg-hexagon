#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds the host side and runs its tests on this machine (Linux, a C compiler; no DSP and no SDK):
#   CC=clang tests/run.sh
set -euo pipefail
CC=${CC:-cc}
HERE=$(cd "$(dirname "$0")" && pwd)
HOST=$HERE/../host
OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
FLAGS=(-std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter -pthread -I "$HOST")
"$CC" "${FLAGS[@]}" -o "$OUT/rpc" "$HERE/test_rpc.c" -ldl -lm
"$OUT/rpc" > "$OUT/rpc.txt" || { cat "$OUT/rpc.txt"; exit 1; }
echo "marshalling: ok"
"$CC" "${FLAGS[@]}" -I "$HERE/../dsp" -idirafter "$HERE/../dsp/sys" -o "$OUT/skel" "$HERE/test_skel.c" -ldl -lm
"$OUT/skel" > "$OUT/skel.txt" || { cat "$OUT/skel.txt"; exit 1; }
echo "both ends of the interface: ok"
"$CC" "${FLAGS[@]}" -o "$OUT/probe" "$HERE/test_probe.c" "$HOST"/lsfg_npu_*.c -ldl -lm
mkdir "$OUT/empty" "$OUT/installed"
echo stand-in > "$OUT/installed/libthorflow_skel.so"
"$OUT/probe" "$OUT/empty" "$OUT/installed" > "$OUT/probe.txt" || { cat "$OUT/probe.txt"; exit 1; }
echo "availability: ok"
"$CC" "${FLAGS[@]}" -o "$OUT/spv" "$HERE/test_spv.c" "$HOST"/lsfg_npu_params_*.c -lm
"$OUT/spv" > "$OUT/spv.txt" || { cat "$OUT/spv.txt"; exit 1; }
echo "shader evaluation: ok"
CXX=${CXX:-c++}
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -I "$HERE/host_sys" -I "$HERE/../dsp" -idirafter "$HERE/../dsp/sys" \
  -o "$OUT/vtcm" "$HERE/test_vtcm.cpp"
"$OUT/vtcm"
echo "VTCM allocation: ok"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -I "$HERE/host_sys" -I "$HERE/../dsp" -idirafter "$HERE/../dsp/sys" \
  -o "$OUT/clocks" "$HERE/test_clocks.cpp"
"$OUT/clocks"
echo "clock steps: ok"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I "$HERE/../dsp/kernels" -o "$OUT/mip_gen" "$HERE/test_mip_gen.cpp" -lm
"$OUT/mip_gen" > "$OUT/mip_gen.txt" || { cat "$OUT/mip_gen.txt"; exit 1; }
echo "mipmaps and generate kernels: ok"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-parameter -pthread -I "$HERE/host_sys" -I "$HERE/../dsp" -idirafter "$HERE/../dsp/sys" \
  -o "$OUT/fd_cache" "$HERE/test_fd_cache.cpp"
"$OUT/fd_cache" > "$OUT/fd_cache.txt" || { cat "$OUT/fd_cache.txt"; exit 1; }
echo "the fd calls' cache maintenance: ok"
sed -n '/^struct BacBandArgV2 {/,/^}/p; /^void bac_[a-z0-9_]*task(/,/^}/p' "$HERE/../dsp/tf_flow.cpp" > "$OUT/bacteria_tasks.inc"
sed -n '/^int bac_ensure_state(/,/^}/p' "$HERE/../dsp/tf_flow.cpp" > "$OUT/bacteria_state.inc"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I "$HERE/host_sys" -I "$HERE/../dsp" -idirafter "$HERE/../dsp/sys" -I "$OUT" \
  -o "$OUT/bacteria" "$HERE/test_bacteria.cpp"
"$OUT/bacteria" > "$OUT/bacteria.txt" || { cat "$OUT/bacteria.txt"; exit 1; }
echo "BacterIA's dispatch and state: ok"
