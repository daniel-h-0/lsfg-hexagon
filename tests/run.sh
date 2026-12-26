#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds the host side and runs its tests on this machine (Linux, a C compiler; no DSP and no SDK):
#   CC=clang tests/run.sh
set -euo pipefail
CC=${CC:-cc}
CXX=${CXX:-c++}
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
"$CC" "${FLAGS[@]}" -o "$OUT/dxbc_ops" "$HERE/test_dxbc_ops.c" "$HOST"/lsfg_npu_params_*.c -lm
"$OUT/dxbc_ops" > "$OUT/dxbc_ops.txt" || { cat "$OUT/dxbc_ops.txt"; exit 1; }
echo "LSFG 4's decoder operations: ok"
"$CC" "${FLAGS[@]}" -o "$OUT/l4_lines" "$HERE/test_l4_lines.c" "$HOST"/lsfg_npu_params_{fit,model,pack,spv}.c -lm
"$OUT/l4_lines" > "$OUT/l4_lines.txt" || { cat "$OUT/l4_lines.txt"; exit 1; }
echo "LSFG 4's sampling positions: ok"
"$CC" "${FLAGS[@]}" -o "$OUT/l4_refused" "$HERE/test_l4_refused.c" "$HOST"/lsfg_npu_{client,engine,params_*,rpc,vtcm}.c -ldl -lm
mkdir "$OUT/refused"
"$OUT/l4_refused" "$OUT/refused" > "$OUT/l4_refused.txt" || { cat "$OUT/l4_refused.txt"; exit 1; }
echo "a refused DLL is read once a minute: ok"
mkdir "$OUT/empty" "$OUT/installed"
echo stand-in > "$OUT/installed/libthorflow_skel.so"
"$OUT/probe" "$OUT/empty" "$OUT/installed" > "$OUT/probe.txt" || { cat "$OUT/probe.txt"; exit 1; }
echo "availability: ok"
"$CC" "${FLAGS[@]}" -o "$OUT/spv" "$HERE/test_spv.c" "$HOST"/lsfg_npu_params_*.c -lm
"$OUT/spv" > "$OUT/spv.txt" || { cat "$OUT/spv.txt"; exit 1; }
echo "shader evaluation: ok"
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
# LSFG 4 from a host's worker to the DSP's sources and back. With the DLL's shader translator (HOST_DXBC: the objects DroidDeck links
# for it) and a Lossless.dll (LOSSLESS_DLL), the parameters are the real ones, made on the way.
I4=(-I "$HERE/host_sys" -I "$HERE/../dsp" -I "$HERE/../dsp/kernels" -idirafter "$HERE/../dsp/sys")
mkdir "$OUT/l4"; jobs=()
"$CC" -std=gnu11 -O2 "${I4[@]}" -c "$HERE/../dsp/thorflow_skel.c" -o "$OUT/l4/skel.o" & jobs+=($!)
"$CXX" -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter -pthread "${I4[@]}" -c "$HERE/l4_dsp.cpp" -o "$OUT/l4/dsp.o" & jobs+=($!)
"$CXX" -std=c++17 -O3 -Wall -Wextra -Werror "${I4[@]}" -c "$HERE/l4_ref.cpp" -o "$OUT/l4/ref.o" & jobs+=($!)
for f in "$HOST"/lsfg_npu_*.c "$HERE/test_l4.c"; do
  "$CC" "${FLAGS[@]}" -c "$f" -o "$OUT/l4/$(basename "$f" .c).o" & jobs+=($!)
done
"$CXX" -std=c++17 -DTF_NO_MATRIX_UNIT -Wall -Wextra -Werror -Wno-unused-parameter "${I4[@]}" -fsyntax-only "$HERE/l4_dsp.cpp" & jobs+=($!)   # (a library without it)
for j in "${jobs[@]}"; do wait "$j"; done
read -ra dxbc <<< "${HOST_DXBC:-}"
"$CXX" -pthread -o "$OUT/l4/test" "$OUT"/l4/*.o ${dxbc[@]+"${dxbc[@]}"} -ldl -lm
"$OUT/l4/test" ${LOSSLESS_DLL:+"$LOSSLESS_DLL"} > "$OUT/l4.txt" || { cat "$OUT/l4.txt"; exit 1; }
echo "LSFG 4 from end to end: ok"
"$CXX" -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter -I "$HERE/../dsp/kernels" -o "$OUT/l4_orders" "$HERE/test_l4_orders.cpp" "$OUT/l4/ref.o"
"$OUT/l4_orders" > "$OUT/l4_orders.txt" || { cat "$OUT/l4_orders.txt"; exit 1; }
echo "LSFG 4's blocks in other orders: ok"
sed -n '/^constexpr int NL = /,/^constexpr int VSLACK/p' "$HERE/../dsp/tf_flow.cpp" > "$OUT/flow_consts.inc"
sed -n '/Choose the layout from the actual lease/,/^  f->vtcm_need = TOTAL;/p' "$HERE/../dsp/tf_flow.cpp" > "$OUT/flow_layout.inc"
sed -n '/ size_t beta_vtcm_bytes()/p; /^inline size_t chain_mask_bytes(/p' "$HERE"/../dsp/kernels/{beta_hvx,chain_blob}.h > "$OUT/flow_sizes.inc"
"$CC" "${FLAGS[@]}" -c "$HOST/lsfg_npu_vtcm.c" -o "$OUT/vtcm_sum.o"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-parameter "${I4[@]}" -I "$HOST" -I "$OUT" -o "$OUT/flow_vtcm" "$HERE/test_flow_vtcm.cpp" "$OUT/vtcm_sum.o" "$OUT/l4/ref.o"
"$OUT/flow_vtcm" > "$OUT/flow_vtcm.txt" || { cat "$OUT/flow_vtcm.txt"; exit 1; }
echo "which flow sizes fit, against the DSP's layouts: ok"
"$CXX" -std=c++17 -O3 -Wall -Wextra -Werror -I "$HERE/../dsp/kernels" -o "$OUT/l4_unit" "$HERE/test_l4_unit.cpp"
"$OUT/l4_unit" > "$OUT/l4_unit.txt" || { cat "$OUT/l4_unit.txt"; exit 1; }
echo "LSFG 4's convolutions on the matrix unit: ok"
# LSFG 4's vector kernels, each against its definition and then all of them in the test above, with the Hexagon SDK's emulation of the
# vector unit where there is one: HEXAGON_NATIVE=<SDK>/tools/HEXAGON_Tools/<version>/Tools/libnative
if [[ -n ${HEXAGON_NATIVE:-} ]]; then
  HVX=(-std=c++17 -O2 -w -D__HVX__ -D__HVXDBL__ -D__HVX_ARCH__=73 -D__HVX_LENGTH__=128 -I "$HEXAGON_NATIVE/include")   # (before the empty stand-ins of host_sys)
  "$CXX" "${HVX[@]}" -pthread "${I4[@]}" -c "$HERE/l4_dsp.cpp" -o "$OUT/l4/dsp.o" & jobs=($!)
  "$CXX" "${HVX[@]}" -I "$HERE/../dsp/kernels" -o "$OUT/l4_kernels" "$HERE/test_l4_kernels.cpp" "$HEXAGON_NATIVE/lib/libnative.a" -lm & jobs+=($!)
  for j in "${jobs[@]}"; do wait "$j"; done
  "$CXX" -pthread -o "$OUT/l4/test_hvx" "$OUT"/l4/*.o ${dxbc[@]+"${dxbc[@]}"} "$HEXAGON_NATIVE/lib/libnative.a" -ldl -lm
  "$OUT/l4/test_hvx" ${LOSSLESS_DLL:+"$LOSSLESS_DLL"} > "$OUT/l4.txt" || { cat "$OUT/l4.txt"; exit 1; }
  "$OUT/l4_kernels" > "$OUT/l4_kernels.txt" || { cat "$OUT/l4_kernels.txt"; exit 1; }
  echo "LSFG 4's vector kernels: ok"
fi
