#!/bin/bash
# Builds the DSP side of the engine, libthorflow_skel.so (Hexagon v73, HVX 128 B), with the Hexagon SDK (6.x).
#   HEXAGON_SDK_ROOT=/path/to/Hexagon_SDK/6.x ./build_dsp.sh [out dir]
# The SDK is Qualcomm's and is not part of this repository. A v73 binary also runs on newer generations (README).
set -euo pipefail
SDK=${HEXAGON_SDK_ROOT:?set HEXAGON_SDK_ROOT}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(mkdir -p "${1:-$HERE/out}" && cd "${1:-$HERE/out}" && pwd)
TOOLS=$(ls -d "$SDK"/tools/HEXAGON_Tools/*/Tools | head -n1)
QURT=$SDK/rtos/qurt/computev73
GEN=$(mktemp -d); trap 'rm -rf "$GEN"' EXIT
"$SDK/ipc/fastrpc/qaic/Ubuntu/qaic" -mdll -I "$SDK/incs" -I "$SDK/incs/stddef" -o "$GEN" "$HERE/dsp/thorflow.idl" > /dev/null
INCS=(-I"$HERE/dsp" -I"$GEN" -I"$HERE/dsp/kernels" -I"$QURT/include/qurt" -I"$QURT/include/posix" -I"$SDK/incs" -I"$SDK/incs/stddef")
FLAGS=(-ffile-prefix-map="$HERE"=. -ffile-prefix-map="$GEN"=gen -mv73 -G0 -fpic -O2 -mhvx -mhvx-length=128B -D__V_DYNAMIC__ -Wall -Wno-unused-function -fdata-sections)
OBJS=("$GEN/thorflow_skel.o")
"$TOOLS/bin/hexagon-clang" "${FLAGS[@]}" "${INCS[@]}" -c -o "$GEN/thorflow_skel.o" "$GEN/thorflow_skel.c"
for f in "$HERE"/dsp/tf_*.cpp "$HERE/dsp/thorflow_dsp.cpp"; do
  o="$GEN/$(basename "${f%.cpp}").o"
  "$TOOLS/bin/hexagon-clang++" "${FLAGS[@]}" -std=c++17 -fno-exceptions -fno-rtti "${INCS[@]}" -c -o "$o" "$f"
  OBJS+=("$o")
done
"$TOOLS/bin/hexagon-clang++" -mv73 -G0 -fpic -shared -Wl,--no-threads -Wl,-Bsymbolic -Wl,-soname=libthorflow_skel.so -o "$OUT/libthorflow_skel.so" \
  -nodefaultlibs -Wl,-Bstatic -lc++ -lc++abi -lc_eh -lgcc -Wl,-Bdynamic "${OBJS[@]}"
# (one linker thread: with more, the order of the jump table changes from build to build.) No paths of the machine it was built on (debug names, the linker's command line)
"$TOOLS/bin/hexagon-strip" --strip-unneeded -R .comment "$OUT/libthorflow_skel.so"
sha256sum "$OUT/libthorflow_skel.so"
