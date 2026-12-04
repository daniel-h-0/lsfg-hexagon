# LSFG motion estimation on the Hexagon compute DSP

The motion-estimation half of Lossless Scaling frame generation (its alpha, beta, gamma and delta passes), computed on a
Qualcomm Hexagon compute DSP ("NPU") instead of the GPU. The mipmaps and the final generate pass stay on the GPU. It is
made to be embedded in an app that already has an LSFG implementation on Vulkan.

Not affiliated with Lossless Scaling or its author. This repository holds **no shader code, no weights and no other data of
Lossless Scaling**: the engine's parameters are derived on the device from the user's own `Lossless.dll`, where it stays. The integer
kernels in `dsp/` compute the same arithmetic as that program's motion-estimation shaders; they were written by analysing
those shaders, and the parameters come from the user's own copy of the program at run time.

## What is where

| | |
|---|---|
| `dsp/` | The DSP side: a FastRPC library (`libthorflow_skel.so`) with hand-written HVX kernels, run in the unsigned process domain |
| `host/` | The app side, C11, no vendor SDK and nothing linked: FastRPC through `dlopen` (`lsfg_npu_rpc`), the engine's client (`lsfg_npu_engine`), a serving thread in the app's own process and an availability probe (`lsfg_npu_local`), the client and worker a renderer uses (`lsfg_npu_client`, `lsfg_npu_pipe`), and the parameters from the DLL (`lsfg_npu_params`) |
| `build_dsp.sh` | Builds the DSP library with an ordinary Clang and LLD (see below) |

## Building the DSP library

```
CLANG=clang++-18 ./build_dsp.sh
```

It takes a Clang with the Hexagon target, and LLD: Ubuntu 24.04's Clang 18 has it. Nothing of Qualcomm's SDK is used or linked: the DSP's system
functions are declared in `dsp/sys`, where each header names the public source it was written from, and the DSP's own process provides them
when it loads the library. The same sources and tools give the same file.

Tested so far: the library Clang 18 and LLD 18 make gives the same output as the one Qualcomm's compiler makes, in Qualcomm's simulator and
on one device (AYN Thor, QCS8550). There a frame with a 1920x1080 flow at 2x takes 11.1 ms against 10.8, and 9.4 against 9.2 at the next
clock step. It asks the DSP for one clock step for core and bus together, or leaves the clock to the DSP where no public source gives the
number of the step asked for.

## Using it in an app

1. Name the vendor's FastRPC library in the manifest, inside `<application>`:
   `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`
2. Ship `libthorflow_skel.so` as a plain file in the app's own folder (it is loaded by the DSP, not by the app's linker).
3. Ask `lsfg_npu_local_probe` (off the main thread) whether this process can run the engine. It opens a real session, so a
   yes means yes; a no comes with one sentence to show under a greyed-out switch.
4. Build the parameters for the flow size once from the user's `Lossless.dll` (`lsfg_npu_params.h`).
5. Give `lsfg_npu_pipe` the connector `lsfg_npu_local_open`, and hand it each frame's seven flow inputs.

There is no fallback inside: an app decides what a frame without an answer shows.

## Which devices

| | |
|---|---|
| Snapdragon 8 Gen 2 (Hexagon v73) | Runs on one device (AYN Thor, QCS8550), in an ordinary app's process, with SELinux permissive: about 10.7 ms for a 1920x1080 flow (with the library Qualcomm's compiler made) |
| Hexagon v75, v79, v81 (8 Gen 3, 8 Elite, 8 Elite Gen 5) | The same binary gives the same output in Qualcomm's simulator. No such device has been tried |
| A DSP with less than 8 MB of VTCM | Refused by the probe |
| A device whose system policy keeps apps from opening a DSP session | Refused by the probe. This includes the AYN Thor with SELinux enforcing |

How many phones and handhelds let an app open a session on the compute DSP is the open question. Some expose the vendor's
library to apps, some do not.

## Licence

GPL-3.0-or-later.
