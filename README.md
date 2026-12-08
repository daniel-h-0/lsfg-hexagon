# lsfg-hexagon

Runs LSFG's motion estimation on a phone's NPU (Qualcomm's Hexagon compute DSP) instead of the GPU. LSFG is the frame
generation of Lossless Scaling. This is for apps that already run LSFG on Vulkan: the app's GPU code still prepares the input
images and draws the generated frames.

A game frame at 2x, with motion estimated at 1920x1080, takes about 11 ms on a Snapdragon 8 Gen 2.

This project isn't affiliated with Lossless Scaling. It was written by analysing that program's motion estimation shaders. It
contains none of their code or data, and reads the weights from the user's own `Lossless.dll` on the device.

## Where it runs

| Device | Result |
|---|---|
| AYN Thor (Snapdragon 8 Gen 2), NPU enabled with a modified boot image, SELinux permissive | Works, in an ordinary app without root |
| The same device, SELinux enforcing | The system stops apps from starting an NPU session |
| A stock AYN Thor | The NPU is switched off |
| Newer NPUs (8 Gen 3, 8 Elite, 8 Elite Gen 5) | Same output in Qualcomm's simulator, no device tried |
| Snapdragon 8 Elite handhelds | Apps can't load Qualcomm's NPU library on two of them, according to another project |
| Others | Not tested. The NPU needs 8 MB of fast memory (VTCM) |

## What's in it

| Folder | Contents |
|---|---|
| `host/` | The app's side, in C. It loads Qualcomm's NPU library at run time and links nothing of it. |
| `dsp/` | The program that runs on the NPU. |
| `tests/` | Tests for the app's side. They need no NPU: `bash tests/run.sh` |

## Using it in an app

1. Add this to the manifest, inside `<application>`:
   `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`
2. Ship `libthorflow_skel.so` as a plain file in the app's own folder. The [releases](https://github.com/daniel-h-0/lsfg-hexagon/releases)
   have it, or build it as below.
3. Fill in an `lsfg_npu_local_config`: the library's folder, a private folder for parameters, and the path of `Lossless.dll`.
4. Call `lsfg_npu_local_probe` off the main thread to find out if the NPU can be used, then `lsfg_npu_local_check_dll` for the DLL. If not, each gives
   a reason to show the user.
5. Give `lsfg_npu_pipe` the connector `lsfg_npu_local_open`, then hand it each frame's seven input images. It returns the motion.

The first use with a new `Lossless.dll` takes 2 to 3 seconds. If the NPU has no answer for a frame, the app decides what to show.

## Building the NPU library

```
CLANG=clang++-18 ./build_dsp.sh
```

This needs Clang 18 and LLD 18 (Ubuntu 24.04's packages) and no vendor SDK. The same sources give the same file. The system
functions it uses are declared in `dsp/sys`, and each header names the public source it was written from.

## Licence

GPL-3.0-or-later.

**Additional permission under GNU GPL version 3 section 7.** If you modify this library, or any covered work, by linking or combining it with Qualcomm's QNN runtime libraries of the Qualcomm AI Runtime SDK (QAIRT), or a modified version of those libraries, containing parts covered by the terms of Qualcomm's AI Stack License, the licensors of those parts grant you additional permission to convey the resulting work.

The DSP side's declarations of the system interface follow public sources under BSD and MIT licences: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
