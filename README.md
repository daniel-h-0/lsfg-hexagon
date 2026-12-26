# lsfg-hexagon

Runs LSFG's motion estimation on a phone's NPU (Qualcomm's Hexagon compute DSP) instead of the GPU. LSFG is the frame
generation of Lossless Scaling. This is for apps that already run LSFG on Vulkan. It has two tiers:

- **Tier 1:** the NPU estimates the motion. The app's GPU code still prepares the input images and draws the generated frames.
- **Tier 2:** the NPU also prepares the input images and draws the generated frames, in buffers the app shares with it.

Both tiers remain active: use **Tier 2** when linear DMA-BUF buffers and the NPU frame budget allow, and **Tier 1** for larger/over-budget modes, post-upscaling, or map-refusal fallback. Optional BacterIA HUD hold works on both.

LSFG 4, the model Lossless Scaling 3.3 added, runs in Tier 1 only: [its own section](#lsfg-4) says what is different and what has been tried.
The rest of this page is about LSFG 3.1.

A game frame at 2x, with motion estimated at 1920x1080, takes about 11 ms on a Snapdragon 8 Gen 2.

This project isn't affiliated with Lossless Scaling. It was written by analysing that program's motion estimation shaders. It
contains none of their code or data, and reads the weights from the user's own `Lossless.dll` on the device.

## Where it runs

| Device | Result |
|---|---|
| AYN Thor (Snapdragon 8 Gen 2), cDSP enabled at runtime (stock `vendor_boot`, e.g. Thor NPU Kit) or with a modified boot image, SELinux permissive | Works, in an ordinary app without root |
| The same device, SELinux enforcing | The system stops apps from starting an NPU session |
| A stock AYN Thor | The NPU is switched off |
| Newer NPUs (8 Gen 3, 8 Elite, 8 Elite Gen 5) | Same output in Qualcomm's simulator, no device tried |
| Snapdragon 8 Elite handhelds | Apps can't load Qualcomm's NPU library on two of them, according to another project |
| Poco F6 (Snapdragon 8s Gen 3, SM8635) | [Contributor tested the 4 MB path with a modified DroidDeck build](https://github.com/daniel-h-0/lsfg-hexagon/pull/1) |
| Others | Not tested |

The engine requests 8 MB of fast memory (VTCM) when available. With 4 MB it keeps frame history in system memory
and loads it into VTCM as needed. Each request requires a single page because the DSP's vector gathers cannot cross
page boundaries. The probe checks total capacity. Whether a flow size fits in it, `lsfg_npu_local_flow_fits` tells before anything
is opened ([below](#flow-sizes)). Opening a session can still fail if another app holds a part of the memory at that moment.

## What's in it

| Folder | Contents |
|---|---|
| `host/` | The app's side, in C. It loads Qualcomm's NPU library at run time and links nothing of it. |
| `dsp/` | The program that runs on the NPU. |
| `tests/` | Tests of both sides, on a PC. They need no NPU: `bash tests/run.sh` |

## Using it in an app

1. Add this to the manifest, inside `<application>`:
   `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`
2. Ship `libthorflow_skel.so` as a plain file in the app's own folder. The [releases](https://github.com/daniel-h-0/lsfg-hexagon/releases)
   have it, or build it as below. Use the library built from the same commit as the `host/` files: release `v0.1.0` has
   no Tier 2; `v0.2.2` adds 4 MB VTCM support and bounded BacterIA HUD hold.
3. Fill in an `lsfg_npu_local_config`: the library's folder, a private folder for parameters, and the path of `Lossless.dll`.
4. Call `lsfg_npu_local_probe` off the main thread to find out if the NPU can be used, then `lsfg_npu_local_check_dll` for the DLL. If not, each gives
   a reason to show the user. Keep the probe's status: `lsfg_npu_local_flow_fits` tells from it which [flow sizes](#flow-sizes) fit.
5. Give `lsfg_npu_pipe` the connector `lsfg_npu_local_open`, then hand it each frame's seven input images. It returns the motion.

### Flow sizes

How large a flow the NPU can take depends on the DSP's fast memory, on its number of vector units and on the model.
`lsfg_npu_local_flow_fits` works it out from the probe's status, without a call to the DSP and in microseconds, so an app can ask it
for every size in a menu:

```c
uint32_t w, h;
switch (lsfg_npu_local_flow_fits(&status, LSFG_NPU_MODEL_3, 2432, 1523, &w, &h)) {
case 1:  break;   // it fits. If w x h is smaller than asked, it runs with fewer workers, and w x h is the better choice
case 0:  break;   // it does not: w x h, here 2058x1288, is the largest of this shape that does (0 x 0: none)
default: break;   // -1: the probe got no answer from a DSP
}
```

The largest flows on a DSP with four 128-byte vector contexts, such as the Thor's:

| VTCM | LSFG 3.1, 16:9 | LSFG 3.1, 16:10 | LSFG 4, 16:9 | LSFG 4, 16:10 |
|---|---|---|---|---|
| 8 MB | 2170x1220 | 2060x1287 | 1280x720 | 1280x800 |
| 4 MB | 2241x1260 | 2124x1327 | 768x432 | 768x480 |

They say what fits, not what is fast enough for a game. (With 4 MB, LSFG 3.1's frame history is in system memory, which leaves room for a
slightly larger flow.) The engine uses fewer workers by itself where a size has no room for all of them.
`host/lsfg_npu_vtcm.h` has the same questions for a given number of workers and amount of memory.

For Tier 2, use the `lsfg_npu_pipe_t2_*` calls in `host/lsfg_npu_pipe.h`. `lsfg_npu_pipe_t2_ok` says if the NPU offers it.
The app lends output buffers through the callbacks of `lsfg_npu_pipe_t2_set_cb` and posts each frame with
`lsfg_npu_pipe_t2_post`. Both name linear RGBA8 buffers by their DMA-BUF descriptors, and the pipe maps them. It collects the generated frames with
`lsfg_npu_pipe_t2_join`. `lsfg_npu_pipe_t2_set_rot` asks for output turned 90 or 270 degrees, for a portrait panel.

Both tiers also support optional neural HUD hold via the BacterIA model (`LSFG_NPU_PLAN_BACTERIA`, MIT — see
`LICENSES/BacterIA-MIT.txt`). In Tier 2, `lsfg_npu_pipe_set_bacteria` enables fused HUD-hold blending inside the NPU's
generate pass. In Tier 1, apps supply packed inputs (`x->bac_in`/`x->bac_out`) to receive an 8-bit HUD hold mask
(`w4`) at one quarter of the width and height. To match Tier 2, bilinearly interpolate the mask first. Where the
two source RGB triplets are identical, add one sixteenth of the rounded mask byte (integer division), saturating
at 255. Leave the existing difference gate and generated alpha intact. The mask and recurrent state do not change.

The first use with a new `Lossless.dll` takes 2 to 3 seconds. If the NPU has no answer for a frame, the app decides what to show.

## LSFG 4

LSFG 4 finds the motion once a game frame, whatever the number of generated frames between two of them. The NPU does
that part: everything between the picture's pyramid (the program's shaders 401 and 402) and the drawing of a generated
frame (404), which stay with the app's GPU.

- Set `model = LSFG_NPU_MODEL_4` in the `lsfg_npu_xfer`, the flow's size in `w[0]` and `h[0]`, the pyramid's levels in
  `l4_mip` and room for the 11 images that 404 reads in `l4_out`. `lsfg_npu_l4_levels`, `lsfg_npu_l4_size` and
  `lsfg_npu_l4_form` in `host/lsfg_npu.h` give their number, sizes and formats. The rest is as in step 5 above.
- `lsfg_npu_local_check_dll_l4` is the check of the DLL. It takes a fraction of a second. The app must link a translator
  from DXBC to SPIR-V, as for LSFG 3.1 with a DLL of that kind (`lsfg_npu_translate_dxbc`, declared in `host/lsfg_npu_params_l4.c`).
- The flow's size is 64x64 to 4096x4096, as far as it [fits](#flow-sizes): 1280x720 in 8 MB of VTCM, 768x432 in 4 MB. For a size
  that does not fit, `lsfg_npu_pipe_service` sets `hello` to `LSFG_NPU_READY_FLOW_MEMORY`.
- The NPU's matrix unit does most of the convolutions, with the same results, on a Hexagon V73 (Snapdragon 8 Gen 2) when the
  system grants it with all 8 MB of VTCM. `matrix_unit = 0` in `lsfg_npu_local_config` leaves them to the vector units. So does
  the engine by itself, for the rest of the session, when the unit is refused; the frame at which that happens counts as a
  first one. The engine holds the unit as it holds the VTCM, from open to close: a neural network in another app waits or
  runs without it. Built with `EXTRA=-DTF_NO_MATRIX_UNIT ./build_dsp.sh`, the library never asks for it.
- `lsfg_npu_local_selftest_l4` runs frames of a moving pattern through all of it and gives the time of each pass, and the
  matrix unit's part.

On an AYN Thor (Snapdragon 8 Gen 2) without a game running, a frame takes 2.5 ms at a flow of 576x324, 4.9 ms at 960x540 and
8.3 ms at 1280x720. With the vector units alone it takes 3.3, 6.8 and 11.1 ms, with the same bytes as on a PC. The matrix
unit gives the same bytes in Qualcomm's simulator. That of the one Thor tried has a defect: one bit of some sums is wrong,
and the images differ a little from the PC's (PSNR about 50 dB and more). With those sums made again on the scalar unit, they are
the PC's, byte for byte.

Beside a game, Skyrim at 1920x1080 in a test build of DroidDeck, a call took 7 ms on average and 10.3 ms at worst at a flow
of 1280x720, about 40 times a second. In ten minutes of play no frame went without an answer. (That library was built with
Qualcomm's compiler. Clang 18's, which the figures above are for, takes about 3 % longer.)

On a PC the vector code gives the same bytes as the plain C++ definitions of the passes, in Qualcomm's simulator too.
Against the program's own shaders on a GPU, frames generated from five 720p sequences are as close to the real frame in
between (within 0.2 dB).

## Building the NPU library

```
CLANG=clang++-18 ./build_dsp.sh
```

This needs Clang 18 and LLD 18 (Ubuntu 24.04's packages) and no vendor SDK. The same sources give the same file. The system
functions it uses are declared in `dsp/sys`, and each header names the public source it was written from.

## Licence

GPL-3.0-or-later.

**Additional permission under GNU GPL version 3 section 7.** If you modify this library, or any covered work, by linking or combining it with Qualcomm's QNN runtime libraries of the Qualcomm AI Runtime SDK (QAIRT), or a modified version of those libraries, containing parts covered by the terms of Qualcomm's AI Stack License, the licensors of those parts grant you additional permission to convey the resulting work.

The DSP side's system-interface declarations and the optional BacterIA HUD-hold weights/architecture follow public sources under BSD and MIT licences: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
