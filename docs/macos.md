# Running VisoMaster Fusion on macOS

Macs have no CUDA or TensorRT. Models run through ONNX Runtime's CoreML provider
instead, which uses the GPU (Metal) and, on Apple Silicon, the Neural Engine.

| Mac | Default provider | SDR Recording (H.264 / HEVC) |
| --- | --- | --- |
| Apple Silicon, macOS 14 or later | CoreML | VideoToolbox (hardware) |
| Intel | CPU (CoreML selectable) | libx264 / libx265 |

AV1 recording uses `libsvtav1` on CPU, and 10-bit HDR10 recording uses `libx265`.

## Setup

```bash
brew install uv ffmpeg
git clone https://github.com/VisoMasterFusion/VisoMaster-Fusion
cd VisoMaster-Fusion
./Start_mac.sh
```

The first run installs Python 3.12, the macOS requirements, and the model files
(about 20+ GB). Later runs start the app directly. After a `git pull`, run:

```bash
./Start_mac.sh --update
```

`Start.bat`, `Start_Portable.bat`, and the portable launcher are Windows-only.

## How CoreML is made to work

Handing the original models directly to CoreML gains little. CoreML only accepts
fixed input sizes here (`RequireStaticInputShapes=1`), and has no native MLProgram
kernel for `Pad`, `BatchNormalization`, `Flatten`, `Gather`, `ReduceL2`, or older
`Split` operators. Each unsupported node splits the model, and every split copies
data to the CPU and back.

`app/processors/utils/coreml_graph.py` rewrites each eligible model the first time
CoreML loads it: it pins the input sizes to those the app uses (including 512 px
for `RetinaFace`, `SCRFD2.5g`, `MODNet`, and 512 px frame-enhancer tiles) and
replaces unsupported operators with exact equivalents. Most models used in a swap
then execute as a single CoreML partition. Weights and numerics do not change,
apart from normal rounding in half-precision models. `CodeFormer` is widened to
single precision (FP32) because CoreML refuses to compile it in half precision.
External-data models larger than 2 GB (such as `OSDFaceUNet`) skip graph rewriting
and load as-is.

Rewritten and compiled models are cached in `coreml-cache/`. The first load of a
model is therefore slower and subsequent loads are fast. The folder can be deleted
at any time and will be rebuilt on demand.

If CoreML rejects a model at compile time, the app prints a warning and
transparently falls back to running that model on the CPU.

## Measuring and tuning speed

```bash
.venv/bin/python -m app.tools.benchmark_macos --units ALL CPUAndGPU CPUAndNeuralEngine
```

This compares CPU and CoreML for each downloaded model, with the original and
rewritten graphs. `pieces` is how many subgraphs CoreML split the model into
(`1` is ideal).

Without `--units` it uses the hardware the app selects automatically. Results
measured on an Apple M4 Pro:

| Model | CPU | CoreML |
| --- | --- | --- |
| RetinaFace | 25 ms | 4 ms |
| Inswapper128 | 290 ms | 36 ms |
| InStyleSwapper256 A | 960 ms | 136 ms |
| XSeg | 42 ms | 21 ms |
| FaceParser | 50 ms | 9 ms |
| GFPGAN v1.4 | 597 ms | 103 ms |
| CodeFormer | 1548 ms | 135 ms |
| RestoreFormer++ | 1531 ms | 113 ms |
| RealESRGAN x2 (512 px tile) | 6658 ms | 146 ms |

The app runs most models on the GPU (`CPUAndGPU`) and frame upscalers with the
Neural Engine (`COMPUTE_UNITS` in `coreml_graph.py`). To force one setting for
every model instead:

```bash
VISOMASTER_COREML_UNITS=ALL ./Start_mac.sh
```

On Intel Macs, `CPU` remains the default provider. CoreML was slower there on the
original graphs (i7-9750H / Radeon Pro 5300M: `inswapper_128` 1244 ms vs 1021 ms
on CPU), and the rewritten graphs have not been benchmarked on Intel hardware.

## Why PyTorch stays on the CPU

Only the ONNX models run on the GPU / Neural Engine; tensor pre- and
post-processing between models runs on the CPU. PyTorch supports Metal (MPS),
but the pipeline passes tensors to ONNX Runtime directly by buffer address
(`io_binding`), and ONNX Runtime cannot read a Metal buffer pointer. Moving
PyTorch tensors to MPS would require copying every bound tensor back to CPU
memory before every model call. `platform_support.torch_device_for_provider()`
is the single place that controls this.

## Notes

- **Webcam:** macOS asks for camera permission for your terminal app. If no
  webcam appears, enable it under **System Settings > Privacy & Security >
  Camera**, then restart the terminal.
- **Virtual camera:** Requires OBS with its virtual camera installed.
- **Detector Input Size:** On CoreML, `RetinaFace` and `SCRFD` use their static
  512 px prepared graph regardless of the `Detector Input Size` (512 / 640)
  setting or VR Face Editor crop size.
- **SDR presets & quality:** `p1`–`p7` are NVIDIA presets. On Intel Macs using
  `libx264` / `libx265`, they select the nearest software preset; Apple Silicon's
  VideoToolbox hardware encoder ignores presets and AQ toggles, and maps the
  0–51 quality slider to VideoToolbox's 1–100 `-q:v` scale.
- **Memory bar:** Shows macOS unified memory usage, which the GPU shares.
- **Workspaces from Windows:** A saved TensorRT, TensorRT-RTX, or CUDA provider
  falls back to the best provider available locally, and a Windows webcam backend
  falls back to the default backend.
- **Rosetta:** An Intel (`x86_64`) Python running on Apple Silicon has no GPU
  acceleration. `Start_mac.sh` detects this and refuses to run under Rosetta.

## Credits

Apple Silicon CoreML graph rewriting, M4 Pro hardware tuning, VideoToolbox
improvements, and the self-bootstrapping macOS setup were originally developed
by **[@phend0](https://github.com/phend0)** and adapted for `dev`.
