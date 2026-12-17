# Switch2Play

Low-latency Switch 2 monitor player built for the **AVerMedia Live Gamer Ultra 2.1 (GC553G2)** and **AMD Radeon AI PRO R9700** (Windows DirectX 11/12 + DirectML, and Linux Wayland/Vulkan + V4L2 + PipeWire).

## Features
- **4 Complete Image Quality Enhancement Options (All Stackable & Selectable in Settings):**
  1. **Temporal Optical-Flow AA (`T`) — FSR/TAA-Style Shimmer Elimination:**
     - Reuses the 4-level bidirectional optical-flow pyramid (zero duplicate flow cost with 2× Frame Gen), 5-tap sharp Catmull-Rom history reprojection, **3×3 YCoCg Variance Clipping** (anti-ghosting), forward-backward disocclusion rejection, scene-cut reset, and static HUD protection.
  2. **Stronger Neural HLSL Shaders (`ArtCNN C4F16 DN` MIT):**
     - **ArtCNN Neural SSAA** (16-channel shared-memory CNN doing 2× neural reconstruction → 1× anti-aliased SSAA resolve, much cleaner on 3D games than Anime4K).
     - **ArtCNN 2× Neural Super-Resolution** upscaler (ideal for 1080p→4K or 1440p→4K Switch 2 capture modes).
     - Also retains **Anime4K Restore CNN (Natural / Crisp)** and **SMAA 1×**.
  3. **DirectML ONNX AI Engine (Zero-Copy DX11↔DX12 GPU Interop):**
     - Runs real `.onnx` neural models directly on GPU AI/Matrix hardware via **ONNX Runtime + DirectML** with zero CPU readback.
     - Works for both **1:1 Native AA** and **2× Super-Resolution** (`DirectML ONNX AI` / `DirectML ONNX 2x SR`).
     - Auto-discovers any 1-channel (Luma) or 3-channel (RGB) FP16/FP32 `.onnx` model dropped into `models/` (ships with MIT-licensed `ArtCNN_C4F16_DN`, `ArtCNN_C4F32_DN`, `ArtCNN_R8F64`, and `ArtCNN_R8F64_JPEG444`).
  4. **Precision Analytical Pipeline (Zero "AI Look"):**
     - **CMAA2** (Conservative Morphological Anti-Aliasing 2 with perceptual RGB edges, local contrast adaptation, and 16-px Z-shape diagonal span reconstruction).
     - **Luma-Guided Joint Bilateral Chroma Upsampling** for NV12 / YUY2 / P010 HDMI capture (sharpens colored edges and HUD text).
     - **Edge-Preserving Multi-Ring Debanding + Triangular IGN Dithering** (removes 8-bit sky/shadow banding).
- **Real-Time GPU 2× Frame Generation (30→60, 60→120, 120→240 fps):**
  - 4-level coarse-to-fine pyramidal optical flow with sub-pixel Lucas-Kanade refinement, joint bilateral smoothing, occlusion-aware bidirectional warping, static HUD protection, and scene-cut detection.
- **AMD FidelityFX FSR 1.0 (EASU) + RCAS Sharpening** plus Catmull-Rom Bicubic & Neural 2× Super-Resolution.
- **Auto-Detected AVerMedia GC553G2 Video & Audio + Smart Signal Auto-Standby:**
  - Async Windows Media Foundation video capture (`NV12`, `YUY2`, `P010 HDR10` with ACES tone-mapping, `RGB24`/`RGB32`) + event-driven WASAPI low-latency audio passthrough.
  - Auto-opens borderless fullscreen when Switch 2 turns on and hides to the system tray (`~0% GPU`) when Switch 2 sleeps.

## Quick Start
- **Windows:** Double-click **`Launch_Switch2Play.bat`** (or run `build\Release\Switch2Play.exe`).
- **Linux:** Run **`./Launch_Switch2Play.sh`** (or `./build/Switch2Play --show`).
- Press **`Tab`** (or **`F1`**) to open the Settings Drawer and mix & match image quality options live, or press **`F4`** for split-screen Before/After comparison.

## Hotkeys
| Key | Action |
|---|---|
| `Tab` or `F1` | Open / close Settings Drawer |
| `F11` or `Alt+Enter` or Double-Click | Toggle Borderless Fullscreen |
| `A` | Cycle **Native AA Mode** (ArtCNN / ArtCNN+CMAA2 / DirectML ONNX / CMAA2 / Anime4K / SMAA / Off) |
| `T` | Toggle **Temporal Optical-Flow AA (FSR-Style TAA)** ON / OFF |
| `G` | Toggle **2× Frame Generation** ON / OFF |
| `F4` | Toggle **Split-Screen Before/After Compare** (drag horizontally on video) |
| `F3` | Toggle **Performance HUD** |
| `M` | Mute / Unmute Audio |
| `R` | Refresh / reconnect capture devices |
| `H` | Hide to System Tray (Standby) |
| `Esc` | Close menu or exit fullscreen |

## Logs & Crash Reports

Switch2Play writes a diagnostic log next to the executable:

- `Switch2Play.log` — timestamped, thread-tagged lifecycle and error events
  (capture start/stop, HDMI signal acquired/lost, renderer/capture/audio failures, shutdown).
  Rotates to `Switch2Play.log.1` once it passes 8 MB.
- `Switch2Play.crash.log` — written on a crash (SIGSEGV/SIGBUS/SIGABRT/SIGFPE/SIGILL on
  Linux, unhandled exceptions and `std::terminate` on Windows): signal/exception context,
  the last 512 log lines, and a native stack trace. The process then re-raises, so core
  dumps still work on Linux.

Set `S2P_LOG=debug|info|warn|error|off` (default `info`) to change verbosity, and
`S2P_LOG_FILE=/path/to.log` to relocate the log. When investigating a crash, attach both
files plus the last lines of `Switch2Play.log`.

## Rebuild from Source

### Windows
```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

### Linux (Arch / CachyOS / Wayland / Vulkan)
Requires `cmake`, `ninja`, `glslang` (`glslangValidator`), `sdl3`, `vulkan-icd-loader`, `cairo`, `pango`, and `libpulse` (PipeWire PulseAudio compat).
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/s2p_probe
./Launch_Switch2Play.sh
```
*(Note: DirectML ONNX AI is Windows-only; on Linux, `DirectML_ONNX` and `DirectML_2x` cleanly fall back to ArtCNN Neural SSAA / AMD FSR 1.0, while Temporal Optical-Flow AA, ArtCNN C4F16 DN, Anime4K CNNs, CMAA2, SMAA 1×, Guided Chroma, Debanding, 2× Frame Generation, and RCAS run natively on Vulkan.)*
