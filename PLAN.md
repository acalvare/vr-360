# Pano3D v2 — Insta360 X6 to Quest 3 Stereoscopic 3D Pipeline

*Revised after [adversarial_review.md](file:///home/alexc/.gemini/antigravity/brain/67d76d62-9bd1-4c52-82d2-6734cd168942/adversarial_review.md).*

A local **RTX 4090 (24 GB VRAM)** pipeline that converts stitched 2:1 equirectangular JPGs from an **Insta360 X6** into sharp, optically comfortable **8K (`8192 × 8192`) Stereoscopic 3D 360° Over-Under** photos for **Meta Quest 3**, built validation-first around a clean **source-space Layered Depth Image (LDI)** core.

---

## Key Architectural Upgrades (From Adversarial Review)

| Area | Original Plan | Revised Plan (v2) | Why |
| --- | --- | --- | --- |
| **Comfort Math** | `near_clamp_m`, `depth_gamma`, `convergence_m`, `cos(φ)` pole taper | Single $C^1$ angular-shift soft knee pinned to $\Delta=0$ at $\infty$, `smoothstep(60°, 80°, \|φ\|)` pole merge, $\rho > r$ guard, auto per-photo $\Delta_{\max}$ | Eliminates eye divergence (`convergence_m`), bent geometry (`depth_gamma`), pole twist (`cos φ`), and nadir NaNs |
| **Metric Scale** | Treated DA² as metric | Explicit **metric scale estimator**: ground-plane camera-height fit (−45° to −75°, excluding nadir) + metric model votes (median log-scale) | DA²/DA360 are scale-invariant; wrong scale causes dollhouse/giantism and gallery scale jumps |
| **Depth Edges** | RGB-guided filter upsampling | **Bimodal discontinuity snapping** (color-affinity / joint weighted median) + **soft boundary alpha** on fine edges (hair/foliage) | Guided filters create intermediate depths along silhouettes → rubber-sheeting halos no inpainter can fix |
| **Rendering & Inpainting** | Forward point splat + per-eye LaMa + FLUX.1-Fill-dev | **Source-space two-layer LDI** inpainted **once** (context-sanitized **LaMa** + local **grain matching**) → crack-free **per-row 1D / per-layer backward GPU warp** | Eliminates cracks, eliminates binocular rivalry behind thin occluders (poles/arms/branches), makes slider re-renders instant, and cuts FLUX (comfort knee caps holes ≤ ~50 px, where FLUX's 16 px tokens hurt more than help) |
| **Depth Fusion** | Default two-stage cubemap affine fusion | **In-headset bake-off first** (DA²/DA360 vs. MoGe-2 panorama); if fusion is needed, use **equatorial tangent views** with explicit $r = z/\cos\alpha$ conversion + **gradient-domain Poisson fusion** in log-distance | Avoids cubemap corner $1.73\times$ distortion, avoids affine seam kinks, and skips wasted compute above 65° elevation |
| **Quest 3 Metadata & I/O** | `piexif` + copy `GPano` XMP + 12K preset + PIL I/O | `PyTurboJPEG`/nvJPEG decode straight to working size, **baseline (non-progressive) 8K JPEG**, **strip stale `GPano`**, `exiftool` allow-list (Date/GPS/Make/Model/sRGB ICC + `--strip-gps`), filename + 1:1 detection | Copying 15520×7760 `GPano` onto 8192² TB breaks GPano viewers; baseline JPEG decodes faster on Quest; 8K matches Quest 3's ~25 PPD |
| **Web UI & WebXR** | Full FastAPI UI + Three.js sphere + auto self-signed HTTPS in v1 | **Defer full Web UI** until M3 passes Quest 3 inspection; use SMB/Quest player + CLI contact sheets first; shrink optional M5 WebXR to static **`XREquirectLayer`** (`stereo-top-bottom`) over `adb reverse` or Tailscale | Avoids premature UI work, avoids self-signed cert friction, and `XREquirectLayer` is sharper than a double-resampled Three.js sphere |
| **Sequencing** | Validation last (M6) | **Validation first (M0)**: calibration panorama + analytic ground-truth test + rough baseline on the 8 X6 photos in Quest 3 immediately | Locks down eye order, player filename tokens, resolution limits, and depth winner on real footage before optimizing |

---

## Revised Pipeline Architecture

```mermaid
flowchart TD
    A["Stitched 2:1 Equirectangular JPG (X6 120 MP)"] --> B["Stage 0: Fast GPU/TurboJPEG Decode to 8K Working Size + sRGB ICC + Optional Manual Horizon Level"]
    B --> C1["Stage 1: Spherical Depth Estimation (Bake-off Winner: DA2 / DA360 / MoGe-2 + Optional Equatorial Poisson Fusion)"]
    C1 --> C2["Metric Scale Calibration (Floor Plane Fit + Metric Model Votes) + Sky -> Infinity + Nadir -> Ground Plane"]
    C2 --> C3["Bimodal Discontinuity Edge Snapping + Boundary Alpha"]
    C3 --> D["Stage 2: Source-Space 2-Layer LDI Construction (Max Comfort Shift Band + Depth Extrapolation)"]
    D --> E["Stage 3: Single-Pass Background Inpainting (Foreground-Sanitized Context -> LaMa on 1-2K Crops + Local Grain Matching)"]
    E --> CACHE[("Disk Cache: Float16 Log-Distance + Scale Meta + 2-Layer LDI + JSON Settings")]
    CACHE --> F["Stage 4: Comfort Mapping (Auto C1 Angular-Shift Knee, Smoothstep Pole Merge, rho > r Guard) + Crack-Free 1D / Layer-Backward GPU ODS Render"]
    F --> G["Stage 5: Stack 8192x8192 Over-Under Baseline JPEG + Strip Stale GPano + Allow-Listed EXIF via exiftool"]
    G --> OUT1["Mirrored output/ Folder (_360_TB.jpg for immerGallery / Skybox / 4XVR / Moon VR)"]
    G --> OUT2["CLI Diagnostic Contact Sheets (Depth + Edge Overlay + Anaglyph PNG)"]
    CACHE -. "Optional M5 / Future" .-> OPT["Static XREquirectLayer WebXR Preview / Future 6DoF Asset"]
```

---

## Core Mathematical & Engineering Specifications

### 1. Validated ODS Comfort Mapping (`vr360/stereo/comfort.py`)
For source direction $(\theta, \phi)$ and metric **radial** distance $d$:
- Horizontal radial distance: $\rho = d \cos\phi$
- Smooth pole merge (zero well before zenith/nadir — matches Blender Cycles' validated pole merge, avoiding `cos(φ)` rotational twist):
  $$w(\phi) = 1 - \operatorname{smoothstep}(\phi_0, \phi_1, |\phi|), \qquad \phi_0 \approx 60^\circ,\ \phi_1 \approx 80^\circ$$
- Safe eye-circle radius with near-axis guard (prevents `asin` NaNs on nadir hands/stick):
  $$r_{\text{eff}} = \min\!\big(\tfrac{\text{IPD}}{2}\,w(\phi),\ 0.8\,\rho\big)$$
- Per-eye azimuth shift and $C^1$-continuous comfort soft knee (zero disparity strictly pinned to optical infinity; no `convergence_m` or `depth_gamma`):
  $$\Delta = \arcsin(r_{\text{eff}} / \rho), \qquad \Delta_{\text{eff}} = \begin{cases} \Delta & \Delta \le \Delta_k \\ \Delta_k + (\Delta_{\max} - \Delta_k)\tanh\!\left(\dfrac{\Delta - \Delta_k}{\Delta_{\max} - \Delta_k}\right) & \Delta > \Delta_k \end{cases}$$
- Stereo azimuth mapping ($\theta$ increasing to the right; verified by synthetic sign unit test):
  $$\theta_L = \theta + \Delta_{\text{eff}}, \qquad \theta_R = \theta - \Delta_{\text{eff}}$$
- **Automatic per-photo $\Delta_{\max}$:** Derived from the 1st–2nd percentile of near distance (excluding the nadir cap), capped near the Quest 3 VAC comfort ceiling (~0.6–0.8 m equivalent, capping max holes at ≤ ~50 px at 8K). Hyperstereo boost is opt-in only, never active in `auto`.

### 2. Metric Scale, Sky, Nadir & Edge Snapping (`vr360/depth/`)
- **Metric Scale Estimation:**
  1. Fit a ground plane in elevation $-45^\circ$ to $-75^\circ$ (excluding nadir selfie-stick/logo cap) and solve scale from `cam_height_m` (default ~1.6 m handheld / configurable per batch; indoor ceiling cross-check at ~2.5 m).
  2. Gather metric depth model votes (MoGe-2 / Depth Pro / UniK3D / DAC).
  3. Combine robustly via median log-scale; store in cache for optional per-photo override.
- **Explicit Radial Conversion ($r = z / \cos\alpha$):** Mandatory on every perspective view before alignment or fusion, enforced by unit tests.
- **Sky & Nadir Cleanup:** Clamp sky/distant regions (> 30–50 m or sky mask) cleanly to $\infty$ ($\Delta = 0$) to prevent cloud/sky disparity noise; force the nadir cap onto the fitted ground plane so selfie-stick/logo patches never trigger false near-field clamping.
- **Edge Snapping + Boundary Alpha:** Upsample in disparity, detect discontinuities ($|\nabla \text{disp}| > \tau$), snap boundary pixels bimodally to foreground or background by color affinity (no guided-filter bleeding), and compute a narrow soft alpha band (2–3 px / lightweight local matte) for hair, foliage, and thin structures.

### 3. Source-Space Two-Layer LDI & Single-Pass LaMa (`vr360/ldi/` & `vr360/inpaint/`)
- **Layer 0 (Foreground/Source):** Working-resolution RGB (`8192 × 4096`) + snapped metric radial distance + boundary alpha.
- **Layer 1 (Occluded Background Band):** Built once in source equirectangular space behind every discontinuity, sized horizontally to cover $\pm \Delta_{\max}$ on both sides.
- **Context-Sanitized LaMa + Grain Matching:**
  1. Extrapolate background depth horizontally into the occluded band from the background side.
  2. Sanitize RGB context by replacing adjacent foreground pixels with background-side push-pull extrapolation so LaMa never extends foreground objects into holes.
  3. Run LaMa on batched ~1–2K working crops around occluded bands (never full 8K in one pass), then add local Gaussian grain matched to the neighboring background noise $\sigma$ (critical for indoor/night X6 shots).
- **Crack-Free GPU Rendering:** Render Left and Right eyes from the shared LDI using per-row 1D occlusion-compatible warping / per-layer circular backward `grid_sample` — zero cracks, zero binocular rivalry behind thin poles/arms, and instant (< 0.5 s) re-rendering whenever comfort parameters change.

### 4. Systems, I/O & Quest 3 Delivery (`vr360/io/`)
- **Decode/Resize:** `PyTurboJPEG` (DCT-domain scaling) or `torchvision.io.decode_jpeg(device="cuda")` straight to working resolution (`8192 × 4096`, or `1.25×` supersample). Never run full float32 pipelines at 120 MP; set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Convert non-sRGB ICC profiles to sRGB; never `exif_transpose` equirectangular images; reject non-2:1 inputs explicitly.
- **Batching:** Process libraries **stage-by-stage** (depth all → LDI/inpaint all → render/encode all) to eliminate repeated model loads.
- **Encode & Metadata:** **Baseline (non-progressive) Q95 JPEG** at `8192 × 8192` via TurboJPEG/nvJPEG. **Strip original `GPano` XMP** (which carries stale `15520 × 7760` mono dimensions that break TB viewers); copy allow-listed EXIF (`DateTimeOriginal`, `GPS`, `Make`, `Model`, ICC) via persistent `exiftool -stay_open`, with an optional `--strip-gps` privacy flag.
- **Cache:** Compact `float16` log-distance + JSON metadata + compressed LDI layer in `cache/`, separate from read-only `input/` and spotless SMB/DLNA-ready `output/`.

---

## Proposed Project Layout

Location: `/home/alexc/Workspace/vr360`

```text
vr360/
├── pyproject.toml              # Python 3.12 + PyTorch CUDA + PyTurboJPEG + LaMa deps
├── PLAN.md                     # Checked-in copy of this finalized plan
├── input/                      # Read-only stitched X6 JPGs (your 8 samples live here)
├── output/                     # Clean mirrored Quest-ready *_360_TB.jpg exports
├── cache/                      # Float16 log-distance, scale meta, 2-layer LDI, settings
├── src/vr360/
│   ├── cli.py                  # `vr360 calibrate`, `vr360 bakeoff`, `vr360 convert`
│   ├── config.py               # Comfort defaults, camera height, resolution & I/O config
│   ├── geometry/
│   │   └── spherical.py        # ERP <-> tangent views, z->r conversion, wrap-safe sampling, manual horizon rot
│   ├── depth/
│   │   ├── base.py             # Thin DepthEstimator protocol
│   │   ├── models.py           # DA² / DA360 / MoGe-2 (and optional Depth Pro) wrappers
│   │   ├── scale.py            # Floor-plane camera-height fit + metric votes + sky/nadir cleanup
│   │   ├── snapping.py         # Bimodal discontinuity snapping + boundary alpha
│   │   └── poisson_fusion.py   # Only built if M2 bake-off shows single-model / MoGe-2 isn't enough
│   ├── ldi/
│   │   ├── builder.py          # Source-space 2-layer LDI band construction + depth extrapolation
│   │   └── inpaint.py          # Foreground-sanitized context + batched 1-2K LaMa + local grain matching
│   ├── stereo/
│   │   ├── comfort.py          # Auto C1 angular-shift knee, smoothstep pole merge, rho > r guard
│   │   └── renderer.py         # Crack-free per-row 1D / per-layer backward GPU ODS renderer
│   ├── io/
│   │   ├── images.py           # TurboJPEG/nvJPEG decode/encode, ICC->sRGB, baseline 8K TB stacking
│   │   ├── metadata.py         # Persistent exiftool allow-list copy, GPano strip, --strip-gps
│   │   └── diagnostics.py      # CLI contact sheets (depth overlay, edge alignment, anaglyph PNG)
│   └── calibration/
│       ├── chart.py            # Quest 3 calibration panorama generator
│       └── synthetic_gt.py     # Analytic raytraced 360° ODS ground-truth test scene (no Blender needed)
└── tests/                      # Sign, wrap-seam, pole-fade, z->r, LDI thin-occluder & synthetic GT tests
```

---

## Re-Sequenced Milestones (Validation First)

1. **Milestone 0 — Calibration, Ground Truth & Rough Baseline in Quest 3 (First!)**
   - Scaffold `/home/alexc/Workspace/vr360` (Python 3.12 + PyTorch CUDA on RTX 4090).
   - Generate the **Quest 3 Calibration Panorama** (LEFT/RIGHT eye labels, 0.5/1/2/5/∞ m depth ladder, resolution wedge to catch silent downsampling, pole markers, wrap-seam target) in 2–3 filename variants (`_360_TB`, `_TB_360`, `_3dv`) and verify directly in your Quest 3 players.
   - Build the **analytic synthetic 360° ODS ground-truth test suite** (exact closed-form raytraced spheres, floor, sky, thin vertical pole across $\theta = \pm 180^\circ$) to lock in stereo sign, scale, seam, and pole math independently of AI depth.
   - Run a deliberately rough end-to-end baseline (**DA² → simple 1D warp → no inpainting**) on your **8 real X6 sample JPGs** and view them in Quest 3 immediately to establish an honest visual baseline.

2. **Milestone 1 — Comfort Math, Metric Scale & Edge Snapping**
   - Implement the full $C^1$ angular-shift comfort mapping (auto $\Delta_{\max}$, smoothstep pole merge `60°→80°`, $\rho > r$ guard), ground-plane camera-height metric scale + metric model votes, sky → ∞ clamping, nadir → ground plane, and bimodal discontinuity snapping + boundary alpha.
   - Verify with synthetic GT tests and inspect the 8 X6 photos in Quest 3 (confirming halo elimination and floor/pole comfort on indoor vs. outdoor shots).

3. **Milestone 2 — In-Headset Depth Model Bake-Off**
   - Run the exact same M1 comfort/snapping/renderer pipeline across **DA² (or DA360)** vs. **MoGe-2 (`infer_panorama.py`)** on all 8 X6 photos and judge them **in the Quest 3 headset**.
   - *Decision gate:* Only build equatorial-band **gradient-domain log-distance Poisson fusion** (with explicit $r = z/\cos\alpha$) if neither single baseline delivers clean edges/geometry in the headset.

4. **Milestone 3 — Source-Space Two-Layer LDI + Context-Sanitized LaMa + Grain Matching**
   - Build the single-pass source-space LDI background band, foreground-sanitized context extrapolation, batched 1–2K LaMa filling, local grain matching, and crack-free per-layer backward/1D GPU renderer.
   - Verify binocular consistency behind thin occluders (poles, arms, foliage) and confirm ~8–20 s/photo total runtime on the 4090.

5. **Milestone 4 — Batch CLI, I/O Performance & Metadata Polish**
   - Stage-by-stage library batching, TurboJPEG/nvJPEG fast I/O, sRGB ICC normalization, baseline 8K JPEG, `exiftool -stay_open` allow-listed metadata (stripped stale `GPano`, `--strip-gps`), float16 LDI disk cache, and CLI diagnostic contact sheets.

6. **Milestone 5 *(Optional — After M3/M4 Quest Sign-Off)* — Lightweight WebXR Viewer & Tuning UI**
   - Static ~150-line **WebXR `XREquirectLayer`** (`stereo-top-bottom`) viewer with split/async textures served via wireless `adb reverse` (`http://localhost`) or Tailscale — plus optional desktop tuning sliders on top of the cached LDI only if CLI + Quest player iteration still feels like a bottleneck.
   - *(FLUX diffusion, 360° video temporal stabilization, and 6DoF 3DGS stay cleanly deferred until M4 photo quality is verified in Quest 3.)*

---

## Verified Environment & Self-Contained Handoff Notes

### Local Machine (Verified)
- **OS / GPU:** Linux with **NVIDIA GeForce RTX 4090 (24564 MiB VRAM, driver `621.40`)**.
- **Python / Tooling:** `Python 3.12.3` present; `uv`, `conda`, `poetry`, and `ffmpeg` were not found in default `PATH` (use `python3 -m venv` or install `uv` as needed; verify `exiftool` and `libturbojpeg` availability during M0 scaffold).
- **Sample Inputs:** 8 already-stitched **Insta360 X6** equirectangular JPGs (`15520 × 7760`, 120 MP, tone-mapped sRGB) have been placed in `/home/alexc/Workspace/vr360` (move or reference cleanly under `input/` without modifying originals).
- **Model Auth / Weights:** **No gated models or `HF_TOKEN` required for v1** (FLUX.1-Fill-dev was cut). All v1 models are ungated open weights.

### Depth Model References & Caveats (M0 / M2 Bake-Off)
- **DA² (`EnVision-Research/DA-2`, SphereViT):** Native ERP, scale-invariant distance (NOT metric — requires §2 scale calibration). Strong single-model M0/M2 baseline.
- **DA360:** Native ERP (DA-V2 + learned shift + circular padding), scale-invariant disparity (NOT metric). Alternative single-model baseline.
- **MoGe-2 (`microsoft/MoGe`, `infer_panorama.py`):** ~12-view panorama split + merge, **metric** depth, very sharp edges — prime M2 bake-off contender.
- **Depth Pro / UniK3D / DAC (Optional scale votes or M2 equatorial fusion):** If running **Depth Pro** on perspective tangent crops, **always pass the known focal length per view** so its FOV head does not guess, and apply $r = z / \cos\alpha$ before fusion. Skip high-res refinement above $|\phi| \approx 65^\circ$.

### M0 Calibration Panorama Specification
Generate at `8192 × 8192` Over-Under (`_360_TB.jpg`, `_TB_360.jpg`, `_3dv.jpg`) with:
- Burned-in `"LEFT"` / `"RIGHT"` eye verification labels (catches eye-swap immediately).
- Synthesized stereo depth ladder at `0.5 m`, `1.0 m`, `2.0 m`, `5.0 m`, and `∞` (0 disparity).
- High-frequency resolution wedge (catches silent player downsampling of 8K textures).
- Elevation ring markers at `±60°`, `±75°`, `±85°` to inspect pole-merge comfort.
- High-contrast near target crossing the $\theta = \pm 180^\circ$ wrap seam.

### Edge Cases & Runtime Targets (M1–M4 Checklist)
- **Performance target on RTX 4090:** **~8–20 s/photo total** (decode/resize 0.5–1 s; depth 1–8 s; snapping/alpha 0.5–2 s; LDI inpaint 2–6 s; 1D/layer render < 0.5 s; baseline JPEG encode + `exiftool` 1–2 s).
- **120 MP Decode Safety:** Avoid PIL's `DecompressionBombWarning` (> 89 MP) and 120 MP float32 OOMs — decode directly to working size (`8192 × 4096` or `1.25×`) via PyTurboJPEG DCT scaling or `torchvision.io.decode_jpeg(device="cuda")`.
- **Selfie-stick / Close-up Photographer (`0.4–0.8 m`):** Common X6 composition; drives the automatic near-knee. Guard `ρ > r` and fade extreme close-ups (< 0.25 m) toward zero disparity.
- **Nadir & Stitch Seam:** Force nadir cap to fitted ground plane (never let nadir drive auto $\Delta_{\max}$); watch for dual-lens stitch parallax/ghosting artifacts.
- **Sky & Far Horizon:** Clamp sky / distances > 30–50 m cleanly to $\infty$ ($\Delta = 0$) to prevent disparity noise on clouds.
- **Low Light / High ISO:** Optionally feed a lightly denoised copy to depth inference only (keep original RGB for rendering), and match local background noise $\sigma$ onto all LaMa fills.
- **I/O & Privacy:** Normalize non-sRGB ICC profiles to sRGB, never `exif_transpose` equirectangular images, reject non-2:1 inputs explicitly, strip stale `GPano` XMP on TB outputs, and expose `--strip-gps`.
