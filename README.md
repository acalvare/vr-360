# vr360

Converts 360° photos from **Insta360 cameras (X2, X3, X4, X5, X6)** into 3D 360° photos (`*_TB_360.jpg`) ready to view on **Meta Quest 3** (Skybox VR).

## Before You Start

- **Export stitched JPGs first:** Export your 360° photos as standard stitched JPGs from **Insta360 Studio** or the Insta360 mobile app. Raw `.insp` files are skipped automatically.
- **Mixed folders are fine:** If a trip folder also contains regular flat photos, `.insp` files, or previously converted `*_TB_360.jpg` files, they are skipped without stopping the batch.
- **Originals are never touched:** Your input folder is strictly read-only.
- **Hardware:** Runs locally on an NVIDIA CUDA GPU. The first run downloads the required AI models automatically.

## Convert a Folder of Photos

```bash
.venv/bin/vr360 convert \
  --input-dir /path/to/trip_photos \
  --output-dir /path/to/trip_3d
```

What this does automatically:
- Mirrors your input subfolders into the output folder.
- Skips photos that have already been converted, so it's safe to stop and re-run on the same folder as you add more photos.
- Chooses the best resolution per camera:
  - **X6 (120 MP)** and **X3 / X4 / X5 (72 MP)** export at **10K (`10240 × 10240`)** — noticeably sharper than 8K while staying stable in Skybox VR.
  - **X2** and **18 MP X3 / X4 / X5** stay at their native resolution (`6080 × 6080` or `5952 × 5952`) instead of being stretched.
- Preserves your photo dates, camera info, and GPS tags.

## Viewing on Meta Quest 3

1. Copy the converted `*_TB_360.jpg` files to your Quest, or share the output folder over your local network (SMB).
2. Open them in **Skybox VR**. The `_TB_360` filename automatically triggers **360° 3D Top-Bottom** mode — no manual settings needed.

## Useful Options

```bash
# Remove GPS location data before sharing
.venv/bin/vr360 convert --input-dir input --output-dir output/final_10k --strip-gps

# Re-convert photos even if they already exist in the output folder
.venv/bin/vr360 convert --input-dir input --output-dir output/final_10k --overwrite

# Save smaller 8K files instead of 10K
.venv/bin/vr360 convert --input-dir input --output-dir output/final_8k --width 8192

# Convert only the top-level folder (ignore subfolders)
.venv/bin/vr360 convert --input-dir input --output-dir output/final_10k --no-recursive

# Convert a single photo matching part of its filename
.venv/bin/vr360 convert --input-dir input --output-dir output/test --photo 00_224

# Manually level a tilted horizon (in degrees)
.venv/bin/vr360 convert --input-dir input --output-dir output/leveled --roll-deg 1.5 --pitch-deg -0.8
```

## 6DoF Mode (Lean & Tilt Inside Photos in Quest Browser)

Instead of static 3DoF JPEGs for Skybox VR, you can export interactive 6DoF 3D scenes and view them straight from your PC in the **Meta Quest Browser** (nothing uploaded to the cloud):

```bash
# 1. Export 6DoF scenes (reuses cached depth from `convert` automatically)
.venv/bin/vr360 export-6dof --input-dir /path/to/trip_photos --output-dir output/sixdof

# 2. Start the local HTTPS gallery server
.venv/bin/vr360 serve-6dof --scenes-dir output/sixdof
```

Open the printed `https://<your-pc-ip>:8443/` address in the **Meta Quest Browser**, accept your local certificate warning once (`Advanced → Proceed`), and tap **Enter VR**:
- **Next / Previous photo:** Right / Left trigger, bare-hand pinch, or thumbstick flick.
- **Recenter:** Grip (squeeze) or B/Y button.
- **Desktop preview:** Open `https://localhost:8443/` on your PC — drag to look, `WASD`/`Q`/`E` to lean, or click **Auto-Sway**.

## Troubleshooting

Check that your GPU and dependencies are working:

```bash
.venv/bin/vr360 verify
```
