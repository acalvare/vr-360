# How `vr360` Turns Flat 360° Photos into 3D VR

Put on a Meta Quest 3 and open one of these photos, and you aren't looking at a flat panorama painted onto a sphere. People step out in front of rocks, railings float ahead of the water behind them, and distant mountains sit naturally on the horizon. Yet the source file came from a standard consumer 360° camera (Insta360 X2–X6) that only captured a single **2D** sphere of pixels, with no lidar, no stereo camera rig, and no second eye offset.

Turning one flat 360° JPEG into a convincing, eye-comfortable 3D VR photograph comes down to solving **six distinct engineering problems**. After a quick primer on how 360° photos are stored, we'll walk through each problem in order, from guessing depth out of thin air all the way to shipping a crisp 10K file that plays cleanly on a headset.

---

## Background: Unwrapping a 360° Sphere into a Rectangle

A stitched 360° photo is a flat world map of every light ray arriving at the camera from every direction. Cameras store it in **equirectangular projection (ERP)**, a 2:1 rectangle where horizontal position maps to **longitude** (compass direction, from `-180°` behind you on the left, through `0°` straight ahead, to `+180°` behind you on the right) and vertical position maps to **latitude** (up/down angle, from `-90°` straight down at your feet to `+90°` straight up at the sky).

Just like a flat map of Earth, this layout introduces two quirks that show up across almost every problem below. First, **polar stretching**: small circles directly overhead and underfoot get stretched across the entire width of the image. Second, the **`±180°` wrap seam**: the leftmost pixel column and the rightmost pixel column physically touch in 3D space. Any filter or neural network that treats the file like a normal flat photo with hard left and right edges will leave a visible vertical tear right behind the viewer's head.

![360-degree viewing sphere unwrapped into a 2:1 equirectangular map](assets/01_equirectangular_map.png)

---

## Problem 1: How Do We Figure Out Depth from a Flat 2D Photo?

The camera records zero depth information: no lidar, no rangefinder, and no dual-eye offset. To build 3D out of a flat image, we first need an estimated distance in meters for every pixel.

Surprisingly, a single 2D photo is already packed with depth clues, the exact same ones your own brain uses when you close one eye. Familiar object sizes immediately anchor scale (a human head is about 22 cm wide, a doorway is roughly 2 m tall). Parallel lines like roads and railings converge toward the horizon. Overlap tells you order (if a shoulder hides part of a rock, the person is closer). Ground contact, lighting, and atmospheric haze reinforce the rest. Modern **monocular depth neural networks**, trained on millions of real-world and synthetic 3D scenes, combine all of these visual cues at once to predict a dense distance map from RGB pixels alone.

> **What is `MoGe-2`?** *Monocular Geometry Estimation v2* is an open-source Vision Transformer from Microsoft Research. Given one regular flat photograph, it predicts real **metric distances in meters** for every pixel alongside a built-in sky mask.

The catch is that models like `MoGe-2` were trained on normal flat camera lenses, not warped 360° world maps. Feeding an equirectangular rectangle straight into a depth model bends horizons, blurs details near the poles, and creates a nasty depth cliff across the `±180°` wrap seam.

To avoid that distortion, we slice the 360° sphere into **14 overlapping normal flat photos**: 8 high-resolution views spaced every 45° around the horizon (each 95° wide, with one aimed straight across the `±180°` wrap seam so people standing behind the camera are never sliced in half), plus 3 upper dome views (+55° up) and 3 lower dome views (-55° down). We run `MoGe-2` on all 14 distortion-free views, align small scale differences where their borders overlap, and stitch them back into a single seamless 360° depth sphere.

There is one subtle geometric trap when stitching flat views back onto a sphere. A flat camera model predicts **planar depth $z$** (perpendicular distance straight out from the camera sensor), *not* true **radial distance $r$** from the camera center. On a wide 95° view, the corners of a flat wall are actually **41% farther from the camera** than the center (`cos(45°) ≈ 0.71`). If you skip converting $z$ to $r$, every flat wall in VR bows visibly inward toward your face. So for every pixel at off-center angle $\alpha$, we convert planar depth to true radial distance before stitching:

$$r = \frac{z}{\cos(\alpha)}$$

![14 virtual flat cameras, planar z to radial r conversion, and seamless 360 depth stitching](assets/04_multiview_depth.png)

Finally, we run a quick physical sanity pass over the stitched depth sphere. Monocular models occasionally misread bright clouds as solid surfaces 15 m away, or latch onto the blurred selfie-stick stitch straight beneath the camera as an object 0.3 m away. Picture holding a 360° camera at typical chest or head height (~1.6 m off the ground): looking downward at 45° should hit the floor about 2.3 m away, and looking steeper down at 60° should hit the floor about 1.85 m away. Checking that downward floor ring (while ignoring closer obstacles like tables or knees) lets us verify the overall scale, smoothly blend the blurry selfie-stick nadir cap onto that fitted floor plane, and pin open sky and anything past 50 m cleanly to infinity.

---

## Problem 2: How Do We Represent 3D in Every Direction?

In real life, your brain perceives depth largely through **binocular parallax**. Your eyes sit horizontally separated by an **interpupillary distance (IPD)** of roughly 64 mm (32 mm left and right of head center). Hold up a thumb and alternate blinking each eye: the thumb jumps **right** in your left eye and **left** in your right eye, while distant mountains barely move.

For a flat 3D movie, putting two cameras 64 mm apart pointing forward is enough. In 360° VR, two fixed cameras break completely. Look North and stereo works fine; turn 90° East and one camera sits *behind* the other so 3D collapses to zero; turn 180° South and left and right swap, flipping depth inside-out.

To keep 3D working in *every* horizontal direction you turn your head, VR panoramas use **Omni-Directional Stereo (ODS)**. Imagine a tiny horizontal **eye-circle** of radius 32 mm centered on your head. Whichever direction you face, your left and right eyes sit on opposite sides of that circle looking out along tangent rays.

![Omni-Directional Stereo eye-circle geometry and 10K pixel shifts](assets/02_ods_eye_circle.png)

From the right triangle formed by the head center, one eye on the 32 mm circle, and a scene object at a given horizontal distance away, basic trigonometry gives the viewing shift angle $\Delta$ for each eye:

$$\sin(\Delta) = \frac{32\text{ mm}}{\text{horizontal distance}}, \qquad \text{Left eye} = \theta + \Delta, \quad \text{Right eye} = \theta - \Delta$$

This simple rule is the geometric heart of the entire system: closer objects shift more, sky at infinity shifts `0`, and **turning a 2D sphere into a 3D stereo pair is purely a horizontal per-row shift** (pushing pixels right for the left eye and left for the right eye).

On a 10K panorama (`10,240 px` wide, about `28.4 px` per degree), that math translates into intuitive pixel shifts: sky stays at `0 px`, a group 2.0 m away shifts `26 px` per eye (`52 px` total Left-vs-Right separation), a person 1.0 m away shifts `52 px` per eye (`104 px` total), and a hand 0.5 m away jumps to `104 px` per eye (`208 px` total). That last number brings us straight to Problem 3.

---

## Problem 3: How Do We Keep 3D from Hurting Your Eyes in VR?

Rendering raw, mathematically exact ODS geometry looks great on paper and feels painful in a real headset. Three separate ergonomics issues can trigger instant VR eye strain if left unchecked.

First, **a tilted camera breaks horizontal stereo**. If you held the Insta360 tilted by even 3°–5°, the horizon slants across the equirectangular image. Shifting pixels strictly horizontally along tilted rows places one eye's view slightly *above* the other, producing vertical eye mismatch and an immediate headache. Before running the rest of the pipeline, we read the camera's stored tilt metadata and apply a 3D spherical rotation to level the horizon completely flat.

Second, **super-close objects cause Vergence-Accommodation Conflict**. In the real world, looking at a hand 0.5 m away causes your eyeballs to cross inward (**vergence**) while your eye lenses flex to focus at 0.5 m (**accommodation**). Inside a Quest 3, however, the optical lenses fix focus at a comfortable mid-distance (~1.3–2 m). Asking your eyes to cross steeply for a 0.5 m object while your lenses stay focused at 1.5 m creates instant eye strain and double vision.

We solve this with a **soft comfort limiter**, much like an audio compressor or a camera's highlight roll-off. Beyond about **1.75 m**, we preserve **exact 1:1 physical geometry**. Closer than 1.75 m, we gently compress extra shift along a smooth S-curve (a hyperbolic tangent bend) toward a comfort ceiling of `1.9°` per eye (roughly **1 meter** equivalent). Why a smooth bend instead of a hard clamp? Hard-clamping everything closer than 1 m would flatten a hand at 0.5 m and a face at 0.9 m onto the same invisible glass pane; a smooth bend keeps the hand noticeably closer than the face without ever crossing into eye strain. We also measure each photo's near-object distribution to tune the ceiling smoothly per photo (never artificially exaggerating distant landscapes) and gently fade shift from 30 m down to `0°` at 50 m+ so clouds and distant horizons stay effortless.

Third, **looking straight up or straight down twists stereo geometry**. Near the north and south poles of the sphere, left-vs-right horizontal eye separation loses meaning and causes uncomfortable vertical twist when you turn your head while looking straight up. Inside the main `-50°` to `+50°` viewing band, you get 100% full stereo separation; between `50°` and `75°` up or down, we smoothly dial stereo strength down from 100% to 0%, turning the tiny overhead and underfoot caps into relaxed 2D.

![Soft comfort limiter curve and smooth overhead/underfoot pole fade](assets/03_comfort_mapping.png)

---

## Problem 4: How Do We Keep People from Looking Like Jagged Cutouts?

Even a strong depth model outputs a slightly coarser depth map (`3072 × 1536`) than our 10K photograph, with fuzzy 2–4 pixel transition ramps along object silhouettes. If you simply stretch that depth map up to 10K, shoulders and heads smear toward the background like pulled taffy. If you sharpen it crudely with a hard threshold, people turn into jagged **cardboard cutouts** with a bright glowing halo of sky or rock glued around their hair.

We clean up silhouettes in two stages. First, we sharpen the coarse depth edges using the crisp 10K color photo as a guide through a step called **multiscale color-affinity edge snapping**. Picture zooming in on the edge where a dark jacket meets a bright grey rock wall: at the depth model's native 3K resolution, that boundary isn't a sharp 1-pixel drop, it's a fuzzy 2-to-4-pixel slope of "in-between" depths. As we scale the depth map up toward 10K in gradual steps (3K -> 5K -> 10K, the "multiscale" part), we look *only* at the pixels sitting inside those original fuzzy slopes. For each uncertain edge pixel, we compare its RGB color against the solid foreground pixels on one side and the solid background pixels on the other side ("color affinity"). If the pixel looks like dark jacket, it snaps cleanly to the jacket's depth; if it looks like grey rock, it snaps cleanly to the rock's depth. Because snapping is restricted strictly to those narrow original transition bands, every silhouette sharpens down to exact 10K pixels while guaranteeing the algorithm can never wander across an object and accidentally split a person's hat onto the background layer.

Hard binary snapping works great on walls, poles, and jackets, but human hair is never strictly foreground or background: wisps of hair let sky and rock peek right through them. For near and midground foreground silhouettes (within 4.5 m, skipping distant treetops), we automatically construct a tight 3-color **trimap** around every depth cliff (solid foreground inside, solid background outside, and a narrow unknown strip tracing the hair edge) and feed overlapping tiles into `ViTMatte`.

> **What is `ViTMatte`?** A lightweight Vision Transformer built for **alpha matting**, the same task movie visual-effects teams solve when pulling wispy hair off a green screen. Given an image crop and a rough 3-color trimap, it predicts smooth per-pixel transparency from 0% (fully see-through background) to 100% (solid foreground), just like a PNG alpha channel.

To finish the edge, we run **foreground color decontamination** on those semi-transparent hair pixels. A 50%-transparent strand of dark hair photographed against bright blue sky literally has blue sky color averaged into its RGB value; if left untouched, shifting that hair over a dark rock cliff would carry a glowing blue outline with it. Subtracting out the old background color lets every delicate hair strand blend cleanly over whatever background sits behind it in both eyes.

![Illustrative comparison showing a jagged haloed depth cutout, an auto-generated trimap, and clean ViTMatte hair blending](assets/06_hair_matting_example.png)

---

## Problem 5: How Do We Fill the Missing Background Behind Shifted Objects?

Shift a foreground person right for the left eye and left for the right eye, and **empty gaps open up behind their head and shoulders**. Those newly revealed strips of stone wall, foliage, or water were physically hidden behind the person when the 2D photo was taken (**disocclusions**).

Almost every naive 2D-to-3D demo tries to solve this in the wrong order: warp the left eye and run an AI inpainter to fill the left gap, then warp the right eye and run the AI inpainter *again* on the right gap. On a flat monitor, side-by-side screenshots look fine. Inside a VR headset, they feel awful. Behind thin objects like railings, poles, arms, or heads where *both* eyes peek behind the occluder, two independent AI runs hallucinate slightly different textures. Your brain cannot merge two conflicting backgrounds, causing a shimmering, nauseating sensation called **binocular rivalry**.

Even with a single inpainting pass, two more traps ruin realism right away. First, **foreground color bleed**: a person's bright jacket, skin, or dark hair sits right against the edge of the hidden strip behind them, so an inpainter with normal context happily smears jacket and hair colors sideways onto the background wall. Second, **plastic patches**: neural inpainters output slightly cleaner, smoother pixels than a real camera sensor, leaving painted regions looking like airbrushed smudges next to grainy stone or foliage at 10K.

![Illustrative example of a stereo disocclusion gap, naive foreground color bleed, and clean context-sanitized BigLaMa stone fill](assets/07_disocclusion_example.png)

> **What is `BigLaMa`?** *Large Mask Inpainting* is an open-source neural inpainter built with **Fast Fourier Convolutions** (operating in the frequency domain). That gives it wide spatial awareness across an entire tile so it naturally continues straight mortar lines, tile grout, rock strata, water ripples, and foliage across missing holes.

`vr360` solves all three issues together by flipping the order of operations and building a **Source-Space Two-Layer Layered Depth Image (LDI)**:

1. **Paint the hidden background once in source 360° space:** Before rendering either eye, we create two aligned layers in the original 360° photo. **Layer 0** is the visible foreground plus `ViTMatte` hair transparency. **Layer 1** extends a hidden background strip behind every horizontal depth cliff wide enough to cover whatever *either* eye could ever peek into. Because both eyes render from that exact same Layer 1, **binocular rivalry vanishes completely**.
2. **Sanitize the inpainter's context by depth:** We slice the hidden Layer 1 bands into overlapping `1024 × 1024` tiles (wrapping seamlessly across `±180°`) and mask out **every pixel closer than the hole's background depth** before handing each tile to `BigLaMa`. That hides the foreground hiker's jacket and head completely from the inpainter, while keeping genuine *midground* scenery (such as a second person standing further back) intact as real context.
3. **Match local camera sensor grain:** Once the tiles blend smoothly back into Layer 1, we measure the fine high-frequency noise in the surrounding untouched background pixels and synthesize matching sensor grain strictly inside the painted strips.

![Architecture comparison of naive per-eye inpainting versus vr360 source-space two-layer LDI](assets/05_two_layer_ldi.png)

---

## Problem 6: How Do We Render and Package a Clean 10K File for Quest 3?

With our comfort-mapped horizontal shifts, soft hair edges, and shared Layer 1 background ready, turning them into a final Quest 3 image still has two last pitfalls: rendering cracks and VR player compatibility.

Simply moving individual source pixels to their shifted left/right positions causes ugly 1-pixel black cracks. Imagine a slanted wall where pixel 100 shifts to column `120.2` and its neighbor pixel 101 shifts to column `121.8`: if you just drop each pixel as an isolated dot onto the nearest integer column, column `121` gets skipped completely, leaving a vertical tear right through the wall.

Instead, our GPU renderer treats every adjacent pair of pixels on the same continuous surface as a tiny **connected horizontal span** (like stretching a miniature rubber band across `120.2 -> 121.8`), filling every pixel column in between smoothly with zero cracks. We only break the connection when two neighbors sit across a genuine depth cliff (such as a person's shoulder next to a rock 5 m behind them) so foreground edges never smear across empty space. When a shifted foreground object overlaps a background surface on the same output column, the renderer uses a **depth buffer** (the exact same trick 3D video games use): it records the distance of the closest pixel drawn at every coordinate so nearer surfaces always win and hide whatever sits behind them.

Finally, we run this warp in **two clean passes per eye** so wispy hair never glitches over closer objects. First, we draw the shared **Layer 1** background, then draw every **solid Layer 0** foreground pixel (90%+ opaque) on top using the depth buffer, with smooth sub-pixel anti-aliasing along hard edges. In the second pass, we blend the soft semi-transparent **hair fringes** on top, checking the depth buffer so a foreground hair strand only blends over objects that are actually *behind* it (preventing hair from bleeding like an X-ray through another person standing closer in front).

For output packaging, resolution and metadata matter just as much as pixels. Pushing a raw 120 MP X6 export at full 15K crashes Quest 3's image decoder, while artificially stretching an older 18 MP X2 or X3 export up to 10K wastes VRAM without adding real sharpness. So we size adaptively: 72–120 MP cameras cap cleanly at **10K (`10240 × 5120` per eye, stacked Left-on-Top / Right-on-Bottom into a `10240 × 10240` square)**, the sharpness and stability sweet spot on Quest 3, while lower-res cameras stay at their exact native 2:1 resolution.

> **What are `TurboJPEG` and `ExifTool`?** `TurboJPEG` is a SIMD-accelerated Python wrapper around `libjpeg-turbo` that decodes and encodes massive 100-megapixel JPEGs in milliseconds. `ExifTool` is the standard command-line metadata utility for copying and cleaning EXIF/XMP photo tags without re-compressing image pixels.

We encode the stacked Over-Under image via `TurboJPEG` as a standard **Baseline DCT Quality 95** JPEG (progressive JPEGs can choke mobile VR decoders at 10K), use `ExifTool` to strip stale flat-360° `XMP-GPano` tags (which otherwise trick players into displaying the file in 2D) while preserving capture dates, camera info, and optional GPS, and name the file `*_TB_360.jpg` so Skybox VR switches automatically into 360° 3D Top-Bottom mode.

---

## Putting It All Together

At runtime, the solutions to those six problems chain together into one automated pipeline. Notice that horizon leveling and adaptive sizing run first up front so every downstream step operates on a level, cleanly sized sphere. For folders of photos, we split batch runs into two GPU-friendly phases: **Phase 1** loads `MoGe-2` once and caches compressed depth maps for every photo; **Phase 2** unloads depth, loads `ViTMatte` and `BigLaMa` once, and renders the whole folder at roughly **15–20 seconds per photo** on an RTX 4090.

![End-to-end two-phase vr360 photo pipeline overview](assets/08_pipeline_overview.png)

| Problem Solved | Core Idea | Key Tool / Technique |
| :--- | :--- | :--- |
| **1. Figure out depth from 2D** | Slice 360° into 14 flat views, fix $r = z / \cos(\alpha)$, sanity-check floor & sky | `MoGe-2` (Vision Transformer depth) |
| **2. Represent 3D in 360°** | Virtual 32 mm eye-circle turns depth into purely horizontal row shifts | Omni-Directional Stereo (ODS) |
| **3. Keep it comfortable in VR** | Level tilted horizons, soft-limit close-ups, fade stereo at poles | Spherical rotation, soft `tanh` bend, 50° to 75° fade |
| **4. Natural hair & silhouettes** | Snap fuzzy depth cliffs to colors, then pull soft hair transparency | Multiscale snapping + `ViTMatte` + decontamination |
| **5. Fill missing backgrounds** | Paint shared Layer 1 once in source space, hide foreground, match grain | Source-space 2-layer LDI + `BigLaMa` |
| **6. Render & ship to Quest 3** | Crack-free 2-pass warping, 10K Over-Under Baseline JPEG, clean metadata | GPU segment warp + `TurboJPEG` + `ExifTool` |

---

## Known Limitations

Even with metric depth, hair matting, and shared two-layer inpainting, turning a single 2D photograph into 3D hits a few physical limits:

- **Glass, windows, and mirrors:** Monocular depth models infer 3D shape from appearance and generally treat clear windows, transparent glass railings, and mirrors as solid opaque walls at the distance of the glass. In VR, this makes the view *through* a window or reflected in a mirror look as if it were painted onto the surface. Fixing this cleanly requires dedicated glass/mirror segmentation and multi-layer transparency.
- **Extreme close-ups:** When a hand or face sits just inches from a 360° lens, it hides a wide swath of background behind it. The soft comfort limiter keeps viewing painless, though `BigLaMa` has to invent a much wider strip of missing scenery, which can occasionally look slightly softer than a normal portrait distance.
