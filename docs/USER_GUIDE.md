# Jasonifier / Luciafier — User Guide

Jasonifier is a unified 3D head-wrapping, facial sculpting, material compositing, and GTA VI binary injection suite supporting both **Jason** (`.jsnf`) and **Lucia** (`.lsnf`).

---

## 1. First-Run Setup (Automatic Game Asset Extraction)

Jasonifier **does not ship any GTA VI meshes or textures**.

1. Double-click **`Jasonifier.cmd`**.
   - On first run, it automatically creates a local `.venv` using Python 3.10+ (64-bit) and installs `numpy`, `scipy`, `pillow`, `deflate`, and `zopfli`.
   - If Python is not installed, `Jasonifier.cmd` attempts to install Python 3.12 via `winget` automatically.
2. When the **GTA VI Base Asset Setup** window appears:
   - Click **Browse…** and select your GTA VI **`Game`** folder (the folder containing `packs.rpf`).
   - Click **Extract Base Assets**.
   - In ~1 second, Jasonifier extracts Jason & Lucia's stock LOD0 heads, eyes + 43-bone rigs, teeth, diffuse/normal/eye textures, and canonical `head_delta` vertex maps locally into `base/`.
   - Your selected `Game` folder is remembered automatically for future injections.
3. You can re-extract fresh stock assets anytime via **Project → Extract / Refresh GTA VI base assets…** (if a `Jasonifier_Backup` already exists in your `Game` folder, Jasonifier automatically reads from the stock backup).

---

## 2. Creating a New Face Project

1. Click **Project → New from donor…**.
2. Choose the target character:
   - **Jason (`.jsnf`)**
   - **Lucia (`.lsnf`)**
3. Select any 3D donor head model:
   - **Native instant import:** `.glb`, `.gltf`, `.obj` (including `.mtl` diffuse/normal maps), `.stl` (binary & ASCII), `.ply` (binary & ASCII).
   - **Automatic Blender bridge:** `.fbx`, `.blend`, `.dae`, `.usd` / `.usdc` / `.usda`, `.abc` (requires Blender installed; transforms, modifiers, and packed textures are handled automatically).
   - Both **textured** and **untextured** donor meshes are supported. Untextured meshes keep stock base skin textures and still support all adjustment/image layers.

---

## 3. Step-by-Step Shaping Workflow

### Step A — Align the Donor (`G` / `R` / `S`)
- Switch to **Align Gizmo (`G`)** in the **Fit** tab.
- Click **Auto-Fit Donor** to match the donor's bounding box to Jason/Lucia's head, then fine-tune with the 3D gizmo:
  - **`G`**: Move
  - **`R`**: Rotate
  - **`S`**: Scale
- Toggle **Overlay (`O`)** or **X-Ray (`Z`)** to compare alignment directly over the base head.

### Step B — Pair Landmarks (`L`)
- Switch to **Landmarks (`L`)** to place or refine correspondence pins between the base head (left) and donor head (right).
- **Drag** any existing pin directly across either mesh surface to refine placement.
- **Click** an unpaired landmark on one viewport, then click its matching point on the other viewport.
- Press **`Delete`** / **`BackSpace`** to remove the selected landmark.
- Adjust the **Strength** slider to blend between the stock base head (`0%`) and the full landmark wrap (`100%`).

### Step C — Sculpting (`B`) & Master Geo Mask (`M`)
- **Sculpt / Mix (`B`)** offers 9 brushes:
  - `Topo Fit` — pulls vertices smoothly toward the donor surface along local topology
  - `Conform` — projects vertices onto the donor surface
  - `To Base` — smoothly conforms any area back to stock Jason/Lucia (works accurately even with whole-head transforms active)
  - `Smooth` / `Relax` — evens out surface bumps or triangle spacing
  - `Grab` — pulls a localized region freely in screen space
  - `Inflate` / `Deflate` — pushes vertices in/out along surface normals
  - `Restore` — removes local sculpt offsets
- **Master Geo Mask (`M`)**:
  - Controls **all** geometry deformations (landmark wrap, sculpt offsets, Face Nodes, and whole-head transforms).
  - Paint **Subtract** or **Erase** on any region (neck, scalp, ears, etc.) to smoothly conform it back to `0.000 mm` stock base and lock it against Sculpt/Grab brushes.
  - Paint **Add** to restore your edits non-destructively.
- **Automatic Neck Seam Lock**: All 24 neck-collar boundary vertices are protected by a 3D distance guard so the head-to-body neck seam stays at **`0.000 mm`** drift even under heavy sculpting or whole-head transforms.

### Step D — Sims-Style Face Nodes (`N`)
Click **Face Nodes (`N`)** for direct, non-destructive anatomical shaping on the final face:
- **34 anatomical nodes** across 8 filterable regions (`All`, `Brows`, `Eyes`, `Nose`, `Mouth`, `Cheeks`, `Jaw`, `Ears`) using surface-geodesic falloff (dragging `Upper Lip` will not pull `Lower Lip`, dragging `L Ear` will not pull `L Temple`).
- **Direct 3D controls:**
  - **Left-drag a pin**: Move in your current camera plane (Front = width/height, Side = depth/projection, 3/4 = natural 3D).
  - **`Shift` + Left-drag** (or **`Shift` + Mouse Wheel** over a pin): Local **Size / Puff** (fuller/slimmer lips, wider/narrower nose tip, puff/hollow cheeks, bigger/smaller eyes).
  - **`Ctrl` + Left-drag** (or **`Ctrl` + Mouse Wheel** over a pin): **Canthal Tilt / Rotational Angle (`±25°`)** — rotates the eye opening cleanly around the eyeball center (`+°` upturned / hunter tilt, `-°` downturned tilt), slants brows/cheeks/jaw/ears, or pitches center nodes (nose tip, forehead, chin).
  - **Right-click a pin**: Instantly reset that node (and its mirror).
  - **Left-drag outside pins**: Orbit the camera freely while shaping.
- **Whole-Eye Nodes (`L Eye` / `R Eye`)**: Shown with a double-ring target pin on each pupil. Moving or scaling them moves/scales the **eyelids, socket, and eyeballs together 1:1** (even when manual eye offset / `auto_fit=False` is active).
- **Bake**: Click **Bake** to collapse active Face Node edits into Sculpt offsets if desired, or leave them non-destructive (saved inside `.jsnf` / `.lsnf` with full `Ctrl+Z` / `Ctrl+Y` undo/redo).

---

## 4. Eyes, Teeth & Materials

### Eyes
- **Eye Alignment**: Auto-tracks the eyelid rim and inner/outer corners by default; you can also fine-tune manually via the Eye gizmo/sliders.
- **Eye Color**: Enable Eye Color and choose a preset (`Blue`, `Ice Blue`, `Green`, `Hazel`, `Amber`, `Brown`, `Dark`, `Grey`) or custom RGB color, plus **Saturation** and **Brightness**.
  - **Jason:** edits the primary HSV color ramp of authored preset 116 in `data.rpf`; original secondary ramp and textures are preserved. NPCs sharing the preset may also be affected.
  - **Lucia:** edits her individual BC7 diffuse iris region, preserving alpha, interpolation and outside-iris blocks. Minor boundary bleeding may occur.
  - The characters' eye settings are independent. Default + eye injection, or **Restore Iris Only**, restores the selected character. Preview is approximate. Close the game before injecting or restoring.
  - Keep **Saturation** near `1.0` for vivid colours — low saturation pulls any colour toward grey/brown.

### Teeth
- Use the **Teeth** tab to preview Jason/Lucia's 3D teeth inside the mouth and adjust position, rotation, and scale so teeth align cleanly with your reshaped lips and jaw.

### Skin Materials & Texture Mask (`T`)
- In the **Materials** tab, Jasonifier projects the donor's diffuse texture onto Jason/Lucia's UV layout (while automatically protecting the eyelids from painted donor irises).
- Stack non-destructive **Adjustment Layers** (color, exposure, contrast, curves) or **Custom Image Layers** (`.png`) with per-layer opacity and **Tex Mask (`T`)** brush painting.
- Export fitted meshes & maps anytime via **Project → Export fitted GLBs and maps…**.

---

## 5. Injecting into GTA VI & Restoring Backups

1. **Close GTA VI completely** before injecting or restoring.
2. Click **Inject to Game…** (top bar or **Project → Inject into GTA VI…**).
3. Verify your GTA VI `Game` folder path, choose what to inject (Meshes & Rig, Head Textures, Eye Color), and click **Inject**.
4. **Automatic Stock Backups**: Before touching any game byte, Jasonifier saves every original slice into `<Game>\Jasonifier_Backup\manifest.json`.
   - Jason and Lucia backups coexist cleanly inside the same backup folder, so you can mod both characters simultaneously.
   - Click **Project → Restore GTA VI backup…** anytime to restore every patched file bit-for-bit back to stock.

---

## 6. Sharing Face Projects with Friends

A `.jsnf` / `.lsnf` file stores all landmarks, sculpt offsets, Face Nodes, masks, transforms, eye color, teeth settings, and layer adjustments.
- To share a finished face, place the **`.jsnf` / `.lsnf`** file and its **donor `.glb`** (plus any custom `.png` image layers you added) in the **same folder** and zip it.
- Your friend can drop that folder anywhere on their PC and open the `.jsnf` / `.lsnf` in Jasonifier — Jasonifier automatically finds the donor right next to the project file and resolves its own local `base/` assets automatically.
