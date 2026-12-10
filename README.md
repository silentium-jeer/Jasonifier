# Jasonifier / Luciafier

Interactive 3D head-wrapping, Sims-style facial sculpting, eye/teeth/texture editing, and direct GTA VI binary injection tool for **Jason** (`.jsnf`) and **Lucia** (`.lsnf`).

> **No game assets are included in this repository or in any release.**
> On first launch, Jasonifier asks for your local GTA VI `Game` folder (containing `packs.rpf`) and extracts Jason & Lucia's stock head, eye, and teeth base meshes & textures locally (~1 second).

## Features

- **Jason & Lucia Unified Workflow**: Create and edit `.jsnf` (Jason) or `.lsnf` (Lucia) face projects in one app.
- **Universal 3D Donor Importer**: Import `.glb`, `.gltf`, `.obj` (+ `.mtl`), `.stl`, `.ply` natively, plus `.fbx`, `.blend`, `.dae`, `.usd`, `.abc` automatically via Blender if installed. Works with textured or untextured meshes.
- **66-Landmark Topological Wrap + Sculpting**: Non-rigid landmark fitting with automatic 3D neck-collar seam locking (`0.000 mm` seam drift), sculpt brushes (`Topo Fit`, `Conform`, `To Base`, `Smooth`, `Relax`, `Grab`, `Inflate`, `Deflate`, `Restore`), and a master `Geo Mask`.
- **Sims-Style Face Nodes (`N`)**: 34 anatomical nodes with surface-geodesic falloff, direct 3D drag, local **Size / Puff** (`Shift+Drag`), and **Canthal Tilt / Angle** (`Ctrl+Drag`) with 1:1 eyeball tracking.
- **Eyes, Teeth & Skin Materials**: Live eyeball alignment & recoloring (Jason's native authored HSV iris preset; Lucia's original baked diffuse RGB path), teeth positioning, multi-layer diffuse/normal compositing, and GLB/PNG export.
- **Direct GTA VI Injection & Safe Backups**: Patches `packs.rpf` (head/eyes/eyecaps/teeth/piercings/facial rig/`head_delta`) `data.rpf` (Jason iris preset), and `data/ttdb/peds/*.ttpf` (BC1/BC5/BC7 textures) in-place with automatic immutable stock backups in `<Game>\Jasonifier_Backup`.

> Eye-color update: Jason and Lucia use independent injection paths. Jason uses authored preset 116; Lucia uses iris-only diffuse RGB. Restore Iris Only restores the chosen character. The existing PDF manual predates this change; the updated Markdown guides below describe the current behavior.

## Documentation

- **[Full PDF Manual (`docs/Jasonifier_Manual.pdf`)](docs/Jasonifier_Manual.pdf)** — Print-ready illustrated guide & reference
- **[User Guide (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md)** — First-run asset extraction, workflow, Face Nodes, Eyes/Teeth/Materials, and project sharing
- **[Controls & Shortcuts (`docs/CONTROLS_AND_SHORTCUTS.md`)](docs/CONTROLS_AND_SHORTCUTS.md)** — Complete keyboard & mouse reference
- **[Technical Architecture (`docs/TECHNICAL_ARCHITECTURE.md`)](docs/TECHNICAL_ARCHITECTURE.md)** — RAGE9 `s1`/`s0`/`.ttpf` extraction, binary injection, and native DLL builds
- **[Troubleshooting & FAQ (`docs/TROUBLESHOOTING.md`)](docs/TROUBLESHOOTING.md)** — Common fixes & setup help

## Quick Start (Windows Release)

1. Download and extract **`Jasonifier-Windows-x64.zip`** from the [Releases](../../releases) page.
2. Make sure **Python 3.10+ (64-bit)** is installed (if not, the launcher can install Python 3.12 via `winget`).
3. Double-click **`Jasonifier.cmd`**:
   - First run automatically creates a local `.venv` and installs `numpy`, `scipy`, `pillow`, `deflate`, and `zopfli`.
   - When prompted, select your GTA VI **`Game`** folder (the folder containing `packs.rpf`) to extract stock base assets locally.
4. Click **Project → New from donor…**, pick **Jason** or **Lucia**, choose any 3D head model, and start shaping!
5. Close GTA VI before clicking **Inject to Game…** or **Restore GTA VI backup…**.

## Building Native DLLs from Source

The Windows release includes precompiled `raster.dll` and `bc_enc.dll`. If you clone this repository from source on Windows (x64), open a **x64 Native Tools Command Prompt for Visual Studio** and run:

```cmd
build_dlls.cmd
```

This compiles `raster.cpp` -> `raster.dll` and `bc_enc.cpp` -> `bc_enc.dll` with `/O2 /openmp`.

## Requirements

- Windows 10/11 (x64)
- Python 3.10+ (64-bit)
- Visual C++ 2015–2022 Redistributable (x64)
- Local GTA VI installation (`packs.rpf` + `data.rpf` + `data/ttdb/peds/*.ttpf`)

## Disclaimer

This tool does not distribute any Rockstar Games / Take-Two Interactive assets, meshes, textures, or game binaries. All game assets are extracted locally by the user from their own copy of the game.
