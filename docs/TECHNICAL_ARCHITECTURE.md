# Technical Architecture

## 1. Repository Layout

| File | Responsibility |
|---|---|
| `editor.py` | Tkinter desktop UI, dual 3D viewports, tool dispatch, undo/redo, first-run asset extraction dialog, and game injection UI |
| `wrap.py` | 66-landmark RBF/TPS topological warp, 3D neck-collar seam protection, master `Geo Mask`, 34-node geodesic Sims Face Nodes + Canthal Tilt, unified `compute_eye_transform()`, and facial rig retargeting |
| `mesh.py` | Universal 3D mesh loader (`.glb`/`.gltf`/`.obj`/`.stl`/`.ply` native + headless Blender bridge for `.fbx`/`.blend`/`.dae`/`.usd`/`.abc`), software rasterizer wrapper (`raster.dll`), and tangent-space normal mapping |
| `materials.py` | Multi-view visibility-weighted diffuse projection (`transfer()`), layer stack compositing (`compose()`), eye preview recoloring (`recolor_eye_texture()`), and GLB/PNG asset export |
| `asset_extract.py` | Pure-Python GTA VI base asset extractor: decodes stock Jason & Lucia LOD0 heads, eyes + 43-bone `s0` rigs, teeth, BC1/BC5/BC7 `.ttpf` textures, and canonical `head_delta` vertex maps directly from `Game/` |
| `game_inject.py` | Direct GTA VI binary injector (`packs.rpf` RPF9 streams + `data/ttdb/peds/*.ttpf` RDS5/ETPF textures), GFX10 block swizzling, `bc_enc.dll` PCA BC1/BC5/BC7 encoding, and immutable slice backups |
| `gizmo.py` | Interactive 3D Move / Rotate / Scale screen-space transform gizmo |
| `workspace_ui.py` | Dark-theme ttk styling and persistent user preferences (`%APPDATA%` / local prefs) |
| `raster.cpp` | OpenMP C++ triangle rasterizer & barycentric/depth buffer (`raster.dll`) |
| `bc_enc.cpp` | OpenMP C++ PCA BC1, BC5, and BC7 block texture encoder (`bc_enc.dll`) |
| `templates/` | Non-copyrighted 66-landmark JSON templates (`template_jason.jsnf`, `template_lucia.lsnf`) and canonical `mr1`/`fr1` vertex index orderings (`mr1_order.bin`, `fr1_order.bin`) |

---

## 2. Pure-Python Base Asset Extraction (`asset_extract.py`)

Jasonifier ships **zero** game assets. On first run, `extract_base_assets(game_dir)` reads directly from the user's GTA VI `Game` directory (preferring `<Game>\Jasonifier_Backup` if a mod is already installed):

1. **RAGE9 `s1` Mesh Decoding**:
   - **Positions (`slot 0`)**: 24/24/16-bit quantized `uint64` vectors with `u108` axis-order decoding (`RAGE Z-up → glTF Y-up`).
   - **Normals (`sec2_off`)**: 10+10-bit octahedral normals (`t2 == 2`) decoded back to glTF Y-up, supplemented with area-weighted smooth normals.
   - **UVs (`slot 3`)**: Signed Q3.13 fixed-point `int16 / 8192.0` (`0.000000` error).
   - **Triangles**: RAGE9 meshlet header (`0x80000000 | n_meshlets`), 7-bit packed local indices + meshlet ID (`u32`), and `uint16` vertex remap table (`vmap`).
2. **43-Bone Facial & Eyeball Skeleton (`s0`)**:
   - Decodes `EYES_S0_BONES` inverse bind matrices at `s0 + 6272 + i*64` and maps them to glTF space via each character's verified `s0_gltf_offset`, giving exact `FB_L_Eyeball_Roll` and `FB_R_Eyeball_Roll` world centers (`< 1e-6 m`).
3. **TTPF Texture Decoding**:
   - Reads RDS5/ETPF chunk tables (`_read_ttpf_chunk_info`), zlib-decompresses mip 0, unswizzles AMD GFX10 micro-tiling (`unswizzle_gfx10`), wraps in a DX10 DDS header (`BC1=71`, `BC5=83`, `BC7=98`), decodes via Pillow, and reconstructs `Z` for BC5 tangent-space normal maps.
4. **Canonical `head_delta` Vertex Maps**:
   - Reorders the extracted stock `Jason_Head_LOD0` and `Lucia_Head_LOD0` positions into canonical `head_delta_lod0` order using `templates/mr1_order.bin` and `templates/fr1_order.bin` so `head_delta_lod0` injection produces zero ear/face spikes.

---

## 3. GTA VI Binary Injection (`game_inject.py`)

- **In-Place RPF9 Slot Packing**: Every patched mesh stream (`head_lod0/1/2`, `eyes_lod0/1/2`, `eyecap_0/1`, `teeth*`, `piercing_0/1/2`, `head_delta_lod0`) and `s0` skeleton is re-quantized and compressed via `deflate` level 12 (with adaptive bit-drop fallback if needed) to fit strictly `<=` the original RPF9 compressed slot size — requiring no RPF table rebuild.
- **Rigid Piercing Offset**: Piercing streams update their `base` offset header (`blob_off + 96`) rigidly so rings shift cleanly with zero geometry distortion.
- **TTPF / RDS5 Texture Patching**: Encodes head diffuse (`BC1`) and normal (`BC5`) with `bc_enc.dll`, applies GFX10 swizzling, and packs in-place using the 12-bit trailer field.
- **Independent iris injection**: `eye_presets.py` edits Jason’s authored HSV preset 116 in `data.rpf` using exact-length zlib compression; `lucia_eyes.py` edits Lucia’s own BC7 diffuse iris endpoints across four chunks / eight mips, preserving alpha and outside-iris blocks. Shared iris masks are not recolored. `zopfli` provides a fallback compressor.
- **Immutable Backups**: Every target byte range is hashed (`SHA-256`) and saved to `<Game>\Jasonifier_Backup\slice_XX_<tag>.bin` before first modification. Existing slices are never overwritten.

---

## 4. Building Native DLLs from Source

Open **x64 Native Tools Command Prompt for Visual Studio** in the repository root and run:

```cmd
build_dlls.cmd
```

This runs:
```cmd
cl /O2 /LD /openmp /EHsc raster.cpp /Fe:raster.dll
cl /O2 /LD /openmp /EHsc bc_enc.cpp /Fe:bc_enc.dll
```
