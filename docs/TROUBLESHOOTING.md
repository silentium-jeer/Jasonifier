# Troubleshooting & FAQ

### `Jasonifier.cmd` says Python 3.10+ (64-bit) was not found
- Install **Python 3.12 (64-bit)** from [python.org/downloads](https://www.python.org/downloads/) and check **"Add python.exe to PATH"**.
- Re-run `Jasonifier.cmd` — it will automatically create `.venv` and install `numpy`, `scipy`, `pillow`, `deflate`, and `zopfli`.

### Missing `VCOMP140.DLL` or `raster.dll` / `bc_enc.dll` fails to load
- Install the official **Microsoft Visual C++ 2015–2022 Redistributable (x64)**.
- If you cloned the **source code repository** (instead of downloading the Windows Release zip), compile the DLLs first using `build_dlls.cmd` from an *x64 Native Tools Command Prompt for Visual Studio*, or copy `raster.dll` and `bc_enc.dll` from the GitHub Release.

### Asset extraction says "Missing required GTA VI game files"
- Make sure you selected the **`Game`** subfolder — the exact folder that directly contains **`packs.rpf`** and **`data\ttdb\peds\ttdb_peds_0_3.ttpf`** (not the parent folder above `Game`).

### Importing `.fbx`, `.blend`, `.dae`, `.usd`, or `.abc` fails
- Native formats (`.glb`, `.gltf`, `.obj`, `.stl`, `.ply`) work with zero extra software.
- `.fbx`, `.blend`, `.dae`, `.usd`, and `.abc` use a headless **Blender** bridge. Install Blender (3.6+ or 4.x/5.x) in the default `C:\Program Files\Blender Foundation\` location or add `blender.exe` to your system `PATH`.

### Injection fails with `PermissionError` or file-in-use error
- **Close GTA VI completely** before injecting or restoring backups. Windows locks `packs.rpf` and `.ttpf` archives while the game is running.

### How do I revert GTA VI completely back to stock?
- Close GTA VI, open Jasonifier, and click **Project → Restore GTA VI backup…** (select your `Game` folder). Every modified byte across both Jason and Lucia is restored bit-for-bit from `<Game>\Jasonifier_Backup`.

### My friend can't open the `.jsnf` / `.lsnf` I sent them
- Put the `.jsnf` / `.lsnf` file and its **donor `.glb`** (plus any custom `.png` image layers you added) in the **same folder** before zipping and sending.
- Jasonifier automatically resolves the donor `.glb` next to the project file and resolves its own local `base/` assets regardless of where your friend unzips it.

### Slow viewport or `MemoryError` on Windows
- Press **`Tab`** to focus a single viewport (the hidden pane is skipped completely).
- If Windows throws `MemoryError` on small allocations, check Task Manager → **Details** → **Commit size** for background apps leaking virtual memory (e.g., RGB lighting suites or browser tabs) and restart them.
