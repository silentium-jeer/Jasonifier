"""Pure-Python GTA VI base asset extractor for Jasonifier / Luciafier.

Extracts Jason & Lucia stock LOD0 head, eye, and teeth meshes, textures,
eyeball skeletons, and canonical head_delta vertex maps directly from a
user-provided GTA VI `Game` directory (`packs.rpf` + `data/ttdb/peds/*.ttpf`).
No copyrighted game assets are shipped with Jasonifier.
"""
import io
import json
import shutil
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from mesh import ROOT, F32
import game_inject as gi

REQUIRED_BASE_FILES = (
    'base/Jason_Head_LOD0.glb',
    'base/eyes/Jason_Eyes_LOD0.glb',
    'base/teeth/Jason_Teeth_LOD0.glb',
    'base/mr1_lod0_jason_pos.npy',
    'base/template_jason.jsnf',
    'base/lucia/Lucia_Head_LOD0.glb',
    'base/lucia/Lucia_Eyes_LOD0.glb',
    'base/lucia/Lucia_Teeth_LOD0.glb',
    'base/lucia/fr1_lod0_lucia_pos.npy',
    'base/lucia/template.lsnf',
)

# RAGE9 s1 attribute format byte -> bytes per vertex
_FMT_BPV = {
    0x42: 8,
    0x26: 4,
    0x21: 4,
    0x28: 4,
    0x8C: 16,
    0x84: 16,
    0x27: 4,
    0x25: 4,
}


def has_base_assets(root=ROOT):
    r = Path(root)
    return all((r / rel).is_file() for rel in REQUIRED_BASE_FILES)


def missing_base_assets(root=ROOT):
    r = Path(root)
    return [rel for rel in REQUIRED_BASE_FILES if not (r / rel).is_file()]


def _load_backup_manifest(game_dir):
    mpath = gi.backup_dir(game_dir) / 'manifest.json'
    if mpath.is_file():
        try:
            return json.loads(mpath.read_text('utf-8'))
        except Exception:
            pass
    return {'version': 1, 'slices': []}


def _read_stock_bytes(game_dir, manifest, rel, off, length):
    return gi._read_stock_slice(game_dir, manifest, rel, off, length)


def _smooth_normals(pos, tris):
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int32)
    v0, v1, v2 = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    n = np.zeros_like(p)
    np.add.at(n, t[:, 0], fn)
    np.add.at(n, t[:, 1], fn)
    np.add.at(n, t[:, 2], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), np.array([[0.0, 0.0, 1.0]]))
    return n.astype(F32)


def _oct_decode_rage(sec2_u32):
    """Decode RAGE9 t2==2 octahedral normals into glTF Y-up (N, 3) float32."""
    m2 = ((sec2_u32 >> 30) & 3) == 2
    ox = ((sec2_u32 & 0x3FF).astype(np.float64) / 1023.0) * 2.0 - 1.0
    oy = (((sec2_u32 >> 10) & 0x3FF).astype(np.float64) / 1023.0) * 2.0 - 1.0
    oz = 1.0 - np.abs(ox) - np.abs(oy)
    neg = oz < 0.0
    if neg.any():
        ox_n = (1.0 - np.abs(oy[neg])) * np.where(ox[neg] >= 0.0, 1.0, -1.0)
        oy_n = (1.0 - np.abs(ox[neg])) * np.where(oy[neg] >= 0.0, 1.0, -1.0)
        ox[neg] = ox_n
        oy[neg] = oy_n
    n_rage = np.column_stack([ox, oy, oz])
    n_rage /= np.maximum(np.linalg.norm(n_rage, axis=1, keepdims=True), 1e-12)
    # RAGE Z-up (x, y, z) -> glTF Y-up (x, z, -y)
    n_gltf = np.column_stack([n_rage[:, 0], n_rage[:, 2], -n_rage[:, 1]]).astype(F32)
    return n_gltf, m2


def _decode_s1_mesh(s1_bytes, vcount, sec2_off=None):
    """Decode positions, normals, UVs, and meshlet triangles from a RAGE9 s1 stream."""
    hdr = struct.unpack_from('<24I', s1_bytes, 0)
    pos = gi.decode_mesh_blob_positions_gltf(s1_bytes, vcount)

    # TEXCOORD_0 at slot 3 (signed Q3.13 fixed-point int16 / 8192.0)
    off_uv = (hdr[3] >> 8) * 2
    uv = np.frombuffer(s1_bytes[off_uv:off_uv + vcount * 4], dtype='<i2').reshape(vcount, 2).astype(F32) / 8192.0

    # Locate meshlet header right after the last vertex attribute channel
    max_end = 128
    for i in range(23):
        v = hdr[i]
        if not v:
            continue
        off = (v >> 8) * 2
        bpv = _FMT_BPV.get(v & 0xFF, 4)
        max_end = max(max_end, off + vcount * bpv)

    # Scan near max_end for the meshlet header signature (u32 with bit 31 set = 0x80000000 | n_meshlets)
    base = None
    for delta in range(-16, 64, 4):
        cand = max_end + delta
        if cand < 0 or cand + 20 > len(s1_bytes):
            continue
        w2, n_t = struct.unpack_from('<2I', s1_bytes, cand + 8)
        if (w2 & 0x80000000) and 1 <= (w2 & 0x7FFFFFFF) <= 1024 and 1 <= n_t <= 200000:
            n_m = w2 & 0x7FFFFFFF
            off_tris = cand + 20 + n_m * 16
            if off_tris + n_t * 4 <= len(s1_bytes):
                base = cand
                break
    if base is None:
        raise RuntimeError(f'Could not locate RAGE9 meshlet header near offset {max_end}')

    n_m = struct.unpack_from('<I', s1_bytes, base + 8)[0] & 0x7FFFFFFF
    n_t = struct.unpack_from('<I', s1_bytes, base + 12)[0]
    off_tris = base + 20 + n_m * 16
    tris_raw = np.frombuffer(s1_bytes[off_tris:off_tris + n_t * 4], dtype='<u4')
    i0 = (tris_raw & 0x7F).astype(np.int32)
    i1 = ((tris_raw >> 7) & 0x7F).astype(np.int32)
    i2 = ((tris_raw >> 14) & 0x7F).astype(np.int32)
    mid = (tris_raw >> 21).astype(np.int32)
    vmap = np.frombuffer(s1_bytes[off_tris + n_t * 4:], dtype='<u2')
    voffs = np.array(
        [struct.unpack_from('<I', s1_bytes, base + 16 + m * 16 + 8)[0] & 0xFFFF for m in range(n_m)],
        dtype=np.int32,
    )
    tris = np.column_stack([
        vmap[voffs[mid] + i0],
        vmap[voffs[mid] + i1],
        vmap[voffs[mid] + i2],
    ]).astype(np.uint32)

    normals = _smooth_normals(pos, tris)
    if sec2_off is not None and sec2_off + vcount * 4 <= len(s1_bytes):
        sec2 = np.frombuffer(s1_bytes[sec2_off:sec2_off + vcount * 4], dtype='<u4')
        oct_n, m2 = _oct_decode_rage(sec2)
        if m2.any():
            normals[m2] = oct_n[m2]
    return pos, normals, uv, tris


def _decode_ttpf_texture(game_dir, manifest, spec, mip_idx=0):
    """Decode a stock BC1/BC5/BC7 texture mip from a GTA VI .ttpf archive to PIL Image."""
    rel = spec['rel']
    cid, w, h = spec['mips'][mip_idx]
    ttpf_path = Path(game_dir) / rel
    with ttpf_path.open('rb') as f:
        foff, slot, pad, lo, hi = gi._read_ttpf_chunk_info(f, cid)
    comp = _read_stock_bytes(game_dir, manifest, rel, foff, slot)
    raw = zlib.decompress(comp)
    lin = gi.unswizzle_gfx10(raw, w // 4, h // 4, spec['bpb'], spec['swiz_kind'], spec['swiz_blk'])

    fmt = spec['fmt']
    bpb = spec['bpb']
    dxgi = {'bc1': 71, 'bc5': 83, 'bc7': 98}[fmt]
    mip0_sz = (w // 4) * (h // 4) * bpb
    hdr = bytearray(128)
    hdr[0:4] = b'DDS '
    struct.pack_into('<I', hdr, 4, 124)
    struct.pack_into('<I', hdr, 8, 0x1007)
    struct.pack_into('<I', hdr, 12, h)
    struct.pack_into('<I', hdr, 16, w)
    struct.pack_into('<I', hdr, 20, mip0_sz)
    struct.pack_into('<I', hdr, 28, 1)
    struct.pack_into('<I', hdr, 76, 32)
    struct.pack_into('<I', hdr, 80, 4)
    hdr[84:88] = b'DX10'
    struct.pack_into('<I', hdr, 108, 0x1000)
    dx10 = struct.pack('<5I', dxgi, 3, 0, 1, 0)
    with Image.open(io.BytesIO(bytes(hdr) + dx10 + lin[:mip0_sz])) as im:
        if fmt == 'bc5':
            arr = np.array(im.convert('RGB'), np.uint8, copy=True)
            nx = arr[:, :, 0].astype(np.float32) / 127.5 - 1.0
            ny = arr[:, :, 1].astype(np.float32) / 127.5 - 1.0
            nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
            arr[:, :, 2] = np.clip(np.rint((nz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
            return Image.fromarray(arr, 'RGB')
        if fmt == 'bc7':
            return im.convert('RGBA').copy()
        return im.convert('RGB').copy()


def _build_eyes_s0_nodes(s0_bytes, s0_offset):
    """Build glTF nodes for the 43-bone facial/eyeball rig from eyes_lod0 s0."""
    off_y, off_z = s0_offset
    world_pos = []
    for i, par, name in gi.EYES_S0_BONES:
        m = np.array(struct.unpack_from('<16f', s0_bytes, 6272 + i * 64), dtype=np.float64).reshape(4, 4)
        m[:, 3] = (0.0, 0.0, 0.0, 1.0)
        piv = np.linalg.inv(m)[3, :3]
        p_gltf = np.array([piv[2], piv[0] + off_y, piv[1] + off_z], dtype=np.float64)
        world_pos.append(p_gltf)

    children_map = {i: [] for i in range(len(gi.EYES_S0_BONES))}
    roots = []
    for i, par, name in gi.EYES_S0_BONES:
        if par is None:
            roots.append(i)
        else:
            children_map[par].append(i)

    nodes = []
    for i, par, name in gi.EYES_S0_BONES:
        t = world_pos[i] if par is None else (world_pos[i] - world_pos[par])
        nd = {'name': name, 'translation': [float(t[0]), float(t[1]), float(t[2])]}
        if children_map[i]:
            nd['children'] = children_map[i]
        nodes.append(nd)
    return nodes, roots


def _write_glb(out_path, name, pos, normals, uv, tris, base_img=None, normal_img=None, extra_nodes=None, extra_roots=None):
    """Write a self-contained glTF 2.0 binary (.glb) file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pos = np.ascontiguousarray(pos, dtype=F32)
    normals = np.ascontiguousarray(normals, dtype=F32)
    uv = np.ascontiguousarray(uv, dtype=F32)
    idx = np.ascontiguousarray(tris.reshape(-1), dtype=np.uint32)

    bin_buf = bytearray()
    bvs = []
    accs = []

    def add_bv(raw_bytes, target=None):
        pad = (-len(bin_buf)) % 4
        if pad:
            bin_buf.extend(b'\x00' * pad)
        off = len(bin_buf)
        bin_buf.extend(raw_bytes)
        entry = {'buffer': 0, 'byteOffset': off, 'byteLength': len(raw_bytes)}
        if target is not None:
            entry['target'] = target
        bvs.append(entry)
        return len(bvs) - 1

    def add_acc(arr, comp_type, acc_type, target=None, minmax=False):
        bv = add_bv(arr.tobytes(), target=target)
        a = {
            'bufferView': bv,
            'componentType': comp_type,
            'count': int(len(arr)),
            'type': acc_type,
        }
        if minmax:
            a['min'] = [float(x) for x in arr.min(axis=0)]
            a['max'] = [float(x) for x in arr.max(axis=0)]
        accs.append(a)
        return len(accs) - 1

    acc_pos = add_acc(pos, 5126, 'VEC3', target=34962, minmax=True)
    acc_nrm = add_acc(normals, 5126, 'VEC3', target=34962)
    acc_uv = add_acc(uv, 5126, 'VEC2', target=34962)
    acc_idx = add_acc(idx, 5125, 'SCALAR', target=34963)

    images = []
    textures = []
    samplers = []
    mat = {
        'name': f'{name}_mat',
        'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 0.85},
    }

    def add_image(pil_img):
        if not samplers:
            samplers.append({'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497})
        bio = io.BytesIO()
        pil_img.save(bio, format='PNG')
        bv = add_bv(bio.getvalue())
        images.append({'bufferView': bv, 'mimeType': 'image/png'})
        img_i = len(images) - 1
        textures.append({'sampler': 0, 'source': img_i})
        return len(textures) - 1

    if base_img is not None:
        mat['pbrMetallicRoughness']['baseColorTexture'] = {'index': add_image(base_img)}
    if normal_img is not None:
        mat['normalTexture'] = {'index': add_image(normal_img)}

    nodes = []
    scene_nodes = []
    if extra_nodes:
        nodes.extend(extra_nodes)
        scene_nodes.extend(extra_roots or [])
    mesh_node_idx = len(nodes)
    nodes.append({'name': name, 'mesh': 0})
    scene_nodes.append(mesh_node_idx)

    pad = (-len(bin_buf)) % 4
    if pad:
        bin_buf.extend(b'\x00' * pad)

    doc = {
        'asset': {'version': '2.0', 'generator': 'Jasonifier'},
        'scene': 0,
        'scenes': [{'name': 'Scene', 'nodes': scene_nodes}],
        'nodes': nodes,
        'meshes': [{
            'name': name,
            'primitives': [{
                'attributes': {'POSITION': acc_pos, 'NORMAL': acc_nrm, 'TEXCOORD_0': acc_uv},
                'indices': acc_idx,
                'material': 0,
            }],
        }],
        'materials': [mat],
        'accessors': accs,
        'bufferViews': bvs,
        'buffers': [{'byteLength': len(bin_buf)}],
    }
    if images:
        doc['images'] = images
        doc['textures'] = textures
        doc['samplers'] = samplers

    jbytes = json.dumps(doc, separators=(',', ':')).encode('utf-8')
    jpad = (-len(jbytes)) % 4
    if jpad:
        jbytes += b' ' * jpad

    total_len = 12 + 8 + len(jbytes) + 8 + len(bin_buf)
    header = struct.pack('<3I', 0x46546C67, 2, total_len)
    jhdr = struct.pack('<2I', len(jbytes), 0x4E4F534A)
    bhdr = struct.pack('<2I', len(bin_buf), 0x004E4942)
    out_path.write_bytes(header + jhdr + jbytes + bhdr + bytes(bin_buf))


def extract_base_assets(game_dir, root=ROOT, progress=None):
    """Extract all Jason & Lucia base meshes, textures, skeletons, and delta maps from GTA VI."""
    g = gi.validate_game_dir(game_dir)
    root = Path(root)
    manifest = _load_backup_manifest(g)
    total_steps = 10
    step = 0

    def report(msg):
        nonlocal step
        step += 1
        if progress:
            progress(step, total_steps, msg)

    def load_s1(spec):
        comp = _read_stock_bytes(g, manifest, 'packs.rpf', spec['s1_off'], spec['s1_csize'])
        return zlib.decompress(comp)

    def load_s0(spec):
        comp = _read_stock_bytes(g, manifest, 'packs.rpf', spec['s0_off'], spec['s0_csize'])
        return zlib.decompress(comp)

    # 1. Jason Head LOD0 + diffuse + normal + canonical mr1 pos map
    report('Extracting Jason head mesh & textures...')
    j_prof = gi.CHARACTER_PROFILES['jason']
    j_head_spec = j_prof['packs_entries']['head_lod0']
    j_pos, j_nrm, j_uv, j_tris = _decode_s1_mesh(load_s1(j_head_spec), j_head_spec['vcount'], j_head_spec['sec2_off'])
    j_diff = _decode_ttpf_texture(g, manifest, j_prof['ttpf_targets']['head_diffuse'])
    j_norm = _decode_ttpf_texture(g, manifest, j_prof['ttpf_targets']['head_normal'])
    _write_glb(root / 'base/Jason_Head_LOD0.glb', 'Jason_Head_LOD0', j_pos, j_nrm, j_uv, j_tris, j_diff, j_norm)

    report('Building Jason canonical head_delta map...')
    mr1_order = np.frombuffer(zlib.decompress((root / 'templates/mr1_order.bin').read_bytes()), dtype='<u2')
    np.save(root / 'base/mr1_lod0_jason_pos.npy', j_pos[mr1_order].astype(F32))

    # 2. Jason Eyes LOD0 + 43-bone rig + eye diffuse
    report('Extracting Jason eyes & facial rig...')
    j_eye_spec = j_prof['packs_entries']['eyes_lod0']
    je_pos, je_nrm, je_uv, je_tris = _decode_s1_mesh(load_s1(j_eye_spec), j_eye_spec['vcount'], j_eye_spec['sec2_off'])
    je_nodes, je_roots = _build_eyes_s0_nodes(load_s0(j_eye_spec), j_prof['s0_gltf_offset'])
    je_diff = _decode_ttpf_texture(g, manifest, j_prof['ttpf_targets']['eye_diffuse'])
    _write_glb(
        root / 'base/eyes/Jason_Eyes_LOD0.glb', 'Jason_Eyes_LOD0',
        je_pos, je_nrm, je_uv, je_tris, je_diff, None,
        extra_nodes=je_nodes, extra_roots=je_roots,
    )

    # 3. Jason Teeth LOD0
    report('Extracting Jason teeth mesh...')
    j_teeth_spec = j_prof['packs_entries']['teeth_lod0_a']
    jt_pos, jt_nrm, jt_uv, jt_tris = _decode_s1_mesh(load_s1(j_teeth_spec), j_teeth_spec['vcount'])
    _write_glb(root / 'base/teeth/Jason_Teeth_LOD0.glb', 'Jason_Teeth_LOD0', jt_pos, jt_nrm, jt_uv, jt_tris)

    # 4. Lucia Head LOD0 + diffuse + normal + canonical fr1 pos map
    report('Extracting Lucia head mesh & textures...')
    l_prof = gi.CHARACTER_PROFILES['lucia']
    l_head_spec = l_prof['packs_entries']['head_lod0']
    l_pos, l_nrm, l_uv, l_tris = _decode_s1_mesh(load_s1(l_head_spec), l_head_spec['vcount'], l_head_spec['sec2_off'])
    l_diff = _decode_ttpf_texture(g, manifest, l_prof['ttpf_targets']['head_diffuse'])
    l_norm = _decode_ttpf_texture(g, manifest, l_prof['ttpf_targets']['head_normal'])
    _write_glb(root / 'base/lucia/Lucia_Head_LOD0.glb', 'Lucia_Head_LOD0', l_pos, l_nrm, l_uv, l_tris, l_diff, l_norm)

    report('Building Lucia canonical head_delta map...')
    fr1_order = np.frombuffer(zlib.decompress((root / 'templates/fr1_order.bin').read_bytes()), dtype='<u2')
    np.save(root / 'base/lucia/fr1_lod0_lucia_pos.npy', l_pos[fr1_order].astype(F32))

    # 5. Lucia Eyes LOD0 + 43-bone rig + eye diffuse
    report('Extracting Lucia eyes & facial rig...')
    l_eye_spec = l_prof['packs_entries']['eyes_lod0']
    le_pos, le_nrm, le_uv, le_tris = _decode_s1_mesh(load_s1(l_eye_spec), l_eye_spec['vcount'], l_eye_spec['sec2_off'])
    le_nodes, le_roots = _build_eyes_s0_nodes(load_s0(l_eye_spec), l_prof['s0_gltf_offset'])
    le_diff = _decode_ttpf_texture(g, manifest, l_prof['ttpf_targets']['eye_diffuse'])
    _write_glb(
        root / 'base/lucia/Lucia_Eyes_LOD0.glb', 'Lucia_Eyes_LOD0',
        le_pos, le_nrm, le_uv, le_tris, le_diff, None,
        extra_nodes=le_nodes, extra_roots=le_roots,
    )

    # 6. Lucia Teeth LOD0
    report('Extracting Lucia teeth mesh...')
    l_teeth_spec = l_prof['packs_entries']['teeth_mod_lod0']
    lt_pos, lt_nrm, lt_uv, lt_tris = _decode_s1_mesh(load_s1(l_teeth_spec), l_teeth_spec['vcount'])
    _write_glb(root / 'base/lucia/Lucia_Teeth_LOD0.glb', 'Lucia_Teeth_LOD0', lt_pos, lt_nrm, lt_uv, lt_tris)

    # 7. Copy landmark templates into base/
    report('Installing landmark templates...')
    (root / 'base').mkdir(parents=True, exist_ok=True)
    (root / 'base/lucia').mkdir(parents=True, exist_ok=True)
    if (root / 'templates/template_jason.jsnf').is_file():
        shutil.copy2(root / 'templates/template_jason.jsnf', root / 'base/template_jason.jsnf')
    if (root / 'templates/template_lucia.lsnf').is_file():
        shutil.copy2(root / 'templates/template_lucia.lsnf', root / 'base/lucia/template.lsnf')

    report('Done! Extracted all Jason & Lucia base assets.')
    return True
