import base64
import ctypes
import io
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
F32 = np.float32
TYPES = {5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
LANES = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
_NORM_DIV = {5120:127.0, 5121:255.0, 5122:32767.0, 5123:65535.0}


def _compute_vertex_normals(p, tri):
    """Compute smooth area-weighted vertex normals for (N, 3) positions and (M, 3) triangles."""
    n = np.zeros_like(p, dtype=np.float64)
    if len(tri):
        p0, p1, p2 = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0).astype(np.float64)
        for col in range(3):
            np.add.at(n, tri[:, col], fn)
    mag = np.linalg.norm(n, axis=1, keepdims=True)
    bad = (mag[:, 0] < 1e-12)
    n = n / np.maximum(mag, 1e-12)
    if bad.any():
        n[bad] = [0.0, 0.0, 1.0]
    return np.ascontiguousarray(n, dtype=F32)


def _node_local_matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix'], dtype=np.float64).reshape(4, 4).T
    M = np.eye(4, dtype=np.float64)
    if 'scale' in node:
        sx, sy, sz = node['scale']
        S = np.diag([sx, sy, sz, 1.0])
    else:
        S = np.eye(4, dtype=np.float64)
    if 'rotation' in node:
        R = np.eye(4, dtype=np.float64)
        R[:3, :3] = Rotation.from_quat(node['rotation']).as_matrix()
    else:
        R = np.eye(4, dtype=np.float64)
    if 'translation' in node:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = node['translation']
    else:
        T = np.eye(4, dtype=np.float64)
    return T @ R @ S


def _gltf_world_matrices(doc):
    nodes = doc.get('nodes', [])
    n = len(nodes)
    if n == 0:
        return []
    parents = [-1] * n
    for pi, nd in enumerate(nodes):
        for ci in nd.get('children', []):
            if 0 <= ci < n:
                parents[ci] = pi
    local = [_node_local_matrix(nd) for nd in nodes]
    world = [None] * n
    def get_w(i):
        if world[i] is not None:
            return world[i]
        p = parents[i]
        world[i] = local[i] if p < 0 else (get_w(p) @ local[i])
        return world[i]
    for i in range(n):
        get_w(i)
    return world


def _decode_data_uri(uri):
    _, payload = uri.split(',', 1)
    return base64.b64decode(payload)


def _triangulate_mode(idx, mode):
    if mode == 4:  # TRIANGLES
        n = (len(idx) // 3) * 3
        return idx[:n].reshape(-1, 3)
    if mode == 5:  # TRIANGLE_STRIP
        if len(idx) < 3:
            return np.zeros((0, 3), np.int32)
        a, b, c = idx[:-2], idx[1:-1], idx[2:]
        flip = (np.arange(len(a)) & 1) == 1
        t = np.column_stack([a, b, c])
        t[flip] = t[flip][:, [0, 2, 1]]
        return t
    if mode == 6:  # TRIANGLE_FAN
        if len(idx) < 3:
            return np.zeros((0, 3), np.int32)
        return np.column_stack([np.full(len(idx) - 2, idx[0], idx.dtype), idx[1:-1], idx[2:]])
    return np.zeros((0, 3), np.int32)


class GLB:
    def __init__(self, path):
        self.path = Path(path)
        self._buffers = []
        if self.path.suffix.lower() == '.gltf':
            self.doc = json.loads(self.path.read_text('utf-8'))
            for b in self.doc.get('buffers', []):
                uri = b.get('uri', '')
                if uri.startswith('data:'):
                    self._buffers.append(bytearray(_decode_data_uri(uri)))
                elif uri:
                    self._buffers.append(bytearray((self.path.parent / unquote(uri)).read_bytes()))
                else:
                    self._buffers.append(bytearray())
            self.data = self._buffers[0] if self._buffers else bytearray()
        else:
            with self.path.open('rb') as f:
                hdr = f.read(20)
                if len(hdr) < 20:
                    raise ValueError('Truncated glTF 2 binary file')
                magic, version, total, size, tag = struct.unpack('<4s4I', hdr)
                if magic != b'glTF' or version != 2:
                    raise ValueError('Expected a valid glTF 2 binary file')
                self.doc = json.loads(f.read(size))
                rest = f.read(8)
                if len(rest) == 8:
                    bsize, btag = struct.unpack('<II', rest)
                    self.data = bytearray(f.read(bsize))
                else:
                    self.data = bytearray()
            self._buffers = [self.data]
            for b in self.doc.get('buffers', [])[1:]:
                uri = b.get('uri', '')
                if uri.startswith('data:'):
                    self._buffers.append(bytearray(_decode_data_uri(uri)))
                elif uri:
                    self._buffers.append(bytearray((self.path.parent / unquote(uri)).read_bytes()))
                else:
                    self._buffers.append(bytearray())
        meshes = self.doc.get('meshes', [])
        self.prim = meshes[0]['primitives'][0] if (meshes and meshes[0].get('primitives')) else None

    def view(self, idx):
        v = self.doc['bufferViews'][idx]
        buf = self._buffers[v.get('buffer', 0)]
        start = v.get('byteOffset', 0)
        return memoryview(buf)[start:start+v['byteLength']]

    def array(self, idx):
        a = self.doc['accessors'][idx]
        dtype = np.dtype(TYPES[a['componentType']])
        n = LANES[a['type']]
        count = a['count']
        if 'bufferView' in a:
            v = self.doc['bufferViews'][a['bufferView']]
            arr = np.ndarray((count, n), dtype, self.view(a['bufferView']),
                             a.get('byteOffset', 0), (v.get('byteStride', n * dtype.itemsize), dtype.itemsize))
        else:
            arr = np.zeros((count, n), dtype=dtype)
        if 'sparse' in a:
            arr = arr.copy()
            sp = a['sparse']
            sp_i = sp['indices']
            iv = self.doc['bufferViews'][sp_i['bufferView']]
            idtype = np.dtype(TYPES[sp_i['componentType']])
            sidx = np.ndarray((sp['count'],), idtype, self.view(sp_i['bufferView']),
                              sp_i.get('byteOffset', 0), (iv.get('byteStride', idtype.itemsize),))
            sp_v = sp['values']
            vv = self.doc['bufferViews'][sp_v['bufferView']]
            sval = np.ndarray((sp['count'], n), dtype, self.view(sp_v['bufferView']),
                              sp_v.get('byteOffset', 0), (vv.get('byteStride', n * dtype.itemsize), dtype.itemsize))
            arr[sidx] = sval
        if a.get('normalized') and a['componentType'] in _NORM_DIV:
            arr = np.clip(arr.astype(F32) / _NORM_DIV[a['componentType']], -1.0, 1.0)
        return arr

    def write_array(self, idx, values):
        self.array(idx)[:] = values
        a = self.doc['accessors'][idx]
        if 'min' in a or 'max' in a:
            a.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())

    def attr(self, name):
        return self.array(self.prim['attributes'][name])

    def image_for_material(self, mat_idx, slot):
        mats = self.doc.get('materials') or []
        if mat_idx is None or not (0 <= mat_idx < len(mats)):
            return None
        m = mats[mat_idx]
        if slot == 'base':
            bind = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
            if bind is None:
                bind = m.get('extensions', {}).get('KHR_materials_pbrSpecularGlossiness', {}).get('diffuseTexture')
        else:
            bind = m.get('normalTexture')
        if bind is None:
            return None
        textures = self.doc.get('textures') or []
        images = self.doc.get('images') or []
        tidx = bind.get('index')
        if tidx is None or not (0 <= tidx < len(textures)):
            return None
        tex = textures[tidx]
        sidx = tex.get('source')
        if sidx is None:
            for ext_val in tex.get('extensions', {}).values():
                if isinstance(ext_val, dict) and 'source' in ext_val:
                    sidx = ext_val['source']
                    break
        if sidx is None or not (0 <= sidx < len(images)):
            return None
        im = images[sidx]
        try:
            if 'uri' in im:
                uri = im['uri']
                source = io.BytesIO(_decode_data_uri(uri)) if uri.startswith('data:') else (self.path.parent / unquote(uri))
            elif 'bufferView' in im:
                source = io.BytesIO(self.view(im['bufferView']))
            else:
                return None
            with Image.open(source) as pil_im:
                return np.asarray(pil_im.convert('RGB'), dtype=np.uint8)
        except Exception:
            return None

    def image(self, slot):
        if self.prim is None:
            return None
        return self.image_for_material(self.prim.get('material', 0), slot)

    def save(self, path):
        from tempfile import NamedTemporaryFile
        j = json.dumps(self.doc,separators=(',',':')).encode()
        j += b' ' * (-len(j)%4)
        with NamedTemporaryFile(dir=Path(path).parent,delete=False) as f:
            tmp = Path(f.name)
            f.write(struct.pack('<4s4I',b'glTF',2,28+len(j)+len(self.data),len(j),0x4e4f534a))
            f.write(j); f.write(struct.pack('<II',len(self.data),0x004e4942)); f.write(self.data)
        tmp.replace(path)


class Surface:
    def __init__(self, glb=None, *, p=None, n=None, uv=None, tri=None, color=None, normal_map=None):
        if glb is not None:
            self._init_from_gltf(glb)
            return
        self.p = np.ascontiguousarray(p, dtype=F32)
        self.tri = np.ascontiguousarray(tri, dtype=np.int32).reshape(-1, 3)
        self.n = np.ascontiguousarray(n, dtype=F32) if n is not None else _compute_vertex_normals(self.p, self.tri)
        self.uv = np.ascontiguousarray(uv, dtype=F32) if uv is not None else np.zeros((len(self.p), 2), dtype=F32)
        self._set_textures(color, normal_map)
        self.node = 0

    def _set_textures(self, color, normal_map):
        if color is not None:
            self.color = np.ascontiguousarray(color, dtype=np.uint8)
            h, w = self.color.shape[:2]
            if max(h, w) > 2048:
                scale = 2048 / max(h, w)
                self.color_preview = np.ascontiguousarray(
                    Image.fromarray(self.color).resize(
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        Image.Resampling.BILINEAR),
                    dtype=np.uint8)
            else:
                self.color_preview = self.color
        else:
            self.color = None
            self.color_preview = None
        if normal_map is not None:
            self.normal_map = np.ascontiguousarray(normal_map, dtype=np.uint8)
        else:
            self.normal_map = None

    def _init_from_gltf(self, glb):
        g = glb.doc
        meshes = g.get('meshes') or []
        if not meshes:
            raise ValueError('No mesh geometry found in this file')
        nodes = g.get('nodes') or []
        worlds = _gltf_world_matrices(g) if nodes else []

        # Collect all (mesh_idx, world_matrix, node_idx) instances
        instances = []
        for ni, nd in enumerate(nodes):
            if 'mesh' in nd and 0 <= nd['mesh'] < len(meshes):
                instances.append((nd['mesh'], worlds[ni], ni))
        if not instances:
            for mi in range(len(meshes)):
                instances.append((mi, np.eye(4, dtype=np.float64), 0))

        # Fast path for single un-transformed single-primitive mesh (e.g. Jasonifier template GLBs)
        if len(instances) == 1 and len(meshes[instances[0][0]].get('primitives', [])) == 1:
            mi, W, ni = instances[0]
            prim = meshes[mi]['primitives'][0]
            attrs = prim.get('attributes', {})
            if 'POSITION' in attrs and np.allclose(W, np.eye(4), atol=1e-6) and prim.get('mode', 4) == 4:
                self.p = np.ascontiguousarray(glb.array(attrs['POSITION']), dtype=F32)
                if 'indices' in prim:
                    self.tri = np.ascontiguousarray(glb.array(prim['indices']).reshape(-1, 3), dtype=np.int32)
                else:
                    n3 = (len(self.p) // 3) * 3
                    self.tri = np.arange(n3, dtype=np.int32).reshape(-1, 3)
                if 'NORMAL' in attrs:
                    self.n = np.ascontiguousarray(glb.array(attrs['NORMAL']), dtype=F32)
                else:
                    self.n = _compute_vertex_normals(self.p, self.tri)
                if 'TEXCOORD_0' in attrs:
                    self.uv = np.ascontiguousarray(glb.array(attrs['TEXCOORD_0']), dtype=F32)
                else:
                    self.uv = np.zeros((len(self.p), 2), dtype=F32)
                mat_idx = prim.get('material', 0 if g.get('materials') else None)
                self._set_textures(glb.image_for_material(mat_idx, 'base'), glb.image_for_material(mat_idx, 'normal'))
                self.node = ni
                return

        # Universal multi-mesh / multi-primitive / hierarchical-transform path
        ps, ns, uvs, tris = [], [], [], []
        v_off = 0
        best_color = None
        best_color_tris = -1
        best_normal = None
        best_normal_tris = -1

        for mi, W, ni in instances:
            lin = W[:3, :3]
            t_vec = W[:3, 3]
            det = float(np.linalg.det(lin))
            try:
                nmat = np.linalg.inv(lin).T
            except np.linalg.LinAlgError:
                nmat = np.eye(3, dtype=np.float64)

            for prim in meshes[mi].get('primitives', []):
                attrs = prim.get('attributes', {})
                if 'POSITION' not in attrs:
                    continue
                mode = prim.get('mode', 4)
                if mode not in (4, 5, 6):
                    continue
                pos = np.asarray(glb.array(attrs['POSITION']), dtype=np.float64)
                if len(pos) == 0:
                    continue
                if 'indices' in prim:
                    raw_idx = np.asarray(glb.array(prim['indices']), dtype=np.int32).reshape(-1)
                else:
                    raw_idx = np.arange(len(pos), dtype=np.int32)
                t = _triangulate_mode(raw_idx, mode).astype(np.int32)
                if len(t) == 0:
                    continue
                pos_w = (pos @ lin.T + t_vec).astype(F32)
                if det < 0.0:
                    t = t[:, [0, 2, 1]].copy()
                if 'NORMAL' in attrs:
                    nrm = np.asarray(glb.array(attrs['NORMAL']), dtype=np.float64)
                    nrm_w = nrm @ nmat.T
                    nrm_w = (nrm_w / np.maximum(np.linalg.norm(nrm_w, axis=1, keepdims=True), 1e-12)).astype(F32)
                else:
                    nrm_w = _compute_vertex_normals(pos_w, t)
                if 'TEXCOORD_0' in attrs:
                    uv_a = np.asarray(glb.array(attrs['TEXCOORD_0']), dtype=F32)[:, :2]
                else:
                    uv_a = np.zeros((len(pos_w), 2), dtype=F32)

                ps.append(pos_w)
                ns.append(nrm_w)
                uvs.append(uv_a)
                tris.append(t + v_off)
                v_off += len(pos_w)

                mat_idx = prim.get('material')
                if mat_idx is not None:
                    if len(t) > best_color_tris:
                        c_img = glb.image_for_material(mat_idx, 'base')
                        if c_img is not None:
                            best_color = c_img
                            best_color_tris = len(t)
                    if len(t) > best_normal_tris:
                        n_img = glb.image_for_material(mat_idx, 'normal')
                        if n_img is not None:
                            best_normal = n_img
                            best_normal_tris = len(t)

        if not ps:
            raise ValueError('No triangle geometry found in this glTF/GLB file')

        self.p = np.ascontiguousarray(np.vstack(ps), dtype=F32)
        self.n = np.ascontiguousarray(np.vstack(ns), dtype=F32)
        self.uv = np.ascontiguousarray(np.vstack(uvs), dtype=F32)
        self.tri = np.ascontiguousarray(np.vstack(tris), dtype=np.int32)
        self._set_textures(best_color, best_normal)
        self.node = instances[0][2]


def _resolve_tex_file(base_dir, raw_path):
    """Resolve an MTL texture path, stripping common MTL options (-bm, -s, -o, etc.)."""
    toks = raw_path.strip().split()
    if not toks:
        return None
    # Strip option flags like -bm 1.0, -s 1 1 1, -o 0 0 0, -clamp on
    i = 0
    while i < len(toks) and toks[i].startswith('-'):
        flag = toks[i].lower()
        i += 1
        if flag in ('-o', '-s', '-t'):
            for _ in range(3):
                if i < len(toks):
                    try:
                        float(toks[i]); i += 1
                    except ValueError:
                        break
        elif flag in ('-bm', '-boost', '-mm', '-texres', '-imfchan', '-type', '-blendu', '-blendv', '-clamp', '-cc'):
            if i < len(toks):
                i += 1
    rel = ' '.join(toks[i:]).strip().strip('"').strip("'")
    if not rel:
        return None
    p = Path(rel)
    candidates = [p, base_dir / p, base_dir / p.name]
    for c in candidates:
        if c.is_file():
            return c
    # Case-insensitive fallback in same directory
    low = p.name.lower()
    for c in base_dir.iterdir():
        if c.is_file() and c.name.lower() == low:
            return c
    return None


def _load_obj_surface(path):
    path = Path(path)
    vs, vts, vns = [], [], []
    faces = []
    mtl_files = []
    cur_mtl = None
    mtl_tri_counts = {}
    with path.open('r', encoding='utf-8', errors='replace') as f:
        for line in f:
            s = line.strip()
            if not s or s[0] == '#':
                continue
            if s.startswith('v '):
                parts = s.split()
                if len(parts) >= 4:
                    vs.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif s.startswith('vt '):
                parts = s.split()
                if len(parts) >= 3:
                    vts.append((float(parts[1]), 1.0 - float(parts[2])))
            elif s.startswith('vn '):
                parts = s.split()
                if len(parts) >= 4:
                    vns.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif s.startswith('f '):
                parts = s.split()[1:]
                if len(parts) < 3:
                    continue
                nv, nvt, nvn = len(vs), len(vts), len(vns)
                poly = []
                for tok in parts:
                    sp = tok.split('/')
                    vi = int(sp[0])
                    vi = vi - 1 if vi > 0 else nv + vi
                    ti = -1
                    if len(sp) > 1 and sp[1]:
                        ti = int(sp[1])
                        ti = ti - 1 if ti > 0 else nvt + ti
                    ni = -1
                    if len(sp) > 2 and sp[2]:
                        ni = int(sp[2])
                        ni = ni - 1 if ni > 0 else nvn + ni
                    poly.append((vi, ti, ni))
                for k in range(1, len(poly) - 1):
                    faces.append((poly[0], poly[k], poly[k + 1]))
                if cur_mtl is not None:
                    mtl_tri_counts[cur_mtl] = mtl_tri_counts.get(cur_mtl, 0) + (len(poly) - 2)
            elif s.startswith('mtllib '):
                mtl_files.append(s[7:].strip())
            elif s.startswith('usemtl '):
                cur_mtl = s[7:].strip()

    if not vs or not faces:
        raise ValueError('OBJ file contains no triangle mesh geometry')

    # Deduplicate (vi, ti, ni) corners
    corner_map = {}
    out_p, out_uv, out_n = [], [], []
    has_uv = bool(vts)
    has_n = bool(vns)
    tris = np.empty((len(faces), 3), dtype=np.int32)
    for fi, tri_c in enumerate(faces):
        for j, key in enumerate(tri_c):
            idx = corner_map.get(key)
            if idx is None:
                idx = len(out_p)
                corner_map[key] = idx
                vi, ti, ni = key
                out_p.append(vs[vi])
                if has_uv:
                    out_uv.append(vts[ti] if 0 <= ti < len(vts) else (0.0, 0.0))
                if has_n:
                    out_n.append(vns[ni] if 0 <= ni < len(vns) else (0.0, 0.0, 1.0))
            tris[fi, j] = idx

    p_arr = np.asarray(out_p, dtype=F32)
    uv_arr = np.asarray(out_uv, dtype=F32) if has_uv else np.zeros((len(p_arr), 2), dtype=F32)
    n_arr = np.asarray(out_n, dtype=F32) if has_n else None
    if n_arr is not None:
        mag = np.linalg.norm(n_arr, axis=1, keepdims=True)
        if (mag < 1e-6).any():
            n_arr = _compute_vertex_normals(p_arr, tris)
        else:
            n_arr = (n_arr / mag).astype(F32)

    # Parse optional .mtl for diffuse & normal textures
    mtls = {}
    for mf in mtl_files:
        mp = path.parent / mf
        if not mp.is_file():
            continue
        cur = None
        with mp.open('r', encoding='utf-8', errors='replace') as f:
            for line in f:
                s = line.strip()
                if not s or s[0] == '#':
                    continue
                low = s.lower()
                if low.startswith('newmtl '):
                    cur = s[7:].strip()
                    mtls.setdefault(cur, {})
                elif cur is not None:
                    if low.startswith('map_kd '):
                        mtls[cur]['base'] = _resolve_tex_file(mp.parent, s[7:])
                    elif low.startswith(('map_bump ', 'bump ', 'norm ', 'map_kn ')):
                        mtls[cur]['normal'] = _resolve_tex_file(mp.parent, s.split(None, 1)[1])

    color_img = None
    normal_img = None
    # Pick textures from the material with the most triangles (or any material that has one)
    ordered = sorted(mtls.keys(), key=lambda k: mtl_tri_counts.get(k, 0), reverse=True)
    for k in ordered:
        if color_img is None and mtls[k].get('base'):
            try:
                with Image.open(mtls[k]['base']) as im:
                    color_img = np.asarray(im.convert('RGB'), dtype=np.uint8)
            except Exception:
                pass
        if normal_img is None and mtls[k].get('normal'):
            try:
                with Image.open(mtls[k]['normal']) as im:
                    normal_img = np.asarray(im.convert('RGB'), dtype=np.uint8)
            except Exception:
                pass

    return Surface(p=p_arr, n=n_arr, uv=uv_arr, tri=tris, color=color_img, normal_map=normal_img)


def _load_stl_surface(path):
    path = Path(path)
    raw = path.read_bytes()
    # Check if binary STL: 80-byte header + u32 count + count * 50 bytes
    is_bin = False
    if len(raw) >= 84:
        ntri = struct.unpack_from('<I', raw, 80)[0]
        if 84 + ntri * 50 == len(raw):
            is_bin = True
    if is_bin:
        dt = np.dtype([('n', '<3f4'), ('v', '<3f4', (3,)), ('attr', '<u2')])
        arr = np.frombuffer(raw, dtype=dt, offset=84, count=ntri)
        verts = arr['v'].reshape(-1, 3).astype(F32)
    else:
        vs = []
        for line in raw.decode('utf-8', errors='replace').splitlines():
            s = line.strip()
            if s.lower().startswith('vertex '):
                parts = s.split()
                if len(parts) >= 4:
                    vs.append((float(parts[1]), float(parts[2]), float(parts[3])))
        verts = np.asarray(vs, dtype=F32)
    if len(verts) < 3:
        raise ValueError('STL file contains no triangle mesh geometry')
    n3 = (len(verts) // 3) * 3
    verts = verts[:n3]
    # Weld identical vertices so smooth normals work cleanly
    uniq, inv = np.unique(verts.round(6), axis=0, return_inverse=True)
    tri = inv.astype(np.int32).reshape(-1, 3)
    return Surface(p=uniq.astype(F32), tri=tri)


def _load_ply_surface(path):
    path = Path(path)
    raw = path.read_bytes()
    end_idx = raw.find(b'end_header')
    if end_idx < 0:
        raise ValueError('Invalid PLY file (missing end_header)')
    nl = raw.find(b'\n', end_idx)
    hdr_text = raw[:nl].decode('ascii', errors='replace')
    body = raw[nl + 1:]

    fmt = 'ascii'
    elements = []
    cur_el = None
    for line in hdr_text.splitlines():
        toks = line.strip().split()
        if not toks:
            continue
        if toks[0] == 'format':
            fmt = toks[1]
        elif toks[0] == 'element':
            cur_el = {'name': toks[1], 'count': int(toks[2]), 'props': []}
            elements.append(cur_el)
        elif toks[0] == 'property' and cur_el is not None:
            if toks[1] == 'list':
                cur_el['props'].append(('list', toks[2], toks[3], toks[4]))
            else:
                cur_el['props'].append(('scalar', toks[1], toks[2]))

    ply_dt = {
        'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
        'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
        'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
        'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
    }
    endian = '<' if 'little' in fmt else ('>' if 'big' in fmt else '<')

    verts = None
    nrms = None
    uvs = None
    tris = []

    if fmt == 'ascii':
        lines = iter(body.decode('utf-8', errors='replace').splitlines())
        for el in elements:
            if el['name'] == 'vertex':
                names = [p[2] for p in el['props'] if p[0] == 'scalar']
                data = np.zeros((el['count'], len(names)), dtype=np.float32)
                for i in range(el['count']):
                    parts = next(lines).split()
                    for j in range(min(len(names), len(parts))):
                        data[i, j] = float(parts[j])
                idx_of = {nm: i for i, nm in enumerate(names)}
                verts = np.column_stack([data[:, idx_of['x']], data[:, idx_of['y']], data[:, idx_of['z']]]).astype(F32)
                if all(k in idx_of for k in ('nx', 'ny', 'nz')):
                    nrms = np.column_stack([data[:, idx_of['nx']], data[:, idx_of['ny']], data[:, idx_of['nz']]]).astype(F32)
                for uk, vk in (('s', 't'), ('u', 'v'), ('texture_u', 'texture_v')):
                    if uk in idx_of and vk in idx_of:
                        uvs = np.column_stack([data[:, idx_of[uk]], 1.0 - data[:, idx_of[vk]]]).astype(F32)
                        break
            elif el['name'] == 'face':
                for _ in range(el['count']):
                    parts = next(lines).split()
                    if not parts:
                        continue
                    k = int(parts[0])
                    idx = [int(x) for x in parts[1:1 + k]]
                    for j in range(1, len(idx) - 1):
                        tris.append((idx[0], idx[j], idx[j + 1]))
            else:
                for _ in range(el['count']):
                    next(lines, None)
    else:
        off = 0
        for el in elements:
            if el['name'] == 'vertex' and all(p[0] == 'scalar' for p in el['props']):
                dt = np.dtype([(p[2], endian + ply_dt[p[1]]) for p in el['props']])
                arr = np.frombuffer(body, dtype=dt, count=el['count'], offset=off)
                off += el['count'] * dt.itemsize
                names = arr.dtype.names
                verts = np.column_stack([arr['x'], arr['y'], arr['z']]).astype(F32)
                if all(k in names for k in ('nx', 'ny', 'nz')):
                    nrms = np.column_stack([arr['nx'], arr['ny'], arr['nz']]).astype(F32)
                for uk, vk in (('s', 't'), ('u', 'v'), ('texture_u', 'texture_v')):
                    if uk in names and vk in names:
                        uvs = np.column_stack([arr[uk], 1.0 - arr[vk]]).astype(F32)
                        break
            elif el['name'] == 'face':
                for _ in range(el['count']):
                    for p in el['props']:
                        if p[0] == 'list':
                            cdt = np.dtype(endian + ply_dt[p[1]])
                            idt = np.dtype(endian + ply_dt[p[2]])
                            k = int(np.frombuffer(body, dtype=cdt, count=1, offset=off)[0])
                            off += cdt.itemsize
                            idx = np.frombuffer(body, dtype=idt, count=k, offset=off).astype(np.int32)
                            off += k * idt.itemsize
                            if p[3] in ('vertex_indices', 'vertex_index'):
                                for j in range(1, k - 1):
                                    tris.append((int(idx[0]), int(idx[j]), int(idx[j + 1])))
                        else:
                            sdt = np.dtype(endian + ply_dt[p[1]])
                            off += sdt.itemsize
            else:
                for _ in range(el['count']):
                    for p in el['props']:
                        if p[0] == 'list':
                            cdt = np.dtype(endian + ply_dt[p[1]])
                            idt = np.dtype(endian + ply_dt[p[2]])
                            k = int(np.frombuffer(body, dtype=cdt, count=1, offset=off)[0])
                            off += cdt.itemsize + k * idt.itemsize
                        else:
                            off += np.dtype(endian + ply_dt[p[1]]).itemsize

    if verts is None or not tris:
        raise ValueError('PLY file contains no triangle mesh geometry')
    return Surface(p=verts, n=nrms, uv=uvs, tri=np.asarray(tris, dtype=np.int32))


def _find_blender():
    b = shutil.which('blender')
    if b:
        return b
    bf = Path(r'C:\Program Files\Blender Foundation')
    if bf.is_dir():
        cands = sorted(bf.glob('Blender*/blender.exe'), reverse=True)
        if cands:
            return str(cands[0])
    return None


def _load_via_blender(path):
    blender = _find_blender()
    if not blender:
        raise ValueError(
            f'Importing {Path(path).suffix.upper()} requires Blender installed '
            f'(or export to .glb / .gltf / .obj / .ply / .stl).'
        )
    path = Path(path).resolve()
    ext = path.suffix.lower()
    script = r"""
import bpy, sys, os
argv = sys.argv[sys.argv.index('--') + 1:]
src, dst, ext = argv[0], argv[1], argv[2].lower()
if ext == '.blend':
    bpy.ops.wm.open_mainfile(filepath=src)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if ext == '.fbx':
        bpy.ops.import_scene.fbx(filepath=src)
    elif ext == '.dae':
        bpy.ops.wm.collada_import(filepath=src)
    elif ext in ('.usd', '.usdc', '.usda'):
        bpy.ops.wm.usd_import(filepath=src)
    elif ext == '.abc':
        bpy.ops.wm.alembic_import(filepath=src)
    elif ext == '.obj':
        bpy.ops.wm.obj_import(filepath=src)
    elif ext == '.ply':
        bpy.ops.wm.ply_import(filepath=src)
    elif ext == '.stl':
        bpy.ops.wm.stl_import(filepath=src)
    else:
        raise RuntimeError(f'Unsupported format: {ext}')
# Select only mesh objects and export a clean GLB with applied modifiers & transforms
bpy.ops.object.select_all(action='DESELECT')
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
if not meshes:
    raise RuntimeError('No mesh objects found in file')
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
try:
    bpy.ops.file.pack_all()
except Exception:
    pass
bpy.ops.export_scene.gltf(
    filepath=dst,
    export_format='GLB',
    use_selection=True,
    export_apply=True,
    export_texcoords=True,
    export_normals=True,
    export_materials='EXPORT',
)
"""
    with tempfile.TemporaryDirectory(prefix='jasonifier_imp_') as td:
        out_glb = Path(td) / 'converted.glb'
        py_file = Path(td) / 'convert.py'
        py_file.write_text(script, encoding='utf-8')
        res = subprocess.run(
            [blender, '--background', '--python', str(py_file), '--', str(path), str(out_glb), ext],
            capture_output=True, text=True, timeout=180
        )
        if res.returncode != 0 or not out_glb.is_file():
            err = (res.stderr or res.stdout or '').strip().splitlines()[-8:]
            raise ValueError(f'Failed to import {path.name} via Blender:\n' + '\n'.join(err))
        return Surface(GLB(out_glb))


def load_surface(path):
    """Universal 3D mesh loader supporting GLB, glTF, OBJ, STL, PLY, FBX, DAE, USD, ABC, BLEND (with or without textures)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in ('.glb', '.gltf'):
        return Surface(GLB(p))
    if ext == '.obj':
        return _load_obj_surface(p)
    if ext == '.stl':
        return _load_stl_surface(p)
    if ext == '.ply':
        return _load_ply_surface(p)
    if ext in ('.fbx', '.dae', '.usd', '.usdc', '.usda', '.abc', '.blend'):
        return _load_via_blender(p)
    # Unknown extension: try GLB first, then Blender
    try:
        return Surface(GLB(p))
    except Exception:
        return _load_via_blender(p)


_dll = ctypes.CDLL(str(ROOT/'raster.dll'))
ptr = ctypes.c_void_p
_raster = _dll.raster
_raster.argtypes = [ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ptr,ptr,ptr]
_raster.restype = None

_raster_ex = _dll.raster_ex
_raster_ex.argtypes = [ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ptr,ptr,ptr,ctypes.c_int]
_raster_ex.restype = None

_compute_tri_tb = _dll.compute_tri_tb
_compute_tri_tb.argtypes = [ptr,ptr,ptr,ctypes.c_int,ptr]
_compute_tri_tb.restype = None

_shade_buffer = _dll.shade_buffer
_shade_buffer.argtypes = [
    ptr, ptr, ptr, ptr, ptr, ptr,
    ptr, ctypes.c_int, ctypes.c_int,
    ptr, ctypes.c_int, ctypes.c_int,
    ptr, ptr, ctypes.c_float,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ptr
]
_shade_buffer.restype = None

_sample_rgb = _dll.sample_rgb
_sample_rgb.argtypes = [ptr, ctypes.c_int, ctypes.c_int, ptr, ctypes.c_int, ptr]
_sample_rgb.restype = None

_draw_wireframe = _dll.draw_wireframe
_draw_wireframe.argtypes = [
    ptr, ptr, ctypes.c_int, ptr, ctypes.c_int, ctypes.c_int, ptr,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float, ctypes.c_float
]
_draw_wireframe.restype = None

_MODE_IDS = {'lit': 0, 'clay': 1, 'base': 2, 'normal': 3, 'mask': 4}


def wireframe(q, edges, depth, im,
              front_rgb=(140.0, 232.0, 210.0), front_alpha=0.28,
              hidden_rgb=(255.0, 178.0, 72.0), hidden_alpha=0.38,
              far_alpha=0.07, z_bias=0.0018, max_xray_depth=0.0):
    q_c = np.ascontiguousarray(q, dtype=F32)
    e_c = np.ascontiguousarray(edges, dtype=np.int32)
    d_c = np.ascontiguousarray(depth, dtype=F32)
    im_c = np.ascontiguousarray(im, dtype=np.uint8)
    h, w = im_c.shape[:2]
    _draw_wireframe(
        q_c.ctypes.data, e_c.ctypes.data, len(e_c),
        d_c.ctypes.data, w, h, im_c.ctypes.data,
        float(front_rgb[0]), float(front_rgb[1]), float(front_rgb[2]), float(front_alpha),
        float(hidden_rgb[0]), float(hidden_rgb[1]), float(hidden_rgb[2]), float(hidden_alpha),
        float(far_alpha), float(z_bias), float(max_xray_depth)
    )
    return im_c


def raster(p, tri, w, h, cull=0):
    p = np.ascontiguousarray(p,dtype=F32)
    tri = np.ascontiguousarray(tri,dtype=np.int32)
    depth = np.full((h,w),-np.inf,F32)
    face = np.full((h,w),-1,np.int32)
    bary = np.zeros((h,w,2),F32)
    _raster_ex(p.ctypes.data,tri.ctypes.data,len(tri),w,h,depth.ctypes.data,face.ctypes.data,bary.ctypes.data,int(cull))
    return face,bary,depth


def interp(values, tri, faces, bary):
    a,b,c = np.moveaxis(values[tri[faces]],1,0)
    return c+(a-c)*bary[:,0,None]+(b-c)*bary[:,1,None]


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def sample(image, uv):
    if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3:
        img = np.ascontiguousarray(image, np.uint8)
        uv_c = np.ascontiguousarray(uv, F32)
        out = np.empty((len(uv_c), 3), F32)
        _sample_rgb(img.ctypes.data, img.shape[1], img.shape[0], uv_c.ctypes.data, len(uv_c), out.ctypes.data)
        return out
    h,w = image.shape[:2]
    xy = (uv % 1)*[w,h]-.5
    x,y = np.floor(xy).astype(int).T
    u,v = (xy-np.floor(xy)).T
    u,v=u[:,None],v[:,None]
    return ((1-u)*(1-v)*image[y%h,x%w]+u*(1-v)*image[y%h,(x+1)%w]+
            (1-u)*v*image[(y+1)%h,x%w]+u*v*image[(y+1)%h,(x+1)%w])


def camera(points, width, height, angles=(0,0), zoom=1, bounds=None,pan=(0,0)):
    rotate = Rotation.from_euler('yx', angles, degrees=True).as_matrix().astype(F32)
    lo,hi = bounds if bounds is not None else (points.min(0),points.max(0))
    scale = min(width,height)*.90/max(hi-lo)*zoom
    q = (points-(lo+hi)*.5) @ rotate.T
    q[:,:2] *= [scale,-scale]; q[:,:2] += [(width-1)/2+pan[0]*width,(height-1)/2+pan[1]*height]
    return q,rotate


def render(surface, points, w,h, angles=(0,0),zoom=1,mode='lit',colors=None,normals=None,bounds=None,
           light_angle=0, normal_map=None,pan=(0,0), return_extra=False, cull=0):
    q,rot = camera(points,w,h,angles,zoom,bounds,pan)
    tri = getattr(surface, '_tri_c', None)
    if tri is None or tri.shape != surface.tri.shape:
        tri = np.ascontiguousarray(surface.tri, np.int32)
        surface._tri_c = tri
    uv = getattr(surface, '_uv_c', None)
    if uv is None or uv.shape != surface.uv.shape:
        uv = np.ascontiguousarray(surface.uv, F32)
        surface._uv_c = uv
    face,bary,depth = raster(q,tri,w,h,cull=cull)
    im = np.empty((h,w,3),np.uint8)
    mode_id = _MODE_IDS.get(mode, 0)
    rot_c = np.ascontiguousarray(rot, F32)

    mask_arr = None
    tex_arr = None
    nm_arr = None
    norm_arr = None
    tb_arr = None

    if mode_id == 4:
        mask_arr = np.ascontiguousarray(colors.reshape(-1), F32)
    else:
        if mode_id in (0, 2):
            if colors is not None:
                tex_arr = np.ascontiguousarray(colors, np.uint8)
            else:
                tex_arr = getattr(surface, 'color_preview', surface.color)
                if tex_arr is not None:
                    tex_arr = np.ascontiguousarray(tex_arr, np.uint8)
        if mode_id in (0, 3):
            nm = normal_map if normal_map is not None else surface.normal_map
            if nm is not None:
                nm_arr = np.ascontiguousarray(nm, np.uint8)
        if mode_id in (0, 1):
            norm_arr = np.ascontiguousarray(surface.n if normals is None else normals, F32)
            if mode_id == 0 and nm_arr is not None:
                pts_c = np.ascontiguousarray(points, F32)
                n_p = len(pts_c)
                mid_i = n_p >> 1
                tb_key = (pts_c.ctypes.data, len(tri),
                          float(pts_c[0, 0]), float(pts_c[0, 1]),
                          float(pts_c[mid_i, 0]), float(pts_c[mid_i, 2]),
                          float(pts_c[-1, 1]), float(pts_c[-1, 2]))
                tb_cache = getattr(surface, '_tb_cache', None)
                if tb_cache is not None and tb_cache[0] == tb_key:
                    tb_arr = tb_cache[1]
                else:
                    tb_arr = np.empty((len(tri), 6), F32)
                    _compute_tri_tb(pts_c.ctypes.data, uv.ctypes.data, tri.ctypes.data, len(tri), tb_arr.ctypes.data)
                    surface._tb_cache = (tb_key, tb_arr)

    _shade_buffer(
        face.ctypes.data, bary.ctypes.data,
        tri.ctypes.data, uv.ctypes.data,
        norm_arr.ctypes.data if norm_arr is not None else 0,
        tb_arr.ctypes.data if tb_arr is not None else 0,
        tex_arr.ctypes.data if tex_arr is not None else 0,
        tex_arr.shape[1] if tex_arr is not None else 0,
        tex_arr.shape[0] if tex_arr is not None else 0,
        nm_arr.ctypes.data if nm_arr is not None else 0,
        nm_arr.shape[1] if nm_arr is not None else 0,
        nm_arr.shape[0] if nm_arr is not None else 0,
        mask_arr.ctypes.data if mask_arr is not None else 0,
        rot_c.ctypes.data, float(light_angle),
        mode_id, w, h, im.ctypes.data
    )
    if return_extra:
        return im, face, bary, depth, q
    return im, face, bary
