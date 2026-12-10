import ctypes
import hashlib
import io
import json
import os
import struct
import sys
import zlib
from pathlib import Path

import deflate
import numpy as np
from PIL import Image, ImageFilter
from scipy.spatial import cKDTree

from mesh import GLB, ROOT, F32
from wrap import skeleton
import eye_presets as ep
import lucia_eyes as le

EYE_SUPPORTED = {"jason", "lucia"}

DEFAULT_GAME_DIR = Path('')
BACKUP_FOLDER = 'Jasonifier_Backup'

# Exact verified RPF9 stream locations for Jason's head, eyes, eyecaps, piercings & facial rig in packs.rpf
PACKS_ENTRIES = {
    'head_lod0': dict(name='player_story000_01_head_mr1_cau_000_m (LOD0)', s1_off=3343271120, s1_csize=434594, s1_usize=1048576, vcount=8983, sec2_off=71992, kind='head'),
    'head_lod1': dict(name='player_story000_01_head_mr1_cau_000_m (LOD1)', s1_off=3343078928, s1_csize=187598, s1_usize=524288,  vcount=2958, sec2_off=23792, kind='head'),
    'head_lod2': dict(name='player_story000_01_head_mr1_cau_000_m (LOD2)', s1_off=3343709264, s1_csize=21160,  s1_usize=65536,   vcount=599,  sec2_off=4920,  kind='head'),
    'eyes_lod0': dict(name='player_story000_01_head_mr1_cau_000_m_eyes (LOD0)', s0_off=3343777808, s0_csize=6916, s0_usize=14816, s1_off=3343784736, s1_csize=10538, s1_usize=25424, vcount=434, sec2_off=3600, kind='eyes'),
    'eyes_lod1': dict(name='player_story000_01_head_mr1_cau_000_m_eyes (LOD1)', s0_off=3343761424, s0_csize=7068, s0_usize=15744, s1_off=3343768496, s1_csize=6985,  s1_usize=19456, vcount=230, sec2_off=1968, kind='eyes'),
    'eyes_lod2': dict(name='player_story000_01_head_mr1_cau_000_m_eyes (LOD2)', s0_off=3343798288, s0_csize=6903, s0_usize=14816, s1_off=3343805200, s1_csize=1335,  s1_usize=3232,  vcount=55,  sec2_off=568,  kind='eyes'),
    'eyecap_0':  dict(name='player_story000_01_head_mr1_cau_000_m_eyecap (0)', s1_off=3343737920, s1_csize=10861, s1_usize=41248, vcount=428, kind='eyecap'),
    'eyecap_1':  dict(name='player_story000_01_head_mr1_cau_000_m_eyecap (1)', s1_off=3343750208, s1_csize=11025, s1_usize=41248, vcount=428, kind='eyecap'),
    'piercing_0': dict(name='player_story000_01_mr1_piercing_000 (0)', s1_off=3351917872, s1_csize=2670, s1_usize=11744, blobs=[(0, 146), (7728, 50)], kind='piercing'),
    'piercing_1': dict(name='player_story000_01_mr1_piercing_000 (1)', s1_off=3351921760, s1_csize=4635, s1_usize=15344, vcount=252, kind='piercing'),
    'piercing_2': dict(name='player_story000_01_mr1_piercing_000 (2)', s1_off=3351929888, s1_csize=518,  s1_usize=1216,  vcount=20,  kind='piercing'),
    'teeth_lod0_a': dict(name='teeth_mr1_000_straight (LOD0 upper/lower)', s1_off=3831453184, s1_csize=50985, s1_usize=131072, vcount=1161, kind='teeth'),
    'teeth_lod0_b': dict(name='teeth_mr1_000_straight (LOD0 inner)', s1_off=3831504176, s1_csize=20479, s1_usize=47792, vcount=627, kind='teeth'),
    'teeth_lod1': dict(name='teeth_mr1_000_straight (LOD1)', s1_off=3831526672, s1_csize=43567, s1_usize=131072, vcount=1709, kind='teeth'),
    'teeth_lod2': dict(name='teeth_mr1_000_straight (LOD2)', s1_off=3831588048, s1_csize=17295, s1_usize=30000, vcount=431, kind='teeth'),
    'teeth_mod_lod0': dict(name='teethmodular_mr1_000_regular (LOD0)', s1_off=3833120112, s1_csize=100620, s1_usize=327680, vcount=3611, kind='teeth'),
    'teeth_mod_lod1_a': dict(name='teethmodular_mr1_000_regular (LOD1 a)', s1_off=3833054800, s1_csize=44447, s1_usize=131072, vcount=1359, kind='teeth'),
    'teeth_mod_lod1_b': dict(name='teethmodular_mr1_000_regular (LOD1 b)', s1_off=3833099248, s1_csize=16118, s1_usize=60400, vcount=793, kind='teeth'),
    'teeth_mod_lod2': dict(name='teethmodular_mr1_000_regular (LOD2)', s1_off=3833222448, s1_csize=10536, s1_usize=25584, vcount=372, kind='teeth'),
    'head_delta_lod0': dict(name='player_story000_01_head_delta (mr1 LOD0)', s1_off=3368804432, s1_csize=57586, s1_usize=131072, vcount=8983, pos_map='base/mr1_lod0_jason_pos.npy', kind='head_delta'),
}

# Verified 43-bone facial retargeting & eyeball skeleton in eyes_lod0/1/2 s0
# (index, parent_index_or_None, bone_name)
EYES_S0_BONES = [
    (0,  None, 'FACIAL_C_FacialRoot'),
    (1,  0,    'FB_C_Eyeball'),
    (2,  0,    'FB_L_Eyeball'),
    (3,  2,    'FB_L_Eyeball_Roll'),
    (4,  3,    'FB_L_Iris'),
    (5,  3,    'FB_L_Pupil'),
    (6,  0,    'FB_R_Eyeball'),
    (7,  6,    'FB_R_Eyeball_Roll'),
    (8,  7,    'FB_R_Iris'),
    (9,  7,    'FB_R_Pupil'),
    (10, 0,    'LOC_L_Eye_LookDriver'),
    (11, 0,    'LOC_R_Eye_LookDriver'),
    (12, 0,    'OH_LookAtRoot'),
    (13, 12,   'GRP_C_LookAt_Body'),
    (14, 13,   'Face_C_LookAt_Body'),
    (15, 12,   'GRP_C_LookAt_Primary'),
    (16, 15,   'Face_C_LookAt_Primary'),
    (17, None, 'FB_RetargetingRoot'),
    (18, 17,   'FB_Retargeting_C_MouthUpper'),
    (19, 18,   'FB_Retargeting_C_LipUpper'),
    (20, 18,   'FB_Retargeting_L_LipUpper'),
    (21, 18,   'FB_Retargeting_R_LipUpper'),
    (22, 17,   'FB_Retargeting_Jaw'),
    (23, 22,   'FB_Retargeting_C_Chin'),
    (24, 22,   'FB_Retargeting_C_MouthLower'),
    (25, 24,   'FB_Retargeting_C_LipLower'),
    (26, 24,   'FB_Retargeting_L_LipLower'),
    (27, 24,   'FB_Retargeting_R_LipLower'),
    (28, 22,   'FB_Retargeting_L_CheekLower'),
    (29, 22,   'FB_Retargeting_R_CheekLower'),
    (30, 17,   'FB_Retargeting_L_Cheek'),
    (31, 17,   'FB_Retargeting_L_Ear'),
    (32, 17,   'FB_Retargeting_L_EyebrowInner'),
    (33, 17,   'FB_Retargeting_L_EyebrowOuter'),
    (34, 17,   'FB_Retargeting_L_EyeLid'),
    (35, 17,   'FB_Retargeting_Nose'),
    (36, 17,   'FB_Retargeting_R_Cheek'),
    (37, 17,   'FB_Retargeting_R_Ear'),
    (38, 17,   'FB_Retargeting_R_EyebrowInner'),
    (39, 17,   'FB_Retargeting_R_EyebrowOuter'),
    (40, 17,   'FB_Retargeting_R_EyeLid'),
    (41, 17,   'PH_Face'),
    (42, 17,   'FB_Retargeting_NoseTip'),
]

# Exact verified RDS5/ETPF texture mip chunks in data/ttdb/peds/*.ttpf
TTPF_TARGETS = {
    'head_diffuse': dict(
        rel='data/ttdb/peds/ttdb_peds_1_3.ttpf',
        hash64=0xc85ee3b916769181,
        fmt='bc1', bpb=8, swiz_kind=0, swiz_blk=12,
        mips=[(17215, 1024, 1024), (17214, 512, 512), (17213, 256, 256)],
        tail_mip=(17212, [(128, 128, 12, 4096), (64, 64, 11, 2048), (32, 32, 9, 1536), (16, 16, 8, 1280), (8, 8, 8, 1024), (4, 4, 8, 768)]),
    ),
    'eye_diffuse': dict(
        rel='data/ttdb/peds/ttdb_peds_1_3.ttpf',
        hash64=0x242b967b64e4e425,
        fmt='bc7', bpb=16, swiz_kind=0, swiz_blk=12,
        mips=[(3044, 512, 512), (3043, 256, 256), (3042, 128, 128)],
        tail_mip=(3041, [(64, 64, 12, 4096), (32, 32, 10, 2048), (16, 16, 8, 1536), (8, 8, 6, 1280), (4, 4, 4, 1024)]),
    ),
    'eye_iris_mask': dict(
        rel='data/ttdb/peds/peds_loose.ttpf',
        hash64=0,  # res=154517 procedural iris pigment/fiber mask (verified chunk 7463 + tail 7462)
        fmt='bc7', bpb=16, swiz_kind=0, swiz_blk=12,
        mips=[(7463, 256, 256)],
        tail_mip=(7462, [(128, 128, 12, 8192), (64, 64, 12, 4096), (32, 32, 10, 2048), (16, 16, 8, 1536), (8, 8, 6, 1280), (4, 4, 4, 1024)]),
    ),
    'head_normal': dict(
        rel='data/ttdb/peds/ttdb_peds_2_3.ttpf',
        hash64=0x65cea2e4bac4151a,
        fmt='bc5', bpb=16, swiz_kind=1, swiz_blk=16,
        mips=[(8631, 1024, 1024), (8630, 512, 512), (8629, 256, 256)],
        tail_mip=(8628, [(128, 128, 14, 32768), (64, 64, 12, 16384), (32, 32, 10, 8192), (16, 16, 8, 4096), (8, 8, 8, 2048), (4, 4, 8, 1536)]),
    ),
}

# Exact verified RPF9 stream locations for Lucia's head, eyes, eyecaps, teeth & facial rig in packs.rpf
LUCIA_PACKS_ENTRIES = {
    'head_lod0': dict(name='player_story000_00_head_fr1_lat_000_m (LOD0)', s1_off=3305948368, s1_csize=440552, s1_usize=1048576, vcount=8983, sec2_off=71992, kind='head'),
    'head_lod1': dict(name='player_story000_00_head_fr1_lat_000_m (LOD1)', s1_off=3305756192, s1_csize=189033, s1_usize=524288,  vcount=2958, sec2_off=23792, kind='head'),
    'head_lod2': dict(name='player_story000_00_head_fr1_lat_000_m (LOD2)', s1_off=3306390608, s1_csize=19393,  s1_usize=65536,   vcount=599,  sec2_off=4920,  kind='head'),
    'eyes_lod0': dict(name='player_story000_00_head_fr1_lat_000_m_eyes (LOD0)', s0_off=3306455056, s0_csize=6875, s0_usize=14816, s1_off=3306461936, s1_csize=9981, s1_usize=25424, vcount=434, sec2_off=3600, kind='eyes'),
    'eyes_lod1': dict(name='player_story000_00_head_fr1_lat_000_m_eyes (LOD1)', s0_off=3306438672, s0_csize=7019, s0_usize=15744, s1_off=3306445696, s1_csize=6844, s1_usize=18880, vcount=230, sec2_off=1968, kind='eyes'),
    'eyes_lod2': dict(name='player_story000_00_head_fr1_lat_000_m_eyes (LOD2)', s0_off=3306475536, s0_csize=6863, s0_usize=14816, s1_off=3306482400, s1_csize=1250, s1_usize=2976,  vcount=50,  sec2_off=528,  kind='eyes'),
    'eyecap_0':  dict(name='player_story000_00_head_fr1_lat_000_m_eyecap (0)', s1_off=3306415136, s1_csize=8318, s1_usize=20704, vcount=214, kind='eyecap'),
    'eyecap_1':  dict(name='player_story000_00_head_fr1_lat_000_m_eyecap (1)', s1_off=3306427424, s1_csize=8380, s1_usize=20704, vcount=214, kind='eyecap'),
    'teeth_mod_lod0':   dict(name='teethmodular_fr1_000_regular (LOD0)',   s1_off=3832362352, s1_csize=102491, s1_usize=327680, vcount=3628, kind='teeth'),
    'teeth_mod_lod1_a': dict(name='teethmodular_fr1_000_regular (LOD1 a)', s1_off=3832297056, s1_csize=44293,  s1_usize=131072, vcount=1359, kind='teeth'),
    'teeth_mod_lod1_b': dict(name='teethmodular_fr1_000_regular (LOD1 b)', s1_off=3832341360, s1_csize=16260,  s1_usize=60176,  vcount=790,  kind='teeth'),
    'teeth_mod_lod2':   dict(name='teethmodular_fr1_000_regular (LOD2)',   s1_off=3832468800, s1_csize=10589,  s1_usize=25664,  vcount=373,  kind='teeth'),
    'head_delta_lod0':  dict(name='player_story000_00_head_delta (fr1 LOD0)', s1_off=3368718416, s1_csize=55589, s1_usize=131072, vcount=8983, pos_map='base/lucia/fr1_lod0_lucia_pos.npy', kind='head_delta'),
}

# Exact verified RDS5/ETPF texture mip chunks for Lucia in data/ttdb/peds/*.ttpf
LUCIA_TTPF_TARGETS = {
    'head_diffuse': dict(
        rel='data/ttdb/peds/ttdb_peds_2_3.ttpf',
        hash64=0x8edb5664da38c47e,
        fmt='bc1', bpb=8, swiz_kind=0, swiz_blk=12,
        mips=[(12268, 1024, 1024), (12267, 512, 512), (12266, 256, 256)],
        tail_mip=(12265, [(128, 128, 12, 4096), (64, 64, 11, 2048), (32, 32, 9, 1536), (16, 16, 8, 1280), (8, 8, 8, 1024), (4, 4, 8, 768)]),
    ),
    'eye_diffuse': dict(
        rel='data/ttdb/peds/ttdb_peds_0_3.ttpf',
        hash64=0x429453b7a2eb9980,
        fmt='bc7', bpb=16, swiz_kind=0, swiz_blk=12,
        mips=[(6063, 512, 512), (6062, 256, 256), (6061, 128, 128)],
        tail_mip=(6060, [(64, 64, 12, 4096), (32, 32, 10, 2048), (16, 16, 8, 1536), (8, 8, 6, 1280), (4, 4, 4, 1024)]),
    ),
    'eye_iris_mask': dict(
        rel='data/ttdb/peds/peds_loose.ttpf',
        hash64=0,  # shared res=154517 procedural iris pigment/fiber mask (verified chunk 7463 + tail 7462)
        fmt='bc7', bpb=16, swiz_kind=0, swiz_blk=12,
        mips=[(7463, 256, 256)],
        tail_mip=(7462, [(128, 128, 12, 8192), (64, 64, 12, 4096), (32, 32, 10, 2048), (16, 16, 8, 1536), (8, 8, 6, 1280), (4, 4, 4, 1024)]),
    ),
    'head_normal': dict(
        rel='data/ttdb/peds/ttdb_peds_0_3.ttpf',
        hash64=0x953715153d75447c,
        fmt='bc5', bpb=16, swiz_kind=1, swiz_blk=16,
        mips=[(13230, 1024, 1024), (13229, 512, 512), (13228, 256, 256)],
        tail_mip=(13227, [(128, 128, 14, 32768), (64, 64, 12, 16384), (32, 32, 10, 8192), (16, 16, 8, 4096), (8, 8, 8, 2048), (4, 4, 8, 1536)]),
    ),
}

CHARACTER_PROFILES = {
    'jason': dict(
        label='Jason',
        backup_prefix='',
        s0_gltf_offset=(0.648714, 0.014862),
        packs_entries=PACKS_ENTRIES,
        ttpf_targets=TTPF_TARGETS,
        head_tex_desc='ttdb_peds_1_3 & 2_3.ttpf',
        eye_tex_desc='data.rpf (authored preset)',
        mesh_desc='Head, Eyes, Eyecaps, Piercings, Teeth & Facial Rig (packs.rpf)',
    ),
    'lucia': dict(
        label='Lucia',
        backup_prefix='lucia_',
        s0_gltf_offset=(0.555077, 0.015611),
        packs_entries=LUCIA_PACKS_ENTRIES,
        ttpf_targets=LUCIA_TTPF_TARGETS,
        head_tex_desc='ttdb_peds_2_3 & 0_3.ttpf',
        eye_tex_desc='ttdb_peds_0_3.ttpf (diffuse)',
        mesh_desc='Head, Eyes, Eyecaps, Teeth & Facial Rig (packs.rpf)',
    ),
}

_bc_dll = None


def _get_bc_dll():
    global _bc_dll
    if _bc_dll is None:
        dll = ctypes.CDLL(str(ROOT / 'bc_enc.dll'))
        p = ctypes.c_void_p
        for fn in ('encode_bc1', 'encode_bc5', 'encode_bc7_rgba'):
            f = getattr(dll, fn)
            f.argtypes = [p, ctypes.c_int, ctypes.c_int, p]
            f.restype = None
        dll.encode_bc1_ex.argtypes = [p, ctypes.c_int, ctypes.c_int, ctypes.c_int, p]
        dll.encode_bc1_ex.restype = None
        dll.encode_bc5_ex.argtypes = [p, ctypes.c_int, ctypes.c_int, ctypes.c_int, p]
        dll.encode_bc5_ex.restype = None
        dll.encode_bc7_rgba_ex.argtypes = [p, ctypes.c_int, ctypes.c_int, ctypes.c_int, p]
        dll.encode_bc7_rgba_ex.restype = None
        _bc_dll = dll
    return _bc_dll


def encode_bc(img_arr, fmt, flat_thr=0):
    dll = _get_bc_dll()
    h, w = img_arr.shape[:2]
    bw, bh = w // 4, h // 4
    if fmt == 'bc1':
        src = np.ascontiguousarray(img_arr[:, :, :3], np.uint8)
        out = np.empty(bw * bh * 8, np.uint8)
        dll.encode_bc1_ex(src.ctypes.data, w, h, int(flat_thr), out.ctypes.data)
    elif fmt == 'bc5':
        src = np.ascontiguousarray(img_arr[:, :, :3], np.uint8)
        out = np.empty(bw * bh * 16, np.uint8)
        dll.encode_bc5_ex(src.ctypes.data, w, h, int(flat_thr), out.ctypes.data)
    elif fmt == 'bc7':
        src = np.ascontiguousarray(img_arr[:, :, :4], np.uint8)
        out = np.empty(bw * bh * 16, np.uint8)
        dll.encode_bc7_rgba_ex(src.ctypes.data, w, h, int(flat_thr), out.ctypes.data)
    else:
        raise ValueError(f'Unknown BC format: {fmt}')
    return out.tobytes()


_MICRO = [
    ["x0x1x2x3y0y1y2y3", "--x0x1x2y0y1y2x3", "----x0x1y0y1y2x2", "------x0y0y1x1x2", "--------y0y1x0x1"],
    ["x0x1x2y1y0y2x3y3", "--x0x1x2y0y1y2x3", "----x0x1y0y1x2y2", "------x0y0x1x2y1", "--------x0y0x1y1"],
]


def swizzle_gfx10(lin_bytes, bw, bh, bpb, kind, blk_log2):
    el_log2 = {8: 3, 16: 4}[bpb]
    micro = _MICRO[kind][el_log2]
    axes = [[], []]
    for bit in range(8):
        ch, idx = micro[2 * bit], micro[2 * bit + 1]
        if ch in ('x', 'y'):
            ax = 0 if ch == 'x' else 1
            i = int(idx)
            while len(axes[ax]) <= i:
                axes[ax].append(0)
            axes[ax][i] = bit
    order = [1, 0]
    for k, bit in enumerate(range(8, blk_log2)):
        axes[order[k % 2]].append(bit)
    ax_x, ax_y = axes
    tw, th = 1 << len(ax_x), 1 << len(ax_y)
    pw, ph = max(bw, tw), max(bh, th)
    lut_x = np.zeros(tw, np.int32)
    for c in range(tw):
        v = 0
        for i, to in enumerate(ax_x):
            if (c >> i) & 1:
                v |= (1 << to)
        lut_x[c] = v >> el_log2
    lut_y = np.zeros(th, np.int32)
    for c in range(th):
        v = 0
        for i, to in enumerate(ax_y):
            if (c >> i) & 1:
                v |= (1 << to)
        lut_y[c] = v >> el_log2
    arr = np.frombuffer(lin_bytes, dtype=np.uint8).reshape(bh, bw, bpb)
    ys, xs = np.mgrid[0:bh, 0:bw]
    tx, ty = xs % tw, ys % th
    bx, by = xs // tw, ys // th
    dst = (by * (pw // tw) + bx) * (tw * th) + (lut_x[tx] | lut_y[ty])
    out = np.zeros((ph * pw, bpb), np.uint8)
    out[dst.ravel()] = arr.reshape(-1, bpb)
    return out.tobytes()


def unswizzle_gfx10(sw_bytes, bw, bh, bpb, kind, blk_log2):
    el_log2 = {8: 3, 16: 4}[bpb]
    micro = _MICRO[kind][el_log2]
    axes = [[], []]
    for bit in range(8):
        ch, idx = micro[2 * bit], micro[2 * bit + 1]
        if ch in ('x', 'y'):
            ax = 0 if ch == 'x' else 1
            i = int(idx)
            while len(axes[ax]) <= i:
                axes[ax].append(0)
            axes[ax][i] = bit
    order = [1, 0]
    for k, bit in enumerate(range(8, blk_log2)):
        axes[order[k % 2]].append(bit)
    ax_x, ax_y = axes
    tw, th = 1 << len(ax_x), 1 << len(ax_y)
    pw, ph = max(bw, tw), max(bh, th)
    lut_x = np.zeros(tw, np.int32)
    for c in range(tw):
        v = 0
        for i, to in enumerate(ax_x):
            if (c >> i) & 1:
                v |= (1 << to)
        lut_x[c] = v >> el_log2
    lut_y = np.zeros(th, np.int32)
    for c in range(th):
        v = 0
        for i, to in enumerate(ax_y):
            if (c >> i) & 1:
                v |= (1 << to)
        lut_y[c] = v >> el_log2
    ys, xs = np.mgrid[0:bh, 0:bw]
    tx, ty = xs % tw, ys % th
    bx, by = xs // tw, ys // th
    dst = (by * (pw // tw) + bx) * (tw * th) + (lut_x[tx] | lut_y[ty])
    sw_arr = np.frombuffer(sw_bytes, dtype=np.uint8).reshape(ph * pw, bpb)
    return sw_arr[dst.ravel()].reshape(bh, bw, bpb).tobytes()


def _decode_bc7_rgba(lin_bytes, w, h, dxgi=98):
    mip0_sz = (w // 4) * (h // 4) * 16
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
    with Image.open(io.BytesIO(bytes(hdr) + dx10 + lin_bytes[:mip0_sz])) as im:
        return np.asarray(im.convert('RGBA'), np.uint8)


def decode_mesh_blob_positions_gltf(s1_bytes, vcount, blob_off=0):
    """Decode RAGE9 mesh_blob section 0 quantized positions -> glTF Y-up (N, 3) float32.
    Handles all three RAGE9 axis-order modes stored in u32 at blob_off+108:
      0: (Z, Y, X)  [X is 16-bit]
      1: (Z, X, Y)  [Y is 16-bit]
      2: (X, Y, Z)  [Z is 16-bit]
    """
    base = np.array(struct.unpack_from('<3f', s1_bytes, blob_off + 96), dtype=np.float64)
    u108 = struct.unpack_from('<I', s1_bytes, blob_off + 108)[0]
    step = np.array(struct.unpack_from('<3f', s1_bytes, blob_off + 112), dtype=np.float64)
    sec0 = np.frombuffer(s1_bytes[blob_off + 128:blob_off + 128 + vcount * 8], dtype='<u8')
    q0 = (sec0 & 0xFF) | (((sec0 >> 16) & 0xFFFF) << 8)
    q1 = ((sec0 >> 8) & 0xFF) | (((sec0 >> 32) & 0xFFFF) << 8)
    q2 = (sec0 >> 48) & 0xFFFF
    v0 = base[0] + q0 * step[0]
    v1 = base[1] + q1 * step[1]
    v2 = base[2] + q2 * step[2]
    if u108 == 0:
        x_rage, y_rage, z_rage = v2, v1, v0
    elif u108 == 1:
        x_rage, y_rage, z_rage = v1, v2, v0
    elif u108 == 2:
        x_rage, y_rage, z_rage = v0, v1, v2
    else:
        raise ValueError(f'Unsupported mesh_blob axis mode u108={u108}')
    # RAGE Z-up (x, y, z) -> glTF Y-up (x, z, -y)
    return np.column_stack([x_rage, z_rage, -y_rage]).astype(F32)


def _oct_encode(n_rage):
    """Encode unit RAGE Z-up normals (N, 3) into octahedral (ox, oy) in [-1, 1]."""
    l1 = np.maximum(np.abs(n_rage).sum(axis=1, keepdims=True), 1e-12)
    p = n_rage / l1
    ox = p[:, 0].copy()
    oy = p[:, 1].copy()
    neg = p[:, 2] < 0
    if neg.any():
        ox_n = (1.0 - np.abs(oy[neg])) * np.where(ox[neg] >= 0, 1.0, -1.0)
        oy_n = (1.0 - np.abs(ox[neg])) * np.where(oy[neg] >= 0, 1.0, -1.0)
        ox[neg] = ox_n
        oy[neg] = oy_n
    return ox, oy


def _pack_blob_into(buf, positions_gltf, drop_bits, blob_off=0, normals_gltf=None, sec2_off=None):
    """Write quantized positions (and optional t2==2 octahedral normals) into bytearray buf at blob_off."""
    p = np.asarray(positions_gltf, dtype=np.float64)
    u108 = struct.unpack_from('<I', buf, blob_off + 108)[0]
    # glTF Y-up (x, y, z) -> RAGE Z-up (x_r, y_r, z_r) = (p[:,0], -p[:,2], p[:,1])
    x_r, y_r, z_r = p[:, 0], -p[:, 2], p[:, 1]
    if u108 == 0:
        p_ord = np.column_stack([z_r, y_r, x_r])
    elif u108 == 1:
        p_ord = np.column_stack([z_r, x_r, y_r])
    elif u108 == 2:
        p_ord = np.column_stack([x_r, y_r, z_r])
    else:
        raise ValueError(f'Unsupported mesh_blob axis mode u108={u108}')

    lo = p_ord.min(axis=0)
    hi = p_ord.max(axis=0)
    step = np.array([
        max((hi[0] - lo[0]) / 0xFFFFFF, 1e-10),
        max((hi[1] - lo[1]) / 0xFFFFFF, 1e-10),
        max((hi[2] - lo[2]) / 0xFFFF, 1e-10),
    ], dtype=np.float64)
    lo_f = lo.astype(np.float32)
    step_f = step.astype(np.float32)
    lo64 = lo_f.astype(np.float64)
    step64 = step_f.astype(np.float64)

    mask24 = (~((1 << drop_bits) - 1)) & 0xFFFFFF
    q0 = (np.clip(np.rint((p_ord[:, 0] - lo64[0]) / step64[0]), 0, 0xFFFFFF).astype(np.uint64) & mask24)
    q1 = (np.clip(np.rint((p_ord[:, 1] - lo64[1]) / step64[1]), 0, 0xFFFFFF).astype(np.uint64) & mask24)
    mask16 = (~((1 << max(0, drop_bits - 6)) - 1)) & 0xFFFF
    q2 = (np.clip(np.rint((p_ord[:, 2] - lo64[2]) / step64[2]), 0, 0xFFFF).astype(np.uint64) & mask16)
    packed = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | (((q0 >> 8) & 0xFFFF) << 16) | (((q1 >> 8) & 0xFFFF) << 32) | (q2 << 48)

    struct.pack_into('<3f', buf, blob_off + 96, *lo_f)
    struct.pack_into('<3f', buf, blob_off + 112, *step_f)
    buf[blob_off + 128:blob_off + 128 + len(packed) * 8] = packed.astype('<u8').tobytes()

    if normals_gltf is not None and sec2_off is not None:
        vcount = len(p)
        abs_sec2 = blob_off + sec2_off
        sec2 = np.frombuffer(bytes(buf[abs_sec2:abs_sec2 + vcount * 4]), dtype='<u4').copy()
        m2 = ((sec2 >> 30) & 3) == 2
        if m2.any():
            n_g = np.asarray(normals_gltf, dtype=np.float64)
            n_rage = np.column_stack([n_g[:, 0], -n_g[:, 2], n_g[:, 1]])
            ox, oy = _oct_encode(n_rage[m2])
            ua = np.clip(np.rint((ox * 0.5 + 0.5) * 1023.0), 0, 1023).astype(np.uint32)
            ub = np.clip(np.rint((oy * 0.5 + 0.5) * 1023.0), 0, 1023).astype(np.uint32)
            sec2[m2] = (sec2[m2] & 0xFFF00000) | ua | (ub << 10)
            buf[abs_sec2:abs_sec2 + vcount * 4] = sec2.tobytes()


def pack_mesh_blob_stream(orig_s1_bytes, positions_gltf, max_csize, normals_gltf=None, sec2_off=None, blobs=None):
    """Pack one or more RAGE9 mesh_blobs in s1 and compress strictly <= max_csize.
    If blobs is provided, it is a list of (blob_off, positions_gltf, normals_gltf_or_None, sec2_off_or_None).
    """
    if blobs is None:
        blobs = [(0, positions_gltf, normals_gltf, sec2_off)]

    for drop_bits in (0, 2, 4, 6, 8, 10, 12, 14):
        s = bytearray(orig_s1_bytes)
        for boff, pos, norm, s2o in blobs:
            _pack_blob_into(s, pos, drop_bits, blob_off=boff, normals_gltf=norm, sec2_off=s2o)
        comp = deflate.zlib_compress(bytes(s), 12)
        if len(comp) <= max_csize:
            return comp, drop_bits

    try:
        import zopfli.zlib
        comp = zopfli.zlib.compress(bytes(s), numiterations=10)
        if len(comp) <= max_csize:
            return comp, 10
    except Exception:
        pass
    raise RuntimeError(f'Compressed mesh stream ({len(comp)} B) exceeds original RPF9 slot ({max_csize} B)')


def decode_head_delta_gltf(s1_bytes, vcount):
    """Decode RAGE9 head identity delta (32B header + 24/24/16-bit u64 RAGE Z-up offsets) -> glTF Y-up (N, 3)."""
    base = np.array(struct.unpack_from('<3f', s1_bytes, 4), dtype=np.float64)
    step = np.array(struct.unpack_from('<3f', s1_bytes, 16), dtype=np.float64)
    sec = np.frombuffer(s1_bytes[32:32 + vcount * 8], dtype='<u8')
    q0 = (sec & 0xFF) | (((sec >> 16) & 0xFFFF) << 8)
    q1 = ((sec >> 8) & 0xFF) | (((sec >> 32) & 0xFFFF) << 8)
    q2 = (sec >> 48) & 0xFFFF
    dx = base[0] + q0 * step[0]
    dy = base[1] + q1 * step[1]
    dz = base[2] + q2 * step[2]
    # RAGE Z-up (dx, dy, dz) -> glTF Y-up (dx, dz, -dy)
    return np.column_stack([dx, dz, -dy])


def pack_head_delta_stream(orig_s1_bytes, deltas_gltf, max_csize):
    """Pack glTF Y-up head identity deltas into RAGE9 head_delta format and compress <= max_csize."""
    d = np.asarray(deltas_gltf, dtype=np.float64)
    # glTF Y-up (x, y, z) -> RAGE Z-up (x, -z, y)
    d_rage = np.column_stack([d[:, 0], -d[:, 2], d[:, 1]])
    lo_f = d_rage.min(axis=0).astype(np.float32)
    hi_f = d_rage.max(axis=0).astype(np.float32)
    step_f = np.array([
        max((float(hi_f[0]) - float(lo_f[0])) / 0xFFFFFF, 1e-10),
        max((float(hi_f[1]) - float(lo_f[1])) / 0xFFFFFF, 1e-10),
        max((float(hi_f[2]) - float(lo_f[2])) / 0xFFFF, 1e-10),
    ], dtype=np.float32)
    lo64 = lo_f.astype(np.float64)
    step64 = step_f.astype(np.float64)

    for drop_bits in (0, 2, 4, 6, 8, 10, 12):
        m24 = (~((1 << drop_bits) - 1)) & 0xFFFFFF
        m16 = (~((1 << max(0, drop_bits - 6)) - 1)) & 0xFFFF
        q0 = (np.clip(np.rint((d_rage[:, 0] - lo64[0]) / step64[0]), 0, 0xFFFFFF).astype(np.uint64) & m24)
        q1 = (np.clip(np.rint((d_rage[:, 1] - lo64[1]) / step64[1]), 0, 0xFFFFFF).astype(np.uint64) & m24)
        q2 = (np.clip(np.rint((d_rage[:, 2] - lo64[2]) / step64[2]), 0, 0xFFFF).astype(np.uint64) & m16)
        packed = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | (((q0 >> 8) & 0xFFFF) << 16) | (((q1 >> 8) & 0xFFFF) << 32) | (q2 << 48)
        s = bytearray(orig_s1_bytes)
        struct.pack_into('<3f', s, 4, *lo_f)
        struct.pack_into('<3f', s, 16, *step_f)
        s[32:32 + len(packed) * 8] = packed.astype('<u8').tobytes()
        comp = deflate.zlib_compress(bytes(s), 12)
        if len(comp) <= max_csize:
            return comp, drop_bits

    try:
        import zopfli.zlib
        comp = zopfli.zlib.compress(bytes(s), numiterations=10)
        if len(comp) <= max_csize:
            return comp, 12
    except Exception:
        pass
    raise RuntimeError(f'Compressed head_delta stream ({len(comp)} B) exceeds original RPF9 slot ({max_csize} B)')


def patch_eyes_skeleton_s0(orig_s0_bytes, base_tree, head_delta, eye_shifts, max_csize, s0_offset=(0.648714, 0.014862)):
    """Retarget all 43 facial retargeting & eyeball bones inside eyes_lod0/1/2 s0.
    Updates:
      - Bone local translations at s0 + 96 + i*80
      - Bone local 4x4 matrix translations at s0 + 3568 + i*64
      - Inverse bind matrix translations at s0 + 6272 + i*64 + 48
    """
    n_bones = len(EYES_S0_BONES)
    # Read stock inverse bind matrices (RAGE stores 4x3 affine padded to 64 B; w column may be 0)
    ibms = []
    for i in range(n_bones):
        m = np.array(struct.unpack_from('<16f', orig_s0_bytes, 6272 + i * 64), dtype=np.float64).reshape(4, 4)
        m[:, 3] = (0.0, 0.0, 0.0, 1.0)
        ibms.append(m)
    binds = [np.linalg.inv(m) for m in ibms]

    def _disp_gltf(p_gltf):
        ds, ii = base_tree.query(p_gltf, k=8)
        w = 1.0 / np.maximum(ds, 0.0005) ** 2
        return np.average(head_delta[ii], axis=0, weights=w)

    # Exact s0-space -> glTF-space mapping verified to <1e-7 m across all 43 bones:
    # p_gltf = [p_s0.z, p_s0.x + off_y, p_s0.y + off_z]
    # d_s0   = [d_gltf.y, d_gltf.z, d_gltf.x]
    off_y, off_z = s0_offset
    eye_c_shift = 0.5 * (eye_shifts['L'] + eye_shifts['R'])
    d_s0 = [np.zeros(3, dtype=np.float64) for _ in range(n_bones)]

    for i, par, name in EYES_S0_BONES:
        piv = binds[i][3, :3]
        p_gltf = np.array([piv[2], piv[0] + off_y, piv[1] + off_z], dtype=np.float64)
        if name in ('FB_L_Eyeball', 'FB_L_Eyeball_Roll', 'FB_L_Iris', 'FB_L_Pupil', 'LOC_L_Eye_LookDriver'):
            dg = eye_shifts['L']
        elif name in ('FB_R_Eyeball', 'FB_R_Eyeball_Roll', 'FB_R_Iris', 'FB_R_Pupil', 'LOC_R_Eye_LookDriver'):
            dg = eye_shifts['R']
        elif name == 'FB_C_Eyeball':
            dg = eye_c_shift
        elif name.startswith('FB_Retargeting') or name == 'PH_Face':
            dg = _disp_gltf(p_gltf)
        else:
            continue
        d_s0[i] = np.array([dg[1], dg[2], dg[0]], dtype=np.float64)

    def _build_s0(quant_step=0.0):
        s = bytearray(orig_s0_bytes)
        for i, par, _ in EYES_S0_BONES:
            di = d_s0[i]
            dp = d_s0[par] if par is not None else np.zeros(3, dtype=np.float64)
            diff = di - dp
            if np.linalg.norm(diff) > 1e-10:
                if par is not None:
                    # Row-vector convention: step_local @ R_parent = di - dp => step_local = (di - dp) @ inv(R_parent)
                    step = diff @ ibms[par][:3, :3]
                else:
                    step = diff
                t_old = np.array(struct.unpack_from('<3f', orig_s0_bytes, 96 + i * 80), dtype=np.float64)
                t_new = t_old + step
                if quant_step > 0.0:
                    t_new = np.round(t_new / quant_step) * quant_step
                t_f = t_new.astype(np.float32)
                struct.pack_into('<3f', s, 96 + i * 80, *t_f)
                struct.pack_into('<3f', s, 3568 + i * 64, *t_f)
            if np.linalg.norm(di) > 1e-10:
                ibm_t_old = ibms[i][3, :3]
                ibm_t_new = ibm_t_old - di @ ibms[i][:3, :3]
                if quant_step > 0.0:
                    ibm_t_new = np.round(ibm_t_new / quant_step) * quant_step
                struct.pack_into('<3f', s, 6272 + i * 64 + 48, *ibm_t_new.astype(np.float32))
        return bytes(s)

    for qstep in (0.0, 1e-5, 5e-5, 1e-4, 2e-4):
        raw = _build_s0(qstep)
        comp = deflate.zlib_compress(raw, 12)
        if len(comp) <= max_csize:
            return comp, qstep
        if qstep == 0.0:
            try:
                import zopfli.zlib
                zcomp = zopfli.zlib.compress(raw, numiterations=10)
                if len(zcomp) <= max_csize:
                    return zcomp, 0.0
            except Exception:
                pass
    raise RuntimeError(f'Compressed skeleton s0 stream ({len(comp)} B) exceeds original RPF9 slot ({max_csize} B)')


def _pad_zlib_to_slot(comp, slot):
    """If a valid zlib stream is >4095 B shorter than its RDS5 slot, prepend RFC 1951 empty
    non-final stored blocks (5 B each) right after the 2-byte zlib header so the true
    unused trailer fits in the 12-bit RDS5 chunk header pad field (0..4095)."""
    unused = slot - len(comp)
    if unused <= 4095 or len(comp) < 6 or (comp[0] & 0x0F) != 8:
        return comp
    n_blk = (unused - 255) // 5
    if n_blk <= 0:
        return comp
    return comp[:2] + (b'\x00\x00\x00\xff\xff' * n_blk) + comp[2:]


def _compress_ttpf_mip(img_pil, fmt, bpb, swiz_kind, swiz_blk, w, h, max_slot):
    """Encode image to BC1/BC5/BC7, swizzle, and compress strictly <= max_slot with zero color posterization."""
    bw, bh = w // 4, h // 4
    base_arr = np.array(img_pil, np.uint8, copy=True)
    # Never flatten alpha==0 RGB on BC7 eye textures: alpha==0 is the visible sclera + veins,
    # NOT transparency! Only preserve exact alpha when light Gaussian blur is needed to fit slot.
    # Never bit-crush RGB channels (causes pink/yellow/green skin blotches!).
    # Instead use clean PCA BC1 + gentle flat-block threshold / light Gaussian smoothing if over RDS5 slot.
    attempts = [(0, 0.0), (4, 0.0), (7, 0.0), (10, 0.4), (14, 0.7), (18, 1.0), (24, 1.4)]
    for flat_thr, blur_r in attempts:
        if blur_r > 0.0:
            im_try = img_pil.filter(ImageFilter.GaussianBlur(radius=blur_r))
            arr = np.asarray(im_try, np.uint8).copy()
            if fmt == 'bc7' and base_arr.shape[2] == 4:
                arr[:, :, 3] = base_arr[:, :, 3]
        else:
            arr = base_arr
        bc = encode_bc(arr, fmt, flat_thr=flat_thr)
        sw = swizzle_gfx10(bc, bw, bh, bpb, swiz_kind, swiz_blk)
        comp = deflate.zlib_compress(sw, 12)
        if len(comp) <= max_slot:
            return comp, len(sw)
        if flat_thr == 0 and blur_r == 0.0:
            try:
                import zopfli.zlib
                zcomp = zopfli.zlib.compress(sw, numiterations=8)
                if len(zcomp) <= max_slot:
                    return zcomp, len(sw)
            except Exception:
                pass
    raise RuntimeError(f'Compressed {fmt} {w}x{h} texture ({len(comp)} B) exceeds RDS5 slot ({max_slot} B)')


def validate_game_dir(game_dir, character=None):
    g = Path(game_dir)
    needed = {g / 'packs.rpf'}
    if character in CHARACTER_PROFILES:
        for spec in CHARACTER_PROFILES[character]['ttpf_targets'].values():
            needed.add(g / spec['rel'])
    else:
        for prof in CHARACTER_PROFILES.values():
            for spec in prof['ttpf_targets'].values():
                needed.add(g / spec['rel'])
    missing = [str(p) for p in sorted(needed) if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing required GTA VI game files:\n' + '\n'.join(missing))
    return g


def backup_dir(game_dir):
    return Path(game_dir) / BACKUP_FOLDER


def has_backup(game_dir):
    return (backup_dir(game_dir) / 'manifest.json').is_file() or (backup_dir(game_dir) / ep.BACKUP_NAME).is_file()


def _read_ttpf_chunk_info(f, chunk_idx):
    f.seek(0x18 + chunk_idx * 8)
    lo, hi, lo_n, _ = struct.unpack('<4I', f.read(16))
    foff = (lo & 0x00FFFFFF) << 8
    fnxt = (lo_n & 0x00FFFFFF) << 8
    slot = fnxt - foff
    pad = (hi >> 20) & 0xFFF
    return foff, slot, pad, lo, hi


def _ensure_backup(game_dir, slices):
    """Create or extend an immutable stock slice backup before injection.
    Never overwrites any existing backup slice; safely appends newly tracked slices (e.g. skeleton s0, eyecaps, piercings).
    """
    bdir = backup_dir(game_dir)
    mpath = bdir / 'manifest.json'
    bdir.mkdir(parents=True, exist_ok=True)
    if mpath.is_file():
        manifest = json.loads(mpath.read_text('utf-8'))
    else:
        manifest = {'version': 1, 'slices': []}

    existing = {(s['rel'], s['off'], s['length']) for s in manifest['slices']}
    added = False
    for rel, off, length, tag in slices:
        if (rel, off, length) in existing:
            continue
        src = Path(game_dir) / rel
        with src.open('rb') as f:
            f.seek(off)
            raw = f.read(length)
        if len(raw) != length:
            raise IOError(f'Short read while backing up {rel} @ {off:#x}')
        idx = len(manifest['slices'])
        bin_name = f'slice_{idx:02d}_{tag}.bin'
        (bdir / bin_name).write_bytes(raw)
        manifest['slices'].append(dict(
            rel=rel, off=off, length=length, tag=tag, file=bin_name,
            sha256=hashlib.sha256(raw).hexdigest()
        ))
        existing.add((rel, off, length))
        added = True
    if added or not mpath.is_file():
        mpath.write_text(json.dumps(manifest, indent=2), 'utf-8')
    return manifest


def _read_stock_slice(game_dir, manifest, rel, off, length):
    bdir = backup_dir(game_dir)
    for s in manifest['slices']:
        if s['rel'] == rel and s['off'] == off and s['length'] == length:
            return (bdir / s['file']).read_bytes()
    with (Path(game_dir) / rel).open('rb') as f:
        f.seek(off)
        return f.read(length)


def _resize_clean(img, w, h):
    """Resize RGB or RGBA without premultiplied-alpha blackening of transparent sclera pixels."""
    if img.size == (w, h):
        return img
    if img.mode == 'RGBA':
        rgb = img.convert('RGB').resize((w, h), Image.Resampling.LANCZOS)
        a = img.getchannel('A').resize((w, h), Image.Resampling.LANCZOS)
        return Image.merge('RGBA', (*rgb.split(), a))
    return img.resize((w, h), Image.Resampling.LANCZOS)


def restore_backup(game_dir):
    """Restore tracked game slices and the original authored eye preset."""
    ep.require_game_closed()
    g = validate_game_dir(game_dir)
    bdir = backup_dir(g); mpath = bdir / 'manifest.json'
    manifest = json.loads(mpath.read_text('utf-8')) if mpath.is_file() else {'slices': []}
    if not mpath.is_file() and not (bdir / ep.BACKUP_NAME).is_file():
        raise FileNotFoundError(f'No Jasonifier backup found in {bdir}')
    patches=[]; eye_seen=False
    for item in manifest['slices']:
        raw=(bdir/item['file']).read_bytes()
        if len(raw)!=item['length'] or hashlib.sha256(raw).hexdigest()!=item['sha256']:
            raise RuntimeError(f"Backup integrity check failed for {item['file']}")
        if item['rel']=='data.rpf':
            if item['off']!=ep.BLOCK_OFFSET or len(raw)!=ep.SIZE or item['sha256']!=ep.STOCK_SHA:
                raise RuntimeError('Unknown data.rpf backup slice; refusing to restore')
            live, stock, _ = ep.read_state(g)
            if raw!=stock: raise RuntimeError('Eye preset backup mismatch')
            eye_seen=True
        patches.append((item['rel'],item['off'],raw))
    if not eye_seen and (bdir/ep.BACKUP_NAME).is_file():
        live,stock,_=ep.read_state(g)
        if live!=stock: patches.append(('data.rpf',ep.BLOCK_OFFSET,stock))
    _commit_eye_patches(g,patches)
    return len(patches)


def _eye_stock_bytes(game_dir, manifest, rel, off, length):
    """Require an intact backup for the eye path; never silently use live bytes."""
    for entry in manifest['slices']:
        if (entry['rel'],entry['off'],entry['length']) == (rel,off,length):
            raw=(backup_dir(game_dir)/entry['file']).read_bytes()
            if len(raw)!=length or hashlib.sha256(raw).hexdigest()!=entry['sha256']:
                raise RuntimeError('Eye backup integrity failure: '+entry['file'])
            return raw
    raise RuntimeError(f'Missing eye backup for {rel} at {off:#x}')


def _eye_unpack_slot(header, data):
    lo,hi=struct.unpack('<II',header)
    pad=(hi>>20)&0xfff
    if pad>=len(data): raise RuntimeError('Invalid RDS5 eye padding')
    stream=data[:len(data)-pad]
    obj=zlib.decompressobj()
    raw=obj.decompress(stream)+obj.flush()
    if not obj.eof or obj.unused_data or obj.unconsumed_tail:
        raise RuntimeError('Invalid eye zlib stream / 12-bit pad. Check stock backup.')
    return raw


def _eye_pack_slot(raw, slot, lo, hi, comp=None):
    if comp is None: comp=deflate.zlib_compress(raw,12)
    if len(comp)>slot: raise RuntimeError('Eye texture does not fit RDS5 slot')
    comp=_pad_zlib_to_slot(comp,slot)
    pad=slot-len(comp)
    if not 0<=pad<=4095: raise RuntimeError('RDS5 eye pad out of range')
    hdr=struct.pack('<II',lo,(hi&0x000fffff)|(pad<<20))
    data=comp+bytes(pad)
    if _eye_unpack_slot(hdr,data)!=raw: raise RuntimeError('Eye slot byte verification failed')
    return hdr,data


# Stock fingerprints from the verified original eye capture. Only used to
# migrate old Jasonifier eye texture edits; Jason colour injection is PSO-only.
_LEGACY_EYE_STOCK = [('data/ttdb/peds/ttdb_peds_1_3.ttpf', 3044, 70912, '107a0720fd480002', 'b38055a3d6caa1973c1988cd4767b89331204306420a38af111be79509a76203', '9bd3387377e413b885b346ecb710369094e2ce68725d035cf2eee0275f4622c1'), ('data/ttdb/peds/ttdb_peds_1_3.ttpf', 3043, 20736, 'bf790720f948f010', 'a20c57d5879d9cd6bfab99754d453a5029215f6f271ff595cb091b9d97ef6da1', '51f08c114a97f521f66c524ce7c2fe832229b573f1419f05bb6092b009506bd7'), ('data/ttdb/peds/ttdb_peds_1_3.ttpf', 3042, 6144, 'a7790720f848a002', 'd2b3ffac135894a0f35316d486f7ad17b8c8ca6541758dcc8ef37c25a76254eb', '674c8be1cfb6a2be9496e0677ceacd252698c451d0d5d9c0e388fd9187bbaf76'), ('data/ttdb/peds/ttdb_peds_1_3.ttpf', 3041, 3072, '9b7907a0f748000b', '285ef982ea245f851df5d7d1f2fb939e4b7fd3c4d6c01733d7eac000ef01df8d', '8b8210e398e0cae165824c50f2e37ecd5b590ac05b757ab3dbd45d9cc5626483'), ('data/ttdb/peds/peds_loose.ttpf', 7463, 11008, '45ad04203b39803e', 'a814d8f456a77a5235a760089ba2c8bea52eaeeac837a9e79fef9557305e5289', 'fd89a8793482ee291bb0732ae9737eb417d94b826c8d52ae2bdc8a713341741f'), ('data/ttdb/peds/peds_loose.ttpf', 7462, 4096, '35ad04a03939e00b', '75d3d76b4f18bae24607365d373d71c9d7d3577f811a97d097bc2fbe9d95ff2a', '1268a59d2609da7d74291abaf4a77e8a9a0d08c551b608e18f96b9e1c15e92e1')]


def _legacy_eye_restore_patches(g, manifest):
    patches = []
    for rel, ci, expected_slot, header_hex, slot_sha, raw_sha in _LEGACY_EYE_STOCK:
        hoff = 0x18 + ci * 8
        with (g / rel).open('rb') as f:
            off, slot, _, _, _ = _read_ttpf_chunk_info(f, ci)
            f.seek(hoff); h = f.read(8)
            f.seek(off); data = f.read(slot)
        stock_h = bytes.fromhex(header_hex)
        if slot != expected_slot or h[:4] != stock_h[:4] or len(data)!=slot:
            raise RuntimeError(f'Legacy eye texture {ci}: unexpected archive layout; no writes made')
        if h == stock_h and hashlib.sha256(data).hexdigest()==slot_sha:
            continue
        # Accept equivalent unmodified content even if it was recompressed.
        try:
            if hashlib.sha256(_eye_unpack_slot(h,data)).hexdigest()==raw_sha:
                continue
        except Exception:
            pass
        bh = _eye_stock_bytes(g,manifest,rel,hoff,8)
        bd = _eye_stock_bytes(g,manifest,rel,off,slot)
        if bh != stock_h or hashlib.sha256(bd).hexdigest()!=slot_sha:
            raise RuntimeError(f'Legacy eye texture {ci}: backup does not match verified stock; no writes made')
        if h!=bh: patches.append((rel,hoff,bh))
        if data!=bd: patches.append((rel,off,bd))
    return patches


def restore_eye_color(game_dir, character="jason"):
    """Restore only the selected character’s iris, retaining geometry/head edits."""
    g = Path(game_dir)
    if character=='lucia':
        ep.require_game_closed()
        mp=backup_dir(g)/'manifest.json'
        manifest=json.loads(mp.read_text('utf-8')) if mp.is_file() else {'slices':[]}
        patches,slices,expected,_=le.prepare(g,manifest,{'enabled':False},sys.modules[__name__],lambda msg:None)
        if slices and patches:raise RuntimeError('Incomplete Lucia eye backup')
        le.verify_before(g,expected)
        _commit_eye_patches(g,patches)
        return len(patches)
    if character!='jason':raise ValueError('Unknown character')
    live, stock, new = ep.prepare(g,'jason',{'enabled':False})
    if live == stock: return 0
    _commit_eye_patches(g,[('data.rpf',ep.BLOCK_OFFSET,stock)])
    ep.read_state(g)
    return 1


def _commit_eye_patches(game_dir, patches):
    """Rollback to pre-injection eye bytes on write/read-back failure."""
    previous=[]
    for rel,off,new in patches:
        with (game_dir/rel).open('rb') as f:
            f.seek(off);old=f.read(len(new))
        if len(old)!=len(new): raise IOError('Short eye archive read before write')
        previous.append((rel,off,old))
    try:
        for rel,off,new in patches:
            with (game_dir/rel).open('r+b') as f:
                f.seek(off)
                if f.write(new)!=len(new): raise IOError('Short archive write')
                f.flush();os.fsync(f.fileno())
        for rel,off,new in patches:
            with (game_dir/rel).open('rb') as f:
                f.seek(off)
                if f.read(len(new))!=new: raise IOError(f'Eye write verification failed at {rel}:{off:#x}')
    except BaseException:
        for rel,off,old in previous:
            with (game_dir/rel).open('r+b') as f:
                f.seek(off);f.write(old);f.flush();os.fsync(f.fileno())
        for rel,off,old in previous:
            with (game_dir/rel).open('rb') as f:
                f.seek(off)
                if f.read(len(old))!=old: raise RuntimeError('Archive rollback verification failed; do not launch the game')
        raise


def _save_eye_report(report, log):
    try:
        out=ROOT/'eye_debug';out.mkdir(exist_ok=True)
        (out/'last_injection.json').write_text(json.dumps(report,indent=2),'utf-8')
    except OSError as exc:
        log(f'Could not save eye diagnostics: {exc}')


def inject_project(project, game_dir, color_rgb, normal_rgb,
                   inject_meshes=True, inject_head_tex=True, inject_eye_tex=True,
                   log=None):
    """Inject fitted Head + Eyes meshes (all LODs) and Head/Eye textures into GTA VI with automatic backups."""
    char = getattr(project, 'character', 'jason')
    profile = CHARACTER_PROFILES.get(char, CHARACTER_PROFILES['jason'])
    packs_entries = profile['packs_entries']
    ttpf_targets = profile['ttpf_targets']
    b_pref = profile['backup_prefix']
    s0_offset = profile['s0_gltf_offset']
    char_label = profile['label']

    ep.require_game_closed()
    g = validate_game_dir(game_dir, character=char)
    if log is None:
        log = lambda msg: None

    # 1. Gather all exact byte slices we will touch so we can create an atomic stock backup first
    slices = []
    if inject_meshes:
        for key, spec in packs_entries.items():
            slices.append(('packs.rpf', spec['s1_off'], spec['s1_csize'], f'{b_pref}packs_{key}'))
    ttpf_infos = {}
    tex_keys = []
    if inject_head_tex:
        tex_keys += ['head_diffuse', 'head_normal']
    for tkey in tex_keys:
        spec = ttpf_targets[tkey]
        tpath = g / spec['rel']
        with tpath.open('rb') as f:
            # Verify hash exists in ETPF header before trusting chunk offsets
            if spec.get('hash64'):
                f.seek(0)
                hdr_check = f.read(0x200000)
                if struct.pack('<Q', spec['hash64']) not in hdr_check:
                    raise RuntimeError(f"Texture hash {spec['hash64']:#018x} not found in {spec['rel']}")
            for mi, (ci, w, h) in enumerate(spec['mips']):
                foff, slot, pad, lo, hi = _read_ttpf_chunk_info(f, ci)
                ttpf_infos[(tkey, mi)] = (foff, slot, pad, lo, hi, ci, w, h)
                slices.append((spec['rel'], 0x18 + ci * 8, 8, f'{b_pref}{tkey}_m{mi}_hdr'))
                slices.append((spec['rel'], foff, slot, f'{b_pref}{tkey}_m{mi}_data'))
            if 'tail_mip' in spec:
                ci, tail_levels = spec['tail_mip']
                foff, slot, pad, lo, hi = _read_ttpf_chunk_info(f, ci)
                ttpf_infos[(tkey, 'tail')] = (foff, slot, pad, lo, hi, ci, tail_levels)
                slices.append((spec['rel'], 0x18 + ci * 8, 8, f'{b_pref}{tkey}_tail_hdr'))
                slices.append((spec['rel'], foff, slot, f'{b_pref}{tkey}_tail_data'))

    # Prepare all eye writes before any mesh/head writes; no live recoloring.
    eye_patches=[]; eye_report=None; legacy_count=0; eye_slices=[]; eye_expected=[]
    if inject_eye_tex:
        cfg=project.cfg.get('eye_color') or {}
        eye_report={'character':char,'settings':cfg,'method':'authored_hsv_pso' if char=='jason' else 'lucia_diffuse_bc7','status':'preflight'}
        try:
            mp=backup_dir(g)/'manifest.json'
            existing=json.loads(mp.read_text('utf-8')) if mp.is_file() else {'version':1,'slices':[]}
            if char=='jason':
                log('Preparing authored iris preset in data.rpf…')
                live,stock,new=ep.prepare(g,char,cfg)
                legacy=_legacy_eye_restore_patches(g,existing)
                legacy_count=len(legacy)
                eye_patches.extend(legacy)
                if live!=new: eye_patches.append(('data.rpf',ep.BLOCK_OFFSET,new))
                eye_report.update(preset=116,legacy_slices=legacy_count,before_sha256=ep.sha(live),after_sha256=ep.sha(new))
            elif char=='lucia':
                log('Preparing Lucia iris-only BC7 diffuse edits…')
                eye_patches,eye_slices,eye_expected,mips=le.prepare(g,existing,cfg,sys.modules[__name__],log)
                eye_report.update(chunks=mips)
            else:raise ValueError('Unknown eye injection character')
            eye_report.update(status='prepared_not_written')
        except Exception as exc:
            eye_report.update(status='preflight_failed',error=str(exc));raise
        finally:
            _save_eye_report(eye_report,log)
    # Keep stock mesh/texture backups independent of the new eye library.
    all_slices=[]
    if inject_meshes:
        for key,spec in packs_entries.items():
            if 's0_off' in spec:
                all_slices.append(('packs.rpf',spec['s0_off'],spec['s0_csize'],f'{b_pref}packs_{key}_s0'))
            all_slices.append(('packs.rpf',spec['s1_off'],spec['s1_csize'],f'{b_pref}packs_{key}'))
    all_slices.extend(s for s in slices if s[0]!='packs.rpf')
    log(f'Checking / creating stock backup in Jasonifier_Backup ({char_label})…')
    if inject_eye_tex and char=='lucia': le.verify_before(g,eye_expected)
    manifest=_ensure_backup(g,all_slices+eye_slices)
    if inject_eye_tex and char=='jason': ep.register_backup(g,manifest,stock)
    summary=[]

    # 2. Patch Head, Eyes, Eyecaps, Teeth & 43-bone Facial Rig in packs.rpf
    if inject_meshes:
        log(f'Patching {char_label} {profile["mesh_desc"]}…')
        base_tree = cKDTree(project.base.p)
        head_delta = (project.fit - project.base.p).astype(np.float64)

        eg = GLB(project.resolve('eyes'))
        world, _ = skeleton(eg)
        centers = {s: next(world[i][:3, 3] for i, n in enumerate(eg.doc['nodes']) if n.get('name') == f'FB_{s}_Eyeball_Roll') for s in ['L', 'R']}
        eye_shifts_pre, eye_shifts, eye_scales = project.compute_eye_transform(centers, base_tree=base_tree)

        def _warp_by_head(pts):
            ds, ix = base_tree.query(pts, k=4)
            w = 1.0 / np.maximum(ds, 1e-4)
            w /= w.sum(axis=1, keepdims=True)
            disp = (head_delta[ix] * w[:, :, None]).sum(axis=1)
            return (pts + disp).astype(F32), ix, w

        def _warp_by_eyes(pts):
            out, _ = project.transform_eye_points(pts, centers, eye_shifts_pre, eye_scales)
            return out

        rpf_path = g / 'packs.rpf'
        with rpf_path.open('r+b') as f:
            for key, spec in packs_entries.items():
                # Patch 43-bone facial retargeting & eyeball skeleton (s0) if present
                if 's0_off' in spec:
                    orig_s0_comp = _read_stock_slice(g, manifest, 'packs.rpf', spec['s0_off'], spec['s0_csize'])
                    orig_s0 = zlib.decompress(orig_s0_comp)
                    if len(orig_s0) != spec['s0_usize']:
                        raise RuntimeError(f"{key} s0: unexpected size {len(orig_s0)} != {spec['s0_usize']}")
                    new_s0_comp, qstep = patch_eyes_skeleton_s0(orig_s0, base_tree, head_delta, eye_shifts, spec['s0_csize'], s0_offset=s0_offset)
                    padded_s0 = new_s0_comp + b'\x00' * (spec['s0_csize'] - len(new_s0_comp))
                    if len(zlib.decompress(padded_s0)) != spec['s0_usize']:
                        raise RuntimeError(f'{key} s0: round-trip zlib verification failed!')
                    f.seek(spec['s0_off'])
                    f.write(padded_s0)
                    summary.append(f"{key}_rig: {len(new_s0_comp)}/{spec['s0_csize']} B (43 bones, q={qstep:g})")

                orig_comp = _read_stock_slice(g, manifest, 'packs.rpf', spec['s1_off'], spec['s1_csize'])
                orig_s1 = zlib.decompress(orig_comp)
                if len(orig_s1) != spec['s1_usize']:
                    raise RuntimeError(f"{key}: unexpected uncompressed size {len(orig_s1)} != {spec['s1_usize']}")

                kind = spec['kind']
                if kind == 'head':
                    if key == 'head_lod0':
                        new_pos = project.fit
                        new_norm = project.fit_n
                    else:
                        lod_base = decode_mesh_blob_positions_gltf(orig_s1, spec['vcount'])
                        new_pos, ix, w = _warp_by_head(lod_base)
                        nn = (project.fit_n[ix] * w[:, :, None]).sum(axis=1)
                        new_norm = (nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-8)).astype(F32)
                    new_comp, dropped = pack_mesh_blob_stream(
                        orig_s1, new_pos, spec['s1_csize'],
                        normals_gltf=new_norm, sec2_off=spec.get('sec2_off')
                    )
                elif kind in ('eyes', 'eyecap'):
                    lod_pts = decode_mesh_blob_positions_gltf(orig_s1, spec['vcount'])
                    new_pos = _warp_by_eyes(lod_pts)
                    new_comp, dropped = pack_mesh_blob_stream(orig_s1, new_pos, spec['s1_csize'])
                elif kind == 'piercing':
                    blob_specs = spec.get('blobs') or [(0, spec['vcount'])]
                    # Rigidly shift each piercing blob by the mean head displacement at its attachment
                    # points: preserves exact ring/stud geometry AND keeps sec0 bit-identical so drop=0b.
                    s_rigid = bytearray(orig_s1)
                    packed_blobs = []
                    for boff, vc in blob_specs:
                        p_base = decode_mesh_blob_positions_gltf(orig_s1, vc, blob_off=boff)
                        p_warped, _, _ = _warp_by_head(p_base)
                        shift_g = (p_warped - p_base).mean(axis=0).astype(np.float64)
                        packed_blobs.append((boff, (p_base + shift_g).astype(F32), None, None))
                        # glTF Y-up (x, y, z) -> RAGE Z-up (x, -z, y)
                        d_rage = (shift_g[0], -shift_g[2], shift_g[1])
                        u108 = struct.unpack_from('<I', s_rigid, boff + 108)[0]
                        b0, b1, b2 = struct.unpack_from('<3f', s_rigid, boff + 96)
                        if u108 == 0:
                            b_new = (b0 + d_rage[2], b1 + d_rage[1], b2 + d_rage[0])
                        elif u108 == 1:
                            b_new = (b0 + d_rage[2], b1 + d_rage[0], b2 + d_rage[1])
                        else:
                            b_new = (b0 + d_rage[0], b1 + d_rage[1], b2 + d_rage[2])
                        struct.pack_into('<3f', s_rigid, boff + 96, *np.asarray(b_new, np.float32))
                    rigid_comp = deflate.zlib_compress(bytes(s_rigid), 12)
                    if len(rigid_comp) <= spec['s1_csize']:
                        new_comp, dropped = rigid_comp, 0
                    else:
                        new_comp, dropped = pack_mesh_blob_stream(orig_s1, None, spec['s1_csize'], blobs=packed_blobs)
                elif kind == 'teeth':
                    lod_pts = decode_mesh_blob_positions_gltf(orig_s1, spec['vcount']).astype(np.float64)
                    new_pos = project.transform_teeth_points(lod_pts, base_tree=base_tree)
                    new_comp, dropped = pack_mesh_blob_stream(orig_s1, new_pos, spec['s1_csize'])
                elif kind == 'head_delta':
                    p_canon = np.load(ROOT / spec['pos_map']).astype(np.float64)
                    d_stock = decode_head_delta_gltf(orig_s1, spec['vcount'])
                    # Smooth any extreme single-vertex displacement spikes on head_delta before packing
                    disp_rep = head_delta[project.representative].copy()
                    for _ in range(2):
                        avg_d = project.neighbors @ disp_rep
                        r_d = np.linalg.norm(disp_rep - avg_d, axis=1)
                        sp = r_d > 0.0025
                        if not sp.any():
                            break
                        disp_rep[sp] = avg_d[sp]
                    clean_hd = disp_rep[project.weld]
                    ds_c, ix_c = base_tree.query(p_canon, k=4)
                    w_c = 1.0 / np.maximum(ds_c, 1e-4)
                    w_c /= w_c.sum(axis=1, keepdims=True)
                    d_warp = (clean_hd[ix_c] * w_c[:, :, None]).sum(axis=1)
                    # Final spatial outlier guard directly on canonical head_delta vertices (kills any scalp/brow micro-spikes)
                    canon_tree = cKDTree(p_canon)
                    _, c_ii = canon_tree.query(p_canon, k=7)
                    eye_pole_mask = np.zeros(len(p_canon), bool)
                    if getattr(project, 'eye_sockets', None):
                        for sock in project.eye_sockets.values():
                            eye_pole_mask |= (np.linalg.norm(p_canon - sock['center'], axis=1) < 0.008)
                    for _ in range(2):
                        neigh_avg = d_warp[c_ii[:, 1:]].mean(axis=1)
                        c_jump = np.linalg.norm(d_warp - neigh_avg, axis=1)
                        c_bad = (c_jump > 0.0018) & (~eye_pole_mask)
                        if not c_bad.any():
                            break
                        d_warp[c_bad] = neigh_avg[c_bad]
                    d_new = d_stock + d_warp
                    new_comp, dropped = pack_head_delta_stream(orig_s1, d_new, spec['s1_csize'])
                else:
                    raise ValueError(f'Unknown PACKS_ENTRIES kind: {kind}')

                padded = new_comp + b'\x00' * (spec['s1_csize'] - len(new_comp))
                if len(zlib.decompress(padded)) != spec['s1_usize']:
                    raise RuntimeError(f'{key}: round-trip zlib verification failed!')
                f.seek(spec['s1_off'])
                f.write(padded)
                summary.append(f"{key}: {len(new_comp)}/{spec['s1_csize']} B (drop={dropped}b)")

    # 3. Patch Head & Eye textures in ttdb_peds_1_3.ttpf and ttdb_peds_2_3.ttpf
    tex_images = {}
    if inject_head_tex:
        tex_images['head_diffuse'] = Image.fromarray(np.ascontiguousarray(color_rgb, np.uint8), mode='RGB')
        tex_images['head_normal'] = Image.fromarray(np.ascontiguousarray(normal_rgb, np.uint8), mode='RGB')
    # Eye resources have already been prepared separately using their native mips.
    for tkey in (k for k in tex_keys if not k.startswith('eye_')):
        spec = ttpf_targets[tkey]
        tpath = g / spec['rel']
        base_img = tex_images[tkey]
        log(f"Encoding & patching {tkey} ({spec['fmt'].upper()}) in {Path(spec['rel']).name}…")
        with tpath.open('r+b') as f:
            for mi, (ci, w, h) in enumerate(spec['mips']):
                foff, slot, orig_pad, lo, hi, _, _, _ = ttpf_infos[(tkey, mi)]
                im_mip = _resize_clean(base_img, w, h)
                comp, dec_len = _compress_ttpf_mip(im_mip, spec['fmt'], spec['bpb'], spec['swiz_kind'], spec['swiz_blk'], w, h, slot)
                comp = _pad_zlib_to_slot(comp, slot)
                # RDS5 chunk header stores exact 12-bit unused trailer count in hi[31:20]
                pad_bytes = slot - len(comp)
                if pad_bytes > 4095:
                    pad_bytes = 4095
                padded = comp + b'\x00' * (slot - len(comp))
                if len(zlib.decompress(padded[:slot - pad_bytes])) != dec_len:
                    raise RuntimeError(f'{tkey} mip {mi}: round-trip zlib verification failed!')
                new_hi = (hi & 0x000FFFFF) | ((pad_bytes & 0xFFF) << 20)
                f.seek(0x18 + ci * 8)
                f.write(struct.pack('<II', lo, new_hi))
                f.seek(foff)
                f.write(padded)
            if (tkey, 'tail') in ttpf_infos:
                foff, slot, orig_pad, lo, hi, ci, tail_levels = ttpf_infos[(tkey, 'tail')]
                orig_tail_raw = _read_stock_slice(g, manifest, spec['rel'], foff, slot)
                orig_dec = bytearray(zlib.decompress(orig_tail_raw))
                for flat_thr, blur_r in ((0, 0.0), (4, 0.0), (8, 0.0), (14, 0.0), (22, 0.0), (34, 0.4), (48, 0.8), (64, 1.2)):
                    buf_try = bytearray(orig_dec)
                    for tw, th, tblk, toff in tail_levels:
                        im_t = _resize_clean(base_img, tw, th)
                        if blur_r > 0.0:
                            im_t = im_t.filter(ImageFilter.GaussianBlur(radius=blur_r))
                        arr_t = np.array(im_t, np.uint8, copy=True)
                        if spec['fmt'] == 'bc7' and blur_r > 0.0 and arr_t.shape[2] == 4:
                            arr_t[:, :, 3] = np.asarray(_resize_clean(base_img, tw, th), np.uint8)[:, :, 3]
                        bc = encode_bc(arr_t, spec['fmt'], flat_thr=flat_thr)
                        if tblk >= 8:
                            sw = swizzle_gfx10(bc, max(1, tw // 4), max(1, th // 4), spec['bpb'], spec['swiz_kind'], tblk)
                        else:
                            sw = bc
                        if toff + len(sw) <= len(buf_try):
                            buf_try[toff:toff + len(sw)] = sw
                    comp = deflate.zlib_compress(bytes(buf_try), 12)
                    if len(comp) <= slot:
                        break
                if len(comp) > slot:
                    raise RuntimeError(f'{tkey} tail mip ({len(comp)} B) exceeds RDS5 slot ({slot} B)')
                comp = _pad_zlib_to_slot(comp, slot)
                pad_bytes = slot - len(comp)
                if pad_bytes > 4095:
                    pad_bytes = 4095
                padded = comp + b'\x00' * (slot - len(comp))
                if len(zlib.decompress(padded[:slot - pad_bytes])) != len(orig_dec):
                    raise RuntimeError(f'{tkey} tail mip: round-trip zlib verification failed!')
                new_hi = (hi & 0x000FFFFF) | ((pad_bytes & 0xFFF) << 20)
                f.seek(0x18 + ci * 8)
                f.write(struct.pack('<II', lo, new_hi))
                f.seek(foff)
                f.write(padded)
            summary.append(f"{tkey} ({spec['fmt'].upper()}): {len(spec['mips']) + (1 if (tkey, 'tail') in ttpf_infos else 0)} mips patched")

    if inject_eye_tex:
        try:
            ep.require_game_closed()
            if char=='jason':
                if ep.read_state(g)[0]!=live:
                    raise RuntimeError('Eye preset changed during injection; refusing to overwrite')
            else:le.verify_before(g,eye_expected)
            if eye_patches: _commit_eye_patches(g,eye_patches)
            if char=='jason':
                if ep.read_state(g)[0]!=new: raise RuntimeError('Eye preset readback mismatch')
                summary.append('Jason iris preset 116: '+('custom HSV applied' if cfg.get('enabled',False) else 'stock restored')+' (data.rpf verified)')
                if legacy_count: summary.append(f'Legacy eye textures restored from verified stock ({legacy_count} slices)')
            else:
                summary.append('Lucia iris diffuse: '+('custom RGB applied' if cfg.get('enabled',False) else 'stock restored')+' (4 chunks / 8 mips verified)')
            eye_report['status']='written_and_verified'
        except Exception as exc:
            eye_report.update(status='write_failed',error=str(exc));raise
        finally:
            _save_eye_report(eye_report,log)
    log('Injection complete!')
    return summary
