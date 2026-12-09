import math
import numpy as np
from scipy.spatial.transform import Rotation

from mesh import camera, F32

AXIS_COLORS = {
    'x': '#ff5263',
    'y': '#46d96a',
    'z': '#3da1ff',
    'free': '#ffd166',
}
AXIS_DIM = {
    'x': '#7a2b34',
    'y': '#256638',
    'z': '#214e7a',
    'free': '#806933',
}
AXIS_VECS = {
    'x': np.array([1.0, 0.0, 0.0], dtype=np.float64),
    'y': np.array([0.0, 1.0, 0.0], dtype=np.float64),
    'z': np.array([0.0, 0.0, 1.0], dtype=np.float64),
}


def _project(pts, w, h, angles, zoom, bounds, pan, fx, fy):
    q, rot = camera(np.asarray(pts, dtype=F32), w, h, angles, zoom, bounds, pan)
    out = q.astype(np.float64)
    out[:, 0] /= fx
    out[:, 1] /= fy
    return out, rot


def _dist_seg(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def build_gizmo(pivot, radius, mode, w, h, angles, zoom, bounds, pan, fx, fy):
    pivot = np.asarray(pivot, dtype=np.float64)
    geom = {'mode': mode, 'pivot': pivot, 'radius': radius}

    if mode in ('move', 'scale'):
        scale_len = radius * (0.95 if mode == 'move' else 0.85)
        pts = np.vstack([pivot] + [pivot + AXIS_VECS[a] * scale_len for a in ('x', 'y', 'z')])
        proj, rot = _project(pts, w, h, angles, zoom, bounds, pan, fx, fy)
        geom['center'] = proj[0]
        geom['rot'] = rot
        geom['axes'] = {a: proj[idx + 1] for idx, a in enumerate(('x', 'y', 'z'))}
    else:
        # Rotate: 3 gimbal rings (48 segments each)
        nseg = 48
        ts = np.linspace(0.0, 2.0 * np.pi, nseg + 1)
        ct, st = np.cos(ts), np.sin(ts)
        r = radius * 0.90
        ring_pts = {
            'x': pivot + np.column_stack([np.zeros_like(ts), ct * r, st * r]),
            'y': pivot + np.column_stack([ct * r, np.zeros_like(ts), st * r]),
            'z': pivot + np.column_stack([ct * r, st * r, np.zeros_like(ts)]),
        }
        all_pts = np.vstack([pivot[None, :], ring_pts['x'], ring_pts['y'], ring_pts['z']])
        proj, rot = _project(all_pts, w, h, angles, zoom, bounds, pan, fx, fy)
        geom['center'] = proj[0]
        geom['rot'] = rot
        s = nseg + 1
        geom['rings'] = {
            'x': proj[1:1 + s],
            'y': proj[1 + s:1 + 2 * s],
            'z': proj[1 + 2 * s:1 + 3 * s],
        }
    return geom


def hit_test(geom, mx, my):
    if geom is None:
        return None
    cx, cy = geom['center'][0], geom['center'][1]
    mode = geom['mode']

    if mode == 'move':
        if math.hypot(mx - cx, my - cy) <= 13:
            return 'free'
        best, best_d = None, 13.0
        for a, tip in geom['axes'].items():
            d = _dist_seg(mx, my, cx, cy, tip[0], tip[1])
            if d < best_d:
                best, best_d = a, d
        return best

    if mode == 'scale':
        if math.hypot(mx - cx, my - cy) <= 17:
            return 'free'
        best, best_d = None, 14.0
        for a, tip in geom['axes'].items():
            d = min(_dist_seg(mx, my, cx, cy, tip[0], tip[1]), math.hypot(mx - tip[0], my - tip[1]))
            if d < best_d:
                best, best_d = a, d
        return best

    # Rotate rings
    best, best_d = None, 11.0
    cz = geom['center'][2]
    for a, pts in geom['rings'].items():
        for k in range(len(pts) - 1):
            p0, p1 = pts[k], pts[k + 1]
            # Prefer front half, but still allow picking near silhouette
            d = _dist_seg(mx, my, p0[0], p0[1], p1[0], p1[1])
            if 0.5 * (p0[2] + p1[2]) < cz - 0.015:
                d += 4.0
            if d < best_d:
                best, best_d = a, d
    return best


def draw_gizmo(cv, geom, hover_axis=None, active_axis=None, readout=None):
    cv.delete('gizmo')
    if geom is None:
        return
    cx, cy, cz = geom['center']
    mode = geom['mode']
    hi = active_axis or hover_axis

    if mode in ('move', 'scale'):
        # Sort axes back-to-front by tip Z
        order = sorted(geom['axes'].items(), key=lambda kv: kv[1][2])
        for a, tip in order:
            tx, ty = tip[0], tip[1]
            selected = (hi == a)
            col = '#ffffff' if selected else AXIS_COLORS[a]
            w_line = 3.5 if selected else 2.5
            # Dark shadow for readability
            cv.create_line(cx, cy, tx, ty, fill='#0d1014', width=w_line + 2, capstyle='round', tags='gizmo')
            cv.create_line(cx, cy, tx, ty, fill=col, width=w_line, capstyle='round', tags='gizmo')

            dx, dy = tx - cx, ty - cy
            length = math.hypot(dx, dy)
            if length > 6:
                ux, uy = dx / length, dy / length
                if mode == 'move':
                    # Crisp arrowhead triangle
                    px, py = -uy, ux
                    hl, hw = (13.0, 5.5) if selected else (11.0, 4.5)
                    bx, by = tx - ux * hl, ty - uy * hl
                    cv.create_polygon(
                        tx, ty,
                        bx + px * hw, by + py * hw,
                        bx - px * hw, by - py * hw,
                        fill=col, outline='#0d1014', width=1, tags='gizmo'
                    )
                else:
                    # Crisp cube handle
                    r = 6.0 if selected else 4.8
                    cv.create_rectangle(tx - r, ty - r, tx + r, ty + r, fill=col, outline='#0d1014', width=1.5, tags='gizmo')
                # Axis label
                lx, ly = tx + ux * 13, ty + uy * 13
                cv.create_text(lx + 1, ly + 1, text=a.upper(), fill='#0d1014', font=('Segoe UI', 9, 'bold'), tags='gizmo')
                cv.create_text(lx, ly, text=a.upper(), fill=col, font=('Segoe UI', 9, 'bold'), tags='gizmo')

        # Center handle
        sel_free = (hi == 'free')
        col = '#ffffff' if sel_free else AXIS_COLORS['free']
        if mode == 'move':
            r = 8 if sel_free else 6.5
            cv.create_oval(cx - r, cy - r, cx + r, cy + r, fill='#1b2028', outline=col, width=2.5, tags='gizmo')
        else:
            r = 14 if sel_free else 12
            cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline='#0d1014', width=4, tags='gizmo')
            cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline=col, width=2.2, tags='gizmo')
            cv.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill=col, outline='', tags='gizmo')
    else:
        # Rotate gimbal rings: draw back-half segments first, then front-half segments
        back_segs = []
        front_segs = []
        for a, pts in geom['rings'].items():
            selected = (hi == a)
            for k in range(len(pts) - 1):
                p0, p1 = pts[k], pts[k + 1]
                zmid = 0.5 * (p0[2] + p1[2])
                seg = (zmid, a, selected, p0[0], p0[1], p1[0], p1[1])
                if zmid < cz - 0.002:
                    back_segs.append(seg)
                else:
                    front_segs.append(seg)
        for _, a, sel, x0, y0, x1, y1 in back_segs:
            col = '#b8c4cf' if sel else AXIS_DIM[a]
            cv.create_line(x0, y0, x1, y1, fill=col, width=2.0 if sel else 1.5, dash=(3, 3), tags='gizmo')
        front_segs.sort(key=lambda s: s[0])
        for _, a, sel, x0, y0, x1, y1 in front_segs:
            col = '#ffffff' if sel else AXIS_COLORS[a]
            w_line = 3.5 if sel else 2.5
            cv.create_line(x0, y0, x1, y1, fill='#0d1014', width=w_line + 1.5, capstyle='round', tags='gizmo')
            cv.create_line(x0, y0, x1, y1, fill=col, width=w_line, capstyle='round', tags='gizmo')
        # Center pivot dot
        cv.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill='#ffd166', outline='#0d1014', width=1.5, tags='gizmo')

    if readout:
        rx, ry, txt = readout
        cv.create_text(rx + 15, ry - 11, text=txt, fill='#0d1014', font=('Segoe UI', 9, 'bold'), anchor='sw', tags='gizmo')
        cv.create_text(rx + 14, ry - 12, text=txt, fill='#ffffff', font=('Segoe UI', 9, 'bold'), anchor='sw', tags='gizmo')


def apply_drag(start_spec, c_local, pivot, geom, axis, start_xy, cur_xy, w, h, zoom, bounds, fx, fy, shift=False):
    """Compute updated PSR spec from a gizmo drag, pivoting cleanly around `pivot`."""
    pos0 = np.array(start_spec['position'], dtype=np.float64)
    rot0 = np.array(start_spec['rotation'], dtype=np.float64)
    scl0 = np.array(start_spec['scale'], dtype=np.float64)
    c_local = np.asarray(c_local, dtype=np.float64)
    pivot = np.asarray(pivot, dtype=np.float64)
    R0 = Rotation.from_euler('xyz', rot0, degrees=True).as_matrix()

    dx = cur_xy[0] - start_xy[0]
    dy = cur_xy[1] - start_xy[1]
    mode = geom['mode']
    rot_cam = geom['rot'].astype(np.float64)
    lo, hi = bounds
    screen_scale = min(w, h) * 0.90 / max(hi - lo) * zoom

    if mode == 'move':
        if axis == 'free':
            # Convert canvas pixels -> world units in camera screen plane
            wx = (dx * fx) / screen_scale
            wy = -(dy * fy) / screen_scale
            world_delta = rot_cam[0] * wx + rot_cam[1] * wy
            new_pos = pos0 + world_delta
            mm = np.linalg.norm(world_delta) * 1000.0
            label = f'Move: {mm:.1f} mm'
        else:
            cx, cy = geom['center'][0], geom['center'][1]
            tip = geom['axes'][axis]
            vx, vy = tip[0] - cx, tip[1] - cy
            vlen2 = vx * vx + vy * vy
            if vlen2 < 4.0:
                t = 0.0
            else:
                t = ((dx * vx + dy * vy) / vlen2) * (geom['radius'] * 0.95)
            new_pos = pos0 + AXIS_VECS[axis] * t
            label = f'Move {axis.upper()}: {t * 1000.0:+.1f} mm'
        return dict(position=new_pos.tolist(), rotation=rot0.tolist(), scale=scl0.tolist()), label

    if mode == 'rotate':
        cx, cy = geom['center'][0], geom['center'][1]
        a0 = math.atan2(start_xy[1] - cy, start_xy[0] - cx)
        a1 = math.atan2(cur_xy[1] - cy, cur_xy[0] - cx)
        da = a1 - a0
        # Normalize to [-pi, pi]
        while da > math.pi: da -= 2.0 * math.pi
        while da < -math.pi: da += 2.0 * math.pi
        # Match visual rotation direction to camera view direction (note screen Y is down)
        cam_z = rot_cam[2]
        sign = -1.0 if float(np.dot(AXIS_VECS[axis], cam_z)) >= 0.0 else 1.0
        angle_rad = da * sign
        if shift:
            # Snap to 5-degree increments when holding Shift
            deg = round(math.degrees(angle_rad) / 5.0) * 5.0
            angle_rad = math.radians(deg)
        else:
            deg = math.degrees(angle_rad)
        R_delta = Rotation.from_rotvec(AXIS_VECS[axis] * angle_rad).as_matrix()
        R_new = R_delta @ R0
        rot_new = Rotation.from_matrix(R_new).as_euler('xyz', degrees=True)
        # Keep head center fixed in world space
        new_pos = pivot - (c_local * scl0) @ R_new.T
        label = f'Rotate {axis.upper()}: {deg:+.1f}°'
        return dict(position=new_pos.tolist(), rotation=rot_new.tolist(), scale=scl0.tolist()), label

    # Scale mode
    if axis == 'free' or shift:
        factor = float(np.clip(math.exp((dx - dy) * 0.0055), 0.15, 6.0))
        scl_new = scl0 * factor
        label = f'Scale: {factor:.2f}×'
    else:
        cx, cy = geom['center'][0], geom['center'][1]
        tip = geom['axes'][axis]
        vx, vy = tip[0] - cx, tip[1] - cy
        vlen2 = max(vx * vx + vy * vy, 16.0)
        t = (dx * vx + dy * vy) / vlen2
        factor = float(np.clip(math.exp(t * 0.8), 0.15, 6.0))
        scl_new = scl0.copy()
        idx = {'x': 0, 'y': 1, 'z': 2}[axis]
        scl_new[idx] *= factor
        label = f'Scale {axis.upper()}: {factor:.2f}×'
    new_pos = pivot - (c_local * scl_new) @ R0.T
    return dict(position=new_pos.tolist(), rotation=rot0.tolist(), scale=scl_new.tolist()), label
