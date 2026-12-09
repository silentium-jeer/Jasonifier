#include <algorithm>
#include <cmath>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline void sample_bilinear(const uint8_t* img, int w, int h, float u, float v,
                            float& r, float& g, float& b) {
    u -= std::floor(u);
    v -= std::floor(v);
    float fx = u * (float)w - 0.5f;
    float fy = v * (float)h - 0.5f;
    int x0 = (int)std::floor(fx);
    int y0 = (int)std::floor(fy);
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    if (x0 < 0) x0 += w; else if (x0 >= w) x0 -= w;
    if (x1 < 0) x1 += w; else if (x1 >= w) x1 -= w;
    if (y0 < 0) y0 += h; else if (y0 >= h) y0 -= h;
    if (y1 < 0) y1 += h; else if (y1 >= h) y1 -= h;

    const uint8_t* p00 = img + 3 * (y0 * w + x0);
    const uint8_t* p10 = img + 3 * (y0 * w + x1);
    const uint8_t* p01 = img + 3 * (y1 * w + x0);
    const uint8_t* p11 = img + 3 * (y1 * w + x1);

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    r = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
    g = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
    b = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];
}

inline uint8_t clamp_u8(float x) {
    if (x <= 0.0f) return 0;
    if (x >= 255.0f) return 255;
    return (uint8_t)(x + 0.5f);
}

inline void raster_strip(const float* xyz, const int32_t* tri, int nt,
                         int width, int y_min, int y_max,
                         float* depth, int32_t* face, float* bary,
                         int cull_backface) {
    const float fw1 = (float)(width - 1);
    const float fy0 = (float)y_min;
    const float fy1 = (float)y_max;

    for (int t = 0; t < nt; ++t) {
        const int32_t i0 = tri[3 * t];
        const int32_t i1 = tri[3 * t + 1];
        const int32_t i2 = tri[3 * t + 2];
        const float* a = xyz + 3 * i0;
        const float* b = xyz + 3 * i1;
        const float* c = xyz + 3 * i2;

        const float ay = a[1], by = b[1], cy = c[1];
        const float min_y = std::min(ay, std::min(by, cy));
        if (min_y > fy1) continue;
        const float max_y = std::max(ay, std::max(by, cy));
        if (max_y < fy0) continue;

        const float ax = a[0], bx = b[0], cx = c[0];
        const float min_x = std::min(ax, std::min(bx, cx));
        if (min_x > fw1) continue;
        const float max_x = std::max(ax, std::max(bx, cx));
        if (max_x < 0.0f) continue;

        const float dy_bc = by - cy;
        const float dx_cb = cx - bx;
        const float den = dy_bc * (ax - cx) + dx_cb * (ay - cy);
        if (cull_backface > 0) {
            if (den >= -1e-8f) continue;
        } else if (cull_backface < 0) {
            if (den <= 1e-8f) continue;
        } else {
            if (std::fabs(den) < 1e-8f) continue;
        }

        const int x0 = std::max(0, (int)std::ceil(min_x));
        const int x1 = std::min(width - 1, (int)std::floor(max_x));
        if (x0 > x1) continue;
        const int y0 = std::max(y_min, (int)std::ceil(min_y));
        const int y1 = std::min(y_max, (int)std::floor(max_y));
        if (y0 > y1) continue;

        const float inv_den = 1.0f / den;
        const float du_dx = dy_bc * inv_den;
        const float du_dy = dx_cb * inv_den;
        const float dv_dx = (cy - ay) * inv_den;
        const float dv_dy = (ax - cx) * inv_den;

        const float az = a[2], bz = b[2], cz = c[2];
        const float dz_du = az - cz;
        const float dz_dv = bz - cz;
        const float dz_dx = du_dx * dz_du + dv_dx * dz_dv;

        const float start_dx = (float)x0 - cx;
        float u_row = (dy_bc * start_dx + dx_cb * ((float)y0 - cy)) * inv_den;
        float v_row = ((cy - ay) * start_dx + (ax - cx) * ((float)y0 - cy)) * inv_den;
        float z_row = cz + u_row * dz_du + v_row * dz_dv;
        const float dz_dy = du_dy * dz_du + dv_dy * dz_dv;

        for (int y = y0; y <= y1; ++y) {
            float u = u_row;
            float v = v_row;
            float z = z_row;
            const int row_off = y * width;
            for (int x = x0; x <= x1; ++x) {
                if (u >= -1e-5f && v >= -1e-5f && (u + v) <= 1.00001f) {
                    const int i = row_off + x;
                    if (z > depth[i]) {
                        depth[i] = z;
                        face[i] = t;
                        bary[2 * i] = u;
                        bary[2 * i + 1] = v;
                    }
                }
                u += du_dx;
                v += dv_dx;
                z += dz_dx;
            }
            u_row += du_dy;
            v_row += dv_dy;
            z_row += dz_dy;
        }
    }
}

}  // namespace

// Extended orthographic z-buffer with optional backface culling and OpenMP strip parallelism.
extern "C" __declspec(dllexport) void raster_ex(
    const float* xyz, const int32_t* tri, int nt,
    int width, int height, float* depth, int32_t* face, float* bary,
    int cull_backface) {
    if (width <= 0 || height <= 0 || nt <= 0) return;

#ifdef _OPENMP
    int nthreads = omp_get_max_threads();
    if (nt >= 40000 && height >= 64 && nthreads > 1) {
        int strips = std::min(nthreads * 2, 16);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < strips; ++s) {
            int y_min = (s * height) / strips;
            int y_max = ((s + 1) * height) / strips - 1;
            if (y_min <= y_max) {
                raster_strip(xyz, tri, nt, width, y_min, y_max, depth, face, bary, cull_backface);
            }
        }
        return;
    }
#endif
    raster_strip(xyz, tri, nt, width, 0, height - 1, depth, face, bary, cull_backface);
}

// Backwards-compatible orthographic z-buffer entry point.
extern "C" __declspec(dllexport) void raster(
    const float* xyz, const int32_t* tri, int nt,
    int width, int height, float* depth, int32_t* face, float* bary) {
    raster_ex(xyz, tri, nt, width, height, depth, face, bary, 0);
}

// Precompute per-triangle tangent and bitangent basis (6 floats per triangle: tx,ty,tz, bx,by,bz).
extern "C" __declspec(dllexport) void compute_tri_tb(
    const float* xyz, const float* uv, const int32_t* tri, int nt, float* out_tb) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < nt; ++t) {
        const int32_t i0 = tri[3 * t];
        const int32_t i1 = tri[3 * t + 1];
        const int32_t i2 = tri[3 * t + 2];
        const float* v0 = xyz + 3 * i0;
        const float* v1 = xyz + 3 * i1;
        const float* v2 = xyz + 3 * i2;
        const float* uv0 = uv + 2 * i0;
        const float* uv1 = uv + 2 * i1;
        const float* uv2 = uv + 2 * i2;

        float e1x = v1[0] - v0[0], e1y = v1[1] - v0[1], e1z = v1[2] - v0[2];
        float e2x = v2[0] - v0[0], e2y = v2[1] - v0[1], e2z = v2[2] - v0[2];
        float a0 = uv1[0] - uv0[0], a1 = uv1[1] - uv0[1];
        float b0 = uv2[0] - uv0[0], b1 = uv2[1] - uv0[1];

        float det = a0 * b1 - b0 * a1;
        float sgn = (det > 0.0f) ? 1.0f : ((det < 0.0f) ? -1.0f : 0.0f);

        float tx = (e1x * b1 - e2x * a1) * sgn;
        float ty = (e1y * b1 - e2y * a1) * sgn;
        float tz = (e1z * b1 - e2z * a1) * sgn;
        float tl = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (tl > 1e-12f) { float il = 1.0f / tl; tx *= il; ty *= il; tz *= il; }

        float bx = (e2x * a0 - e1x * b0) * sgn;
        float by = (e2y * a0 - e1y * b0) * sgn;
        float bz = (e2z * a0 - e1z * b0) * sgn;
        float bl = std::sqrt(bx * bx + by * by + bz * bz);
        if (bl > 1e-12f) { float il = 1.0f / bl; bx *= il; by *= il; bz *= il; }

        float* dst = out_tb + 6 * t;
        dst[0] = tx; dst[1] = ty; dst[2] = tz;
        dst[3] = bx; dst[4] = by; dst[5] = bz;
    }
}

// Fast parallel pixel shader for viewport rendering.
// mode: 0=lit, 1=clay, 2=base, 3=normal, 4=mask
extern "C" __declspec(dllexport) void shade_buffer(
    const int32_t* face, const float* bary,
    const int32_t* tri, const float* uv, const float* normals, const float* tri_tb,
    const uint8_t* tex, int tex_w, int tex_h,
    const uint8_t* nmap, int nm_w, int nm_h,
    const float* mask_vals,
    const float* rot, float light_angle_deg,
    int mode, int width, int height,
    uint8_t* out_rgb) {

    const float ang = (light_angle_deg - 20.0f) * 0.017453292519943295f;
    const float lx = std::sin(ang) * 0.925f;
    const float ly = 0.38f;
    const float lz = std::cos(ang) * 0.925f;

    // Blinn-Phong half vector for view = (0, 0, 1)
    float hx = lx, hy = ly, hz = lz + 1.0f;
    float hlen = std::sqrt(hx * hx + hy * hy + hz * hz);
    if (hlen > 1e-6f) { hx /= hlen; hy /= hlen; hz /= hlen; }

    const float r00 = rot[0], r01 = rot[1], r02 = rot[2];
    const float r10 = rot[3], r11 = rot[4], r12 = rot[5];
    const float r20 = rot[6], r21 = rot[7], r22 = rot[8];

    const int npix = width * height;
    const bool use_nm = (mode == 0 && nmap != nullptr && tri_tb != nullptr && nm_w > 0 && nm_h > 0);
    const bool use_tex = ((mode == 0 || mode == 2) && tex != nullptr && tex_w > 0 && tex_h > 0);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < npix; ++i) {
        const int32_t f = face[i];
        uint8_t* dst = out_rgb + 3 * i;
        if (f < 0) {
            dst[0] = 35; dst[1] = 39; dst[2] = 45;
            continue;
        }

        const float u = bary[2 * i];
        const float v = bary[2 * i + 1];
        const float w = 1.0f - u - v;
        const int32_t i0 = tri[3 * f];
        const int32_t i1 = tri[3 * f + 1];
        const int32_t i2 = tri[3 * f + 2];

        if (mode == 4) {
            // Mask mode
            float val = mask_vals[i0] * u + mask_vals[i1] * v + mask_vals[i2] * w;
            uint8_t c = clamp_u8(val * 255.0f);
            dst[0] = c; dst[1] = c; dst[2] = c;
            continue;
        }

        const float uu = uv[2 * i0] * u + uv[2 * i1] * v + uv[2 * i2] * w;
        const float vv = uv[2 * i0 + 1] * u + uv[2 * i1 + 1] * v + uv[2 * i2 + 1] * w;

        if (mode == 3) {
            // Normal map display mode
            if (nmap != nullptr && nm_w > 0 && nm_h > 0) {
                float r, g, b;
                sample_bilinear(nmap, nm_w, nm_h, uu, vv, r, g, b);
                dst[0] = clamp_u8(r); dst[1] = clamp_u8(g); dst[2] = clamp_u8(b);
            } else {
                dst[0] = 128; dst[1] = 128; dst[2] = 255;
            }
            continue;
        }

        float r, g, b;
        if (mode == 1) {
            // Warm matte sculpting clay
            r = 208.0f; g = 200.0f; b = 192.0f;
        } else if (use_tex) {
            sample_bilinear(tex, tex_w, tex_h, uu, vv, r, g, b);
        } else {
            r = 205.0f; g = 205.0f; b = 205.0f;
        }

        if (mode == 2) {
            // Base color unlit
            dst[0] = clamp_u8(r); dst[1] = clamp_u8(g); dst[2] = clamp_u8(b);
            continue;
        }

        // Interpolate vertex normal
        const float* n0 = normals + 3 * i0;
        const float* n1 = normals + 3 * i1;
        const float* n2 = normals + 3 * i2;
        float nx = n0[0] * u + n1[0] * v + n2[0] * w;
        float ny = n0[1] * u + n1[1] * v + n2[1] * w;
        float nz = n0[2] * u + n1[2] * v + n2[2] * w;
        float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl > 1e-12f) { float il = 1.0f / nl; nx *= il; ny *= il; nz *= il; }

        if (use_nm) {
            const float* tb = tri_tb + 6 * f;
            float tx = tb[0], ty = tb[1], tz = tb[2];
            // Gram-Schmidt orthogonalize tangent against interpolated normal
            float dot_nt = nx * tx + ny * ty + nz * tz;
            tx -= nx * dot_nt; ty -= ny * dot_nt; tz -= nz * dot_nt;
            float tl = std::sqrt(tx * tx + ty * ty + tz * tz);
            if (tl > 1e-12f) { float il = 1.0f / tl; tx *= il; ty *= il; tz *= il; }

            // Bitangent = cross(n, t) with handedness from precomputed bitangent
            float bix = ny * tz - nz * ty;
            float biy = nz * tx - nx * tz;
            float biz = nx * ty - ny * tx;
            float bil = std::sqrt(bix * bix + biy * biy + biz * biz);
            if (bil > 1e-12f) { float il = 1.0f / bil; bix *= il; biy *= il; biz *= il; }
            if (bix * tb[3] + biy * tb[4] + biz * tb[5] < 0.0f) {
                bix = -bix; biy = -biy; biz = -biz;
            }

            float dr, dg, db;
            sample_bilinear(nmap, nm_w, nm_h, uu, vv, dr, dg, db);
            float dx = dr * (1.0f / 127.5f) - 1.0f;
            float dy = dg * (1.0f / 127.5f) - 1.0f;
            float dz = db * (1.0f / 127.5f) - 1.0f;
            float dl = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (dl > 1e-12f) { float il = 1.0f / dl; dx *= il; dy *= il; dz *= il; }

            float nnx = tx * dx + bix * dy + nx * dz;
            float nny = ty * dx + biy * dy + ny * dz;
            float nnz = tz * dx + biz * dy + nz * dz;
            float nnl = std::sqrt(nnx * nnx + nny * nny + nnz * nnz);
            if (nnl > 1e-12f) { float il = 1.0f / nnl; nx = nnx * il; ny = nny * il; nz = nnz * il; }
        }

        // Rotate normal into view space
        float vx = r00 * nx + r01 * ny + r02 * nz;
        float vy = r10 * nx + r11 * ny + r12 * nz;
        float vz = r20 * nx + r21 * ny + r22 * nz;

        float key = std::max(0.0f, vx * lx + vy * ly + vz * lz);
        float fill = std::max(0.0f, vx * (-0.65f) + vy * (-0.20f) + vz * 0.73f);
        float rim_base = std::max(0.0f, 1.0f - std::max(0.0f, vz));
        float rim = rim_base * rim_base * std::max(0.0f, 0.45f + 0.55f * vy);
        float ndoth = std::max(0.0f, vx * hx + vy * hy + vz * hz);

        if (mode == 1) {
            // Sculpt clay: high-contrast readable 3-point lighting
            float diff = 0.24f + 0.68f * key + 0.14f * fill;
            float spec = std::pow(ndoth, 18.0f) * 22.0f + rim * 20.0f;
            dst[0] = clamp_u8(r * diff + spec);
            dst[1] = clamp_u8(g * diff + spec * 1.02f);
            dst[2] = clamp_u8(b * diff + spec * 1.08f);
        } else {
            // Lit skin/texture: accurate color with gentle 3-point depth + rim
            float diff = 0.44f + 0.52f * key + 0.08f * fill;
            float spec = std::pow(ndoth, 28.0f) * 9.0f + rim * 12.0f;
            dst[0] = clamp_u8(r * diff + spec);
            dst[1] = clamp_u8(g * diff + spec);
            dst[2] = clamp_u8(b * diff + spec * 1.04f);
        }
    }
}

// Fast parallel bilinear RGB texture sampling for transfer/baking.
extern "C" __declspec(dllexport) void sample_rgb(
    const uint8_t* img, int w, int h, const float* uv, int n, float* out_rgb) {
    if (n <= 0 || w <= 0 || h <= 0) return;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        float r, g, b;
        sample_bilinear(img, w, h, uv[2 * i], uv[2 * i + 1], r, g, b);
        out_rgb[3 * i] = r;
        out_rgb[3 * i + 1] = g;
        out_rgb[3 * i + 2] = b;
    }
}

// Fast depth-tested X-Ray wireframe overlay drawn directly into an RGB framebuffer.
// Front edges (z >= depth - z_bias) use front_rgb/fa; hidden edges within max_xray_depth
// (or all hidden edges if max_xray_depth <= 0) use hidden_rgb/ha; far back edges use far_a.
extern "C" __declspec(dllexport) void draw_wireframe(
    const float* xyz, const int32_t* edges, int ne,
    const float* depth, int width, int height,
    uint8_t* rgb,
    float fr, float fg, float fb, float fa,
    float hr, float hg, float hb, float ha,
    float far_a, float z_bias, float max_xray_depth) {
    if (ne <= 0 || width <= 0 || height <= 0) return;
    const float fw = (float)(width - 1);
    const float fh = (float)(height - 1);
    const int max_steps = (width + height) * 2;

    for (int e = 0; e < ne; ++e) {
        const float* a = xyz + 3 * edges[2 * e];
        const float* b = xyz + 3 * edges[2 * e + 1];
        float x0 = a[0], y0 = a[1], z0 = a[2];
        float x1 = b[0], y1 = b[1], z1 = b[2];

        if ((x0 < 0.0f && x1 < 0.0f) || (x0 > fw && x1 > fw) ||
            (y0 < 0.0f && y1 < 0.0f) || (y0 > fh && y1 > fh)) {
            continue;
        }

        float dx = x1 - x0;
        float dy = y1 - y0;
        float adx = std::fabs(dx);
        float ady = std::fabs(dy);
        int steps = (int)std::ceil(std::max(adx, ady));
        if (steps <= 0) steps = 1;
        if (steps > max_steps) continue;

        float inv = 1.0f / (float)steps;
        float sx = dx * inv;
        float sy = dy * inv;
        float sz = (z1 - z0) * inv;
        float x = x0, y = y0, z = z0;

        for (int s = 0; s <= steps; ++s) {
            int px = (int)(x + 0.5f);
            int py = (int)(y + 0.5f);
            if ((unsigned)px < (unsigned)width && (unsigned)py < (unsigned)height) {
                int idx = py * width + px;
                float d = depth[idx];
                float cr, cg, cb, ca;
                if (z >= d - z_bias) {
                    cr = fr; cg = fg; cb = fb; ca = fa;
                } else if (max_xray_depth <= 0.0f || z >= d - max_xray_depth) {
                    cr = hr; cg = hg; cb = hb; ca = ha;
                } else if (far_a > 0.0f) {
                    cr = 110.0f; cg = 148.0f; cb = 178.0f; ca = far_a;
                } else {
                    x += sx; y += sy; z += sz;
                    continue;
                }
                uint8_t* p = rgb + 3 * idx;
                float inv_a = 1.0f - ca;
                p[0] = clamp_u8(p[0] * inv_a + cr * ca);
                p[1] = clamp_u8(p[1] * inv_a + cg * ca);
                p[2] = clamp_u8(p[2] * inv_a + cb * ca);
            }
            x += sx; y += sy; z += sz;
        }
    }
}
