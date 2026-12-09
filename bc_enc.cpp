#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline uint16_t rgb888_to_565(int r, int g, int b) {
    int r5 = (r * 31 + 127) / 255;
    int g6 = (g * 63 + 127) / 255;
    int b5 = (b * 31 + 127) / 255;
    return (uint16_t)((r5 << 11) | (g6 << 5) | b5);
}

inline void rgb565_to_888(uint16_t c, int& r, int& g, int& b) {
    int r5 = (c >> 11) & 31;
    int g6 = (c >> 5) & 63;
    int b5 = c & 31;
    r = (r5 << 3) | (r5 >> 2);
    g = (g6 << 2) | (g6 >> 4);
    b = (b5 << 3) | (b5 >> 2);
}

// Encode one 4x4 RGB block to 8-byte BC1 (4-color opaque mode) using PCA axis + optional flat-block collapse.
inline void encode_bc1_block(const uint8_t px[16][3], uint8_t out[8], int flat_thr) {
    int min_r = 255, min_g = 255, min_b = 255;
    int max_r = 0, max_g = 0, max_b = 0;
    float mean[3] = {0, 0, 0};
    for (int i = 0; i < 16; ++i) {
        int r = px[i][0], g = px[i][1], b = px[i][2];
        min_r = std::min(min_r, r); max_r = std::max(max_r, r);
        min_g = std::min(min_g, g); max_g = std::max(max_g, g);
        min_b = std::min(min_b, b); max_b = std::max(max_b, b);
        mean[0] += r; mean[1] += g; mean[2] += b;
    }
    mean[0] *= 0.0625f; mean[1] *= 0.0625f; mean[2] *= 0.0625f;

    int spread = std::max({max_r - min_r, max_g - min_g, max_b - min_b});
    if (spread <= flat_thr) {
        uint16_t c = rgb888_to_565((int)(mean[0] + 0.5f), (int)(mean[1] + 0.5f), (int)(mean[2] + 0.5f));
        out[0] = (uint8_t)(c & 0xFF); out[1] = (uint8_t)(c >> 8);
        out[2] = (uint8_t)(c & 0xFF); out[3] = (uint8_t)(c >> 8);
        out[4] = out[5] = out[6] = out[7] = 0;
        return;
    }

    // Principal axis in RGB space so endpoints follow actual skin tone correlation (no pink/green corners!)
    float cov[3][3] = {};
    for (int i = 0; i < 16; ++i) {
        float d[3] = {px[i][0] - mean[0], px[i][1] - mean[1], px[i][2] - mean[2]};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) cov[a][b] += d[a] * d[b];
    }
    float axis[3] = {(float)(max_r - min_r), (float)(max_g - min_g), (float)(max_b - min_b)};
    for (int it = 0; it < 5; ++it) {
        float nxt[3] = {0, 0, 0};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) nxt[a] += cov[a][b] * axis[b];
        float len = std::sqrt(nxt[0]*nxt[0] + nxt[1]*nxt[1] + nxt[2]*nxt[2]);
        if (len < 1e-5f) break;
        axis[0] = nxt[0] / len; axis[1] = nxt[1] / len; axis[2] = nxt[2] / len;
    }

    int lo_i = 0, hi_i = 0;
    float lo_t = 1e30f, hi_t = -1e30f;
    for (int i = 0; i < 16; ++i) {
        float t = (px[i][0] - mean[0]) * axis[0] + (px[i][1] - mean[1]) * axis[1] + (px[i][2] - mean[2]) * axis[2];
        if (t < lo_t) { lo_t = t; lo_i = i; }
        if (t > hi_t) { hi_t = t; hi_i = i; }
    }

    uint16_t c0 = rgb888_to_565(px[hi_i][0], px[hi_i][1], px[hi_i][2]);
    uint16_t c1 = rgb888_to_565(px[lo_i][0], px[lo_i][1], px[lo_i][2]);
    if (c0 < c1) { std::swap(c0, c1); }
    if (c0 == c1) {
        out[0] = (uint8_t)(c0 & 0xFF); out[1] = (uint8_t)(c0 >> 8);
        out[2] = (uint8_t)(c1 & 0xFF); out[3] = (uint8_t)(c1 >> 8);
        out[4] = out[5] = out[6] = out[7] = 0;
        return;
    }

    int pal[4][3];
    rgb565_to_888(c0, pal[0][0], pal[0][1], pal[0][2]);
    rgb565_to_888(c1, pal[1][0], pal[1][1], pal[1][2]);
    for (int ch = 0; ch < 3; ++ch) {
        pal[2][ch] = (2 * pal[0][ch] + pal[1][ch] + 1) / 3;
        pal[3][ch] = (pal[0][ch] + 2 * pal[1][ch] + 1) / 3;
    }

    uint32_t bits = 0;
    for (int i = 0; i < 16; ++i) {
        int best = 0, best_d = 0x7FFFFFFF;
        for (int k = 0; k < 4; ++k) {
            int dr = (int)px[i][0] - pal[k][0];
            int dg = (int)px[i][1] - pal[k][1];
            int db = (int)px[i][2] - pal[k][2];
            int d = dr * dr + dg * dg + db * db;
            if (d < best_d) { best_d = d; best = k; }
        }
        bits |= (uint32_t)best << (2 * i);
    }

    out[0] = (uint8_t)(c0 & 0xFF); out[1] = (uint8_t)(c0 >> 8);
    out[2] = (uint8_t)(c1 & 0xFF); out[3] = (uint8_t)(c1 >> 8);
    out[4] = (uint8_t)(bits & 0xFF);
    out[5] = (uint8_t)((bits >> 8) & 0xFF);
    out[6] = (uint8_t)((bits >> 16) & 0xFF);
    out[7] = (uint8_t)((bits >> 24) & 0xFF);
}

// Encode one 4x4 single-channel block to 8-byte BC4 (used twice for BC5 RG) with optional flat_thr.
inline void encode_bc4_block(const uint8_t px[16], uint8_t out[8], int flat_thr) {
    uint8_t mn = 255, mx = 0;
    int sum = 0;
    for (int i = 0; i < 16; ++i) {
        if (px[i] < mn) mn = px[i];
        if (px[i] > mx) mx = px[i];
        sum += px[i];
    }
    if ((int)(mx - mn) <= flat_thr) {
        uint8_t avg = (uint8_t)((sum + 8) >> 4);
        out[0] = avg;
        out[1] = avg;
        memset(out + 2, 0, 6);
        return;
    }
    out[0] = mx;
    out[1] = mn;
    int pal[8];
    pal[0] = mx;
    pal[1] = mn;
    for (int k = 1; k <= 6; ++k) {
        pal[k + 1] = ((7 - k) * mx + k * mn + 3) / 7;
    }
    uint64_t bits = 0;
    for (int i = 0; i < 16; ++i) {
        int best = 0, best_d = 1000;
        for (int k = 0; k < 8; ++k) {
            int d = std::abs((int)px[i] - pal[k]);
            if (d < best_d) { best_d = d; best = k; }
        }
        bits |= (uint64_t)best << (3 * i);
    }
    for (int b = 0; b < 6; ++b) {
        out[2 + b] = (uint8_t)((bits >> (8 * b)) & 0xFF);
    }
}

static const int BC7_W4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

struct BitWriter128 {
    uint64_t lo = 0, hi = 0;
    int pos = 0;
    inline void put(uint64_t val, int nbits) {
        if (pos < 64) {
            lo |= (val << pos);
            if (pos + nbits > 64) {
                hi |= (val >> (64 - pos));
            }
        } else {
            hi |= (val << (pos - 64));
        }
        pos += nbits;
    }
    inline void store(uint8_t out[16]) const {
        memcpy(out, &lo, 8);
        memcpy(out + 8, &hi, 8);
    }
};

// High-quality BC7 Mode 6 (1 subset, 7-bit RGBA endpoints + 2 p-bits = 8-bit RGBA, 4-bit indices).
inline void encode_bc7_mode6_block(const uint8_t px[16][4], uint8_t out[16], int flat_thr) {
    // Compute mean and spread; collapse ultra-flat blocks (e.g. uniform sclera) for clean compression
    float mean[4] = {0, 0, 0, 0};
    int mn[4] = {255, 255, 255, 255}, mx[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; ++i)
        for (int c = 0; c < 4; ++c) {
            int v = px[i][c];
            mean[c] += v;
            if (v < mn[c]) mn[c] = v;
            if (v > mx[c]) mx[c] = v;
        }
    for (int c = 0; c < 4; ++c) mean[c] *= 0.0625f;

    int spread = std::max({mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], (mx[3] - mn[3]) * 2});
    if (spread <= flat_thr) {
        int q[4];
        for (int c = 0; c < 4; ++c) q[c] = std::clamp(((int)(mean[c] + 0.5f)) >> 1, 0, 127);
        int p0 = ((int)(mean[3] + 0.5f)) & 1;
        BitWriter128 bw;
        bw.put(0x40, 7);
        for (int c = 0; c < 4; ++c) { bw.put((uint64_t)q[c], 7); bw.put((uint64_t)q[c], 7); }
        bw.put((uint64_t)p0, 1); bw.put((uint64_t)p0, 1);
        bw.put(0, 3);
        for (int i = 1; i < 16; ++i) bw.put(0, 4);
        bw.store(out);
        return;
    }

    float cov[4][4] = {};
    for (int i = 0; i < 16; ++i) {
        float d[4];
        for (int c = 0; c < 4; ++c) d[c] = px[i][c] - mean[c];
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) cov[a][b] += d[a] * d[b];
    }

    float axis[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    for (int it = 0; it < 6; ++it) {
        float nxt[4] = {0, 0, 0, 0};
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) nxt[a] += cov[a][b] * axis[b];
        float len = std::sqrt(nxt[0]*nxt[0] + nxt[1]*nxt[1] + nxt[2]*nxt[2] + nxt[3]*nxt[3]);
        if (len < 1e-5f) break;
        for (int c = 0; c < 4; ++c) axis[c] = nxt[c] / len;
    }

    int lo_i = 0, hi_i = 0;
    float lo_t = 1e30f, hi_t = -1e30f;
    for (int i = 0; i < 16; ++i) {
        float t = 0;
        for (int c = 0; c < 4; ++c) t += (px[i][c] - mean[c]) * axis[c];
        if (t < lo_t) { lo_t = t; lo_i = i; }
        if (t > hi_t) { hi_t = t; hi_i = i; }
    }

    int e0[4], e1[4];
    for (int c = 0; c < 4; ++c) {
        e0[c] = px[lo_i][c];
        e1[c] = px[hi_i][c];
    }

    // Try all 4 (p0, p1) combinations and pick lowest MSE
    uint64_t best_err = UINT64_MAX;
    int best_q0[4] = {}, best_q1[4] = {}, best_p0 = 0, best_p1 = 0;
    int best_idx[16] = {};

    for (int p0 = 0; p0 <= 1; ++p0) {
        for (int p1 = 0; p1 <= 1; ++p1) {
            int q0[4], q1[4], r0[4], r1[4];
            for (int c = 0; c < 4; ++c) {
                q0[c] = std::clamp((e0[c] - p0 + 1) >> 1, 0, 127);
                q1[c] = std::clamp((e1[c] - p1 + 1) >> 1, 0, 127);
                r0[c] = (q0[c] << 1) | p0;
                r1[c] = (q1[c] << 1) | p1;
            }
            int idx[16];
            uint64_t err = 0;
            for (int i = 0; i < 16; ++i) {
                int bi = 0;
                uint32_t bd = 0xFFFFFFFFu;
                for (int k = 0; k < 16; ++k) {
                    int w = BC7_W4[k];
                    uint32_t d = 0;
                    for (int c = 0; c < 4; ++c) {
                        int val = ((64 - w) * r0[c] + w * r1[c] + 32) >> 6;
                        int diff = (int)px[i][c] - val;
                        // Weight alpha strongly to keep cornea/iris mask crisp
                        d += (uint32_t)(diff * diff) * (c == 3 ? 2u : 1u);
                    }
                    if (d < bd) { bd = d; bi = k; }
                }
                idx[i] = bi;
                err += bd;
            }
            if (err < best_err) {
                best_err = err;
                best_p0 = p0; best_p1 = p1;
                memcpy(best_q0, q0, sizeof(q0));
                memcpy(best_q1, q1, sizeof(q1));
                memcpy(best_idx, idx, sizeof(idx));
            }
        }
    }

    // Anchor index 0 must have MSB = 0 (idx[0] < 8); if >= 8, swap endpoints and flip all indices!
    if (best_idx[0] >= 8) {
        for (int c = 0; c < 4; ++c) std::swap(best_q0[c], best_q1[c]);
        std::swap(best_p0, best_p1);
        for (int i = 0; i < 16; ++i) best_idx[i] = 15 - best_idx[i];
    }

    BitWriter128 bw;
    bw.put(0x40, 7); // Mode 6: 0000001 -> bit 6 set
    for (int c = 0; c < 4; ++c) {
        bw.put((uint64_t)best_q0[c], 7);
        bw.put((uint64_t)best_q1[c], 7);
    }
    bw.put((uint64_t)best_p0, 1);
    bw.put((uint64_t)best_p1, 1);
    bw.put((uint64_t)best_idx[0], 3);
    for (int i = 1; i < 16; ++i) {
        bw.put((uint64_t)best_idx[i], 4);
    }
    bw.store(out);
}

}  // namespace

extern "C" __declspec(dllexport) void encode_bc1_ex(
    const uint8_t* rgb, int w, int h, int flat_thr, uint8_t* out) {
    int bw = w / 4, bh = h / 4;
    #pragma omp parallel for schedule(static)
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            uint8_t px[16][3];
            for (int dy = 0; dy < 4; ++dy) {
                const uint8_t* row = rgb + ((by * 4 + dy) * w + bx * 4) * 3;
                for (int dx = 0; dx < 4; ++dx) {
                    px[dy * 4 + dx][0] = row[dx * 3 + 0];
                    px[dy * 4 + dx][1] = row[dx * 3 + 1];
                    px[dy * 4 + dx][2] = row[dx * 3 + 2];
                }
            }
            encode_bc1_block(px, out + (by * bw + bx) * 8, flat_thr);
        }
    }
}

extern "C" __declspec(dllexport) void encode_bc1(
    const uint8_t* rgb, int w, int h, uint8_t* out) {
    encode_bc1_ex(rgb, w, h, 0, out);
}

extern "C" __declspec(dllexport) void encode_bc5_ex(
    const uint8_t* rgb, int w, int h, int flat_thr, uint8_t* out) {
    int bw = w / 4, bh = h / 4;
    #pragma omp parallel for schedule(static)
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            uint8_t pr[16], pg[16];
            for (int dy = 0; dy < 4; ++dy) {
                const uint8_t* row = rgb + ((by * 4 + dy) * w + bx * 4) * 3;
                for (int dx = 0; dx < 4; ++dx) {
                    pr[dy * 4 + dx] = row[dx * 3 + 0];
                    pg[dy * 4 + dx] = row[dx * 3 + 1];
                }
            }
            uint8_t* dst = out + (by * bw + bx) * 16;
            encode_bc4_block(pr, dst, flat_thr);
            encode_bc4_block(pg, dst + 8, flat_thr);
        }
    }
}

extern "C" __declspec(dllexport) void encode_bc5(
    const uint8_t* rgb, int w, int h, uint8_t* out) {
    encode_bc5_ex(rgb, w, h, 0, out);
}

extern "C" __declspec(dllexport) void encode_bc7_rgba_ex(
    const uint8_t* rgba, int w, int h, int flat_thr, uint8_t* out) {
    int bw = w / 4, bh = h / 4;
    #pragma omp parallel for schedule(static)
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            uint8_t px[16][4];
            for (int dy = 0; dy < 4; ++dy) {
                const uint8_t* row = rgba + ((by * 4 + dy) * w + bx * 4) * 4;
                for (int dx = 0; dx < 4; ++dx) {
                    px[dy * 4 + dx][0] = row[dx * 4 + 0];
                    px[dy * 4 + dx][1] = row[dx * 4 + 1];
                    px[dy * 4 + dx][2] = row[dx * 4 + 2];
                    px[dy * 4 + dx][3] = row[dx * 4 + 3];
                }
            }
            encode_bc7_mode6_block(px, out + (by * bw + bx) * 16, flat_thr);
        }
    }
}

extern "C" __declspec(dllexport) void encode_bc7_rgba(
    const uint8_t* rgba, int w, int h, uint8_t* out) {
    encode_bc7_rgba_ex(rgba, w, h, 0, out);
}
