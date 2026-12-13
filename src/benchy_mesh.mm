#include "benchy_mesh.h"

#include <cmath>
#include <vector>

namespace {

using V3 = simd_float3;

constexpr float kPi = 3.14159265f;

float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
float maxf(float a, float b) { return a > b ? a : b; }
float lerpf(float a, float b, float t) { return a + (b - a) * t; }
float smoothstep01f(float x) {
    float t = clampf(x, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
V3 v3(float x, float y, float z) { return simd_make_float3(x, y, z); }
float dot3(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross3(V3 a, V3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
float len3(V3 a) { return std::sqrt(dot3(a, a)); }
V3 norm3(V3 a) {
    float l = len3(a);
    if (l < 1e-12f) return v3(0.0f, 1.0f, 0.0f);
    return a / l;
}

struct Station {
    float b;
    float yk;
    float ys;
};

Station benchyStation(float zIn) {
    float z = clampf(zIn, -0.50f, 0.50f);
    const float zs[8] = {-0.50f, -0.40f, -0.20f, 0.00f, 0.20f, 0.35f, 0.45f, 0.50f};
    const float bs[8] = {0.240f, 0.258f, 0.258f, 0.255f, 0.238f, 0.198f, 0.128f, 0.022f};
    const float yks[8] = {-0.125f, -0.170f, -0.180f, -0.180f, -0.175f, -0.145f, -0.070f, 0.030f};
    const float yss[8] = {0.120f, 0.105f, 0.095f, 0.095f, 0.105f, 0.130f, 0.165f, 0.180f};
    int i = 0;
    for (int k = 0; k < 7; k++) {
        if (z >= zs[k]) i = k;
    }
    float t = (z - zs[i]) / maxf(zs[i + 1] - zs[i], 1e-5f);
    float s = smoothstep01f(t);
    Station st;
    st.b = lerpf(bs[i], bs[i + 1], s);
    st.yk = lerpf(yks[i], yks[i + 1], s);
    st.ys = lerpf(yss[i], yss[i + 1], s);
    return st;
}

struct HullP {
    float b;
    float yk;
    float ys;
    float yc;
    float hc;
    float sBow;
    float nExp;
};

HullP hullParams(float z) {
    Station st = benchyStation(z);
    HullP h;
    h.b = st.b;
    h.yk = st.yk;
    h.ys = st.ys;
    h.yc = 0.5f * (st.yk + st.ys);
    h.hc = 0.5f * (st.ys - st.yk) + 0.006f;
    h.sBow = smoothstep01f((z - 0.16f) / 0.34f);
    h.nExp = 3.8f - 1.7f * h.sBow;
    return h;
}

float bEffFor(const HullP& h, float y) {
    float up = (y - h.yc) / h.hc;
    if (up < 0.0f) up = 0.0f;
    float v = h.b * (1.0f + 0.10f * h.sBow * up * up);
    return v < 0.022f ? 0.022f : v;
}

float deckYRaw(float ax, float bEff, float ys) {
    float r = clampf(ax / maxf(bEff, 0.02f), 0.0f, 1.0f);
    return (ys - 0.024f) + 0.024f * r * r * r;
}

V3 sectionPoint(const HullP& h, float phi) {
    float c = std::cos(phi);
    float s = std::sin(phi);
    float e = 2.0f / h.nExp;
    float cx = std::pow(std::fabs(c), e);
    float cy = (s >= 0.0f ? 1.0f : -1.0f) * std::pow(std::fabs(s), e);
    float y = h.yc + h.hc * cy;
    float x = bEffFor(h, y) * cx;
    return v3(x, y, 0.0f);
}

float sheerAngle(const HullP& h) {
    float lo = 0.0f;
    float hi = 0.5f * kPi;
    for (int it = 0; it < 56; it++) {
        float mid = 0.5f * (lo + hi);
        V3 p = sectionPoint(h, mid);
        float f = p.y - deckYRaw(p.x, bEffFor(h, p.y), h.ys);
        if (f < 0.0f) lo = mid;
        else hi = mid;
    }
    return 0.5f * (lo + hi);
}

float deckPointY(const HullP& h, float ax) {
    float be = bEffFor(h, h.ys);
    float y = deckYRaw(ax, be, h.ys);
    for (int it = 0; it < 4; it++) {
        be = bEffFor(h, y);
        y = deckYRaw(ax, be, h.ys);
    }
    return y;
}

float interpCtrl(float s, const float* xs, const float* ys, int n) {
    if (s <= xs[0]) return ys[0];
    if (s >= xs[n - 1]) return ys[n - 1];
    for (int i = 0; i + 1 < n; i++) {
        if (s >= xs[i] && s <= xs[i + 1]) {
            float t = smoothstep01f((s - xs[i]) / maxf(xs[i + 1] - xs[i], 1e-6f));
            return lerpf(ys[i], ys[i + 1], t);
        }
    }
    return ys[n - 1];
}

float foilBracket(float xbar) {
    float x = clampf(xbar, 0.0f, 1.0f);
    float v = 0.2969f * std::sqrt(x) - 0.1260f * x - 0.3516f * x * x +
              0.2843f * x * x * x - 0.1036f * x * x * x * x;
    return v > 0.0f ? v : 0.0f;
}

struct Sink {
    std::vector<BenchyVertex>* out = nullptr;

    void vert(V3 p, V3 n, float mat, float grp) {
        BenchyVertex v;
        v.position = p;
        v.mat_id = mat;
        v.normal = n;
        v.part_group = grp;
        out->push_back(v);
    }
    void tri(V3 a, V3 b, V3 c, V3 na, V3 nb, V3 nc, float mat, float grp) {
        vert(a, na, mat, grp);
        vert(b, nb, mat, grp);
        vert(c, nc, mat, grp);
    }
    void triFlat(V3 a, V3 b, V3 c, float mat, float grp) {
        V3 n = norm3(cross3(b - a, c - a));
        tri(a, b, c, n, n, n, mat, grp);
    }
    void triDir(V3 a, V3 b, V3 c, V3 dir, float mat, float grp) {
        if (dot3(cross3(b - a, c - a), dir) < 0.0f) {
            V3 t = b;
            b = c;
            c = t;
        }
        triFlat(a, b, c, mat, grp);
    }
    void quadDir(V3 a, V3 b, V3 c, V3 d, V3 dir, float mat, float grp) {
        triDir(a, b, c, dir, mat, grp);
        triDir(a, c, d, dir, mat, grp);
    }
    void quad(V3 a, V3 b, V3 c, V3 d, V3 na, V3 nb, V3 nc, V3 nd, float mat, float grp) {
        tri(a, b, c, na, nb, nc, mat, grp);
        tri(a, c, d, na, nc, nd, mat, grp);
    }
};

void emitTriChecked(Sink& s, V3 a, V3 b, V3 c, V3 na, V3 nb, V3 nc, float mat, float grp) {
    V3 fn = cross3(b - a, c - a);
    if (dot3(fn, fn) < 1e-18f) return;
    V3 avg = (na + nb + nc) * (1.0f / 3.0f);
    if (dot3(fn, avg) < 0.0f) {
        s.tri(a, c, b, na, nc, nb, mat, grp);
    } else {
        s.tri(a, b, c, na, nb, nc, mat, grp);
    }
}

void chamferedBox(Sink& s, V3 c, V3 h, float w, float mat, float grp) {
    float mh = h.x < h.y ? h.x : h.y;
    mh = mh < h.z ? mh : h.z;
    w = clampf(w, 0.001f, 0.45f * mh);
    auto A = [&](float sx, float sy, float sz) -> V3 {
        return v3(c.x + sx * h.x, c.y + sy * (h.y - w), c.z + sz * (h.z - w));
    };
    auto B = [&](float sx, float sy, float sz) -> V3 {
        return v3(c.x + sx * (h.x - w), c.y + sy * h.y, c.z + sz * (h.z - w));
    };
    auto C = [&](float sx, float sy, float sz) -> V3 {
        return v3(c.x + sx * (h.x - w), c.y + sy * (h.y - w), c.z + sz * h.z);
    };
    const float sg[2] = {-1.0f, 1.0f};
    for (int a = 0; a < 2; a++) {
        float sx = sg[a];
        s.quadDir(A(sx, 1.0f, 1.0f), A(sx, -1.0f, 1.0f), A(sx, -1.0f, -1.0f), A(sx, 1.0f, -1.0f),
                  v3(sx, 0.0f, 0.0f), mat, grp);
    }
    for (int a = 0; a < 2; a++) {
        float sy = sg[a];
        s.quadDir(B(1.0f, sy, 1.0f), B(-1.0f, sy, 1.0f), B(-1.0f, sy, -1.0f), B(1.0f, sy, -1.0f),
                  v3(0.0f, sy, 0.0f), mat, grp);
    }
    for (int a = 0; a < 2; a++) {
        float sz = sg[a];
        s.quadDir(C(1.0f, -1.0f, sz), C(-1.0f, -1.0f, sz), C(-1.0f, 1.0f, sz), C(1.0f, 1.0f, sz),
                  v3(0.0f, 0.0f, sz), mat, grp);
    }
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            float sx = sg[a];
            float sy = sg[b];
            s.quadDir(A(sx, sy, 1.0f), B(sx, sy, 1.0f), B(sx, sy, -1.0f), A(sx, sy, -1.0f),
                      v3(sx, sy, 0.0f), mat, grp);
        }
    }
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            float sx = sg[a];
            float sz = sg[b];
            s.quadDir(A(sx, 1.0f, sz), A(sx, -1.0f, sz), C(sx, -1.0f, sz), C(sx, 1.0f, sz),
                      v3(sx, 0.0f, sz), mat, grp);
        }
    }
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            float sy = sg[a];
            float sz = sg[b];
            s.quadDir(B(1.0f, sy, sz), B(-1.0f, sy, sz), C(-1.0f, sy, sz), C(1.0f, sy, sz),
                      v3(0.0f, sy, sz), mat, grp);
        }
    }
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            for (int d = 0; d < 2; d++) {
                float sx = sg[a];
                float sy = sg[b];
                float sz = sg[d];
                s.triDir(A(sx, sy, sz), B(sx, sy, sz), C(sx, sy, sz), v3(sx, sy, sz), mat, grp);
            }
        }
    }
}

struct ProfPt {
    float r;
    float t;
};

void lathe(Sink& s, V3 O, V3 U, V3 V, V3 A, const std::vector<ProfPt>& prof, int around,
           const std::vector<float>& segMats, float grp, bool smoothProfile) {
    int np = (int)prof.size();
    int ns = around;
    auto segNormal2 = [&](int i, float& nr, float& nt) {
        float dr = prof[i + 1].r - prof[i].r;
        float dt = prof[i + 1].t - prof[i].t;
        float l = std::sqrt(dr * dr + dt * dt);
        if (l < 1e-12f) {
            nr = 1.0f;
            nt = 0.0f;
            return;
        }
        nr = dt / l;
        nt = -dr / l;
    };
    auto ringNormal2 = [&](int i, float& nr, float& nt) {
        int i0 = i > 0 ? i - 1 : i;
        int i1 = i + 1 < np ? i + 1 : i;
        float dr = prof[i1].r - prof[i0].r;
        float dt = prof[i1].t - prof[i0].t;
        float l = std::sqrt(dr * dr + dt * dt);
        if (l < 1e-12f) {
            nr = 1.0f;
            nt = 0.0f;
            return;
        }
        nr = dt / l;
        nt = -dr / l;
    };
    for (int i = 0; i + 1 < np; i++) {
        float nra, nta, nrb, ntb;
        if (smoothProfile) {
            ringNormal2(i, nra, nta);
            ringNormal2(i + 1, nrb, ntb);
        } else {
            segNormal2(i, nra, nta);
            nrb = nra;
            ntb = nta;
        }
        float mat = segMats[i];
        for (int j = 0; j < ns; j++) {
            float th0 = 2.0f * kPi * (float)j / (float)ns;
            float th1 = 2.0f * kPi * (float)(j + 1) / (float)ns;
            V3 d0 = U * std::cos(th0) + V * std::sin(th0);
            V3 d1 = U * std::cos(th1) + V * std::sin(th1);
            V3 a = O + A * prof[i].t + d0 * prof[i].r;
            V3 b = O + A * prof[i + 1].t + d0 * prof[i + 1].r;
            V3 c = O + A * prof[i + 1].t + d1 * prof[i + 1].r;
            V3 d = O + A * prof[i].t + d1 * prof[i].r;
            V3 Na = d0 * nra + A * nta;
            V3 Nb = d0 * nrb + A * ntb;
            V3 Nc = d1 * nrb + A * ntb;
            V3 Nd = d1 * nra + A * nta;
            emitTriChecked(s, a, b, c, Na, Nb, Nc, mat, grp);
            emitTriChecked(s, a, c, d, Na, Nc, Nd, mat, grp);
        }
    }
}

void buildHull(Sink& s) {
    const int NZ = 48;
    const int NJ = 25;
    const int ND = 9;
    const int NH = 13;
    std::vector<V3> side((size_t)NZ * NJ);
    std::vector<V3> deck((size_t)NZ * ND);
    std::vector<float> ycArr(NZ);
    for (int i = 0; i < NZ; i++) {
        float z = -0.5f + (float)i / (float)(NZ - 1);
        HullP h = hullParams(z);
        ycArr[i] = h.yc;
        float thS = sheerAngle(h);
        V3 half[13];
        for (int k = 0; k < NH; k++) {
            float phi = -0.5f * kPi + ((float)k / (float)(NH - 1)) * (thS + 0.5f * kPi);
            V3 p = sectionPoint(h, phi);
            half[k] = v3(p.x, p.y, z);
        }
        float xs = half[NH - 1].x;
        float ySheer = half[NH - 1].y;
        for (int j = 0; j < NJ; j++) {
            V3 q;
            if (j < 12) {
                q = half[12 - j];
                q.x = -q.x;
            } else if (j == 12) {
                q = half[0];
            } else {
                q = half[j - 12];
            }
            side[(size_t)i * NJ + j] = q;
        }
        for (int k = 0; k < ND; k++) {
            float frac = -1.0f + 2.0f * (float)k / (float)(ND - 1);
            float x = frac * xs;
            deck[(size_t)i * ND + k] = v3(x, deckPointY(h, std::fabs(x)), z);
        }
        deck[(size_t)i * ND + 0] = v3(-xs, ySheer, z);
        deck[(size_t)i * ND + (ND - 1)] = half[NH - 1];
    }
    auto SP = [&](int i, int j) -> V3 { return side[(size_t)i * NJ + j]; };
    auto DP = [&](int i, int k) -> V3 { return deck[(size_t)i * ND + k]; };
    std::vector<V3> sN((size_t)NZ * NJ);
    std::vector<V3> dN((size_t)NZ * ND);
    for (int i = 0; i < NZ; i++) {
        for (int j = 0; j < NJ; j++) {
            V3 dJ = (j == 0) ? (SP(i, 1) - SP(i, 0))
                  : (j == NJ - 1) ? (SP(i, NJ - 1) - SP(i, NJ - 2))
                                  : (SP(i, j + 1) - SP(i, j - 1));
            V3 dI = (i == 0) ? (SP(1, j) - SP(0, j))
                  : (i == NZ - 1) ? (SP(NZ - 1, j) - SP(NZ - 2, j))
                                  : (SP(i + 1, j) - SP(i - 1, j));
            V3 n = norm3(cross3(dJ, dI));
            V3 p = SP(i, j);
            V3 radial = v3(p.x, p.y - ycArr[i], 0.0f);
            if (dot3(n, radial) < 0.0f) n = n * -1.0f;
            sN[(size_t)i * NJ + j] = n;
        }
        for (int k = 0; k < ND; k++) {
            V3 dK = (k == 0) ? (DP(i, 1) - DP(i, 0))
                  : (k == ND - 1) ? (DP(i, ND - 1) - DP(i, ND - 2))
                                  : (DP(i, k + 1) - DP(i, k - 1));
            V3 dI = (i == 0) ? (DP(1, k) - DP(0, k))
                  : (i == NZ - 1) ? (DP(NZ - 1, k) - DP(NZ - 2, k))
                                  : (DP(i + 1, k) - DP(i - 1, k));
            V3 n = norm3(cross3(dI, dK));
            if (n.y < 0.0f) n = n * -1.0f;
            dN[(size_t)i * ND + k] = n;
        }
    }
    for (int i = 0; i + 1 < NZ; i++) {
        for (int j = 0; j + 1 < NJ; j++) {
            int a0 = i * NJ + j;
            int a1 = i * NJ + j + 1;
            int b0 = (i + 1) * NJ + j;
            int b1 = (i + 1) * NJ + j + 1;
            s.quad(SP(i, j), SP(i, j + 1), SP(i + 1, j + 1), SP(i + 1, j),
                   sN[(size_t)a0], sN[(size_t)a1], sN[(size_t)b1], sN[(size_t)b0], 0.0f, 0.0f);
        }
        for (int k = 0; k + 1 < ND; k++) {
            int a0 = i * ND + k;
            int a1 = (i + 1) * ND + k;
            int b1 = (i + 1) * ND + k + 1;
            int b0 = i * ND + k + 1;
            s.quad(DP(i, k), DP(i + 1, k), DP(i + 1, k + 1), DP(i, k + 1),
                   dN[(size_t)a0], dN[(size_t)a1], dN[(size_t)b1], dN[(size_t)b0], 1.0f, 0.0f);
        }
    }
    for (int e = 0; e < 2; e++) {
        int i = (e == 0) ? 0 : NZ - 1;
        bool bow = (e == 1);
        std::vector<V3> loop;
        for (int j = 0; j < NJ; j++) loop.push_back(SP(i, j));
        for (int k = ND - 2; k >= 1; k--) loop.push_back(DP(i, k));
        float ay = 0.0f;
        for (int t = 0; t < (int)loop.size(); t++) ay += loop[(size_t)t].y;
        V3 C = v3(0.0f, ay / (float)loop.size(), SP(i, 12).z);
        V3 outDir = v3(0.0f, 0.0f, bow ? 1.0f : -1.0f);
        int L = (int)loop.size();
        for (int t = 0; t < L; t++) {
            s.triDir(C, loop[(size_t)t], loop[(size_t)((t + 1) % L)], outDir, 0.0f, 0.0f);
        }
    }
}

void buildCabin(Sink& s) {
    const float xh = 0.192f;
    const float pz[5] = {-0.21f, 0.03f, 0.03f, -0.015f, -0.21f};
    const float py[5] = {0.05f, 0.05f, 0.18f, 0.30f, 0.30f};
    const float sg[2] = {-1.0f, 1.0f};
    for (int a = 0; a < 2; a++) {
        float sx = sg[a];
        V3 P[5];
        for (int t = 0; t < 5; t++) P[t] = v3(sx * xh, py[t], pz[t]);
        for (int t = 1; t <= 3; t++) {
            s.triDir(P[0], P[t], P[t + 1], v3(sx, 0.0f, 0.0f), 1.0f, 0.0f);
        }
    }
    auto pt = [&](float x, float y, float z) -> V3 { return v3(x, y, z); };
    s.quadDir(pt(-xh, 0.05f, -0.21f), pt(xh, 0.05f, -0.21f), pt(xh, 0.05f, 0.03f),
              pt(-xh, 0.05f, 0.03f), v3(0.0f, -1.0f, 0.0f), 1.0f, 0.0f);
    s.quadDir(pt(-xh, 0.05f, -0.21f), pt(xh, 0.05f, -0.21f), pt(xh, 0.30f, -0.21f),
              pt(-xh, 0.30f, -0.21f), v3(0.0f, 0.0f, -1.0f), 1.0f, 0.0f);
    s.quadDir(pt(-xh, 0.05f, 0.03f), pt(xh, 0.05f, 0.03f), pt(xh, 0.18f, 0.03f),
              pt(-xh, 0.18f, 0.03f), v3(0.0f, 0.0f, 1.0f), 1.0f, 0.0f);
    V3 nSl = norm3(v3(0.0f, 0.375f, 1.0f));
    s.quadDir(pt(-xh, 0.18f, 0.03f), pt(xh, 0.18f, 0.03f), pt(xh, 0.30f, -0.015f),
              pt(-xh, 0.30f, -0.015f), nSl, 1.0f, 0.0f);
    s.quadDir(pt(-xh, 0.30f, -0.21f), pt(xh, 0.30f, -0.21f), pt(xh, 0.30f, -0.015f),
              pt(-xh, 0.30f, -0.015f), v3(0.0f, 1.0f, 0.0f), 1.0f, 0.0f);

    auto slantPt = [&](float x, float y, float off) -> V3 {
        float z = 0.03f - 0.375f * (y - 0.18f);
        return v3(x, y, z) + nSl * off;
    };
    const float paneX[2][2] = {{-0.165f, -0.012f}, {0.012f, 0.165f}};
    for (int a = 0; a < 2; a++) {
        float x0 = paneX[a][0];
        float x1 = paneX[a][1];
        s.quadDir(slantPt(x0, 0.196f, 0.0022f), slantPt(x1, 0.196f, 0.0022f),
                  slantPt(x1, 0.284f, 0.0022f), slantPt(x0, 0.284f, 0.0022f), nSl, 2.0f, 0.0f);
    }
    s.quadDir(slantPt(-0.012f, 0.196f, 0.0034f), slantPt(0.012f, 0.196f, 0.0034f),
              slantPt(0.012f, 0.284f, 0.0034f), slantPt(-0.012f, 0.284f, 0.0034f), nSl, 1.0f, 0.0f);

    const float zb = -0.158f;
    const float zf = -0.032f;
    const float zc = -0.095f;
    const float yb = 0.088f;
    const float ys = 0.188f;
    const float rad = 0.063f;
    for (int a = 0; a < 2; a++) {
        float sx = sg[a];
        float xo = sx * (xh + 0.0018f);
        std::vector<V3> lp;
        lp.push_back(v3(xo, yb, zf));
        lp.push_back(v3(xo, yb, zb));
        lp.push_back(v3(xo, ys, zb));
        for (int ai = 1; ai <= 8; ai++) {
            float th = kPi - (float)ai * (kPi / 8.0f);
            lp.push_back(v3(xo, ys + rad * std::sin(th), zc + rad * std::cos(th)));
        }
        V3 Cc = v3(xo, 0.165f, zc);
        int L = (int)lp.size();
        for (int t = 0; t < L; t++) {
            s.triDir(Cc, lp[(size_t)t], lp[(size_t)((t + 1) % L)], v3(sx, 0.0f, 0.0f), 2.0f, 0.0f);
        }
    }

    const float pcy = 0.205f;
    {
        const float R = 0.030f;
        const float tube = 0.0075f;
        const float cz = -0.2135f;
        const int NT = 30;
        const int NP = 14;
        auto TP = [&](int i, int j) -> V3 {
            float th = 2.0f * kPi * (float)i / (float)NT;
            float ps = 2.0f * kPi * (float)j / (float)NP;
            float rr = R + tube * std::cos(ps);
            return v3(rr * std::cos(th), pcy + rr * std::sin(th), cz + tube * std::sin(ps));
        };
        auto TN = [&](int i, int j) -> V3 {
            float th = 2.0f * kPi * (float)i / (float)NT;
            float ps = 2.0f * kPi * (float)j / (float)NP;
            return v3(std::cos(ps) * std::cos(th), std::cos(ps) * std::sin(th), std::sin(ps));
        };
        for (int i = 0; i < NT; i++) {
            for (int j = 0; j < NP; j++) {
                emitTriChecked(s, TP(i, j), TP(i + 1, j), TP(i + 1, j + 1),
                               TN(i, j), TN(i + 1, j), TN(i + 1, j + 1), 2.0f, 0.0f);
                emitTriChecked(s, TP(i, j), TP(i + 1, j + 1), TP(i, j + 1),
                               TN(i, j), TN(i + 1, j + 1), TN(i, j + 1), 2.0f, 0.0f);
            }
        }
        V3 Cb = v3(0.0f, pcy, -0.2145f);
        for (int i = 0; i < NT; i++) {
            float th0 = 2.0f * kPi * (float)i / (float)NT;
            float th1 = 2.0f * kPi * (float)(i + 1) / (float)NT;
            V3 p0 = v3(0.031f * std::cos(th0), pcy + 0.031f * std::sin(th0), -0.2145f);
            V3 p1 = v3(0.031f * std::cos(th1), pcy + 0.031f * std::sin(th1), -0.2145f);
            s.triDir(Cb, p0, p1, v3(0.0f, 0.0f, -1.0f), 2.0f, 0.0f);
        }
    }
}

struct IdxPair {
    int a;
    int b;
};

struct AccumMesh {
    std::vector<V3> pos;
    std::vector<V3> nrm;
    struct Tri {
        int a;
        int b;
        int c;
    };
    std::vector<Tri> tris;

    void quad(int a, int b, int c, int d) {
        tris.push_back({a, b, c});
        tris.push_back({a, c, d});
    }
    void emit(Sink& s, float mat, float grp, const std::vector<IdxPair>& merges) {
        nrm.assign(pos.size(), v3(0.0f, 0.0f, 0.0f));
        for (int t = 0; t < (int)tris.size(); t++) {
            Tri tr = tris[(size_t)t];
            V3 fn = cross3(pos[(size_t)tr.b] - pos[(size_t)tr.a], pos[(size_t)tr.c] - pos[(size_t)tr.a]);
            nrm[(size_t)tr.a] = nrm[(size_t)tr.a] + fn;
            nrm[(size_t)tr.b] = nrm[(size_t)tr.b] + fn;
            nrm[(size_t)tr.c] = nrm[(size_t)tr.c] + fn;
        }
        for (int t = 0; t < (int)nrm.size(); t++) nrm[(size_t)t] = norm3(nrm[(size_t)t]);
        for (int t = 0; t < (int)merges.size(); t++) {
            IdxPair pr = merges[(size_t)t];
            V3 m = norm3(nrm[(size_t)pr.a] + nrm[(size_t)pr.b]);
            nrm[(size_t)pr.a] = m;
            nrm[(size_t)pr.b] = m;
        }
        for (int t = 0; t < (int)tris.size(); t++) {
            Tri tr = tris[(size_t)t];
            V3 fn = cross3(pos[(size_t)tr.b] - pos[(size_t)tr.a], pos[(size_t)tr.c] - pos[(size_t)tr.a]);
            if (dot3(fn, fn) < 1e-18f) continue;
            s.tri(pos[(size_t)tr.a], pos[(size_t)tr.b], pos[(size_t)tr.c],
                  nrm[(size_t)tr.a], nrm[(size_t)tr.b], nrm[(size_t)tr.c], mat, grp);
        }
    }
};

void buildPropBlade(Sink& s, float phase) {
    const int NS = 16;
    const int NC = 14;
    V3 hubC = v3(0.0f, -0.100f, -0.605f);
    V3 Rh = v3(std::cos(phase), std::sin(phase), 0.0f);
    V3 Th = v3(-std::sin(phase), std::cos(phase), 0.0f);
    V3 Zh = v3(0.0f, 0.0f, 1.0f);
    const float chordXs[7] = {0.0f, 0.2f, 0.45f, 0.7f, 0.88f, 0.96f, 1.0f};
    const float chordYs[7] = {0.046f, 0.066f, 0.075f, 0.069f, 0.050f, 0.034f, 0.016f};
    const float pitchXs[3] = {0.0f, 0.5f, 1.0f};
    const float pitchYs[3] = {0.64f, 0.38f, 0.21f};
    const float thickXs[2] = {0.0f, 1.0f};
    const float thickYs[2] = {0.17f, 0.09f};
    AccumMesh m;
    m.pos.assign((size_t)(2 * NS * NC + 4 * NC), v3(0.0f, 0.0f, 0.0f));
    auto UP = [&](int i, int j) -> int { return i * NC + j; };
    auto LP = [&](int i, int j) -> int { return NS * NC + i * NC + j; };
    auto TU = [&](int j) -> int { return 2 * NS * NC + j; };
    auto TL = [&](int j) -> int { return 2 * NS * NC + NC + j; };
    auto RU = [&](int j) -> int { return 2 * NS * NC + 2 * NC + j; };
    auto RL = [&](int j) -> int { return 2 * NS * NC + 3 * NC + j; };
    for (int i = 0; i < NS; i++) {
        float sf = (float)i / (float)(NS - 1);
        float r = 0.024f + sf * (0.0905f - 0.024f);
        float chord = interpCtrl(sf, chordXs, chordYs, 7);
        float beta = interpCtrl(sf, pitchXs, pitchYs, 3);
        float tau = interpCtrl(sf, thickXs, thickYs, 2);
        float lag = -0.032f * std::pow(sf, 1.6f);
        float rake = -0.010f * sf * sf;
        V3 CS = hubC + Rh * r + Th * lag + Zh * rake;
        V3 CD = Th * std::cos(beta) + Zh * std::sin(beta);
        V3 FN = Th * (-std::sin(beta)) + Zh * std::cos(beta);
        for (int j = 0; j < NC; j++) {
            float xb = (float)j / (float)(NC - 1);
            float along = (xb - 0.35f) * chord;
            float hc = 0.045f * chord * std::sin(kPi * std::pow(xb, 0.9f));
            float ht = 5.0f * tau * chord * foilBracket(xb);
            V3 base = CS + CD * along + FN * hc;
            m.pos[(size_t)UP(i, j)] = base + FN * ht;
            m.pos[(size_t)LP(i, j)] = base - FN * ht;
        }
    }
    for (int i = 0; i + 1 < NS; i++) {
        for (int j = 0; j + 1 < NC; j++) {
            m.quad(UP(i, j), UP(i + 1, j), UP(i + 1, j + 1), UP(i, j + 1));
            m.quad(LP(i, j), LP(i, j + 1), LP(i + 1, j + 1), LP(i + 1, j));
        }
        m.quad(UP(i, 0), LP(i, 0), LP(i + 1, 0), UP(i + 1, 0));
        m.quad(UP(i, NC - 1), UP(i + 1, NC - 1), LP(i + 1, NC - 1), LP(i, NC - 1));
    }
    for (int j = 0; j < NC; j++) {
        m.pos[(size_t)TU(j)] = m.pos[(size_t)UP(NS - 1, j)];
        m.pos[(size_t)TL(j)] = m.pos[(size_t)LP(NS - 1, j)];
        m.pos[(size_t)RU(j)] = m.pos[(size_t)UP(0, j)];
        m.pos[(size_t)RL(j)] = m.pos[(size_t)LP(0, j)];
    }
    for (int j = 0; j + 1 < NC; j++) {
        m.quad(TU(j), TL(j), TL(j + 1), TU(j + 1));
        m.quad(RU(j), RU(j + 1), RL(j + 1), RL(j));
    }
    std::vector<IdxPair> merges;
    for (int i = 1; i + 1 < NS; i++) {
        merges.push_back({UP(i, 0), LP(i, 0)});
        merges.push_back({UP(i, NC - 1), LP(i, NC - 1)});
    }
    m.emit(s, 3.0f, 1.0f, merges);
}

void buildRudderBlade(Sink& s) {
    const int NY = 12;
    const int NC = 12;
    AccumMesh m;
    m.pos.assign((size_t)(2 * NY * NC), v3(0.0f, 0.0f, 0.0f));
    auto SP = [&](int i, int j) -> int { return i * NC + j; };
    auto PP = [&](int i, int j) -> int { return NY * NC + i * NC + j; };
    for (int i = 0; i < NY; i++) {
        float v = (float)i / (float)(NY - 1);
        float y = lerpf(-0.195f, 0.015f, v);
        float zLE = lerpf(-0.663f, -0.655f, v);
        float zTE = lerpf(-0.730f, -0.719f, v);
        float chord = zLE - zTE;
        float tau = lerpf(0.15f, 0.17f, v);
        for (int j = 0; j < NC; j++) {
            float xb = (float)j / (float)(NC - 1);
            float z = zLE + xb * (zTE - zLE);
            float ht = 5.0f * tau * chord * foilBracket(xb);
            m.pos[(size_t)SP(i, j)] = v3(ht, y, z);
            m.pos[(size_t)PP(i, j)] = v3(-ht, y, z);
        }
    }
    for (int i = 0; i + 1 < NY; i++) {
        for (int j = 0; j + 1 < NC; j++) {
            m.quad(SP(i, j), SP(i, j + 1), SP(i + 1, j + 1), SP(i + 1, j));
            m.quad(PP(i, j), PP(i + 1, j), PP(i + 1, j + 1), PP(i, j + 1));
        }
        m.quad(SP(i, 0), SP(i + 1, 0), PP(i + 1, 0), PP(i, 0));
        m.quad(SP(i, NC - 1), PP(i, NC - 1), PP(i + 1, NC - 1), SP(i + 1, NC - 1));
    }
    for (int j = 0; j + 1 < NC; j++) {
        m.quad(SP(NY - 1, j), SP(NY - 1, j + 1), PP(NY - 1, j + 1), PP(NY - 1, j));
        m.quad(SP(0, j), PP(0, j), PP(0, j + 1), SP(0, j + 1));
    }
    std::vector<IdxPair> merges;
    for (int i = 0; i < NY; i++) {
        merges.push_back({SP(i, 0), PP(i, 0)});
        merges.push_back({SP(i, NC - 1), PP(i, NC - 1)});
    }
    m.emit(s, 0.0f, 2.0f, merges);
}

void buildStack(Sink& s) {
    std::vector<ProfPt> prof = {
        {0.000f, 0.252f}, {0.080f, 0.256f}, {0.087f, 0.282f}, {0.088f, 0.302f},
        {0.083f, 0.326f}, {0.075f, 0.348f}, {0.070f, 0.376f}, {0.068f, 0.420f},
        {0.067f, 0.470f}, {0.067f, 0.505f}, {0.068f, 0.545f}, {0.071f, 0.568f},
        {0.077f, 0.588f}, {0.083f, 0.604f}, {0.086f, 0.615f}, {0.085f, 0.619f},
        {0.078f, 0.620f}, {0.069f, 0.618f}, {0.064f, 0.604f}, {0.061f, 0.582f},
        {0.060f, 0.562f}, {0.058f, 0.556f}, {0.000f, 0.555f},
    };
    std::vector<float> segMats;
    for (int i = 0; i + 1 < (int)prof.size(); i++) {
        segMats.push_back(prof[(size_t)i].t < 0.545f ? 1.0f : 2.0f);
    }
    lathe(s, v3(0.0f, 0.0f, -0.105f), v3(1.0f, 0.0f, 0.0f), v3(0.0f, 0.0f, 1.0f),
          v3(0.0f, 1.0f, 0.0f), prof, 44, segMats, 0.0f, false);
}

void buildHawse(Sink& s) {
    std::vector<ProfPt> prof = {
        {0.000f, 0.000f}, {0.031f, 0.004f}, {0.029f, 0.030f}, {0.027f, 0.065f},
        {0.026f, 0.095f}, {0.025f, 0.108f}, {0.020f, 0.112f}, {0.018f, 0.100f},
        {0.018f, 0.060f}, {0.017f, 0.040f}, {0.000f, 0.038f},
    };
    std::vector<float> segMats;
    for (int i = 0; i + 1 < (int)prof.size(); i++) {
        segMats.push_back(i < 5 ? 0.0f : 2.0f);
    }
    V3 A = norm3(v3(0.0f, std::cos(0.314f), std::sin(0.314f)));
    V3 U = v3(1.0f, 0.0f, 0.0f);
    V3 V = norm3(cross3(U, A));
    lathe(s, v3(0.075f, 0.082f, 0.371f), U, V, A, prof, 28, segMats, 0.0f, false);
}

void buildSternGear(Sink& s) {
    {
        std::vector<ProfPt> prof = {
            {0.000f, 0.000f}, {0.037f, 0.006f}, {0.037f, 0.018f}, {0.028f, 0.024f},
            {0.026f, 0.044f}, {0.023f, 0.052f}, {0.017f, 0.055f}, {0.000f, 0.056f},
        };
        std::vector<float> segMats(prof.size() - 1, 4.0f);
        lathe(s, v3(0.0f, -0.100f, -0.490f), v3(1.0f, 0.0f, 0.0f), v3(0.0f, 1.0f, 0.0f),
              v3(0.0f, 0.0f, -1.0f), prof, 36, segMats, 0.0f, false);
    }
    {
        std::vector<ProfPt> prof = {
            {0.000f, 0.000f}, {0.018f, 0.006f}, {0.018f, 0.098f},
            {0.016f, 0.110f}, {0.010f, 0.116f}, {0.000f, 0.118f},
        };
        std::vector<float> segMats(prof.size() - 1, 4.0f);
        lathe(s, v3(0.0f, -0.100f, -0.486f), v3(1.0f, 0.0f, 0.0f), v3(0.0f, 1.0f, 0.0f),
              v3(0.0f, 0.0f, -1.0f), prof, 28, segMats, 1.0f, false);
    }
    {
        std::vector<ProfPt> prof = {
            {0.000f, 0.000f}, {0.018f, 0.007f}, {0.029f, 0.016f}, {0.033f, 0.026f},
            {0.035f, 0.038f}, {0.034f, 0.052f}, {0.029f, 0.064f}, {0.018f, 0.074f},
            {0.000f, 0.082f},
        };
        std::vector<float> segMats(prof.size() - 1, 3.0f);
        lathe(s, v3(0.0f, -0.100f, -0.562f), v3(1.0f, 0.0f, 0.0f), v3(0.0f, 1.0f, 0.0f),
              v3(0.0f, 0.0f, -1.0f), prof, 36, segMats, 1.0f, true);
    }
    for (int k = 0; k < 3; k++) {
        buildPropBlade(s, 0.5f * kPi + (float)k * (2.0f * kPi / 3.0f));
    }
    chamferedBox(s, v3(0.0f, -0.045f, -0.582f), v3(0.030f, 0.019f, 0.096f), 0.008f, 0.0f, 0.0f);
    {
        std::vector<ProfPt> prof = {
            {0.000f, 0.000f}, {0.027f, 0.003f}, {0.027f, 0.047f}, {0.000f, 0.050f},
        };
        std::vector<float> segMats(prof.size() - 1, 0.0f);
        lathe(s, v3(0.0f, -0.070f, -0.668f), v3(1.0f, 0.0f, 0.0f), v3(0.0f, 0.0f, 1.0f),
              v3(0.0f, 1.0f, 0.0f), prof, 24, segMats, 0.0f, false);
    }
    {
        std::vector<ProfPt> prof = {
            {0.000f, 0.000f}, {0.016f, 0.005f}, {0.016f, 0.200f},
            {0.013f, 0.206f}, {0.000f, 0.210f},
        };
        std::vector<float> segMats(prof.size() - 1, 4.0f);
        lathe(s, v3(0.0f, -0.192f, -0.668f), v3(1.0f, 0.0f, 0.0f), v3(0.0f, 0.0f, 1.0f),
              v3(0.0f, 1.0f, 0.0f), prof, 24, segMats, 2.0f, false);
    }
    buildRudderBlade(s);
}

} // namespace

std::vector<BenchyVertex> buildBenchyMesh() {
    std::vector<BenchyVertex> out;
    out.reserve(32000);
    Sink s;
    s.out = &out;
    buildHull(s);
    buildCabin(s);
    chamferedBox(s, v3(0.0f, 0.115f, 0.19f), v3(0.168f, 0.080f, 0.120f), 0.020f, 1.0f, 0.0f);
    chamferedBox(s, v3(0.0f, 0.110f, -0.370f), v3(0.172f, 0.075f, 0.085f), 0.018f, 1.0f, 0.0f);
    chamferedBox(s, v3(0.0f, 0.3175f, -0.090f), v3(0.222f, 0.0175f, 0.165f), 0.006f, 2.0f, 0.0f);
    buildStack(s);
    buildHawse(s);
    buildSternGear(s);
    return out;
}
