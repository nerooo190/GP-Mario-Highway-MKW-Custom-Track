"""Coral Bay Highway - original coastal track, slot beginner_course.
usage: build_track.py texdir outdir base_szs_dir   (base: itembox.brres + posteffect)"""
import sys, os, json, struct, subprocess, shutil
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkwlib as M
TEX, OUT, BASE = sys.argv[1:4]; HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(11); A = np.array
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
# ============================================================ centre line
SC = 640
CP = [(14, 27, 520), (0, 27.5, 520), (-15, 26, 420), (-26, 18.5, 330), (-26.5, 6, 330), (-19, -4.5, 520), (-18.5, -15, 800),
      (-23.3, -25.5, 1250), (-18, -35, 1800), (-5, -37.5, 2150), (8, -33.5, 2150), (13.5, -22.5, 1700), (12.5, -10.5, 1000),
      (20.5, -2, 900), (32, -1.5, 1350), (41.5, 5.5, 1750), (41, 18, 1300), (29, 26, 640)]
c = A([(x * SC, y, z * SC) for x, z, y in CP], float); c = np.vstack([c, c[:1]])
k = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c[:, [0, 2]], axis=0), axis=1) ** .5 )])
cs = CubicSpline(k, c, bc_type='periodic'); f = cs(np.linspace(0, k[-1], 40001))
sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(f[:, [0, 2]], axis=0), axis=1))]); LEN = sl[-1]
N = int(round(LEN / 480)); DS = LEN / N
def P0(s): s = np.asarray(s, float) % LEN; return np.stack([np.interp(s, sl, f[:, i]) for i in range(3)], -1)
def tan(s): d = P0(np.asarray(s) + 60) - P0(np.asarray(s) - 60); d[..., 1] = 0; return d / np.linalg.norm(d, axis=-1, keepdims=True)
def right(s): t = tan(s); return np.stack([-t[..., 2], 0 * t[..., 0], t[..., 0]], -1)
def at(s, o, h=0): p = P0(s) + right(s) * np.asarray(o)[..., None]; p[..., 1] += h; return p
SS = np.arange(N) * DS; hd = np.unwrap(np.arctan2(tan(SS)[:, 0], tan(SS)[:, 2])); curv = np.gradient(hd, DS)
_, near = cKDTree(f[:, [0, 2]]).query(c[:, [0, 2]]); sc = sl[near]            # arc position of control points
print(f'length {LEN:.0f}  min radius {1/np.abs(curv).max():.0f}  max slope {np.abs(np.gradient(P0(SS)[:,1],DS)).max():.3f}')
FIN = 1500.
def rngw(a, b, s, e=1200): s = np.asarray(s, float) % LEN; return ss(a - e, a, s) * (1 - ss(b, b + e, s))
PIER = (sc[3] - 3600, sc[4] + 400); CH0 = sc[3] + 1500; CH1 = CH0 + 2000; RAMP = CH0 - 1500
CH0, CH1, RAMP = [round(x / DS) * DS for x in (CH0, CH1, RAMP)]
TUN = [round(x / DS) * DS for x in (sc[8] + 2500, sc[10] + 1500)]
BRI = [round(x / DS) * DS for x in (sc[13] + 2600, sc[16] + 500)]
def halfw(s): return 2100 + 250 * rngw(LEN - 4000, LEN, s) + 250 * rngw(0, 5000, s) + 150 * rngw(*BRI, s)
def shw(s): return 1300 * (1 - rngw(*BRI, s)) * (1 - .55 * rngw(*TUN, s)) * (1 - .55 * rngw(*PIER, s))
inb = lambda s, r: (r[0] - 1 <= s < r[1] - 1)
# ================================================================ shading
SUN = A([.42, .78, .46]); SUN /= np.linalg.norm(SUN); AMB, SUNC = A([.56, .61, .72]), A([.56, .50, .38]); ALPHA = ('frond', 'foliage', 'shrub', 'tuft', 'pennant')
class Grp:
    def __init__(s, name, tex, bone=0): s.name, s.tex, s.bone, s.q, s.t = name, tex, bone, [], []
G = {}
def grp(tex, bone=0):
    n = tex if not bone else f'{tex}{bone}'; return G.setdefault(n, Grp(n, tex, bone))
def add(tex, pts, uv, tint=(1, 1, 1), nrm=None, bone=0, light=None, cast=True, ao=None):
    """pts (n,k,3) k=3|4; nrm (n,k,3)|None flat; light: fixed rgb (skips sun)"""
    pts = np.asarray(pts, float); uv = np.broadcast_to(np.asarray(uv, float), pts.shape[:2] + (2,))
    if nrm is None:
        n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]); n2 = np.cross(pts[:, 2] - pts[:, 0], pts[:, -1] - pts[:, 0])
        n = n + (n2 if pts.shape[1] == 4 else 0); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; nrm = np.repeat(n[:, None], pts.shape[1], 1)
    col = np.broadcast_to(np.asarray(tint, float), pts.shape)
    g = grp(tex, bone); (g.q if pts.shape[1] == 4 else g.t).append(dict(p=pts, uv=uv, n=np.broadcast_to(nrm, pts.shape), c=col, l=light, cast=cast and light is None, ao=ao))
def strip(tex, R, U, V, **kw):
    """R (n,m,3) rows along the track; quads oriented rows->cols; U (m) V (n)"""
    R = np.asarray(R, float); n, m = R.shape[:2]; U = np.broadcast_to(U, (n, m)); V = np.broadcast_to(np.asarray(V, float)[:, None] if np.ndim(V) == 1 else V, (n, m))
    uv = np.stack([U, V], -1); I = lambda X: np.stack([X[:-1, :-1], X[:-1, 1:], X[1:, 1:], X[1:, :-1]], 2).reshape(-1, 4, X.shape[-1])
    for key in ('tint', 'nrm', 'light'):
        if key in kw and np.ndim(kw[key]) == 3: kw[key] = I(np.asarray(kw[key]))
    if kw.pop('smooth', False):
        a = np.gradient(R, axis=0) if n > 1 else 0; b = np.gradient(R, axis=1); nn = np.cross(b, a); nn /= np.linalg.norm(nn, axis=2, keepdims=True) + 1e-9; kw['nrm'] = I(nn)
    add(tex, I(R), I(uv), **kw)
def box(tex, cen, size, yaw=0, uvs=None, tint=(1, 1, 1), bone=0, bottom=False, light=None):
    x, y, z = A(size) / 2; v = A([(sx * x, sy * y, sz * z) for sy in (-1, 1) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); cc, s_ = np.cos(yaw), np.sin(yaw)
    v = v @ A([[cc, 0, -s_], [0, 1, 0], [s_, 0, cc]]) + A(cen); F = [(1, 0, 4, 5), (3, 2, 6, 7), (2, 1, 5, 6), (0, 3, 7, 4), (7, 6, 5, 4)] + ([(0, 1, 2, 3)] if bottom else [])
    u = []
    for i, _ in enumerate(F):
        a, b = uvs if uvs else (1, 1); u.append([(0, b), (a, b), (a, 0), (0, 0)])
    add(tex, v[A(F)], A(u, float), tint=tint, bone=bone, light=light)
def tube(tex, path, rad, n=6, uvs=(1, 1), tint=(1, 1, 1), bone=0, cap=False, light=None):
    path = np.asarray(path, float); rad = np.broadcast_to(rad, len(path)); d = np.gradient(path, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); R = []
    for p, q, r in zip(path, d, rad):
        a = np.cross(q, [0, 0, 1] if abs(q[2]) < .9 else [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(q, a); th = np.linspace(0, 2 * np.pi, n + 1); R.append(p + r * (np.cos(th)[:, None] * a + np.sin(th)[:, None] * b))
    R = A(R); nr = R - path[:, None]; nr /= np.linalg.norm(nr, axis=2, keepdims=True) + 1e-9
    strip(tex, R, np.linspace(0, uvs[0], n + 1), np.linspace(0, uvs[1], len(path)), nrm=nr, tint=tint, bone=bone, **({'light': light} if light is not None else {}))
def poly_uv(q): return A([(0, 1), (1, 1), (1, 0), (0, 0)], float)[None].repeat(q, 0)
KT, KF = [], []
def kcl(quads, flag, face=None):
    """face: desired normal direction per quad (n,3) or vector"""
    q = np.asarray(quads, float).reshape(-1, 4, 3); face = np.broadcast_to(face, (len(q), 3))
    for a, fc in zip(q, face):
        for t in (a[[0, 1, 2]], a[[0, 2, 3]]):
            n = np.cross(t[1] - t[0], t[2] - t[0])
            if np.linalg.norm(n) < 200: continue
            KT.append(t if n @ fc > 0 else t[::-1]); KF.append(flag)
def kstrip(R, flag, face=(0, 1, 0)):
    R = np.asarray(R); q = np.stack([R[:-1, :-1], R[:-1, 1:], R[1:, 1:], R[1:, :-1]], 2); kcl(q, flag, face if np.ndim(face) == 1 else np.repeat(face[:-1], R.shape[1] - 1, 0))
# ================================================================ terrain
px = f[::40]; T2 = cKDTree(px[:, [0, 2]]); SP = sl[::40]
from shapely.geometry import Polygon; from shapely import contains_xy
PG = Polygon(px[:, [0, 2]]).buffer(0)
def vn(x, z, cell, seed):
    x, z = x / cell, z / cell; i, j = np.floor(x).astype(int), np.floor(z).astype(int); u, v = x - i, z - j; u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    H = lambda a, b: (np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453) % 1
    return (H(i, j) * (1 - u) + H(i + 1, j) * u) * (1 - v) + (H(i, j + 1) * (1 - u) + H(i + 1, j + 1) * u) * v
bs = np.linspace(BRI[0], BRI[1], 40); BT = cKDTree(P0(bs)[:, [0, 2]])
def ground(x, z):
    q = np.stack([x, z], -1); d, i = T2.query(q); s = SP[i]; yr = px[i, 1]; ins = contains_xy(PG, x, z)
    nz = vn(x, z, 5200, 1) * .65 + vn(x, z, 2100, 2) * .35; north = ss(-2000, -15000, z)
    hin = yr * .6 + 200 + (900 + 2600 * north) * nz * ss(3000, 9000, d) + 1300 * ss(5000, 11000, d) * nz
    hout = np.where(True, (yr + 250) * (1 - ss(2500, 9000, d)) - 700 * ss(3500, 9500, d), 0) * (1 - north) + north * (yr + 4200 * nz * ss(3200, 8500, d) - 9500 * ss(9000, 20000, d))
    T = np.where(ins, hin, hout); bd, _ = BT.query(q); bay = (1 - ss(4500, 8800, bd)); T = T * (1 - bay) - 900 * bay
    c0 = halfw(s) + shw(s) + 250; w = ss(0, 4200, d - c0); br = rngw(BRI[0] + 900, BRI[1] - 900, s, 900)
    return np.where(d < 14000, (yr - 170) * (1 - w) + T * w, T) * (1 - br) + T * br, d, s, c0
GS = 1150; gx = np.arange(-34000, 40001, GS); gz = np.arange(-38000, 30001, GS); X, Z = np.meshgrid(gx, gz); H, D, S_, C0 = ground(X, Z)
corr = (D < C0 - 1500) & ~((S_ > BRI[0] + 1500) & (S_ < BRI[1] - 1500)); V3 = np.stack([X, H, Z], -1).astype(float)
nn = np.cross(np.gradient(V3, axis=0), np.gradient(V3, axis=1)); nn /= np.linalg.norm(nn, axis=2, keepdims=True); 
Q = lambda a: np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], 2).reshape((-1, 4) + a.shape[2:])
qp, qn, qc = Q(V3), Q(nn), Q(corr); keep = ~qc.all(1) & (qp[..., 1].max(1) > -160); steep = qn[..., 1].mean(1); hm = qp[..., 1].mean(1)
kind = np.where((steep < .80) | (hm > 3300), 2, np.where(hm < 360, 1, 0))
for i, (tx, sc_) in enumerate((('grass', 2400), ('sand', 2800), ('rock', 4200))):
    m = keep & (kind == i); p = qp[m]; uv = p[..., [0, 2]] / sc_ if i < 2 else np.stack([(p[..., 0] + p[..., 2]) / sc_, -p[..., 1] / sc_], -1)
    add(tx, p, uv, nrm=qn[m], tint=(1, 1, 1) if i != 1 else (1.0, .97, .92))
# sea: fine near the coast, coarse far away
sx = np.concatenate([[-80000, -62000, -48000], np.arange(-40000, 46001, 4300), [54000, 66000, 80000]]); sz = np.concatenate([[-80000, -62000, -50000], np.arange(-42000, 38001, 4300), [46000, 60000, 80000]])
XX, ZZ = np.meshgrid(sx, sz); dd = np.hypot(XX, ZZ); far = ss(30000, 80000, dd)[..., None]; W3 = np.stack([XX, 0 * XX, ZZ], -1)
strip('water', W3.transpose(1, 0, 2), (sz / 3000)[None].repeat(len(sx), 0), (sx / 3000)[:, None].repeat(len(sz), 1), light=(A([.86, .95, 1.]) * (1 - far) + A([.92, 1., 1.]) * far).transpose(1, 0, 2))
# =============================================================== corridor
sN = np.arange(N + 1) * DS; isbr = A([inb(s, BRI) for s in sN[:-1]]); istu = A([inb(s, TUN) for s in sN[:-1]]); ispi = A([inb(s, PIER) for s in sN[:-1]]); isch = A([inb(s, (RAMP, CH1)) for s in sN[:-1]])
def runs(m):
    out = []; i = 0
    while i < N:
        if m[i]:
            j = i
            while j < N and m[j]: j += 1
            out.append(sN[i:j + 1]); i = j
        else: i += 1
    return out
def tunl(s, off=0):  # interior light of the tunnel per arc position
    e = np.minimum(np.abs(s - TUN[0]), np.abs(s - TUN[1])); inside = ((s > TUN[0] + 1) & (s < TUN[1] - 1)).astype(float); lamp = .5 + .5 * np.cos((s - TUN[0]) / 1920 * 2 * np.pi)
    g = np.exp(-e / 1700)[..., None]; return inside, A([.50, .44, .40]) + A([.42, .33, .18]) * lamp[..., None] * .8 + g * A([.35, .4, .45])
def road(ss_, tex, lat, dv, h=0, U=None, tint=(1, 1, 1)):
    hw = halfw(ss_); o = np.stack([hw * l for l in lat], 1); R = at(ss_[:, None].repeat(len(lat), 1), o, h); U = (A(lat) + 1) / 2 if U is None else U; nr = np.zeros_like(R); nr[..., 1] = 1
    ins, L = tunl(ss_)
    if ins.max() > 0: strip(tex, R, U, -ss_ / dv, light=np.clip(L, 0, 1)[:, None].repeat(len(lat), 1))
    else: strip(tex, R, U, -ss_ / dv, nrm=nr, tint=tint, cast=tex == 'deck')
LAT = np.linspace(-1, 1, 9)
for m, tx, dv in ((~isbr & ~ispi & ~istu, 'road', 2200), (istu, 'road', 2200), (isbr, 'deck', 2200), (ispi & ~isch, 'planks', 1100)):
    for r_ in runs(m): L_ = LAT if tx == 'deck' else LAT[::2]; road(r_, tx, L_, dv, U=(L_ + 1) * 2 if tx == 'planks' else None)
for r_ in runs(~isch): hw = halfw(r_); kstrip(at(r_[:, None].repeat(3, 1), np.stack([-hw, 0 * hw, hw], 1)), 0x00)
for side in (-1, 1):
    a = np.ones(N, bool)
    for m, shoulder in ((~isbr & ~istu, 1), (istu, 2), (isbr, 0)):
        for r_ in runs(m):
            hw, sh = halfw(r_), shw(r_); fc = -side * right(r_); ins, L = tunl(r_); lk = dict(light=np.clip(L, 0, 1)[:, None].repeat(2, 1)) if shoulder == 2 else {}; up = {} if lk else dict(nrm=A([0, 1, 0]))
            if shoulder:   # kerb and shoulder
                e = [(hw - 40, 14), (hw + 210, 26)]; R = np.stack([at(r_, side * o, h) for o, h in e], 1); strip('kerb', R[:, ::side], [0, 1], r_ / 1500, cast=False, **up, **lk)
                Rk = np.stack([at(r_, side * hw), at(r_, side * (hw + 210), 22)], 1); kstrip(Rk, 0x00)
                south = (P0(r_)[:, 2] > -1500); mat = 'sand' if south.mean() > .5 else 'grass'
                cut = np.nonzero(np.diff(south.astype(int)))[0]; seg = np.split(np.arange(len(r_)), cut + 1); 
                for g_ in seg:
                    g_ = np.append(g_, g_[-1] + 1) if g_[-1] + 1 < len(r_) else g_
                    if len(g_) < 2: continue
                    R = np.stack([at(r_[g_], side * (hw[g_] + 200), 18), at(r_[g_], side * (hw[g_] + 200 + sh[g_] / 2), 45), at(r_[g_], side * (hw[g_] + sh[g_] + 60), 20)], 1)
                    lk2 = dict(light=np.clip(L[g_], 0, 1)[:, None].repeat(3, 1)) if lk else {}; mt = 'sand' if south[g_[0]] else 'grass'
                    strip(mt, R[:, ::side], (A([0, .5, 1]) * .6)[::side], r_[g_] / 2400, cast=False, **up, **lk2)
                R = np.stack([at(r_, side * (hw + 200), 20), at(r_, side * (hw + sh + 60), 24)], 1); kstrip(R, 0x02)
            o = hw + sh   # rail
            low = -500 if shoulder == 1 else -20
            H_ = 330 if shoulder != 2 else 420
            for (o1, h1), (o2, h2), v1, v2, tx, tn in (((o, -10), (o, H_), .98, .02, 'rail', 1), ((o, H_), (o + 130, H_), 0, 0, 'plain', (1, .96, .88)), ((o + 130, H_), (o + 130, low), .02, .98, 'rail', .92)):
                if shoulder == 2 and o1 is not o: continue
                R = np.stack([at(r_, side * o1, h1), at(r_, side * o2, h2)], 1); strip(tx, R[:, ::-side], A([v1, v2])[None, ::-side].repeat(len(r_), 0), (r_ / 1920)[:, None].repeat(2, 1), tint=np.ones(3) * tn, **lk) if tx == 'plain' else None
                if tx == 'rail':
                    uv_u = (r_ / 1920)[:, None].repeat(2, 1); uv_v = A([v1, v2])[None].repeat(len(r_), 0); fl = -side if o1 is o else side
                    strip('rail', R[:, ::fl], uv_u, uv_v[:, ::fl], tint=np.ones(3) * tn, **lk)
            R = np.stack([at(r_, side * o, -60), at(r_, side * o, 1700)], 1); kstrip(R, 0x0C, fc)
            if shoulder != 2:
                for h1, o1 in ((-420, 4500),): R = np.stack([at(r_, side * (o + 40), h1), at(r_, side * (o + o1), h1)], 1); kstrip(R, 0x10)
# --- tidal channel: ramp, water, bed that climbs back onto the pier
def ramp_y(s): return 430 * ((s - RAMP) / (CH0 - RAMP)) ** 1.25
r_ = np.linspace(RAMP, CH0, 5); hw = halfw(r_); R = np.stack([at(r_, l * hw) + A([0, 1, 0]) * ramp_y(r_)[:, None] for l in LAT], 1); strip('boost', R, (LAT + 1) * 1.5, -(r_ - RAMP) / 1000, smooth=True, cast=False); kstrip(R[:, [0, 8]], 0x2007)
lip = np.stack([R[-1], R[-1] * [1, 0, 1] + [0, 60, 0]], 0); strip('planks', lip, (LAT + 1) * 2, [0, .5], tint=(.8, .8, .8))
for sd in (0, 8): q = R[:, sd]; strip('planks', np.stack([q, at(r_, (LAT[sd]) * hw, -40)], 1), [0, .4], r_ / 1100)
r_ = np.linspace(CH0, CH1, 8); hw = halfw(r_); bed = lambda s: -260 + 262 * ss(CH1 - 1100, CH1, s)
R = np.stack([at(r_, l * hw) + A([0, 1, 0]) * bed(r_)[:, None] for l in LAT], 1); strip('sand', R, (LAT + 1) * .8, r_ / 2600, smooth=True, cast=False, tint=(.86, .93, .95)); kstrip(R[:, [0, 4, 8]], 0x02)
R = np.stack([at(r_[:7], l * hw[:7], -150) for l in LAT], 1); strip('water', R, (LAT + 1) * .9, r_[:7] / 2600, light=A([.92, 1, 1]))
# --- boost pads
PADS = [(6200, 0, 700), (sc[5] + 1500, -900, 650), (TUN[1] + 2200, 800, 650), (BRI[0] + 6500, -1100, 650), (BRI[0] + 6500, 1100, 650), (sc[17] - 2500, 0, 700)]
for s0, o, w in PADS:
    r_ = np.linspace(s0, s0 + 1500, 4); R = np.stack([at(r_, o - w + 0 * r_, 9), at(r_, o + w + 0 * r_, 9)], 1); strip('boost', R, [0, 1], -(r_ - s0) / 750, light=A([1, 1, 1])); R[..., 1] -= 3; kstrip(R, 0x06)
# --- finish line
r_ = A([FIN - 170, FIN + 170]); hw = halfw(r_); R = np.stack([at(r_, l * hw, 8) for l in LAT], 1); strip('finish', R, (LAT + 1) * 4, [1, 0], nrm=A([0, 1, 0]), cast=False)
# =============================================================== tunnel
r_ = np.append(np.arange(TUN[0], TUN[1], DS), TUN[1]); o = halfw(r_) + shw(r_); ins, L = tunl(r_ + 0); a = np.linspace(0, np.pi, 11)
prof = np.stack([-np.cos(a), np.sin(a) ** .8], 1); inner = np.stack([at(r_, o * p[0]) + A([0, 1, 0]) * (350 + 2050 * p[1]) for p in prof], 1); lt = np.clip(L, 0, 1)[:, None] * (.72 + .28 * (1 - prof[:, 1]))[None, :, None]
strip('tunnel', inner, np.linspace(0, 3, 11), r_ / 1900, light=lt)
off = A([-9500, -7200, -5200, -3700, -2000, 0, 2000, 3700, 5200, 7200, 9500], float); hgt = A([-1500, 900, 2300, 3100, 3700, 4000, 3700, 3100, 2300, 900, -1500], float); ed = ss(0, 4200, np.minimum(r_ - TUN[0], TUN[1] - r_))
outer = np.stack([at(r_, x * (.42 + .58 * ed), 0) for x in off], 1); outer[..., 1] += np.where(np.abs(off) < 9000, 2650 + (hgt - 2650) * (.35 + .65 * ed)[:, None], -900) if False else (hgt[None] * (.75 + .25 * ed)[:, None]) + (vn(outer[..., 0], outer[..., 2], 1900, 5) - .5) * 900 * ed[:, None]
for tx, a_, b_ in (('rock', 0, 3), ('grass', 3, 7), ('rock', 7, 10)): strip(tx, outer[:, a_:b_ + 1][:, ::-1][:, ::-1], np.arange(b_ - a_ + 1) * .7, r_ / 3000, smooth=True)
for e, d_ in ((0, 1), (-1, -1)):
    lip2 = inner[e] * .86 + outer[e] * .14; q = np.stack([inner[e], lip2], 0); add('steel', np.stack([q[0, :-1], q[0, 1:], q[1, 1:], q[1, :-1]], 1)[:, ::d_], [[(0, 0), (1, 0), (1, .5), (0, .5)][::d_]] * 10, tint=(1, .97, .92), cast=False, light=A([.96, .90, .82]))
    q = np.stack([lip2, outer[e]], 0); add('rock', np.stack([q[0, :-1], q[0, 1:], q[1, 1:], q[1, :-1]], 1)[:, ::d_], np.stack([q[0, :-1], q[0, 1:], q[1, 1:], q[1, :-1]], 1)[:, ::d_][..., [0, 1]] / 3000)
for s0 in np.arange(TUN[0] + 1920, TUN[1] - 500, 1920):
    for sd in (-1, 1): h_ = tan(s0); box('plain', at(s0, sd * (halfw(s0) + shw(s0) - 90), 1050), (60, 130, 620), np.arctan2(h_[0], h_[2]), light=A([1, .92, .62]))
# =============================================================== bridge
r_ = np.append(np.arange(BRI[0], BRI[1], DS), BRI[1]); o = halfw(r_) + 130; und = np.stack([at(r_, o, -20), at(r_, o * .8, -420), at(r_, -o * .8, -420), at(r_, -o, -20)], 1); strip('steel', und[:, ::-1], [0, .5, 3.5, 4], r_ / 1000, tint=(.86, .93, .96))
mid = (BRI[0] + BRI[1]) / 2; PY = [BRI[0] + (BRI[1] - BRI[0]) * .30, BRI[0] + (BRI[1] - BRI[0]) * .70]
for s0 in PY:
    y0 = P0(s0)[1]; t = tan(s0); yaw = np.arctan2(t[0], t[2]); W0 = halfw(s0) + 420
    tops = []
    for sd in (-1, 1):
        a_, b_ = at(s0, sd * (W0 + 250)), at(s0, sd * (W0 - 500)); a_[1] = -500; b_[1] = y0 + 6200; tube('steel', [a_ + (b_ - a_) * k_ for k_ in (0, .25, .5, .75, .97)], [430, 390, 340, 290, 240], 8, (4, 8), tint=(1, .97, .92)); tube('plain', [a_ + (b_ - a_) * k_ for k_ in (.965, .97, 1.03, 1.035)], [240, 300, 300, 20], 8, tint=(1, .52, .43)); tube('plain', b_ + np.outer([230, 330, 430], [0, 1, 0]), [30, 110, 20], 7, light=A([1, .45, .35])); tops.append(b_)
        for j in range(1, 7):
            for dr in (-1, 1): 
                e = at(s0 + dr * j * 950, sd * (halfw(s0) + 60), 330); p = b_ - A([0, 250 + 260 * (6 - j), 0]); tube('plain', [p, e], 24, 3, light=A([.95, .42, .34]))
    for h_ in (3300, 6000): box('steel', (tops[0] + tops[1]) / 2 * [1, 0, 1] + [0, y0 + h_, 0], (2 * W0 - 700, 420, 360), yaw, (8, .5), tint=(1, .56, .47), bottom=True)
for s0 in np.arange(BRI[0] + 1500, BRI[1] - 800, 3000):
    if min(abs(s0 - PY[0]), abs(s0 - PY[1])) > 1400: q = P0(s0); t = tan(s0); box('plain', (q[0], (q[1] - 400) / 2 - 300, q[2]), (2600, q[1] + 200, 500), np.arctan2(t[0], t[2]), tint=(.86, .9, .92))
# ================================================================= props
def gy(x, z): return float(ground(A([float(x)]), A([float(z)]))[0][0])
def palm(p, h=1500, seed=0):
    r = np.random.default_rng(seed); a = r.random() * 6.28; b = h * (.12 + .20 * r.random()); u = np.linspace(0, 1, 5); path = p + np.stack([np.cos(a) * b * u ** 2, h * u, np.sin(a) * b * u ** 2], 1); path[0, 1] -= 60; tube('trunk', path[[0, 1, 2, 4]], [120, 78, 62, 58], 5, (1, 5)); top = path[-1]; nl = 8
    for j in range(2): t = a + j * 2.6; tube('plain', top + A([np.cos(t) * 62, -40, np.sin(t) * 62]) + np.outer([-48, 40], [0, 1, 0]), [48, 40], 3, tint=(.52, .34, .18))
    for i in range(nl):
        up = i % 3 == 0; t = a + i * 2 * np.pi / nl + r.random() * .25; d = A([np.cos(t), 0, np.sin(t)]); s_ = A([-d[2], 0, d[0]]); L_ = (930 + 260 * r.random()) * (.86 if up else 1); w = A([150, 270, 260, 150]); u = A([0, .34, .68, 1]); k1, k2 = (.95, 1.05) if up else (.52, 1.08)
        c_ = top + d * (L_ * (u - .12 * u ** 2))[:, None] + A([0, 1, 0]) * (L_ * (k1 * u - k2 * u ** 2))[:, None]; dn = A([0, 1, 0]) * w[:, None] * .52
        R = np.stack([c_ - s_ * w[:, None] - dn, c_, c_ + s_ * w[:, None] - dn], 1); n_ = np.zeros_like(R); n_[..., 1] = .85; n_ += d * .4; g_ = .84 + .22 * r.random(); sh_ = np.linspace(.78, 1.05, 4)[:, None, None] * A([g_, 1, g_]); strip('frond', R, u[:, None].repeat(3, 1), A([0, .5, 1])[None].repeat(4, 0), nrm=n_ / np.linalg.norm(n_, axis=2, keepdims=True), tint=np.broadcast_to(sh_, R.shape))
def clear(p, m=500):
    d, i = T2.query(p[[0, 2]]); s = SP[i]; return d > halfw(s) + shw(s) + m and d > 0
def spot(s, o, m=350):
    p = at(s, o); p[1] = gy(p[0], p[2]); return p if clear(p, m) and p[1] > 15 and not inb(s, TUN) and not inb(s, BRI) else None
npalm = 0
for i, s in enumerate(np.arange(800, LEN, 1500)):
    for sd in (-1, 1):
        dens = 1 if P0(s)[2] > -9000 else .35
        if rng.random() < dens * .82:
            o = halfw(s) + shw(s) + 550 + 900 * rng.random(); p = spot(s, sd * o)
            if p is not None: palm(p, 1300 + 700 * rng.random(), i * 2 + (sd > 0)); npalm += 1
def cards(tex, cen, w, h, n, seed, tint=(1, 1, 1), dark=.62):
    """crossed alpha cards with spherical normals"""
    r = np.random.default_rng(seed); a0 = r.random() * 3.14
    for j in range(n):
        a = a0 + j * np.pi / n; e = A([np.cos(a), 0, np.sin(a)]); q = A([cen - e * w / 2 - [0, h / 2, 0], cen + e * w / 2 - [0, h / 2, 0], cen + e * w / 2 + [0, h / 2, 0], cen - e * w / 2 + [0, h / 2, 0]]); nr = q - cen + [0, h * .35, 0]; nr /= np.linalg.norm(nr, axis=1, keepdims=True); t = np.outer([dark, dark, 1, 1], tint); add(tex, [q], [[(0, 1), (1, 1), (1, 0), (0, 0)]], nrm=nr[None], tint=t[None])
def tree(p, h, seed):
    r = np.random.default_rng(seed); tube('trunk', p + np.outer([-60, h * .35, h * .62], [0, 1, 0]), [120, 80, 45], 5, (1, 3)); g = A([.86 + .2 * r.random(), 1, .82 + .2 * r.random()]); a = r.random() * 6
    cards('foliage', p + [0, h * .80, 0], h * .95, h * .72, 3, seed, g)
    for j in range(3): t = a + j * 2.09; cards('foliage', p + A([np.cos(t) * h * .27, h * (.58 + .07 * j), np.sin(t) * h * .27]), h * .66, h * .52, 2, seed + j, g * .95)
nt = 0
for i in range(900):
    p = A([rng.uniform(-22000, 26000), 0, rng.uniform(-27000, 16000)]); y = gy(p[0], p[2])
    if nt < 60 and y > 420 and clear(p, 900) and T2.query(p[[0, 2]])[0] < 8500 and not inb(SP[T2.query(p[[0, 2]])[1]], (TUN[0] - 3000, TUN[1] + 3000)): p[1] = y; tree(p, 1200 + 800 * rng.random(), i); nt += 1
PAST = [(1, .72, .66), (1, .90, .62), (.70, .92, .86), (.78, .84, 1), (1, .97, .90), (.98, .78, .88)]
def house(p, yaw, w, d, h, i):
    cc, s_ = np.cos(yaw), np.sin(yaw); X1, Z1 = A([cc, 0, -s_]), A([s_, 0, cc]); g0 = 560; fl = max(2, round((h - g0) / 420)); h = g0 + fl * 420; bw, bd = max(2, round(w / 420)) / 4, max(2, round(d / 420)) / 4; o_ = (i % 4) / 4
    def ring(y0, y1, gx, tex, vt, vb, tint, ur):
        c_ = [p - X1 * (w / 2 + gx) - Z1 * (d / 2 + gx), p + X1 * (w / 2 + gx) - Z1 * (d / 2 + gx), p + X1 * (w / 2 + gx) + Z1 * (d / 2 + gx), p - X1 * (w / 2 + gx) + Z1 * (d / 2 + gx)]
        for k_ in range(4): a_, b_ = c_[(k_ + 1) % 4], c_[k_]; u_ = (bw if k_ % 2 == 0 else bd) * ur; add(tex, [[a_ + [0, y0, 0], b_ + [0, y0, 0], b_ + [0, y1, 0], a_ + [0, y1, 0]][::1]], [[(o_, vb), (o_ + u_, vb), (o_ + u_, vt), (o_, vt)]], tint=tint)
        return c_
    ring(-500, 0, 30, 'plain', 0, 0, (.72, .68, .62), 1); ring(0, g0, 0, 'shop', 0, 1, (1, 1, 1), 1); ring(g0, h, 0, 'house', 0, fl / 4, PAST[i % 6], 1)
    ring(g0 - 30, g0 + 30, 45, 'plain', 0, 0, (1, .97, .9), 1); ring(h - 40, h + 40, 70, 'plain', 0, 0, (1, .97, .9), 1)
    e = 130; a_, b_, c_, d_ = [p + [0, h + 40, 0] + X1 * sx * (w / 2 + e) + Z1 * sz * (d / 2 + e) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; rh = 420 + 90 * (i % 3); r1, r2 = p + [0, h + 40 + rh, 0] - X1 * w * .26, p + [0, h + 40 + rh, 0] + X1 * w * .26; rt = (1, 1, 1) if i % 3 else (.50, .92, 1.0); U_ = w / 700; V_ = 1.3
    add('roof', [[d_, c_, r2, r1], [b_, a_, r1, r2]], [[(0, V_), (U_, V_), (U_ * .76, 0), (U_ * .24, 0)]] * 2, tint=rt); add('roof', [[c_, b_, r2], [a_, d_, r1]], [[(0, V_), (d / 700, V_), (d / 1400, 0)]] * 2, tint=rt)
    q = p + X1 * w * .24 + Z1 * d * .20 + [0, h + rh * .75, 0]; box('plain', q, (150, 420, 150), yaw, tint=(.86, .60, .50)); box('plain', q + [0, 220, 0], (200, 50, 200), yaw, tint=(1, .97, .9))
i = 0
for s in np.concatenate([np.arange(sc[17] - 3000, LEN, 1900), np.arange(2800, 9500, 1900)]):
    for row in (0, 1):
        p = spot(s + row * 700, halfw(s) + shw(s) + 1500 + row * 2300, 900); t = tan(s)
        if p is not None: house(p, np.arctan2(t[0], t[2]) + np.pi / 2, 1680 if i % 2 else 1260, 1260, 1500 + 1100 * rng.random() + row * 900, i); i += 1
def umbrella(p, i):
    tube('plain', [p, p + [0, 420, 0]], 14, 3, tint=(1, 1, .95)); t = np.linspace(0, 2 * np.pi, 11); q = p + [0, 380, 0] + np.stack([np.cos(t) * 330, 0 * t, np.sin(t) * 330], 1); c1 = [(1, .45, .36), (.12, .68, .68), (1, .72, .25)][i % 3]
    for j in range(10): add('plain', [[q[j + 1], q[j], p + [0, 560, 0]]], np.zeros(2), tint=c1 if j % 2 else (1, .97, .9))
    box('plain', p + [420, 40, 0], (260, 40, 620), i, tint=(1, .97, .9))
nu = 0
for s in np.concatenate([np.arange(1200, sc[3], 900), np.arange(LEN - 7000, LEN, 900)]):
    p = spot(s, -(halfw(s) + shw(s) + 1300 + 1500 * rng.random()), 700)
    if p is not None and p[1] > 30: umbrella(p, nu); nu += 1
def sign(s, sd, tile, w=1900, h=950):
    p = at(s, sd * (halfw(s) + shw(s) + 420)); t = tan(s); r = right(s); d = -t * .92 - r * sd * .38; d /= np.linalg.norm(d); x = np.cross([0, 1, 0], d); y0 = p[1] + 620
    for e in (-.36, .36): tube('plain', [p + x * w * e - [0, 400, 0], p + x * w * e + [0, 640, 0]], 45, 4, tint=(.45, .52, .58))
    u, v = (tile % 2) * .5, (tile // 2) * .5; q = A([p - x * w / 2, p + x * w / 2, p + x * w / 2, p - x * w / 2]); q[:, 1] = [y0, y0, y0 + h, y0 + h]; add('boards', [q], [[(u + .002, v + .498), (u + .498, v + .498), (u + .498, v + .002), (u + .002, v + .002)]]); add('plain', [(q - d * 40)[::-1]], np.zeros(2), tint=(.45, .52, .58))
for j, (s, sd) in enumerate(((3800, 1), (5600, 1), (7400, 1), (9200, 1), (LEN - 2600, 1), (LEN - 5200, 1), (sc[5] - 800, -1), (TUN[0] - 3500, -1), (sc[12] + 1500, -1))): sign(s, sd, j % 4)
# corner arrows, on the outside of real bends
last = -9e9
for i in range(N):
    s = SS[i]
    if abs(curv[i]) > 1 / 9500 and s - last > 1450 and not inb(s, TUN) and not inb(s, BRI):
        turn = -np.sign(curv[i]); sd = -turn; last = s; p = at(s, sd * (halfw(s) + shw(s) - 40), 380); d = -tan(s) * .75 - right(s) * sd * .66; d /= np.linalg.norm(d); x = np.cross([0, 1, 0], d); w = 1000; q = A([p - x * w / 2, p + x * w / 2, p + x * w / 2, p - x * w / 2]); q[2:, 1] += 500; uv = [(0, 1), (1, 1), (1, 0), (0, 0)] if turn < 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]; add('arrow', [q], [uv], light=A([1, 1, 1]))
print('palms', npalm, 'trees', nt, 'umbrellas', nu)
ns = ng = 0
for s in np.arange(300, LEN, 620):
    for sd in (-1, 1):
        if inb(s, TUN) or inb(s, BRI) or rng.random() < .22: continue
        o = halfw(s) + shw(s) + 330 + 130 * rng.random(); p = at(s, sd * o); y = gy(p[0], p[2]); 
        if not clear(p, 150): continue
        p[1] = max(y, P0(s)[1] - 170); sea_ = P0(s)[2] > -1500 and sd < 0
        if sea_ or rng.random() < .25: cards('tuft', p + [0, 200, 0], 560, 440, 2, ns, (1, 1, 1), .8); ng += 1
        else: cards('shrub', p + [0, 270, 0], 780, 640, 2, ns, (1, 1, 1), .72)
        ns += 1
def lamp(s, sd):
    r = right(s); p = at(s, sd * (halfw(s) + shw(s) + 180)); q = -r * sd; tube('steel', [p - [0, 300, 0], p + [0, 160, 0], p + [0, 200, 0], p + [0, 1500, 0]], [75, 70, 38, 30], 5, (1, 4), tint=(.30, .62, .66)); a = np.linspace(0, np.pi * .62, 4); arc_ = p + [0, 1500, 0] + np.outer(300 * (1 - np.cos(a)), q) + np.outer(300 * np.sin(a), [0, 1, 0]); tube('steel', arc_, 28, 3, (1, 1), tint=(.30, .62, .66)); e = arc_[-1]; tube('plain', e + np.outer([40, -20, -60], [0, 1, 0]), [30, 120, 130], 5, tint=(.25, .55, .6)); tube('plain', e + np.outer([-60, -100, -125], [0, 1, 0]), [105, 80, 5], 5, light=A([1, .96, .78]))
for i, s in enumerate(np.concatenate([np.arange(900, sc[2], 2400), np.arange(sc[17] - 1500, LEN - 800, 2400), np.arange(BRI[0] + 700, BRI[1], 2400)])):
    for sd in (-1, 1): lamp(s, sd)
for s in (FIN - 3200, FIN + 2300, FIN + 4600):   # pennant strings between tall masts
    w_ = halfw(s) + shw(s) + 200; m_ = [at(s, sd * w_) for sd in (-1, 1)]
    for q in m_: tube('steel', [q - [0, 300, 0], q + [0, 2250, 0]], [60, 36], 6, (1, 5)); tube('plain', q + np.outer([2230, 2300, 2370], [0, 1, 0]), [10, 80, 10], 6, tint=(1, .78, .25))
    x_ = np.linspace(-w_, w_, 13); dr = 2180 - 420 * (1 - (x_ / w_) ** 2); tp_ = np.stack([at(s, a, b) for a, b in zip(x_, dr)]); strip('pennant', np.stack([tp_, tp_ - [0, 300, 0]], 1), np.stack([np.linspace(0, 3, 13)] * 2, 1), A([0, 1])[None].repeat(13, 0), light=A([.98, .98, .98]))
print('shrubs', ns - ng, 'grass tufts', ng)
# start gate
hw0 = halfw(FIN) + shw(FIN) + 60; t = tan(FIN); yaw = np.arctan2(t[0], t[2]); y0 = P0(FIN)[1]
for sd in (-1, 1): p = at(FIN, sd * hw0); tube('steel', p + np.outer([-200, 0, 260, 300, 2380, 2420, 2500], [0, 1, 0]), [340, 340, 320, 215, 190, 270, 270], 10, (4, 6), tint=(1, .97, .92)); tube('plain', p + np.outer([900, 910, 1150, 1160], [0, 1, 0]), [206, 226, 224, 202], 10, tint=(1, .48, .40)); tube('plain', p + [0, 2500, 0] + np.outer([0, 150, 330, 480], [0, 1, 0]), [300, 380, 300, 20], 8, tint=(1, .78, .25))
n_ = 13; o = np.linspace(-hw0, hw0, n_); arc = 1750 + 480 * (1 - (o / hw0) ** 2)
for sg in (-1, 1):
    b_ = np.stack([at(FIN + sg * 90, x, h) for x, h in zip(o, arc)]); tt = b_ + [0, 820, 0]; R = np.stack([b_, tt], 1); U = np.linspace(0, 1, n_); U = U if sg < 0 else 1 - U; strip('banner', R[:, ::-sg], U[:, None].repeat(2, 1), A([1, 0])[None, ::-sg].repeat(n_, 0), light=A([1, 1, 1]) if sg < 0 else A([.85, .85, .9]))
# grandstand on the land side
for s in (LEN - 900, 700, 2300):
    for k_ in range(5): t = tan(s); box('plain', at(s, halfw(s) + shw(s) + 700 + k_ * 330, 150 + k_ * 210), (330, 420 + 0 * k_, 1450), np.arctan2(t[0], t[2]), tint=(1, .97, .9) if k_ % 2 else (.12, .62, .64))
# lighthouse on the headland after the bridge
LH = at(BRI[1] + 2500, -7600); LH[1] = 0
tube('rock', LH + np.outer([-300, 250, 520], [0, 1, 0]), [2700, 2000, 1500], 9, (5, 1)); add('grass', [[LH + [1500 * np.cos(a_), 520, 1500 * np.sin(a_)], LH + [0, 580, 0], LH + [1500 * np.cos(a_ + .698), 520, 1500 * np.sin(a_ + .698)]] for a_ in np.arange(9) * .698], [[0, 0], [1, 0], [0, 1]])
for j in range(6): tube('plain', LH + np.outer([520 + j * 620, 520 + j * 620 + 620], [0, 1, 0]), [620 - j * 45, 620 - (j + 1) * 45], 10, tint=(1, .97, .92) if j % 2 else (.10, .58, .62))
tube('plain', LH + np.outer([4240, 4330, 4330], [0, 1, 0]) + [[0, 0, 0], [0, 0, 0], [0, 1, 0]], [520, 520, 1], 10, tint=(.25, .32, .4)); tube('plain', LH + np.outer([4330, 4900], [0, 1, 0]), 270, 8, light=A([1, .95, .6])); tube('plain', LH + np.outer([4900, 5350], [0, 1, 0]), [420, 5], 10, tint=(1, .52, .43))
# waterfall next to the descent, sea stacks, distant islands
wf = at(TUN[1] + 5200, -(halfw(0) + 4300)); wy = P0(TUN[1] + 5200)[1]; r0 = right(TUN[1] + 5200); t0 = tan(TUN[1] + 5200); base = max(gy(wf[0], wf[2]), wy - 300)
cl = [wf - r0 * d_ + t0 * o_ + A([0, h_, 0]) for h_ in (0, 1) for d_, o_ in ((0, 0),)]
g_ = np.linspace(-3200, 3200, 9); hh = A([600, 2100, 3000, 3300, 3350, 3300, 2900, 1900, 500]); dp = A([-900, -300, 0, 250, 300, 250, 0, -300, -900]); ft = np.stack([wf - r0 * x + t0 * o_ for x, o_ in zip(dp, g_)]) * [1, 0, 1]
rows = np.stack([ft + [0, 1, 0] * A([wy - 700])[:, None], ft - r0 * 150 + np.outer(wy + hh * .6, [0, 1, 0]), ft - r0 * 500 + np.outer(wy + hh, [0, 1, 0]), ft - r0 * 3200 + np.outer(wy - 900 + 0 * hh, [0, 1, 0])], 1); rows[:, :3] += (np.random.default_rng(8).random((9, 3, 3)) - .5) * [420, 260, 420]; strip('rock', rows[:, ::-1], A([2.0, 1.0, .7, 0])[::-1], g_ / 3200, smooth=True)
for j_ in range(7): q_ = rows[1 + j_, 2] + [0, 170, 0]; cards('foliage', q_ + (-r0 * 350), 820, 620, 2, 950 + j_)
fr = np.stack([wf + r0 * (60 + 40) + t0 * o_ for o_ in (-900, 0, 900)]) * [1, 0, 1]; R = np.stack([fr + [0, wy + 3250, 0] - r0 * 350, fr + [0, wy + 1900, 0] + r0 * 30, fr + [0, wy - 100, 0] + r0 * 260, fr + [0, wy - 500, 0] + r0 * 300], 0); strip('fall', R, [0, 1, 2], [0, .8, 1.9, 2.2], light=A([.96, 1, 1]))
pb = [wf + r0 * 260 + t0 * o_ for o_ in (-1000, -500, 0, 500, 1000)]; pc = wf + r0 * 750; pl = max(gy(q[0], q[2]) for q in pb + [pc, pc + r0 * 500]) + 60
th = np.linspace(0, 2 * np.pi, 15); ring = np.stack([pc + t0 * 1700 * np.cos(a_) + r0 * 1050 * np.sin(a_) for a_ in th]); ring[:, 1] = pl
add('water', [[ring[i_ + 1], ring[i_], pc * [1, 0, 1] + [0, pl, 0]] for i_ in range(14)], [[(np.cos(th[i_ + 1]) * .6, np.sin(th[i_ + 1]) * .4), (np.cos(th[i_]) * .6, np.sin(th[i_]) * .4), (0, 0)] for i_ in range(14)], light=A([.95, 1, 1]))
strip('rock', np.stack([ring + (ring - pc * [1, 0, 1] - [0, pl, 0]) * k_ + A([0, h_, 0]) for k_, h_ in ((0, -10), (.05, 90), (.14, 60), (.42, -330), (.75, -900))]) + (np.random.default_rng(5).random((5, 14, 1)) * 170 * A([0, .15, .6, 1, 1])[:, None, None])[:, list(range(14)) + [0]] * A([1, .5, 1]), th * .8, [0, .15, .3, .7, 1.2], smooth=True)
for j_ in range(9): a_ = 3.5 + j_ * .75; q_ = pc + t0 * 2300 * np.cos(a_) + r0 * 1500 * np.sin(a_); q_[1] = max(gy(q_[0], q_[2]), pl - 380) + 250; cards('shrub' if j_ % 2 else 'foliage', q_, 900, 700, 2, 900 + j_)
for i_, q in enumerate(pb): tube('foam', q * [1, 0, 1] + np.outer([pl - 60, pl + 90, pl + 200, pl + 260], [0, 1, 0]), [330, 300, 190, 10], 7, light=A([1, 1, 1]))
def cone(tex, p, rad, h, n, sd, tint=(1, 1, 1), k=3):
    r = np.random.default_rng(sd); u = np.linspace(0, 1, k + 1); th = np.linspace(0, 2 * np.pi, n + 1); w = r.random((k + 1, n)) * .35 + .8; w = np.concatenate([w, w[:, :1]], 1); R = p + np.stack([np.cos(th)[None] * w * rad * (1 - u[:, None] ** 1.5 * .93), (u[:, None] * h * w ** (u[:, None] < 1)) - 200, np.sin(th)[None] * w * rad * (1 - u[:, None] ** 1.5 * .93)], -1); strip(tex, R[:, ::-1], np.linspace(0, 6, n + 1), u * 2, tint=tint)
for j, (x, z, r_, h_) in enumerate(((34500, 2500, 900, 2300), (36500, 8500, 1200, 3100), (37500, -5500, 800, 1800), (-26500, 13500, 800, 1500), (-28000, 2500, 1100, 2400), (6000, 25500, 700, 900))): cone('rock', A([x, 0, z], float), r_, h_, 8, j)
for j in range(11): 
    a_ = -1.2 + j * .42; d_ = 58000 + 9000 * (j % 3); cone('grass', A([d_ * np.cos(a_), 0, d_ * np.sin(a_)]), 6500 + 2500 * (j % 4), 3000 + 1700 * (j % 3), 11, 40 + j, tint=(.72, .86, 1.0))
# ============================================================ moving parts
BON = [('course', None, (0, 0, 0))]; CHR = {}; LP = 480
def bone(n, p, par=0): BON.append((n, par, tuple(float(x) for x in p))); return len(BON) - 1
sk = lambda fn: M.smooth_keys(fn, LP, 16); W_ = 2 * np.pi / LP
for j, (x, z) in enumerate(((31500, 22500), (36500, 17500), (39500, 24500))):
    b0 = A([x, 0, z], float); tube('plain', b0 + np.outer([-300, 3000, 6200], [0, 1, 0]), [230, 160, 110], 8, tint=(1, 1, 1)); tube('plain', b0 + np.outer([-200, 260], [0, 1, 0]), [420, 330], 8, tint=(1, .78, .25)); yw = .75 * np.pi + .2 * j; d = A([np.sin(yw), 0, np.cos(yw)]); hub = b0 + [0, 6250, 0] - d * 0; box('plain', hub, (260, 260, 700), yw); hp = hub - d * 460; k_ = bone(f'Rotor{j}', hp)
    X_ = A([1., 0, 0]); D_ = A([0, 0, 1.])
    tube('plain', np.outer([-150, 160], D_), [150, 60], 6, bone=k_, tint=(1, .52, .43))
    for q_ in range(3):
        a_ = q_ * 2 * np.pi / 3; e = A([np.cos(a_), np.sin(a_), 0]); g = A([-np.sin(a_), np.cos(a_), 0]); pts = np.stack([np.stack([e * l - g * w0, e * l + g * w1 + D_ * 60 * (1 - l / 3000)]) for l, w0, w1 in ((60, 60, 60), (700, 70, 240), (3000, 20, 70))]); strip('plain', pts, [0, 1], [0, .5, 1], bone=k_, light=A([.97, .98, 1])); strip('plain', pts[2:0:-1] * 1.0 if 0 else np.stack([pts[1:, 0] * [.98, .98, 1], pts[1:, 0] + g * 12 if 0 else pts[1:, 0]], 1), [0, 1], [0, 1], bone=k_, light=A([.9, .92, .95])) if 0 else None
    CHR[f'Rotor{j}'] = dict(r=[0., float(np.degrees(yw)), [(0, 0, 360 * 2 / LP), (LP, 720, 360 * 2 / LP)]], t=[float(v) for v in hp])
def boat(j, x, z, yw):
    k_ = bone(f'Boat{j}', (x, 0, z)); u = np.linspace(-1, 1, 6); w = 230 * (1 - np.clip(u, 0, 1) ** 2.2); w[0] = 170; R = np.stack([np.stack([w * -1, 0 * u + 190, u * 800], 1), np.stack([w * -.6, 0 * u - 90, u * 700], 1), np.stack([w * .6, 0 * u - 90, u * 700], 1), np.stack([w, 0 * u + 190, u * 800], 1)], 1); hc = [(1, .45, .36), (.12, .62, .66), (.18, .32, .55), (1, .75, .3)][j % 4]
    strip('plain', R, np.zeros(4), np.zeros(6), bone=k_, tint=hc); strip('trunk', np.stack([R[:, 0], R[:, 3]], 1)[:, ::-1] - [0, 25, 0], [0, 1], u * 2, bone=k_); tube('plain', [[0, 100, 60], [0, 1900, 60]], 22, 4, bone=k_, tint=(.95, .9, .8))
    add('plain', [[(0, 1850, 40), (0, 330, 40), (150, 330, -760)], [(0, 1700, 90), (90, 330, 760), (0, 330, 90)]], np.zeros(2), bone=k_, light=A([1, .98, .93])); add('plain', [[(4, 1150, 38), (4, 900, 38), (100, 900, -465)]], np.zeros(2), bone=k_, light=A(hc))
    ph = j * 1.3; CHR[f'Boat{j}'] = dict(r=[sk(lambda s: 2.2 * np.sin(2 * W_ * s + ph)), float(yw), sk(lambda s: 4 * np.sin(3 * W_ * s + ph))], t=[sk(lambda s: x + 700 * np.sin(W_ * s + ph) * np.sin(np.radians(yw))), sk(lambda s: 25 * np.sin(4 * W_ * s + ph)), sk(lambda s: z + 700 * np.sin(W_ * s + ph) * np.cos(np.radians(yw)))])
for j, b_ in enumerate(((10500, 23800, 70), (-7500, 25200, 110), (24500, 7000, 20), (28500, -8200, 140), (-25500, 8500, 10))): boat(j, *b_)
def gulls(j, x, y, z, R0):
    k_ = bone(f'Gulls{j}', (x, y, z)); wl = []
    for q_ in range(4):
        a_ = q_ * 1.45; c_ = A([R0 * np.cos(a_), 160 * np.sin(q_ * 2.1), R0 * np.sin(a_)]); d = A([-np.sin(a_), 0, np.cos(a_)]); r = A([np.cos(a_), 0, np.sin(a_)]); up = A([0, 1, 0]); wh = A([1, 1, 1]); add('plain', [[c_ - d * 130, c_ + r * 34, c_ + d * 150], [c_ - d * 130, c_ + d * 150, c_ - r * 34]], np.zeros(2), bone=k_, light=wh * .96)
        for sd in (-1, 1): add('plain', [[c_ + d * 70, c_ - d * 40, c_ + r * sd * 200 + up * 90 - d * 30, c_ + r * sd * 200 + up * 90 + d * 50]], np.zeros(2), bone=k_, light=wh); add('plain', [[c_ + r * sd * 200 + up * 90 + d * 50, c_ + r * sd * 200 + up * 90 - d * 30, c_ + r * sd * 400 + up * 40 - d * 80]], np.zeros(2), bone=k_, light=wh * .62)
    CHR[f'Gulls{j}'] = dict(r=[0., [(0, 0, -360 / LP), (LP, -360, -360 / LP)], 0.], t=[float(x), sk(lambda s: y + 180 * np.sin(2 * W_ * s)), float(z)])
p = P0(5000); gulls(0, p[0], p[1] + 2300, p[2] + 3500, 1700); p = P0(CH0); gulls(1, p[0], p[1] + 2300, p[2], 1500); p = P0(mid); gulls(2, p[0], p[1] + 3000, p[2], 2100)
# ========================================================= bake and export
def allp(sel): return [d for g in G.values() if g.bone == 0 for L in (g.q, g.t) for d in L if sel(d)]
sx_ = np.cross([0, 1, 0], SUN); sx_ /= np.linalg.norm(sx_); sy_ = np.cross(SUN, sx_); RS, ORG = 40., 52000.; DM = np.full((2600, 2600), -1e9, np.float32)
def raster(tri):
    u = (tri @ sx_ + ORG) / RS; v = (tri @ sy_ + ORG) / RS; w = tri @ SUN
    for (a0, a1, a2), (b0, b1, b2), (c0, c1, c2) in zip(u, v, w):
        den = (b1 - b2) * (a0 - a2) + (a2 - a1) * (b0 - b2)
        if abs(den) < 1e-6: continue
        x0, x1, y0_, y1 = max(int(min(a0, a1, a2)), 0), min(int(max(a0, a1, a2)) + 1, 2599), max(int(min(b0, b1, b2)), 0), min(int(max(b0, b1, b2)) + 1, 2599)
        if x1 < x0 or y1 < y0_: continue
        xx, yy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0_, y1 + 1)); l0 = ((b1 - b2) * (xx - a2) + (a2 - a1) * (yy - b2)) / den; l1 = ((b2 - b0) * (xx - a2) + (a0 - a2) * (yy - b2)) / den; l2 = 1 - l0 - l1; m = (l0 >= -.02) & (l1 >= -.02) & (l2 >= -.02)
        z_ = np.where(m, l0 * c0 + l1 * c1 + l2 * c2, -1e9); s_ = DM[y0_:y1 + 1, x0:x1 + 1]; np.maximum(s_, z_, out=s_)
for d in allp(lambda d: d['cast']):
    p = d['p']; p = p[np.abs(p[:, 0, 0]) < 45000]; raster(p[:, :3]); 
    if p.shape[1] == 4: raster(p[:, [0, 2, 3]])
def shadow(p):
    out = np.zeros(p.shape[:-1])
    for a_, b_ in ((0, 0), (3, 1), (-3, -1), (1, -3), (-1, 3)):
        u = np.clip(((p @ sx_ + ORG) / RS + a_).round().astype(int), 0, 2599); v = np.clip(((p @ sy_ + ORG) / RS + b_).round().astype(int), 0, 2599); out += DM[v, u] > p @ SUN + 170
    return 1 - out / 5
shapes, names, maxy = [], [], 0
USED = []
for g in G.values():
    pos, uv, col, idxq, idxt = [], [], [], [], []; n0 = 0
    for L, ix in ((g.q, idxq), (g.t, idxt)):
        for d in L:
            p, n = d['p'], d['n']
            if d['l'] is not None: cc = np.broadcast_to(d['l'], p.shape) * d['c']
            else:
                nd = n @ SUN; nd = np.clip(nd, 0, 1) if g.tex not in ALPHA else np.abs(nd) * .5 + .5; sh = shadow(p + n * 60) if g.bone == 0 and len(p) else 1
                hemi = (.78 + .22 * n[..., 1:2]); cc = d['c'] * (AMB * hemi + SUNC * (nd * sh)[..., None])
            pos.append(p.reshape(-1, 3)); uv.append(d['uv'].reshape(-1, 2)); col.append(np.clip(cc, 0, 1).reshape(-1, 3)); ix.append(np.arange(n0, n0 + p.shape[0] * p.shape[1])); n0 += p.shape[0] * p.shape[1]
    pos, uv, col = np.vstack(pos), np.vstack(uv), np.vstack(col); pos = np.round(pos, 1) + 0.; uv = np.round(uv, 3) + 0.; ci = np.c_[(col * 63).round() * 255 / 63, np.full(len(col), 255)].round().astype(np.uint8)
    up, ip = np.unique(pos, axis=0, return_inverse=True); uc, ic = np.unique(ci, axis=0, return_inverse=True); uu, iu = np.unique(uv, axis=0, return_inverse=True); I = np.stack([ip.ravel(), ic.ravel(), iu.ravel()], 1)
    tx = g.tex; tx in USED or USED.append(tx)
    shapes.append(dict(name=g.name, mat=tx, bone=g.bone, pos=up, clr=uc, uv=uu, quads=I[np.concatenate(idxq)] if idxq else np.zeros((0, 3), int), tris=I[np.concatenate(idxt)] if idxt else np.zeros((0, 3), int)))
for s in shapes: s['mat'] = USED.index(s['mat'])
tpl = {n[:-4]: open(f'{HERE}/template/{n}', 'rb').read() for n in os.listdir(f'{HERE}/template') if n.endswith('.bin')}
am = tpl['mat_tex'].replace(b'\x61\xf3\x3f\x00\x00', b'\x61\xf3\x1e\xff\x80'); assert am != tpl['mat_tex']; tpl['mat_alpha'] = am[:0x1c] + b'\0' + am[0x1d:]
NM = dict(plain=0, sky=0); FM = dict(sky='rgb565', plain='rgb565'); cache = OUT + '/../texcache'; os.makedirs(cache, exist_ok=True)
def tw(n): return n, M.tex_writer(n, M.encode_tex(f'{TEX}/{n}.png', FM.get(n, 'cmpr'), NM.get(n, 4), cache))
ex = np.vstack([s['pos'] for s in shapes if s['bone'] == 0]); ex = [*ex.min(0), *ex.max(0)]; info = {}
def w_course(B): info['faces'] = M.write_mdl0(B, 'course', BON, [(t, t, 'mat_alpha' if t in ALPHA else 'mat_tex', 1, 1, 1 if t == 'plain' else 5) for t in USED], shapes, tpl, ex)[1]
SRT = dict(water=(1, 1), boost=(0, 8), fall=(0, -10))
F = {}
F['course_model.brres'] = M.write_brres({'3DModels(NW4R)': [('course', w_course)], 'Textures(NW4R)': [tw(t) for t in USED], 'AnmTexSrt(NW4R)': [('course', lambda B: M.write_srt0(B, 'course', LP, SRT))], 'AnmChr(NW4R)': [('course', lambda B: M.write_chr0(B, 'course', LP, CHR))]})
# sky dome
el = np.concatenate([[-90, -35, -12], np.linspace(-4, 90, 11)]); az = np.linspace(0, 360, 25); RR = 90000; E_, A_ = np.radians(el)[:, None], np.radians(az)[None]; dome = np.stack([np.cos(E_) * np.cos(A_), np.sin(E_) * np.ones_like(A_), np.cos(E_) * np.sin(A_)], -1) * RR; vv = np.interp(el, [-90, -4, 0, 90], [1, .66, .62, 0]); I = []
pp = dome.reshape(-1, 3); uu = np.stack([(az / 360)[None].repeat(len(el), 0), vv[:, None].repeat(25, 1)], -1).reshape(-1, 2); ix = np.arange(len(pp)).reshape(len(el), 25); q = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1); skyshape = dict(name='sky', mat=0, bone=0, pos=pp, clr=A([[255] * 4]), uv=uu, quads=np.stack([q, 0 * q, q], 1), tris=np.zeros((0, 3), int))
tpl['mat_sky'] = tpl['mat_tex'].replace(b'\x61\x40\x00\x00\x17', b'\x61\x40\x00\x00\x07'); assert tpl['mat_sky'] != tpl['mat_tex']
F['vrcorn_model.brres'] = M.write_brres({'3DModels(NW4R)': [('vrcorn', lambda B: M.write_mdl0(B, 'vrcorn', [('vrcorn', None, (0, 0, 0))], [('sky', 'sky', 'mat_sky', 1, 0, 1)], [skyshape], tpl, [-RR, -RR, -RR, RR, RR, RR]))], 'Textures(NW4R)': [tw('sky')]})
# minimap ribbon
r_ = np.linspace(0, LEN, 241); R = np.stack([at(r_, 0 * r_ - 1000), at(r_, 0 * r_ + 1000)], 1) * [1, 0, 1]; pp = R.reshape(-1, 3); ix = np.arange(len(pp)).reshape(-1, 2); q = np.stack([ix[:-1, 0], ix[:-1, 1], ix[1:, 1], ix[1:, 0]], 1).reshape(-1, 1); mn, mx = pp.min(0), pp.max(0); half = max(mx[0] - mn[0], mx[2] - mn[2]) / 2 + 6000; cx, cz = (mn[0] + mx[0]) / 2, (mn[2] + mx[2]) / 2
F['map_model.brres'] = M.write_brres({'3DModels(NW4R)': [('map', lambda B: M.write_mdl0(B, 'map', [('map', None, (0, 0, 0)), ('posLD', 0, (cx - half, 0, cz + half)), ('posRU', 0, (cx + half, 0, cz - half))], [('MAP1', None, 'mat_flat', 0, 0, 0)], [dict(name='Ribbon', mat=0, bone=0, pos=pp, clr=None, uv=None, quads=q, tris=np.zeros((0, 1), int))], tpl, [*mn, *mx]))]})
for n, d in F.items(): open(f'{OUT}/{n}', 'wb').write(d); print(n, len(d), info if n[0] == 'c' else '')
shutil.copy(BASE + '/itembox.brres', OUT); shutil.copytree(BASE + '/posteffect', OUT + '/posteffect', dirs_exist_ok=True)
# =================================================================== KCL
g_ = np.linspace(-45000, 45000, 7); QQ = [[(g_[i], -450, g_[j]), (g_[i + 1], -450, g_[j]), (g_[i + 1], -450, g_[j + 1]), (g_[i], -450, g_[j + 1])] for i in range(6) for j in range(6)]; kcl(QQ, 0x10, (0, 1, 0))
M.write_kcl(OUT + '/course.kcl', KT, KF); print('kcl tris', len(KT), os.path.getsize(OUT + '/course.kcl'))
# =================================================================== KMP
B_ = struct.pack; deg = lambda v: float(np.degrees(np.arctan2(v[0], v[2]))); K = {}
K['KTPT'] = ([B_('>6fhH', *at(FIN - 500, 0, 30), 0, deg(tan(FIN)), 0, -1, 0)], 0)
nE = 84; sE = FIN + np.arange(nE) * LEN / nE; look = 2600; cur = np.interp((sE + 1200) % LEN, SS, np.convolve(np.r_[curv[-9:], curv, curv[:9]], np.ones(19) / 19, 'valid')); lat = np.clip(-cur * 9.5e6, -900, 900); lat[A([inb(s % LEN, (RAMP - 2500, CH1 + 500)) for s in sE])] = 0
pE = at(sE, lat, 40)
for i, s in enumerate(sE % LEN):
    if RAMP <= s <= CH0: pE[i, 1] += ramp_y(s)
grp1 = lambda n: ([B_('>BB6B6BH', 0, n, *([0] + [255] * 5), *([0] + [255] * 5), 0)], 0)
K['ENPT'] = ([B_('>4fHBB', *p, 10, 0, 0, 0) for p in pE], 0); K['ITPT'] = ([B_('>4fHH', *p, 12, 0, 0) for p in pE], 0); K['ENPH'] = K['ITPH'] = grp1(nE)
nC = 58; sC = FIN + np.arange(nC) * LEN / nC; keyi = {round(j * nC / 12): j for j in range(12)}; JG = []; ck = []; rid = -1
for i, s in enumerate(sC):
    if i % 3 == 0:
        sj = s + 60
        if inb(sj % LEN, (RAMP - 2500, CH1 + 200)): sj = CH1 + 900 if False else RAMP - 3200
        JG.append(B_('>6fHh', *at(sj, 0, 60), 0, deg(tan(sj)), 0, len(JG), -1))
    w = 4300; l_, r2 = at(s, -w), at(s, w); ck.append(B_('>4fBBBB', l_[0], l_[2], r2[0], r2[2], len(JG) - 1, keyi.get(i, 255), i - 1 if i else 255, i + 1 if i < nC - 1 else 255))
K['CKPT'] = (ck, 0); K['CKPH'] = grp1(nC); K['JGPT'] = (JG, 0); K['CNPT'] = K['MSPT'] = ([], 0)
IB = [(sc[2] - 1500, 5), (sc[5] + 4200, 4), (sc[8] - 1500, 5), (sc[12] - 500, 4), (mid, 5), (sc[17] + 1200, 5)]; GO = []
for s, n in IB:
    for o_ in np.linspace(-1, 1, n) * 1400: GO.append(B_('>HH9fh8HH', 0x65, 0, *at(s, o_, 20), 0, deg(tan(s)), 0, 1, 1, 1, -1, *[0] * 8, 7))
K['GOBJ'] = (GO, 0)
OP = [(at(FIN - 6500, -1500, 2300), at(FIN - 1800, -300, 900), at(FIN, 0, 1500), at(FIN + 4000, 0, 700)), (at(mid - 9000, -5200, 3600), at(mid - 3000, -4300, 2500), at(mid, 0, 1500), at(mid + 3500, 0, 900)), (at(RAMP - 4200, 1200, 1300), at(RAMP - 700, 700, 900), at(CH0, 0, 300), at(CH1 + 3500, 0, 100))]
T_ = 132; pot = b''; cam = []
gp = at(FIN + 2600, 1500, 800); cam.append(B_('>4B3H2B15f', 0, 255, 0, 255, 0, 30, 0, 0, 0, *gp, 0, 0, 0, 85, 40, -30, -1, 550, -5, 1, 0, 0))
for i, (a_, b_, v0, v1) in enumerate(OP):
    pot += B_('>HBB', 2, 0, 0) + b''.join(B_('>3fHH', *p, int(round(np.linalg.norm(b_ - a_) / T_)), 0) for p in (a_, b_))
    cam.append(B_('>4B3H2B15f', 5, i + 2 if i < 2 else 255, 0, i, 0, 0, int(100 * np.linalg.norm(v1 - v0) / T_), 0, 0, *a_, 0, 0, 0, 45, 40, *v0, *v1, T_))
K['CAME'] = (cam, 0x101); K['POTI'] = ([pot], 0); K['STGI'] = ([bytes.fromhex('0301000100ffffff4b000000')], 0); K['AREA'] = ([], 0)
M.write_kmp(OUT + '/course.kmp', K); b = bytearray(open(OUT + '/course.kmp', 'rb').read()); o_ = b.index(b'POTI'); struct.pack_into('>HH', b, o_ + 4, len(OP), 2 * len(OP)); open(OUT + '/course.kmp', 'wb').write(b)
json.dump(dict(len=LEN, fin=FIN, pier=PIER, ch=[RAMP, CH0, CH1], tun=TUN, bri=BRI, mid=mid, sc=sc.tolist(), lh=LH.tolist(), wf=wf.tolist(), s=sl[::20].tolist(), p=f[::20].tolist()), open(OUT + '/../track.json', 'w'))
