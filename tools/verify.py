"""Drive test against a finished course.szs dir. usage: verify.py dir [track.json]"""
import sys, struct, json
import numpy as np
D = sys.argv[1]; d = open(D + '/course.kcl', 'rb').read(); po, no, to, oo = struct.unpack('>4I', d[:16]); mn = np.array(struct.unpack('>3f', d[20:32])); MX = struct.unpack('>3I', d[32:44]); sh, sy, sz = struct.unpack('>3I', d[44:56])
P = np.frombuffer(d, '>f4', (no - po) // 12 * 3, po).reshape(-1, 3).astype(float); N = np.frombuffer(d, '>f4', (to + 16 - no) // 12 * 3, no).reshape(-1, 3).astype(float); V = []; F = []; NR = []
for i in range((oo - to - 16) // 16):
    L, p, n, a, b, c, f = struct.unpack_from('>f6H', d, to + 16 * (i + 1)); p, n, a, b, c = P[p], N[n], N[a], N[b], N[c]; q, r = np.cross(a, n), np.cross(b, n); V.append([p, p + r * L / (r @ c), p + q * L / (q @ c)]); F.append(f & 31); NR.append(n)
V, F, NR = np.array(V), np.array(F), np.array(NR)
def leaf(p):
    x = [int(v) for v in p - mn]
    if any(v < 0 or v & m for v, m in zip(x, MX)): return []
    s = sh; base = oo; i = ((x[2] >> s) << sz) | ((x[1] >> s) << sy) | (x[0] >> s); o, = struct.unpack_from('>I', d, base + 4 * i)
    while not o >> 31:
        base += o; s -= 1; i = ((x[2] >> s) & 1) << 2 | ((x[1] >> s) & 1) << 1 | ((x[0] >> s) & 1); o, = struct.unpack_from('>I', d, base + 4 * i)
    q = base + (o & 0x7fffffff) + 2; r = []
    while (t := struct.unpack_from('>H', d, q)[0]): r.append(t - 1); q += 2
    return r
def ray(o, v, cand=None):
    T = V if cand is None else V[cand]; e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; h = np.cross(v, e2); a = (e1 * h).sum(1); a = np.where(np.abs(a) < 1e-9, 1e-9, a); s = o - T[:, 0]; u = (s * h).sum(1) / a; q = np.cross(s, e1); w = q @ v / a; t = (e2 * q).sum(1) / a
    ok = (u >= -1e-4) & (w >= -1e-4) & (u + w <= 1.0001) & (t > 0); 
    if not ok.any(): return None
    i = np.where(ok, t, 1e18).argmin(); return t[i], (i if cand is None else cand[i])
def ground(p):
    h = ray(np.array(p) + [0, 600, 0], np.array([0, -1., 0])); return (h[0] - 600, F[h[1]], h[1]) if h else None
k = open(D + '/course.kmp', 'rb').read(); n, hl = struct.unpack_from('>HH', k, 8); S = {}
for o in struct.unpack_from('>%dI' % n, k, 16): S[k[hl + o:hl + o + 4].decode()] = hl + o
def sec(t, sz, fmt): c, = struct.unpack_from('>H', k, S[t] + 4); return [struct.unpack_from(fmt, k, S[t] + 8 + sz * i) for i in range(c)]
bad = 0
for t, s in (('KTPT', 28), ('ENPT', 20), ('ITPT', 20), ('JGPT', 28)):
    g = [ground(p) for p in sec(t, s, '>3f')]; h = [x[0] for x in g if x]; tp = sorted({hex(x[1]) for x in g if x}); miss = sum(x is None or x[1] == 0x10 for x in g); bad += miss; print(f'{t}: {len(g)} points, height over ground {min(h):.0f}..{max(h):.0f}, surfaces {tp}, without floor: {miss}')
bx = [r[2:5] for r in sec('GOBJ', 60, '>HH3f') if r[0] == 0x65]; g = [ground(p) for p in bx]; print('item boxes over road', sorted({round(x[0]) for x in g if x}), len(bx))
if len(sys.argv) > 2:
    T = json.load(open(sys.argv[2])); s, p = np.array(T['s']), np.array(T['p']); L = T['len']; C = lambda x: np.array([np.interp(x % L, s, p[:, i]) for i in range(3)]); gaps = 0; wmin = 9e9; oct_bad = 0; steps = []; prev = None
    for x in np.arange(0, L, 150):
        c = C(x); t = C(x + 50) - C(x - 50); t[1] = 0; t /= np.linalg.norm(t); r = np.array([-t[2], 0, t[0]])
        for sd in (-1, 1):
            h = ray(c + [0, 700, 0], r * sd, np.nonzero(F == 0xc)[0]); 
            if h is None or h[0] > 4000: gaps += 1
            else: wmin = min(wmin, h[0]); q = c + [0, 700, 0] + r * sd * (h[0] - 30); oct_bad += h[1] not in leaf(q)
        for o in (-1700, 0, 1700):
            q = c + r * o; g_ = ground(q)
            if g_ is None or g_[1] == 0x10: bad += 1; continue
            hit = q - [0, g_[0], 0]; oct_bad += g_[2] not in leaf(hit + [0, 20, 0])
            if o == 0: steps.append((x, hit[1])) 
    y = np.array(steps); j = np.nonzero(np.abs(np.diff(y[:, 1])) > 60)[0]; print(f'rail gaps {gaps}, narrowest half width {wmin:.0f}, octree misses {oct_bad}; surface steps >60:', [(round(y[i, 0]), round(y[i + 1, 1] - y[i, 1])) for i in j], 'channel', T['ch'])
    ck = np.array(sec('CKPT', 20, '>4f')); X = lambda a, b: a[0] * b[1] - a[1] * b[0]; inter = 0
    for i in range(len(ck)):
        a, b = ck[i], ck[(i + 1) % len(ck)]; p1, p2, q1, q2 = a[:2], a[2:], b[:2], b[2:]; inter += X(p2 - p1, q1 - p1) * X(p2 - p1, q2 - p1) < 0 and X(q2 - q1, p1 - q1) * X(q2 - q1, p2 - q1) < 0
        m = (p1 + p2) / 2; tdir = C(T['fin'] + i * L / len(ck) + 100)[[0, 2]] - C(T['fin'] + i * L / len(ck))[[0, 2]]; e = p2 - p1; bad += X(tdir, e) < 0
    print('crossing checkpoint pairs', inter)
    ch = T['ch']; v = 115.; G = 1.3 * 2.6; y0 = C(ch[1])[1] + 430; ang = 1.25 * 430 / (ch[1] - ch[0])
    for v in (70, 90, 120):
        vx, vy = v * np.cos(np.arctan(ang)), v * np.sin(np.arctan(ang)); tt = np.arange(0, 400); yy = y0 + vy * tt - .5 * G * tt ** 2; land = vx * tt[np.nonzero(yy < C(ch[2])[1])[0][0]]; print(f'  jump at {v} u/frame: flight {land:.0f}, channel {ch[2] - ch[1]:.0f}')
print('FAILED' if bad else 'OK', bad)
