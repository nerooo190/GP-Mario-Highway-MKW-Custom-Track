"""Writers for the Mario Kart Wii formats used by this track (big-endian)."""
import struct, subprocess, os
import numpy as np
P = struct.pack
def al(b, n=32): b.extend(b'\0' * (-len(b) % n)); return len(b)
def put(b, o, fmt, *v): struct.pack_into('>' + fmt, b, o, *v)

# ---------------------------------------------------------------- dictionary
def _hb(c): return c.bit_length() - 1
def _cid(obj, sub):
    if len(obj) < len(sub): return ((len(sub) - 1) << 3) | _hb(sub[-1])
    for i in range(len(sub) - 1, -1, -1):
        c = obj[i] ^ sub[i]
        if c: return (i << 3) | _hb(c)
    return 0xffff
def _bit(nm, i): return (i >> 3) < len(nm) and (nm[i >> 3] >> (i & 7)) & 1
def dict_tree(names):
    e = [[0xffff, 0, 0, b'']]
    for k, nm in enumerate(names, 1):
        nm = nm.encode(); n = [_cid(b'', nm), k, k, nm]; e.append(n)
        prev = e[0]; ci = prev[1]; cur = e[ci]; right = False
        while n[0] <= cur[0] < prev[0]:
            if n[0] == cur[0]:
                n[0] = _cid(nm, cur[3])
                if _bit(cur[3], n[0]): n[1], n[2] = k, ci
                else: n[1], n[2] = ci, k
            prev = cur; right = bool(_bit(nm, cur[0]))
            ci = prev[2] if right else prev[1]; cur = e[ci]
        if len(cur[3]) == len(nm) and _bit(cur[3], n[0]): n[2] = ci
        else: n[1] = ci
        prev[2 if right else 1] = k
    for nm in names: assert dict_find(e, nm), nm
    return e
def dict_find(e, nm):
    nm = nm.encode(); p = e[0]; c = e[p[1]]
    while p[0] > c[0]: p, c = c, e[c[2] if _bit(nm, c[0]) else c[1]]
    return c[3] == nm

class Blob:
    """Growing file with deferred, de-duplicated name strings."""
    def __init__(s): s.b = bytearray(); s.names = []
    def name(s, field, base, text): s.names.append((field, base, text))
    def dic(s, names):
        o = len(s.b); t = dict_tree(names)
        s.b += P('>II', 8 + 16 * len(t), len(names))
        for i, (d, l, r, _) in enumerate(t): s.b += P('>HHHHII', d, 0, l, r, 0, 0)
        for i, n in enumerate(names, 1): s.name(o + 8 + 16 * i + 8, o, n)
        return o
    def ptr(s, d, i, target): put(s.b, d + 8 + 16 * (i + 1) + 12, 'I', target - d)
    def strings(s):
        pos = {}; al(s.b, 4)
        for f, base, t in s.names:
            if t not in pos:
                r = t.encode(); s.b += P('>I', len(r)); pos[t] = len(s.b)
                s.b += r + b'\0'; al(s.b, 4)
            put(s.b, f, 'i', pos[t] - base)
        al(s.b, 32)

# --------------------------------------------------------------------- MDL0
def write_mdl0(B, name, bones, mats, shapes, tpl, extents):
    """bones: [(name,parent,(tx,ty,tz))]; mats: [(name,tex|None,template,wrapS,wrapT,minf)]
    shapes: [dict(name,mat,bone,pos,clr,uv,quads,tris)] index arrays (n,k,3)=pos,clr,uv"""
    b = B.b; al(b); M = len(b); b += bytes(0x8c); B.name(M + 0x48, M, name)
    secs = {}
    nf = nv = 0
    b[M + 0x4c - 0x4c:M + 4] = b'MDL0'
    nb = len(bones); b += P('>I', nb)[0:0]
    # node -> bone table
    del b[M + 0x8c:]; b += P('>I', nb) + b''.join(P('>i', i) for i in range(nb))
    def sec(i, names):
        d = B.dic(names); secs[i] = d; put(b, M + 0x10 + 4 * i, 'I', d - M); return d
    has_c = any(s['clr'] is not None for s in shapes); has_u = any(s['uv'] is not None for s in shapes)
    dD = sec(0, ['NodeTree', 'DrawOpa']); dB = sec(1, [x[0] for x in bones])
    sn = [s['name'] for s in shapes]
    dV = sec(2, sn)
    if has_c: dC = sec(4, sn)
    if has_u: dU = sec(5, [n + '#0' for n in sn])
    mn = [m[0] for m in mats]; dM = sec(8, mn); dT = sec(9, mn); dS = sec(10, sn)
    texs = [m[1] for m in mats if m[1]]
    assert len(set(texs)) == len(texs)
    if texs:
        dX = sec(11, texs)
    links = {}
    for i, t in enumerate(texs):
        B.ptr(dX, i, len(b)); links[t] = len(b); b += P('>Iii', 1, 0, 0)
    B.ptr(dD, 0, len(b))
    for i, x in enumerate(bones): b += P('>BHH', 2, i, 0 if x[1] is None else x[1])
    b += b'\1'; B.ptr(dD, 1, len(b))
    for i, s in enumerate(shapes): b += P('>BHHHB', 4, s['mat'], i, s['bone'], 0)
    b += b'\1'; al(b, 4)
    # bones
    bo = [len(b) + 0xd0 * i for i in range(nb)]
    world = []
    for i, (n, p, t) in enumerate(bones):
        w = np.array(t, float) + (world[p] if p is not None else 0); world.append(w)
        r = bytearray(0xd0); put(r, 0, 'Ii', 0xd0, M - bo[i]); put(r, 12, 'II', i, i)
        fl = 0x31e if not any(t) else (0x318 | (0 if p else 4))
        if any(t): fl = 0x318 if name != 'map' else 0x11c
        put(r, 0x14, 'I', fl); put(r, 0x20, '3f', 1, 1, 1); put(r, 0x38, '3f', *t)
        if p is None: put(r, 0x44, '6f', *extents)
        ch = [k for k, x in enumerate(bones) if x[1] == i]
        sib = [k for k, x in enumerate(bones) if x[1] == p and p is not None]
        q = sib.index(i) if sib else 0
        put(r, 0x5c, 'iiii', 0 if p is None else bo[p] - bo[i], bo[ch[0]] - bo[i] if ch else 0,
            bo[sib[q + 1]] - bo[i] if sib and q + 1 < len(sib) else 0, bo[sib[q - 1]] - bo[i] if q else 0)
        put(r, 0x70, '12f', 1, 0, 0, w[0], 0, 1, 0, w[1], 0, 0, 1, w[2])
        put(r, 0xa0, '12f', 1, 0, 0, -w[0], 0, 1, 0, -w[1], 0, 0, 1, -w[2])
        B.ptr(dB, i, len(b)); B.name(len(b) + 8, len(b), n); b += r
    # materials
    mo = []
    for i, (n, t, tp, ws, wt, mf) in enumerate(mats):
        al(b); o = len(b); mo.append(o); r = bytearray(tpl[tp]); put(r, 4, 'i', M - o); put(r, 12, 'I', i)
        if t:
            put(r, 0x430, 'III', ws, wt, mf); B.name(o + 0x418, o + 0x418, t)
            put(b, links[t] + 4, 'ii', o - links[t], o + 0x418 - links[t])
        B.name(o + 8, o, n); B.ptr(dM, i, o); b += r
    al(b); o = len(b); b += tpl['tev_tex' if texs else 'tev_flat']; put(b, o + 4, 'i', M - o)
    for i in range(len(mats)): B.ptr(dT, i, o); put(b, mo[i] + 0x28, 'i', o - mo[i])
    # shapes
    for i, s in enumerate(shapes):
        al(b); o = len(b); d = bytearray(); cnt = faces = 0
        ncol = 1 + (s['clr'] is not None) + (s['uv'] is not None)
        for key, op, k in (('quads', 0x80, 4), ('tris', 0x90, 3)):
            ix = np.asarray(s[key], dtype='>u2').reshape(-1, ncol)
            step = 65532 // 12 * 12
            for a in range(0, len(ix), step):
                c = ix[a:a + step]; d += P('>BH', op, len(c)) + c.tobytes()
            cnt += len(ix); faces += len(ix) // k * (2 if k == 4 else 1)
        al(d); nv += cnt; nf += faces
        r = bytearray(tpl['shape_tex' if s['uv'] is not None else 'shape_flat'])
        put(r, 0, 'Iii', len(r) + len(d), M - o, s['bone'])
        if s['uv'] is not None:
            put(r, 0x0c, 'I', 0x6600); k = r.index(b'\x08\x50'); put(r, k + 2, 'I', 0x6600)
            put(r, 0x48, 'HHHH', i, 0xffff, i, 0xffff)
            put(r, 0x50, 'H', i)
        else: put(r, 0x48, 'HHHH', i, 0xffff, 0xffff, 0xffff)
        put(r, 0x24, 'II', len(d), len(d)); put(r, 0x3c, 'III', i, cnt, faces)
        B.name(o + 0x38, o, s['name']); B.ptr(dS, i, o); b += r + d
    def arr(dic, i, nm, data, comp, fmt, stride, n, mm=None, clr=False):
        al(b); o = len(b); h = 0x20 if clr else 0x40
        b.extend(bytes(h)); put(b, o + 8, 'I', h); B.name(o + 12, o, nm)
        put(b, o + 16, 'III', i, comp, fmt)
        if clr: put(b, o + 0x1c, 'BBH', stride, 0, n)
        else: put(b, o + 0x1c, 'BBH', stride, 0, n); put(b, o + 0x20, '%df' % len(mm), *mm)
        b.extend(data); al(b); put(b, o, 'Ii', len(b) - o, M - o); B.ptr(dic, i, o)
    for i, s in enumerate(shapes):
        v = np.asarray(s['pos'], dtype='>f4'); assert len(v) < 65536
        arr(dV, i, s['name'], v.tobytes(), 1, 4, 12, len(v), [*v.min(0), *v.max(0)])
    if has_c:
        for i, s in enumerate(shapes):
            c = np.asarray(s['clr'], dtype=np.uint8); assert len(c) < 65536
            arr(dC, i, s['name'], c.tobytes(), 1, 5, 4, len(c), clr=True)
    if has_u:
        for i, s in enumerate(shapes):
            u = np.asarray(s['uv'], dtype='>f4'); assert len(u) < 65536
            arr(dU, i, s['name'] + '#0', u.tobytes(), 1, 4, 8, len(u), [*u.min(0), *u.max(0)])
    al(b)
    b[M:M + 4] = b'MDL0'; put(b, M + 4, 'IIi', len(b) - M, 11, -M)
    put(b, M + 0x4c, 'IiIIIIIII', 0x40, -0x4c, 0, 0, nv, nf, 0, nb, 0x01000000)
    put(b, M + 0x70, 'I6f', 0x40, *extents)
    return M, nf

# -------------------------------------------------------------- animations
def _keys(frames, L):  # [(frame,value,slope)]
    return P('>HHf', len(frames), 0, 1.0 / L) + b''.join(P('>3f', *k) for k in frames)
def smooth_keys(fn, L, n=16):
    f = np.linspace(0, L, n + 1); e = .01
    return [(x, float(fn(x)), float((fn(x + e) - fn(x - e)) / (2 * e))) for x in f]
def write_srt0(B, name, L, anims):  # {mat:(du,dv)} cycles per loop
    b = B.b; al(b); o = len(b); b += b'SRT0' + bytes(0x28)
    ks = list(anims); d = B.dic(ks); tab = []
    for i, k in enumerate(ks):
        e = len(b); B.ptr(d, i, e); B.name(e, e, k); du, dv = anims[k]
        code = 0x17 | 0x60 | 0x80 | (0 if du else 0x100) | (0 if dv else 0x200)
        b += P('>IIII', 0, 1, 0, 0x10) + P('>I', code)
        for v in (du, dv):
            if v: tab.append((len(b), v))
            b += bytes(4)
    for f, v in tab: put(b, f, 'I', len(b) - f); b += _keys([(0, 0, v / L), (L, v, v / L)], L)
    put(b, o + 4, 'IIiIII', len(b) - o, 5, -o, 0x2c, 0, 0); B.name(o + 0x18, o, name)
    put(b, o + 0x20, 'HHII', L, len(ks), 0, 1)
def write_chr0(B, name, L, anims):  # {bone: dict(r=[x,y,z], t=[x,y,z])} value or key list
    b = B.b; al(b); o = len(b); b += b'CHR0' + bytes(0x28)
    ks = list(anims); d = B.dic(ks)
    for i, k in enumerate(ks):
        e = len(b); B.ptr(d, i, e); B.name(e, e, k)
        code = 0x19 | 0xe000 | 1 << 23 | 1 << 24 | 3 << 27 | 3 << 30; late = []
        b += bytes(8)
        for ch, base in (('r', 16), ('t', 19)):
            for a, v in enumerate(anims[k][ch]):
                if isinstance(v, list): late.append((len(b), v)); b += bytes(4)
                else: code |= 1 << (base + a); b += P('>f', v)
        put(b, e + 4, 'I', code)
        for f, v in late: put(b, f, 'I', len(b) - e); b += _keys(v, L)
    put(b, o + 4, 'IIiIII', len(b) - o, 5, -o, 0x2c, 0, 0); B.name(o + 0x18, o, name)
    put(b, o + 0x20, 'HHII', L, len(ks), 1, 0)

# ------------------------------------------------------------------ TEX0
def encode_tex(png, fmt, mips, cache):
    out = os.path.join(cache, os.path.basename(png)[:-4] + '.tex0')
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(png):
        subprocess.run(['wimgt', 'encode', png, '-o', '--dest', out, '--transform', 'tex0.' + fmt,
                        '--n-mm', str(mips)], check=True, stdout=subprocess.DEVNULL)
    return bytearray(open(out, 'rb').read())

def write_brres(groups):
    """groups: ordered {folder: [(name, writer(B))]}"""
    B = Blob(); b = B.b; b += b'bres' + P('>HHIHH', 0xfeff, 0, 0, 16, 0) + b'root' + bytes(4)
    d = B.dic(list(groups)); subs = []
    for i, g in enumerate(groups): s = B.dic([n for n, _ in groups[g]]); B.ptr(d, i, s); subs.append(s)
    put(b, 0x14, 'I', len(b) - 16); n = 1
    for g, s in zip(groups, subs):
        for i, (nm, w) in enumerate(groups[g]): al(b); B.ptr(s, i, len(b)); w(B); n += 1
    B.strings(); put(b, 8, 'I', len(b)); put(b, 14, 'H', n)
    return bytes(b)
def tex_writer(name, data):
    def w(B):
        o = len(B.b); B.b.extend(data); al(B.b); put(B.b, o + 12, 'i', -o); B.name(o + 0x14, o, name)
        put(B.b, o + 0x18, 'I', 0)
    return w

# ------------------------------------------------------------------- KCL
def write_kcl(path, tris, flags):
    """tris (n,3,3) with outward counter-clockwise winding. Octree is built by wkclt."""
    pos, nrm, T = [], [], bytearray(); pi, ni = {}, {}
    def idx(d, l, v, q):
        k = tuple(np.round(v, q) + 0.0)
        if k not in d: d[k] = len(l); l.append(v)
        return d[k]
    for (a, b, c), f in zip(tris, flags):
        n = np.cross(b - a, c - a); L = np.linalg.norm(n)
        if L < 200: continue
        n /= L; u = lambda v: v / np.linalg.norm(v)
        nA, nB, nC = u(np.cross(c - a, n)) * -1, u(np.cross(b - a, n)), u(np.cross(c - b, n))
        nA = u(np.cross(n, c - a)); T += P('>f6H', float((b - a) @ nC), idx(pi, pos, a, 2),
            *[idx(ni, nrm, x, 5) for x in (n, nA, nB, nC)], f)
    p0 = np.array(pos, '>f4').tobytes(); n0 = np.array(nrm, '>f4').tobytes()
    a = 0x3c; bb = a + len(p0); c = bb + len(n0) - 16; d = c + 16 + len(T)
    mn = np.array(pos).min(0) - 500
    raw = P('>4If3f3I3If', a, bb, c, d, 300, *mn, 0xffff0000, 0xffff0000, 0xffff0000, 16, 0, 0, 250)
    raw += p0 + n0 + T + P('>IHH', 0x80000002, 0, 0) + P('>H', 0) * 2
    open(path + '.raw', 'wb').write(raw)
    subprocess.run(['wkclt', 'encode', path + '.raw', '-o', '--dest', path, '--kcl', 'new,small'], check=True, stdout=subprocess.DEVNULL)
    os.remove(path + '.raw')

def write_kmp(path, S):
    order = 'KTPT ENPT ENPH ITPT ITPH CKPT CKPH GOBJ POTI AREA CAME JGPT CNPT MSPT STGI'.split()
    body = bytearray(); off = []
    for k in order:
        items, extra = S.get(k, ([], 0)); off.append(len(body))
        body += k.encode() + P('>HH', len(items), extra) + b''.join(items); al(body, 4)
    h = 16 + 4 * len(order)
    open(path, 'wb').write(b'RKMD' + P('>IHHI', h + len(body), len(order), h, 2520) + P('>%dI' % len(off), *off) + body)
