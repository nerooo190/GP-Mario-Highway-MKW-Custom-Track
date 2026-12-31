"""Decode built course/vrcorn BRRES back into plain buffers for the preview renderer.
usage: dump_brres.py brresdir outdir"""
import sys, os, struct, json, subprocess
import numpy as np
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); scene = dict(meshes=[], tex={}, anim={}); blob = bytearray()
for fn in ('vrcorn_model', 'course_model'):
    d = open(f'{src}/{fn}.brres', 'rb').read(); U = lambda o: struct.unpack_from('>I', d, o)[0]; I = lambda o: struct.unpack_from('>i', d, o)[0]; H = lambda o: struct.unpack_from('>H', d, o)[0]; F = lambda o, n=1: struct.unpack_from('>%df' % n, d, o)
    st = lambda o: d[o:o + U(o - 4)].decode(); dic = lambda o: [(st(o + U(o + 16 + 16 * i)), o + U(o + 20 + 16 * i)) for i in range(1, U(o + 4) + 1)]
    R = {g: dict(dic(o)) for g, o in dic(H(12) + 8)}
    m = next(iter(R['3DModels(NW4R)'].values())); S = lambda i: dic(m + U(m + 16 + 4 * i)); bones = S(1); V, C, T, MT, SH = S(2), S(4), S(5), S(8), S(10)
    dl = dict(S(0))['DrawOpa']; draw = []
    while d[dl] == 4: draw.append(struct.unpack_from('>HHH', d, dl + 1)); dl += 8
    assert d[dl] == 1
    bt = {n: F(o + 0x38, 3) for n, o in bones}
    for mi, si, bi in draw:
        o = SH[si][1]; vi, _, ci, _, ti = struct.unpack_from('>5H', d, o + 0x48); vcd = U(o + 0x0c); assert vcd == 0x6600
        def arr(L, i, dt, k): a = L[i][1]; n = H(a + 0x1e); return np.frombuffer(d, dt, n * k, a + U(a + 8)).reshape(n, k)
        vp, vc, vt = arr(V, vi, '>f4', 3), arr(C, ci, 'u1', 4), arr(T, ti, '>f4', 2)
        p = o + 0x24 + U(o + 0x2c); e = p + U(o + 0x24); ix = []
        while p < e and d[p]:
            op, n = d[p], H(p + 1); q = np.frombuffer(d, '>u2', n * 3, p + 3).reshape(-1, 3); p += 3 + 6 * n
            if op == 0x80: q = q.reshape(-1, 4, 3)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
            else: assert op == 0x90
            ix.append(q)
        ix = np.vstack(ix); assert len(vp) > ix[:, 0].max() and len(vc) > ix[:, 1].max() and len(vt) > ix[:, 2].max()
        ma = MT[mi][1]; tr = ma + U(ma + 0x30); off = len(blob); blob += vp[ix[:, 0]].astype('<f4').tobytes() + vt[ix[:, 2]].astype('<f4').tobytes() + vc[ix[:, 1]].tobytes()
        scene['meshes'].append(dict(sky=fn[0] == 'v', off=off, n=len(ix), mat=MT[mi][0], tex=st(tr + U(tr)), alpha=b'\x61\xf3\x1e\xff\x80' in d[ma + 0x460:ma + 0x5e0], wrap=[U(tr + 0x18), U(tr + 0x1c)], bone=bones[bi][0], t=bt[bones[bi][0]]))
    for n, o in R['Textures(NW4R)'].items():
        t = bytearray(d[o:o + U(o + 4)]); struct.pack_into('>i', t, 12, 0); struct.pack_into('>I', t, 0x14, 0); open(f'{out}/{n}.tex0', 'wb').write(t); subprocess.run(['wimgt', 'decode', f'{out}/{n}.tex0', '-o', '--no-mipmaps', '--dest', f'{out}/{n}.png'], check=True, stdout=subprocess.DEVNULL); scene['tex'][n] = n + '.png'
    def ev(o, L):  # hermite keyframes -> one value per frame
        n = H(o); k = [F(o + 8 + 12 * i, 3) for i in range(n)]; r = []
        for f in range(L):
            i = max(0, max(j for j in range(n) if k[j][0] <= f)); a = k[i]; b = k[min(i + 1, n - 1)]; h = b[0] - a[0]
            if h == 0: r.append(a[1]); continue
            t = (f - a[0]) / h; r.append((2 * t**3 - 3 * t*t + 1) * a[1] + (t**3 - 2 * t*t + t) * h * a[2] + (3 * t*t - 2 * t**3) * b[1] + (t**3 - t*t) * h * b[2])
        return r
    if 'AnmChr(NW4R)' in R:
        o = R['AnmChr(NW4R)']['course']; L = H(o + 0x20); scene['frames'] = L
        for n, e in dic(o + U(o + 0x10)):
            c = U(e + 4); q = e + 8; v = []
            for b in range(16, 22):
                v.append([F(q)[0]] * L if c >> b & 1 else ev(e + U(q), L)); q += 4
            scene['anim'][n] = np.round(np.array(v).T, 3).tolist()
        o = R['AnmTexSrt(NW4R)']['course']; L = H(o + 0x20); scene['srt'] = {}
        for n, e in dic(o + U(o + 0x10)):
            q = e + U(e + 12); c = U(q); q += 4; v = []
            for b in (8, 9): v.append([F(q)[0]] * L if c >> b & 1 else ev(q + U(q), L)); q += 4
            scene['srt'][n] = np.round(np.array(v).T, 4).tolist()
open(out + '/scene.bin', 'wb').write(blob); json.dump(scene, open(out + '/scene.json', 'w')); print(len(scene['meshes']), 'meshes', sum(m['n'] for m in scene['meshes']) // 3, 'triangles')
