"""Camera work for the preview. usage: shots.py track.json outprefix"""
import json, sys
import numpy as np
t = json.load(open(sys.argv[1])); s, p = np.array(t['s']), np.array(t['p']); L = t['len']; C = lambda x: np.array([np.interp(x % L, s, p[:, i]) for i in range(3)])
def at(x, o=0, h=0):
    d = C(x + 60) - C(x - 60); d[1] = 0; d /= np.linalg.norm(d); return C(x) + np.array([-d[2], 0, d[0]]) * o + [0, h, 0]
F, (R, C0, C1), (T0, T1), (B0, B1), sc, M = t['fin'], t['ch'], t['tun'], t['bri'], t['sc'], t['mid']; LH = np.array(t['lh']); WF = np.array(t['wf']); AIR = lambda a, h=0: np.array(a, float) + [0, h, 0]
V = [  # seconds, camera from/to, look-at from/to, fov
 (3.0, at(F - 4600, -300, 1150), at(F - 1900, 0, 650), at(F, 0, 1250), at(F + 3500, 0, 700), 56, 56),
 (2.6, at(C0 - 5200, 900, 620), at(C0 - 1700, 200, 900), at(C0, 0, 500), at(C1 + 3000, 0, 150), 58, 58),
 (2.4, at(9000, -8200, 1500), at(12500, -7600, 1900), at(12000, 0, 500), at(16500, 0, 500), 54, 54),
 (2.6, at(T0 - 6200, 700, 900), at(T0 - 1800, 0, 520), at(T0, 0, 1300), at(T0 + 2600, 0, 700), 56, 56),
 (2.4, at(T1 - 6500, 0, 480), at(T1 - 2300, 0, 520), at(T1 - 3000, 0, 650), at(T1 + 2500, 0, 900), 60, 60),
 (2.2, at(T1 + 2200, 900, 700), at(T1 + 3600, 1300, 900), AIR(WF, 1300), AIR(WF, 1500), 56, 50),
 (2.6, at(B0 - 1500, 0, 620), at(M - 1500, -300, 900), at(M - 2500, 0, 1500), at(M + 3500, 0, 900), 58, 58),
 (2.2, at(M, -9500, 2600), at(M + 3500, -9000, 1900), at(M, 0, 1700), at(M + 2000, 0, 1900), 52, 50)]
fps = 30; fr = []; n = 0
for d, a, b, c, e, f0, f1 in V:
    k = round(d * fps)
    for i in range(k): u = i / (k - 1); u = u + .0 * u; fr.append(dict(name=f'{n:04d}.jpg', frame=2 * n, pos=(a + (b - a) * u).tolist(), at=(c + (e - c) * u).tolist(), fov=f0 + (f1 - f0) * u)); n += 1
json.dump(fr, open(sys.argv[2] + '_video.json', 'w'))
W = [('01_start_gate', at(F - 4300, 0, 800), at(F + 500, 0, 1150), 54), ('02_promenade', at(3200, -1500, 700), at(8500, 200, 350), 58), ('03_pier_ramp', at(R - 2300, 300, 620), at(C1 + 600, 0, 350), 58), ('04_beach', at(9500, -8000, 1700), at(12800, 0, 450), 56),
     ('05_tunnel_entry', at(T0 - 3600, 500, 620), at(T0 + 800, 0, 1050), 58), ('06_waterfall', at(T1 + 2300, 1000, 720), AIR(WF, 1250), 58), ('07_bay_bridge', at(B0 + 1200, -600, 620), at(M, 0, 1300), 62), ('08_bay_overview', at(M + 800, -11500, 3600), at(M + 300, 1200, 1300), 56)]
json.dump([dict(name=a + '.png', frame=60 + 25 * i, pos=b.tolist(), at=c.tolist(), fov=f) for i, (a, b, c, f) in enumerate(W)], open(sys.argv[2] + '_stills.json', 'w')); print(n, 'frames', n / fps, 's')
