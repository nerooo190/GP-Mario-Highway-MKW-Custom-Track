"""All artwork is procedural and original. usage: textures.py outdir"""
import sys, os, glob
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
O = sys.argv[1]; os.makedirs(O, exist_ok=True); rng = np.random.default_rng(7)
FONT = [f for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', *glob.glob('/usr/share/fonts/**/*Bold.ttf', recursive=True)) if os.path.exists(f)][0]
C = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)
def noise(w, h, cells, seed=0, octv=4):
    """tileable value noise 0..1"""
    r = np.random.default_rng(seed); out = np.zeros((h, w)); a = 1; t = 0
    for o in range(octv):
        cx, cy = cells[0] << o, cells[1] << o
        if cx > w or cy > h: break
        g = r.random((cy, cx)); g = np.pad(g, 2, mode='wrap')
        s = cv2.warpAffine(g, np.float32([[cx / w, 0, 2 + .5 * cx / w - .5], [0, cy / h, 2 + .5 * cy / h - .5]]), (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        out += a * s; t += a; a *= .55
    return np.clip(out / t, 0, 1)
def mix(a, b, m): return C(a)[None, None] * (1 - m[..., None]) + C(b)[None, None] * m[..., None]
def save(n, a): Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(f'{O}/{n}.png')
def text(d, xy, s, size, fill, stroke=0, sf=None):
    d.text(xy, s, font=ImageFont.truetype(FONT, size), fill=fill, anchor='mm', stroke_width=stroke, stroke_fill=sf)
S = 256
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

# road: u across the whole width, v along
w, h = 512, 256; n = noise(w, h, (32, 16), 1, 4); f = noise(w, h, (8, 4), 2, 3)
r = mix('8b929f', 'b4bac3', .35 * n + .65 * f)
x = np.linspace(0, 1, w)[None].repeat(h, 0); y = np.linspace(0, 1, h, endpoint=False)[:, None].repeat(w, 1)
def line(cx, hw, col, m=1.0):
    k = (np.abs(x - cx) < hw) * m * (.82 + .18 * f); global r; r = r * (1 - k[..., None]) + C(col) * k[..., None]
line(.035, .010, 'fffdf0'); line(.965, .010, 'fffdf0')
for c in (.345, .655): line(c, .007, 'ffd24a', ((y > .1) & (y < .62)).astype(float))
r[(y * h).astype(int) < 3] *= .8
save('road', r)
# deck: bridge road, aqua lanes on pale concrete
r = mix('a9b6c2', 'cbd5dc', .4 * n + .6 * f); line(.04, .014, '16a5a5'); line(.96, .014, '16a5a5'); line(.5, .007, 'ffffff', ((y > .1) & (y < .62)).astype(float))
r[(y * h).astype(int) < 5] *= .62; save('deck', r)
# planks: pier
n = noise(S, S, (4, 64), 3, 3); r = mix('9a6a3c', 'd8a566', n); yy = np.arange(S)
for i in range(8): r[i * 32:i * 32 + 32] *= .88 + .2 * rng.random(); r[i * 32:i * 32 + 3] *= .45
for i in range(8):
    for cx in (20, 236): cv2.circle(r, (cx, i * 32 + 17), 3, (70, 60, 60), -1)
save('planks', r)
n1, n2 = noise(S, S, (8, 8), 4, 5), noise(S, S, (4, 24), 5, 4)
save('sand', mix('e3bf7c', 'fff0be', .5 * n1 + .5 * n2))
n1 = noise(S, S, (16, 16), 6, 5); n2 = noise(S, S, (4, 4), 7, 3); g = mix('2f8f3a', '8fd455', np.clip(1.5 * (.55 * n1 + .45 * n2) - .25, 0, 1)); save('grass', g)
n1 = noise(S, S, (3, 10), 8, 5); n2 = noise(S, S, (12, 6), 9, 4); r = mix('8a5d4c', 'e8b793', np.clip(1.6 * (.6 * n1 + .4 * n2) - .3, 0, 1)); save('rock', r)
# water: caustic web
yy, xx = np.mgrid[0:S, 0:S] / S; pts = rng.random((26, 2)); d = np.full((2, S, S), 9.)
for p in pts:
    q = np.hypot((xx - p[0] + .5) % 1 - .5, (yy - p[1] + .5) % 1 - .5); d[1] = np.minimum(d[1], np.maximum(d[0], q)); d[0] = np.minimum(d[0], q)
e = 1 - ss(0, .06, d[1] - d[0]); w0 = mix('0f8fc4', '2cc4d8', noise(S, S, (4, 4), 10, 4)); save('water', w0 * (1 - .55 * e[..., None]) + C('c8fbff') * .55 * e[..., None])
n = noise(S, S, (48, 2), 11, 3); save('fall', mix('58c4e6', 'ffffff', np.clip(1.8 * n - .4, 0, 1)))
n = noise(S, S, (10, 10), 12, 4); save('foam', mix('bfeef2', 'ffffff', n))
# kerb & rail & boost, own palette: coral / cream / teal
im = Image.new('RGB', (S, S), '#fff6e2'); d = ImageDraw.Draw(im); d.rectangle([0, 0, S, 127], fill='#ff6f59'); save('kerb', np.array(im) * (.92 + .1 * noise(S, S, (8, 8), 13)[..., None]))
im = Image.new('RGB', (512, 128), '#128c8c'); d = ImageDraw.Draw(im); d.rectangle([0, 0, 512, 14], fill='#fff6e2'); d.rectangle([0, 112, 512, 128], fill='#0b5c63')
for i in range(4):
    x0 = i * 128
    d.pieslice([x0 + 24, 40, x0 + 104, 120], 180, 360, fill='#ffb347')
    for k in range(5):
        a = np.pi * (k + .5) / 5; c, s_ = np.cos(a), np.sin(a); d.line([x0 + 64 + 46 * c, 80 - 46 * s_, x0 + 64 + 58 * c, 80 - 58 * s_], fill='#ffb347', width=7)
    d.rectangle([x0, 80, x0 + 128, 111], fill='#17a5a5')
    d.line([(x0 + 8 * k, 92 + 5 * np.sin(k * np.pi / 4)) for k in range(17)], fill='#c8fbff', width=5)
save('rail', np.array(im))
im = Image.new('RGB', (S, S), '#5b2bd6'); d = ImageDraw.Draw(im)
for i in range(-1, 3):
    y0 = i * 128
    d.polygon([(20, y0 + 118), (128, y0 + 40), (236, y0 + 118), (236, y0 + 76), (128, y0 - 2), (20, y0 + 76)], fill='#46f0e0')
    d.polygon([(20, y0 + 76), (128, y0 - 2), (236, y0 + 76), (236, y0 + 64), (128, y0 - 14), (20, y0 + 64)], fill='#fbfff0')
d.rectangle([0, 0, 9, S], fill='#ffd24a'); d.rectangle([S - 10, 0, S, S], fill='#ffd24a'); save('boost', np.array(im))
# arrow sign
im = Image.new('RGB', (256, 128), '#0f6f78'); d = ImageDraw.Draw(im); d.rectangle([5, 5, 250, 122], outline='#fff6e2', width=6)
for k in range(3): x0 = 40 + k * 66; d.polygon([(x0 + 34, 22), (x0 + 62, 22), (x0 + 24, 64), (x0 + 62, 106), (x0 + 34, 106), (x0 - 4, 64)], fill='#ffb347')
save('arrow', np.array(im))
# finish + gate banner
im = Image.new('RGB', (S, 128), '#fff6e2'); d = ImageDraw.Draw(im)
for i in range(8):
    for j in range(4):
        if (i + j) & 1: d.rectangle([i * 32, j * 32, i * 32 + 31, j * 32 + 31], fill='#123a4a')
save('finish', np.array(im))
im = Image.new('RGB', (1024, 128), '#ff6f59'); d = ImageDraw.Draw(im); d.rectangle([0, 0, 1024, 11], fill='#ffd24a'); d.rectangle([0, 116, 1024, 128], fill='#ffd24a')
text(d, (512, 64), 'CORAL BAY HIGHWAY', 68, '#fff6e2', 6, '#123a4a')
for cx in (52, 972): d.pieslice([cx - 34, 30, cx + 34, 98], 0, 360, fill='#ffd24a'); d.ellipse([cx - 20, 44, cx + 20, 84], fill='#fff6e2')
save('banner', np.array(im))
# billboards (fictional brands), 2x2 atlas
im = Image.new('RGB', (512, 256)); d = ImageDraw.Draw(im)
def bb(i, bg, l1, l2, c1, c2): 
    x0, y0 = (i % 2) * 256, (i // 2) * 128; d.rectangle([x0, y0, x0 + 255, y0 + 127], fill=bg, outline='#fff6e2', width=6)
    text(d, (x0 + 128, y0 + 48), l1, 42, c1); text(d, (x0 + 128, y0 + 94), l2, 26, c2)
bb(0, '#1467b8', 'GULL AIR', 'fly the coast', '#ffffff', '#ffd24a'); bb(1, '#ffd24a', 'LIMÓN', 'SHELL SODA', '#0f7a4a', '#d8452f')
bb(2, '#2b2350', 'TIDE FM', '98.5 waves', '#46f0e0', '#ff9ec4'); bb(3, '#fff6e2', 'CRABBY', "TYRES & OIL", '#d8452f', '#123a4a'); save('boards', np.array(im))
# houses: pastel facade, tunnel tiles, trunk, leaf, plain, stripes
im = Image.new('RGB', (S, S), '#ffffff'); d = ImageDraw.Draw(im)
for i in range(4):
    for j in range(4):
        x0, y0 = i * 64, j * 64; d.rectangle([x0 + 14, y0 + 12, x0 + 49, y0 + 50], fill='#d9d2c4'); d.rectangle([x0 + 18, y0 + 16, x0 + 45, y0 + 46], fill='#4aa3bd'); d.polygon([(x0 + 18, y0 + 46), (x0 + 18, y0 + 30), (x0 + 34, y0 + 16), (x0 + 45, y0 + 16)], fill='#8fd4e2'); d.rectangle([x0 + 10, y0 + 50, x0 + 53, y0 + 55], fill='#c9b79c')
save('house', np.array(im))
r = np.zeros((S, S, 3)); r[:] = C('2f6f86')
for j in range(8):
    for i in range(8):
        k = rng.random(); o_ = (j % 2) * 16; c = C('3f93a8') * (1 - k) + C('6fc3cc') * k
        x0 = (i * 32 + o_) % S; cv2.rectangle(r, (x0 + 1, j * 32 + 1), (min(x0 + 30, 255), j * 32 + 30), c.tolist(), -1)
r[96:160] = C('fff6e2'); r[104:152] = C('ffcf6a'); save('tunnel', r)
n = noise(S, S, (2, 2), 14, 2); r = mix('a7794c', 'dcb27c', noise(S, S, (24, 4), 15, 3)); r[np.arange(S) % 32 < 5] *= .6; save('trunk', r)
r = mix('1f8a45', '63cf4f', noise(S, S, (4, 32), 16, 3)); v = np.abs(np.arange(S) - 128); r[v < 6] = C('c8e86a'); save('leaf', r)
r = np.full((16, 16, 3), 255.); save('plain', r)
# ---------------------------------------------------------------- high detail set
def saveA(n, rgb, a): Image.fromarray(np.dstack([np.clip(rgb, 0, 255), np.where(a > .5, 255, 0)]).astype(np.uint8), 'RGBA').save(f'{O}/{n}.png')
def spk(w, h, seed, amp): return (np.random.default_rng(seed).random((h, w, 1)) - .5) * amp
def cracks(w, h, n, seed, r_, dark=.72):
    r = np.random.default_rng(seed); m = np.ones((h, w), np.float32)
    for _ in range(n):
        p = r.random(2) * [w, h]; a = r.random() * 6.28
        for _ in range(22): q = p + 9 * np.array([np.cos(a), np.sin(a)]); cv2.line(m, tuple(int(v) for v in p), tuple(int(v) for v in q), dark, 1, cv2.LINE_AA); p = q; a += r.normal() * .55
    return r_ * m[..., None]
W2 = 512; big, mid_, fine = noise(W2, W2, (4, 4), 31, 4), noise(W2, W2, (24, 24), 32, 3), noise(W2, W2, (96, 96), 33, 2)
yy2, xx2 = np.mgrid[0:W2, 0:W2] / W2
def lane(r, cx, hw, col, m=1.0): k = ss(hw + .003, hw, np.abs(xx2 - cx)) * m * (.72 + .28 * (fine > .35)); return r * (1 - k[..., None]) + C(col) * k[..., None]
r = mix('838c9b', 'b0b8c4', .5 * big + .3 * mid_ + .2 * fine) + spk(W2, W2, 34, 26)
for cx in (.17, .27, .45, .55, .73, .83): r *= (1 - .10 * np.exp(-((xx2 - cx) / .022) ** 2) * (.5 + big))[..., None]   # tyre wear
r = cracks(W2, W2, 5, 35, r); r = lane(lane(r, .035, .011, 'fffdf0'), .965, .011, 'fffdf0')
for cx in (.345, .655): r = lane(r, cx, .0075, 'ffd24a', ((yy2 > .1) & (yy2 < .62)).astype(float))
r[:4] *= .78; r[4:6] *= 1.06; save('road', r)
r = mix('a3b0bc', 'd2dbe1', .5 * big + .3 * mid_ + .2 * fine) + spk(W2, W2, 36, 16); r = lane(lane(lane(r, .04, .015, '12a3a3'), .96, .015, '12a3a3'), .5, .0075, 'ffffff', ((yy2 > .1) & (yy2 < .62)).astype(float))
r[:9] = C('4b5a68'); r[2:7:2] = C('8b98a5'); r[250:253] *= .86; save('deck', r)
# strata rock with lit ledges
h_ = .5 * noise(W2, W2, (3, 14), 41, 5) + .3 * noise(W2, W2, (9, 9), 42, 5) + .2 * noise(W2, W2, (40, 26), 43, 3); g = np.clip(.5 + 9 * (h_ - np.roll(h_, -3, 0)) + 5 * (h_ - np.roll(h_, 3, 1)), 0, 1); r = mix('9a5f45', 'eeb98c', np.clip(1.7 * h_ - .35, 0, 1)) * (.62 + .62 * g[..., None]); save('rock', cracks(W2, W2, 12, 44, r, .6))
h_ = noise(W2, W2, (14, 14), 45, 5); g = .5 + 6 * (h_ - np.roll(h_, 2, 0)); r = mix('2f8a34', '93d858', np.clip(1.5 * (.5 * h_ + .5 * big) - .25, 0, 1)); rr = np.random.default_rng(46)
for _ in range(5200): x0, y0 = rr.integers(0, W2, 2); c = C(['3f9f3c', '7fcf4e', 'a9e368', '2f7f34'][rr.integers(4)]); cv2.line(r, (int(x0), int(y0)), (int(x0 + rr.integers(-3, 4)), int(y0 - rr.integers(4, 10))), c.tolist(), 1)
save('grass', r * (.8 + .4 * np.clip(g, 0, 1))[..., None])
rip = np.sin((yy2 * 26 + 1.1 * noise(W2, W2, (4, 4), 47, 3) * 6) * 2 * np.pi * 1.0); r = mix('e2be7e', 'fff1c4', np.clip(.45 + .22 * rip * ss(.35, .7, big) + .4 * (mid_ - .5), 0, 1)) + spk(W2, W2, 48, 18); save('sand', r)
# palm frond (alpha): u along the leaf, v across
fw, fh = 256, 128; ss4 = 4; im = Image.new('L', (fw * ss4, fh * ss4), 0); co = Image.new('RGB', (fw * ss4, fh * ss4), '#2f9a3c'); d, dc = ImageDraw.Draw(im), ImageDraw.Draw(co); rr = np.random.default_rng(51)
for i in range(44):
    t = (i + .5) / 44; x0 = (t * .93 + .02) * fw; L_ = (58 * np.sin(np.pi * min(1, t * .85 + .16)) ** .75 + 4)
    for sd in (-1, 1):
        x1, y1 = x0 + L_ * .62 + 6, 64 + sd * L_; q = [(x0 - 3.2, 64), (x0 + 3.6, 64), (x0 + L_ * .42 + 5, 64 + sd * L_ * .62), (x1, y1), (x0 + L_ * .25 - 1, 64 + sd * L_ * .55)]; q = [(a * ss4, b * ss4) for a, b in q]; d.polygon(q, fill=255); g = rr.random(); dc.polygon(q, fill=tuple(int(v) for v in C('1f8238') * (1 - g) + C('6cd052') * g)); dc.line([q[0], q[3]], fill='#a4e36a', width=3)
d.rectangle([0, 61 * ss4, fw * ss4 * .96, 67 * ss4], fill=255); dc.rectangle([0, 61 * ss4, fw * ss4, 67 * ss4], fill='#c9e873'); saveA('frond', np.array(co.resize((fw, fh), Image.LANCZOS), float), np.array(im.resize((fw, fh), Image.LANCZOS)) / 255)
# leafy clump and flowering shrub (alpha)
def clump(n, seed, cols, flowers=None, count=420, S_=256, low=False):
    r = np.random.default_rng(seed); im = Image.new('L', (S_ * 2, S_ * 2), 0); co = Image.new('RGB', (S_ * 2, S_ * 2), cols[0]); d, dc = ImageDraw.Draw(im), ImageDraw.Draw(co); P_ = []
    while len(P_) < count:
        x, y = r.random(2) * 2 - 1; rad = np.hypot(x, y * (1.0 if not low else .9)); edge = .80 + .10 * np.sin(np.arctan2(y, x) * 7 + seed) + .06 * np.sin(np.arctan2(y, x) * 13)
        if rad < edge: P_.append((x, y))
    P_.sort(key=lambda q: -q[1] + .5 * r.random())
    for k, (x, y) in enumerate(P_):
        cx, cy = (x * .5 + .5) * S_ * 2, (y * .5 + .5) * S_ * 2; a = r.random() * 6.28; l, w = 26 + 14 * r.random(), 10 + 5 * r.random(); e = np.array([np.cos(a), np.sin(a)]); f = np.array([-e[1], e[0]]); c0 = np.array([cx, cy]); q = [tuple(c0 - e * l), tuple(c0 + f * w), tuple(c0 + e * l), tuple(c0 - f * w)]; b = np.clip(.5 - .45 * y + .25 * (r.random() - .5), 0, 1); col = tuple(int(v) for v in C(cols[0][1:]) * (1 - b) + C(cols[1][1:]) * b); d.polygon(q, fill=255); dc.polygon(q, fill=col)
        if flowers and r.random() < .13:
            fc = flowers[r.integers(len(flowers))]
            for j in range(5): t = j * 1.257; dc.ellipse([cx + 9 * np.cos(t) - 8, cy + 9 * np.sin(t) - 8, cx + 9 * np.cos(t) + 8, cy + 9 * np.sin(t) + 8], fill=fc)
            dc.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill='#ffe27a'); d.ellipse([cx - 17, cy - 17, cx + 17, cy + 17], fill=255)
    saveA(n, np.array(co.resize((S_, S_), Image.LANCZOS), float), np.array(im.resize((S_, S_), Image.LANCZOS)) / 255)
clump('foliage', 61, ('#1d6a34', '#8fdc5a')); clump('shrub', 62, ('#1f7436', '#7fd257'), ('#ff5f7e', '#ff8a3d', '#ffffff', '#ff4fa3'), 380, 256, True)
# beach grass (alpha)
im = Image.new('L', (512, 256), 0); co = Image.new('RGB', (512, 256), '#5aa845'); d, dc = ImageDraw.Draw(im), ImageDraw.Draw(co); rr = np.random.default_rng(63)
for _ in range(150):
    x = rr.integers(16, 496); h_ = rr.integers(90, 240); b = rr.normal() * 46; q = [(x - 6, 256), (x + b * .35 - 3, 256 - h_ * .6), (x + b, 256 - h_), (x + b * .35 + 5, 256 - h_ * .6), (x + 6, 256)]; d.polygon(q, fill=255); g = rr.random(); dc.polygon(q, fill=tuple(int(v) for v in C('4f9f3f') * (1 - g) + C('d3e07c') * g))
saveA('tuft', np.array(co.resize((256, 128), Image.LANCZOS), float), np.array(im.resize((256, 128), Image.LANCZOS)) / 255)
# pennant string (alpha)
im = Image.new('L', (512, 128), 0); co = Image.new('RGB', (512, 128), '#fff6e2'); d, dc = ImageDraw.Draw(im), ImageDraw.Draw(co); d.rectangle([0, 4, 512, 14], fill=255); dc.rectangle([0, 0, 512, 16], fill='#fff6e2')
for i in range(8): q = [(i * 64 + 5, 12), (i * 64 + 59, 12), (i * 64 + 32, 122)]; d.polygon(q, fill=255); dc.polygon([(i * 64, 12), (i * 64 + 64, 12), (i * 64 + 32, 128)], fill=['#ff6f59', '#ffd24a', '#17a5a5', '#fff6e2'][i % 4])
saveA('pennant', np.array(co.resize((256, 64), Image.LANCZOS), float), np.array(im.resize((256, 64), Image.LANCZOS)) / 255)
# facade 512: 4x4 bays with shutters, balconies, stucco relief
st = (238 + 16 * (mid_ - .5) + 10 * (fine - .5))[..., None].repeat(3, 2); im = Image.fromarray(np.clip(st, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im); rr = np.random.default_rng(71)
for j in range(4):
    y0 = j * 128; d.rectangle([0, y0, 512, y0 + 6], fill='#fffaf0'); d.rectangle([0, y0 + 7, 512, y0 + 9], fill='#b9ad9a')
    for i in range(4):
        x0 = i * 128; sc_ = ['#2a8f94', '#d9654c', '#3f6fae', '#4f9a5b'][(i + j) % 4]; bal = (i + j) % 2 == 0; top, bot = y0 + 24, y0 + (112 if bal else 92)
        d.rectangle([x0 + 34, top - 6, x0 + 94, bot + 4], fill='#fffaf0'); d.rectangle([x0 + 40, top, x0 + 88, bot], fill='#2c5a72'); d.polygon([(x0 + 40, bot), (x0 + 40, top + 34), (x0 + 74, top), (x0 + 88, top), (x0 + 88, top + 12)], fill='#79bfd4'); d.line([x0 + 64, top, x0 + 64, bot], fill='#fffaf0', width=4); d.line([x0 + 40, top + 28, x0 + 88, top + 28], fill='#fffaf0', width=3)
        for sx_ in (x0 + 14, x0 + 96):
            d.rectangle([sx_, top - 2, sx_ + 18, bot], fill=sc_)
            for q in range(top + 4, bot - 3, 7): d.line([sx_ + 3, q, sx_ + 15, q], fill='#24434a', width=2)
        if bal:
            d.rectangle([x0 + 8, y0 + 112, x0 + 120, y0 + 120], fill='#d8cbb5'); d.rectangle([x0 + 8, y0 + 120, x0 + 120, y0 + 123], fill='#93866f')
            for q in range(x0 + 12, x0 + 120, 9): d.line([q, y0 + 88, q, y0 + 112], fill='#34454f', width=2)
            d.line([x0 + 10, y0 + 87, x0 + 119, y0 + 87], fill='#34454f', width=4)
        else:
            d.rectangle([x0 + 32, y0 + 96, x0 + 96, y0 + 103], fill='#a5623f')
            for q in range(x0 + 34, x0 + 96, 7): d.ellipse([q - 5, y0 + 86 + rr.integers(0, 4), q + 6, y0 + 98], fill=['#ff5f7e', '#ffd24a', '#4fae4b'][rr.integers(3)])
im.resize((256, 256), Image.LANCZOS).save(f'{O}/house.png')
# ground floor shops
im = Image.new('RGB', (512, 128), '#efe4d0'); d = ImageDraw.Draw(im); nm = ['SURF', 'GELATO', 'CAFE', 'FISH']; aw = [('#ff6f59', '#fff6e2'), ('#17a5a5', '#fff6e2'), ('#ffb347', '#fff6e2'), ('#3f6fae', '#fff6e2')]
for i in range(4):
    x0 = i * 128; d.rectangle([x0 + 6, 44, x0 + 122, 122], fill='#274a5a'); d.polygon([(x0 + 6, 122), (x0 + 6, 80), (x0 + 50, 44), (x0 + 84, 44)], fill='#5fa9bf'); d.rectangle([x0 + 82, 50, x0 + 116, 128], fill='#8a4f33'); d.rectangle([x0 + 88, 56, x0 + 110, 92], fill='#8fd0dc'); d.rectangle([x0 + 6, 2, x0 + 122, 22], fill='#123a4a'); text(d, (x0 + 64, 12), nm[i], 18, '#ffe9b0')
    for k in range(8): d.polygon([(x0 + 4 + k * 15, 24), (x0 + 19 + k * 15, 24), (x0 + 19 + k * 15, 46), (x0 + 11 + k * 15, 53), (x0 + 4 + k * 15, 46)], fill=aw[i][k % 2])
save('shop', np.array(im))
# roof tiles, steel panels
r = np.zeros((S, S, 3)) + 60; rr = np.random.default_rng(73)
for j in range(9):
    for i in range(-1, 9): x0 = i * 32 + (j % 2) * 16; c = C('d9614a') * (.78 + .34 * rr.random()); cv2.ellipse(r, (x0 + 16, j * 32 - 6), (15, 34), 0, 0, 180, c.tolist(), -1, cv2.LINE_AA); cv2.ellipse(r, (x0 + 13, j * 32 - 6), (5, 28), 0, 0, 180, (c * 1.16).clip(0, 255).tolist(), -1, cv2.LINE_AA)
save('roof', r)
r = mix('e4e9ec', 'ffffff', noise(S, S, (6, 6), 74, 4)) * (1 - .10 * noise(S, S, (30, 2), 75, 3)[..., None])
for q in (0, 128): r[q:q + 4] *= .62; r[q + 4:q + 6] *= 1.05; r[:, q:q + 3] *= .72
for y0 in (12, 116, 140, 244):
    for x0 in range(14, 256, 24): cv2.circle(r, (x0, y0), 3, (150, 160, 168), -1, cv2.LINE_AA); cv2.circle(r, (x0 - 1, y0 - 1), 1, (255, 255, 255), -1)
save('steel', r)
# sky dome: u azimuth, v 0 = zenith .. 1 = below horizon
w, h = 1024, 512; v = np.linspace(0, 1, h)[:, None].repeat(w, 1); t = np.clip(v / .62, 0, 1)
sky = mix('1f6fd6', 'bfeaf7', t ** 1.6)
q = (noise(w, h, (8, 12), 17, 6)); band = ss(.12, .3, v) * (1 - ss(.55, .63, v)); cl = ss(.50, .66, q + .10 * (band - 1)) * band
q2 = np.roll(q, -9, 0); sh = np.clip(.5 + 4.5 * (q - q2), 0, 1); col = mix('b7cfe6', 'ffffff', sh); sky = sky * (1 - .93 * cl[..., None]) + col * .93 * cl[..., None]
glow = np.exp(-(((np.linspace(0, 1, w)[None] - .2) / .05) ** 2 + ((v - .3) / .1) ** 2)); sky += glow[..., None] * np.array([70, 60, 25]); sky[v[:, 0] > .635] = C('8fd6e6'); save('sky', sky)
print(len(os.listdir(O)), 'textures')
