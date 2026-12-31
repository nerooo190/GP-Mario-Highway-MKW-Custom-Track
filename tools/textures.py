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
# sky dome: u azimuth, v 0 = zenith .. 1 = below horizon
w, h = 1024, 512; v = np.linspace(0, 1, h)[:, None].repeat(w, 1); t = np.clip(v / .62, 0, 1)
sky = mix('1f6fd6', 'bfeaf7', t ** 1.6)
q = (noise(w, h, (8, 12), 17, 6)); band = ss(.12, .3, v) * (1 - ss(.55, .63, v)); cl = ss(.50, .66, q + .10 * (band - 1)) * band
q2 = np.roll(q, -9, 0); sh = np.clip(.5 + 4.5 * (q - q2), 0, 1); col = mix('b7cfe6', 'ffffff', sh); sky = sky * (1 - .93 * cl[..., None]) + col * .93 * cl[..., None]
glow = np.exp(-(((np.linspace(0, 1, w)[None] - .2) / .05) ** 2 + ((v - .3) / .1) ** 2)); sky += glow[..., None] * np.array([70, 60, 25]); sky[v[:, 0] > .635] = C('8fd6e6'); save('sky', sky)
print(len(os.listdir(O)), 'textures')
