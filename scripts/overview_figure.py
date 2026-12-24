"""One network from every family, coloured by class (from the website's pictures).   python scripts/overview_figure.py out.png [columns]"""
import json, math, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "site" / "data"
def oklch(L, C, h):
    a, b = C * math.cos(math.radians(h)), C * math.sin(math.radians(h))
    l, m, s = (L + .3963377774 * a + .2158037573 * b) ** 3, (L - .1055613458 * a - .0638541728 * b) ** 3, (L - .0894841775 * a - 1.291485548 * b) ** 3
    f = lambda x: round(255 * (12.92 * x if x <= .0031308 else 1.055 * x ** (1 / 2.4) - .055)) if x > 0 else 0
    return tuple(min(255, f(x)) for x in (4.0767416621 * l - 3.3077115913 * m + .2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - .3413193965 * s, -.0041960863 * l - .7034186147 * m + 1.707614701 * s))
I, M = json.loads((D / "index.json").read_text()), json.loads((D / "meta.json").read_text())
cols, s, pad = int(sys.argv[2]) if len(sys.argv) > 2 else 12, 200, 10
F = [(c["letter"], f) for c in I["classes"] for f in c["families"]]
rows = -(-len(F) // cols); W, H = cols * (s + pad) + pad, rows * (s + pad + 26) + pad
im = Image.new("RGB", (W, H), "#f7f6f2"); d = ImageDraw.Draw(im); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
for j, (l, f) in enumerate(F):
    h = (25 + "ABCDEFGHIJKL".index(l) * 150) % 360; x, y = pad + j % cols * (s + pad), pad + j // cols * (s + pad + 26)
    ids = [m["id"] for m in M if m["fam"] == f["name"]]; t = Image.open(D / "thumb" / f"{ids[len(ids) // 2]}.webp").convert("RGBA").resize((s - 10, s - 10))
    d.rounded_rectangle((x, y, x + s, y + s + 22), 14, fill=oklch(.965, .028, h), outline=oklch(.89, .07, h))
    im.paste(Image.new("RGB", t.size, oklch(.47, .12, h)), (x + 5, y + 5), t.getchannel("A"))
    name = f["title"]
    while d.textlength(name, font) > s - 14: name = name[:-2].rstrip("…") + "…"
    d.text((x + 7, y + s + 1), name, fill=oklch(.47, .12, h), font=font)
im.save(sys.argv[1])
