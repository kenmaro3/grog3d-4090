"""The headline numbers as one static PNG (three stat tiles).

    python -I numbers_png.py OUT.png
"""
import sys
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f = lambda s, b=False: ImageFont.truetype(FONTB if b else FONT, s)
W, H = 1920, 1080
INK, INK2, MUTED, LINE = (24, 24, 27), (63, 63, 70), (113, 113, 122), (212, 212, 216)
ACCENT, CRIT = (37, 99, 235), (185, 28, 28)
img = Image.new("RGB", (W, H), (250, 250, 250)); d = ImageDraw.Draw(img)
d.text((80, 60), "Grog3D on a 24 GB RTX 4090", font=f(64, True), fill=INK)
d.text((80, 145), "4 photos → room mesh with texture  ·  same weights, inference only", font=f(36), fill=MUTED)

tiles = [
    ("Upstream settings", "RTX 4090 (24 GB)",
     [("OOM", CRIT, "out of memory at 22.4 GB"), ("≈32 GB", INK, "estimated need")],
     "all networks resident"),
    ("Low-VRAM patch", "RTX 4090 (24 GB)",
     [("9.6 GB", ACCENT, "PyTorch peak; GPU total \u2264 12.3"), ("99 s", ACCENT, "one run, incl. 62 s model loads")],
     "CPU offload + chunked point encoder"),
    ("HF Space", "hosted demo GPU",
     [("≈28 GB", INK, "models resident (Space README)"), ("171 s", INK, "one run (12/17 post), unverified")],
     "browser time incl. queue, other GPU"),
]
tw, gap, top, th = 560, 40, 250, 740
for i, (title, gpu, stats, note) in enumerate(tiles):
    x = 80 + i * (tw + gap)
    d.rounded_rectangle([x, top, x + tw, top + th], radius=18, fill=(255, 255, 255), outline=LINE, width=2)
    d.text((x + 40, top + 36), title, font=f(44, True), fill=INK)
    d.text((x + 40, top + 96), gpu, font=f(32), fill=MUTED)
    for j, (big, col, lab) in enumerate(stats):
        y = top + 175 + j * 225
        d.text((x + 40, y), big, font=f(110, True), fill=col)
        d.text((x + 44, y + 135), lab, font=f(30), fill=INK2)
    d.text((x + 40, top + th - 70), note, font=f(26), fill=MUTED)
d.text((80, H - 60), "Memory: torch peak allocated (GiB). Times are wall-clock for one run. "
       "Need (est.) = weights 16.6 + point encoder 15.4. Space time: not like-for-like.", font=f(24), fill=MUTED)
img.save(sys.argv[1]); print(sys.argv[1])
