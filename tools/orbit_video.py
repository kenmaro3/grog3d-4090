"""Side-by-side orbit frames of two or more meshes (same frame, same camera path), as PNGs.

    python -I orbit_video.py OUTDIR TITLE "LABEL|SUBLABEL=mesh.ply" ... [--frames 600]

Camera: swings around the reference mesh's centre (first mesh) at a fixed elevation, looking
down from behind the first input camera (the side the photos see into); the top of the room
(ceiling) is cut away so the inside stays visible.
Encode the PNGs with ffmpeg separately (no audio track).
"""
import argparse, math, os
import numpy as np, torch, trimesh
import nvdiffrast.torch as dr
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("outdir"); ap.add_argument("title"); ap.add_argument("meshes", nargs="+")
ap.add_argument("--frames", type=int, default=600)
ap.add_argument("--W", type=int, default=1920); ap.add_argument("--H", type=int, default=1080)
ap.add_argument("--elev", type=float, default=38.0)
ap.add_argument("--dist", type=float, default=1.05)
ap.add_argument("--cull", choices=("front", "back", "none"), default="none")
ap.add_argument("--cut", type=float, default=0.15, help="drop faces in this top fraction of the height (the ceiling)")
ap.add_argument("--swing", type=float, default=60.0, help="azimuth swing in degrees around the open side (0 = full orbit)")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
ctx = dr.RasterizeCudaContext()
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f_title, f_lab, f_sub = ImageFont.truetype(FONTB, 44), ImageFont.truetype(FONTB, 40), ImageFont.truetype(FONT, 30)

items = []
for spec in a.meshes:
    lab, path = spec.rsplit("=", 1)
    lab, sub = (lab.split("|", 1) + [""])[:2]
    m = trimesh.load(path, process=False, force="mesh")
    items.append((lab, sub,
                  torch.tensor(np.asarray(m.vertices), dtype=torch.float32, device="cuda"),
                  torch.tensor(np.asarray(m.faces), dtype=torch.int32, device="cuda")))
ref_v = items[0][2]
lo, hi = ref_v.min(0).values, ref_v.max(0).values
center = (lo + hi) / 2; ext = float((hi - lo).norm())
y_cut = float(lo[1] + a.cut * (hi[1] - lo[1]))  # OpenCV frame: smaller y is higher up
for i, (lab, sub, v, f) in enumerate(items):
    cy = v[f.long()][..., 1].mean(1)
    items[i] = (lab, sub, v, f[cy > y_cut].contiguous())
n = len(items); top = 110
pw, ph = a.W // n, a.H - top

def look_at(eye, target, up):
    f = target - eye; f = f / f.norm()
    r = torch.linalg.cross(f, up); r = r / r.norm()
    d = torch.linalg.cross(f, r)
    R = torch.stack([r, d, f]); return R, -R @ eye

def render(v, f, R, t, fov=50.0):
    vc = v @ R.T + t
    fx = 1 / math.tan(math.radians(fov) / 2); asp = pw / ph
    near, far = 0.01, 100.0
    z = vc[:, 2:3]
    clip = torch.cat([vc[:, :1] * fx / asp, -vc[:, 1:2] * fx,
                      z * (far + near) / (far - near) - 2 * far * near / (far - near), z], 1)
    # face normals in camera space; drop faces by orientation relative to the view ray
    v0, v1, v2 = vc[f[:, 0].long()], vc[f[:, 1].long()], vc[f[:, 2].long()]
    fn = torch.nn.functional.normalize(torch.linalg.cross(v1 - v0, v2 - v0), dim=-1)
    facing = (fn * (v0 + v1 + v2) / 3).sum(-1)  # >0: normal points away from the camera
    keep = {"front": facing > 0, "back": facing < 0, "none": torch.ones_like(facing, dtype=torch.bool)}[a.cull]
    fk = f[keep].contiguous()
    rast, _ = dr.rasterize(ctx, clip[None].contiguous(), fk, (ph, pw))
    tri = rast[0, ..., 3].long() - 1
    nrm = fn[keep][tri.clamp(min=0)]
    light = torch.nn.functional.normalize(torch.tensor([0.3, -0.5, -1.0], device="cuda"), dim=0)
    shade = 0.35 + 0.65 * (nrm * -light).sum(-1).abs()
    base = torch.tensor([0.86, 0.80, 0.72], device="cuda")
    col = shade[..., None] * base
    bg = torch.tensor([0.96, 0.96, 0.97], device="cuda")
    col = torch.where((tri >= 0)[..., None], col, bg)
    return (col.flip(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

up = torch.tensor([0, -1.0, 0], device="cuda")  # OpenCV frame: y down
el = math.radians(a.elev)
for k in range(a.frames):
    ph_ = 2 * math.pi * k / a.frames
    az = math.radians(a.swing) * math.sin(ph_) if a.swing > 0 else ph_
    # orbit around the vertical (y) axis, starting behind the reference camera (z < centre)
    d = torch.tensor([math.sin(az) * math.cos(el), -math.sin(el), -math.cos(az) * math.cos(el)], device="cuda")
    eye = center + d * ext * a.dist
    R, t = look_at(eye, center, up)
    canvas = Image.new("RGB", (a.W, a.H), (255, 255, 255))
    for i, (lab, sub, v, f) in enumerate(items):
        canvas.paste(Image.fromarray(render(v, f, R, t)), (i * pw, top))
    dr_ = ImageDraw.Draw(canvas)
    dr_.text((a.W // 2, 12), a.title, font=f_title, fill=(20, 20, 20), anchor="mt")
    for i, (lab, sub, _, _) in enumerate(items):
        cx = i * pw + pw // 2
        dr_.text((cx, top + 14), lab, font=f_lab, fill=(20, 20, 20), anchor="mt")
        if sub:
            dr_.text((cx, top + 62), sub, font=f_sub, fill=(70, 70, 70), anchor="mt")
        if i:
            dr_.line([(i * pw, top), (i * pw, a.H)], fill=(200, 200, 200), width=3)
    canvas.save(f"{a.outdir}/f{k:04d}.png")
print("frames", a.frames, a.outdir)
