"""Normal-shaded renders of meshes (camera-0 frame, OpenCV axes) from two viewpoints,
tiled into one PNG with labels. Rows = meshes, columns = views.

    python -I render.py OUT.png LABEL=mesh.ply [LABEL=mesh.ply ...] [--input img.jpg]
"""
import argparse, math
import numpy as np, torch, trimesh
import nvdiffrast.torch as dr
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("meshes", nargs="+")
ap.add_argument("--input", default=None)
ap.add_argument("--w", type=int, default=480); ap.add_argument("--h", type=int, default=360)
a = ap.parse_args()
ctx = dr.RasterizeCudaContext()

def look_at(eye, target, up):
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    d = np.cross(f, r)  # OpenCV: x right, y down, z forward
    R = np.stack([r, d, f]); return R, -R @ eye

def render(mesh, R, t, fov=60.0):
    v = torch.tensor(np.asarray(mesh.vertices) @ R.T + t, dtype=torch.float32, device="cuda")
    f = torch.tensor(np.asarray(mesh.faces), dtype=torch.int32, device="cuda")
    n = torch.tensor(np.asarray(mesh.vertex_normals) @ R.T, dtype=torch.float32, device="cuda")
    fx = 1 / math.tan(math.radians(fov) / 2); asp = a.w / a.h
    near, far = 0.01, 100.0
    z = v[:, 2:3]
    clip = torch.cat([v[:, :1] * fx / asp, -v[:, 1:2] * fx,
                      z * (far + near) / (far - near) - 2 * far * near / (far - near), z], 1)
    rast, _ = dr.rasterize(ctx, clip[None].contiguous(), f, (a.h, a.w))
    nn_, _ = dr.interpolate(n[None].contiguous(), rast, f)
    nn_ = torch.nn.functional.normalize(nn_, dim=-1)
    col = (nn_ * torch.tensor([1, -1, -1.0], device="cuda") * 0.5 + 0.5)
    col = torch.where(rast[..., 3:] > 0, col, torch.ones_like(col))
    return (col[0].flip(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

items = [m.split("=", 1) for m in a.meshes]
meshes = [(lab, trimesh.load(p, process=False)) for lab, p in items]
ref = meshes[0][1]
c = ref.vertices.mean(0); ext = np.linalg.norm(ref.bounds[1] - ref.bounds[0])
views = [(np.eye(3), np.zeros(3), 70.0)]
eye = c + np.array([0.0, -0.6, -0.9]) * ext  # above and behind the reference camera
R, t = look_at(eye, c, np.array([0, -1.0, 0])); views.append((R, t, 55.0))
eye2 = c + np.array([0.9, -0.5, -0.2]) * ext
R2, t2 = look_at(eye2, c, np.array([0, -1.0, 0])); views.append((R2, t2, 55.0))
rows = []
for lab, m in meshes:
    row = np.concatenate([render(m, R_, t_, fov) for R_, t_, fov in views], 1)
    img = Image.fromarray(row); ImageDraw.Draw(img).text((8, 8), lab, fill=(0, 0, 0))
    rows.append(np.asarray(img))
grid = np.concatenate(rows, 0)
if a.input:
    inp = Image.open(a.input).convert("RGB"); inp.thumbnail((a.w, a.h))
    pad = np.full((a.h, grid.shape[1], 3), 255, np.uint8); x = np.asarray(inp)
    pad[: x.shape[0], : x.shape[1]] = x
    ImageDraw.Draw(Image.fromarray(pad))
    grid = np.concatenate([pad, grid], 0)
Image.fromarray(grid).save(a.out)
print(a.out, grid.shape)
