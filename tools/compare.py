"""Chamfer distance and F-score between two meshes (same frame), normalised by the cube side.

    python -I compare.py REF.ply TEST.ply [--side S] [--n 300000]
"""
import argparse, json
import numpy as np, trimesh
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("ref"); ap.add_argument("test")
ap.add_argument("--side", type=float, default=None)
ap.add_argument("--n", type=int, default=300000)
a = ap.parse_args()
r = trimesh.load(a.ref, process=False); t = trimesh.load(a.test, process=False)
side = a.side or float(np.max(r.bounds[1] - r.bounds[0]))
rng = np.random.default_rng(0)
pr = trimesh.sample.sample_surface(r, a.n, seed=0)[0]
pt = trimesh.sample.sample_surface(t, a.n, seed=1)[0]
d_rt = cKDTree(pt).query(pr)[0] / side   # ref -> test (completeness)
d_tr = cKDTree(pr).query(pt)[0] / side   # test -> ref (accuracy)
out = {"ref": a.ref, "test": a.test, "side": side,
       "faces_ref": int(len(r.faces)), "faces_test": int(len(t.faces)),
       "identical_arrays": bool(r.vertices.shape == t.vertices.shape and r.faces.shape == t.faces.shape and np.array_equal(r.vertices, t.vertices) and np.array_equal(r.faces, t.faces)),
       "chamfer_l1_x1e3": round(float(d_rt.mean() + d_tr.mean()) / 2 * 1e3, 4)}
for tau in (0.005, 0.01):
    p = float((d_tr < tau).mean()); rc = float((d_rt < tau).mean())
    out[f"F@{tau}"] = round(2 * p * rc / (p + rc + 1e-12), 4)
print(json.dumps(out))
