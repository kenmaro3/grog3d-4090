"""Call the public Grog3D HF Space anonymously and save the returned mesh."""
import json, os, shutil, sys, time
from gradio_client import Client, handle_file
out, texture, *imgs = sys.argv[1:]
c = Client("facebook/grog3d", verbose=False)
t = time.time()
seed = int(os.environ.get("SEED", "0"))
r = c.predict([handle_file(p) for p in imgs], texture == "1", 1, 0, 0, False, seed, api_name="/reconstruct")
dt = time.time() - t
print(json.dumps(r, default=str)[:2000])
import os; os.makedirs(out, exist_ok=True)
def find(x):
    if isinstance(x, str) and os.path.isfile(x): yield x
    elif isinstance(x, dict):
        for v in x.values(): yield from find(v)
    elif isinstance(x, (list, tuple)):
        for v in x: yield from find(v)
import subprocess
base = c.src.rstrip("/")
files = []
for f in r.get("files", []):
    if f["name"] in ("single_repaired.ply", "run.json"):
        dst = f"{out}/{f['name']}"
        subprocess.run(["curl", "-sS", "-m", "3000", "--retry", "3", "-o", dst, base + f["url"]], check=True); files.append(dst)
json.dump({"wall_sec": dt, "result": r, "files": files}, open(f"{out}/space.json", "w"), default=str, indent=1)
print("wall", dt, files)
