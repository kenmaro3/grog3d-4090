"""Stage-by-stage GPU memory and time of one Grog3D run (run.run, unchanged pipeline).

    python -I bench.py --out DIR [--low-vram] [--texture] IMAGES...

Per stage: torch.cuda.max_memory_allocated / max_memory_reserved of this process (reset at
the start of each stage) and the device-wide used memory peak (polled, includes the bake
subprocess and non-torch allocations), minus the device-wide use before the run.
"""
import argparse, json, os, sys, threading, time, traceback
import torch

ap = argparse.ArgumentParser()
ap.add_argument("images", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--low-vram", action="store_true")
ap.add_argument("--texture", action="store_true")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import pynvml
pynvml.nvmlInit()
H = pynvml.nvmlDeviceGetHandleByIndex(0)
def dev_used():
    return pynvml.nvmlDeviceGetMemoryInfo(H).used
BASE = dev_used()

class Poll:
    def __init__(s):
        s.peak = 0; s.stop = False
        threading.Thread(target=s.loop, daemon=True).start()
    def loop(s):
        while not s.stop:
            u = dev_used()
            if u > s.peak: s.peak = u
            time.sleep(0.005)
    def reset(s):
        s.peak = dev_used()
P = Poll()
GiB = 2**30
stages = []
cur = {"name": None}

def start(name):
    torch.cuda.synchronize() if torch.cuda.is_initialized() else None
    if torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()
    P.reset()
    cur.update(name=name, t=time.perf_counter())

def close():
    if cur["name"] is None: return
    if torch.cuda.is_initialized(): torch.cuda.synchronize()
    alloc = torch.cuda.max_memory_allocated() / GiB if torch.cuda.is_initialized() else 0
    resv = torch.cuda.max_memory_reserved() / GiB if torch.cuda.is_initialized() else 0
    time.sleep(0.02)
    stages.append({"stage": cur["name"], "sec": round(time.perf_counter() - cur["t"], 2),
                   "torch_alloc_GiB": round(alloc, 2), "torch_reserved_GiB": round(resv, 2),
                   "device_peak_GiB": round((P.peak - BASE) / GiB, 2)})
    print(json.dumps(stages[-1]), flush=True)
    cur["name"] = None

def seg(name, fn):
    def w(*args, **kw):
        close(); start(name if not callable(name) else name())
        try:
            return fn(*args, **kw)
        finally:
            close(); start("other")
    return w

from grog3d.inference import pipeline, run as runmod, texture, sampler
from grog3d.models import encoders
count = {"n": 0}
names = ["ss_sample", "geo_sample", "tex_sample"]
def sname():
    count["n"] += 1
    return names[count["n"] - 1] if count["n"] <= 3 else f"sample{count['n']}"
sampler.sample = seg(sname, sampler.sample)
pipeline.decode_structure = seg("ss_decode", pipeline.decode_structure)
pipeline.decode_mesh = seg("mesh_decode", pipeline.decode_mesh)
encoders.VGGT.__call__ = seg("vggt", encoders.VGGT.__call__)
encoders.DINOv3.__call__ = seg("dino", encoders.DINOv3.__call__)
runmod.write = seg("repair_write", runmod.write)
texture.shape_latent = seg("shape_encode", texture.shape_latent)
bake_fn = seg("bake(subprocess)", texture.bake)

t0 = time.perf_counter()
status = "ok"; err = None
try:
    start("load_models")
    models = pipeline.Models(torch.device("cuda"), low_vram=a.low_vram) if a.low_vram else pipeline.Models(torch.device("cuda"))
    close(); start("other")
    args = runmod.parse_args(a.images + ["--out", a.out, "--seed", str(a.seed)] + (["--texture", "--bake-kernels", "trellis2-cuda"] if a.texture else []))
    def tex_models():
        close(); start("load_texture_models")
        if a.low_vram:
            t = texture.TextureModels(models.device, models.offloader)
        else:
            t = texture.TextureModels(models.device)
        close(); start("other")
        return t
    def bake_wrapped(*x):
        if a.low_vram:
            models.offloader.release()
        return bake_fn(*x)
    runmod.run(args, models, tex_models, bake_wrapped)
    close()
except Exception as e:
    status = "error"; err = "".join(traceback.format_exception_only(type(e), e)).strip()
    close()
    traceback.print_exc()
total = time.perf_counter() - t0
P.stop = True
res = {"status": status, "error": err, "low_vram": a.low_vram, "texture": a.texture,
       "images": len(a.images), "total_sec": round(total, 1),
       "sec_excluding_model_load": round(total - sum(s["sec"] for s in stages if s["stage"] in ("load_models", "load_texture_models")), 1),
       "max_torch_alloc_GiB": max((s["torch_alloc_GiB"] for s in stages), default=0),
       "max_device_peak_GiB": max((s["device_peak_GiB"] for s in stages), default=0),
       "gpu": torch.cuda.get_device_name(0), "stages": stages}
json.dump(res, open(os.path.join(a.out, "bench.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "stages"}))
