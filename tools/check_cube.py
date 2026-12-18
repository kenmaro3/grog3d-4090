"""Scene preparation (VGGT + DINOv3 + cube) with all networks resident vs low-VRAM offload:
the two must agree bitwise, since offloading only moves the weights.

    python -I check_cube.py IMAGES...
"""
import json, sys
import torch
from grog3d.inference import pipeline

out = {}
for mode in (False, True):
    models = pipeline.Models(torch.device("cuda"), low_vram=mode)
    scene = pipeline.prepare_scene(models, sys.argv[1:], gravity=False)
    out[mode] = {k: (v.detach().float().cpu() if torch.is_tensor(v) else v) for k, v in vars(scene).items()}
    if models.offloader: models.offloader.release()
    del models, scene; torch.cuda.empty_cache()
res = {}
for k, a in out[False].items():
    b = out[True][k]
    if torch.is_tensor(a):
        res[k] = {"shape": list(a.shape), "bitwise_equal": bool(torch.equal(a, b))}
    else:
        res[k] = {"equal": str(a) == str(b), "value": str(a)[:120]}
print(json.dumps(res, indent=1))
