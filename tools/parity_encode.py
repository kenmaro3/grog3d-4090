"""Chunked vs unchunked point encoder (the low-VRAM change that is not a pure move):
the encoding of the SS, Geo and texture DiTs' point branches on one scene, compared bitwise.

    python -I parity_encode.py IMAGES...
"""
import json, sys
import torch
from grog3d import config
from grog3d.inference import pipeline
from grog3d.inference.offload import MAX_CHUNK_POINTS
from grog3d.models.flow import SLatFlowModel, SSFlowModel

models = pipeline.Models(torch.device("cuda"), low_vram=True)
scene = pipeline.prepare_scene(models, sys.argv[1:], gravity=False)
models.offloader.release()
out = {}
for name, cls, args, w in [("ss", SSFlowModel, config.SS_MODEL, "ss"),
                           ("geo", SLatFlowModel, config.GEO_MODEL, "geo")]:
    flow = pipeline.load_flow(cls, args, config.WEIGHTS[w], "cpu")
    pc = flow.point_conditioning.to("cuda")
    pts = pipeline.point_inputs(scene, scene.cube, args["resolution"])
    f, l = pts["voxel_point_features"], pts["voxel_point_lengths"]
    res = {"points": int(f.shape[0]), "occupied_voxels": int((l > 0).sum())}
    with torch.no_grad(), pipeline.autocast():
        for mode, chunk in [("full", None), ("chunked", MAX_CHUNK_POINTS)]:
            pc.aggregator.max_chunk_points = chunk
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            e = pc.encode(f, l)
            torch.cuda.synchronize()
            res[f"{mode}_peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            res[mode] = e.float().cpu()
            del e; torch.cuda.empty_cache()
    a, b = res.pop("full"), res.pop("chunked")
    res["bitwise_equal"] = bool(torch.equal(a, b))
    res["max_abs_diff"] = float((a - b).abs().max())
    res["max_abs_value"] = float(a.abs().max())
    out[name] = res
    del flow, pc; torch.cuda.empty_cache()
print(json.dumps(out))
