import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

PHASES = ("non_contrast", "arterial", "portal", "delayed")


def cache_path(work, pid, phase, source):
    stat = source.stat()
    signature = json.dumps(["radar-query-las-v1", pid, phase, str(source), stat.st_size, stat.st_mtime_ns])
    return work / "features" / (hashlib.sha256(signature.encode()).hexdigest() + ".npy")


def extract(paths, work):
    import nibabel as nib
    import torch

    folder = work / "damo-radar/RADAR_inference"
    sys.path.insert(0, str(folder))
    import inference_feat as radar

    if not torch.cuda.is_available():
        raise RuntimeError("RADAR extraction requires CUDA")
    target = nib.orientations.axcodes2ornt(("L", "A", "S"))
    (work / "features").mkdir(exist_ok=True)
    original = Path.cwd()
    model = None
    try:
        for phase in PHASES:
            pending = []
            for pid, path in paths[phase].items():
                source = (original / path).resolve()
                dest = cache_path(work, pid, phase, source)
                if not dest.exists():
                    pending.append((source, dest))
            print(f"{phase}: {len(pending)} of {len(paths)} scans to extract", flush=True)
            if not pending:
                continue
            os.chdir(folder)  # upstream reads ../ckpt/infer_text_embedding_radar.pt
            if model is None:
                model = radar.initialize()
            for start in range(0, len(pending), 8):
                batch = pending[start:start + 8]
                with tempfile.TemporaryDirectory(dir=work) as tmp:
                    scans = Path(tmp) / "scans"
                    scans.mkdir()
                    for j, (source, _) in enumerate(batch):
                        img = nib.load(source)
                        orient = nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine), target)
                        nib.save(img.as_reoriented(orient), scans / f"{j}.nii.gz")
                    radar.inference(model, str(scans), tmp, phase)
                    records = torch.load(Path(tmp) / f"RADAR_organ_feats_{phase}.pt",
                                         map_location="cpu", weights_only=False)
                    for j, (source, dest) in enumerate(batch):
                        liver = records.get(f"{j}.nii.gz", {}).get("肝", {})
                        vec = np.asarray(liver.get("query"), dtype=np.float32)
                        if vec.shape != (256,) or not np.isfinite(vec).all():
                            raise ValueError(f"Missing/invalid RADAR liver query: {source}")
                        staged = Path(tmp) / "vector.npy"
                        np.save(staged, vec)
                        staged.replace(dest)
                print(f"{phase}: {start+len(batch)}/{len(pending)} newly extracted", flush=True)
    finally:
        os.chdir(original)
