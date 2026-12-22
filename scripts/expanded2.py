"""Expanded2 inference for one four-phase CT."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import radar
from radiomics import local_inputs

FOLDS = range(5)
EXTRA = ("non_contrast", "arterial", "delayed")


def predict_head(state, portal, diff, matrices):
    z = (portal - state["mean"]) / state["std"]
    d = (diff.reshape(len(portal), -1) - state["dmean"]) / state["dstd"]
    pc = (d - state["center"]) @ state["components"].T
    base = z @ state["coef"] + state["bias"] + pc @ state["phase"]
    scores = base.copy()
    for name, data in zip(("local", "expanded"), matrices):
        valid = np.isfinite(data).all(axis=1)
        z = (data[valid] - state[name+"_mean"]) / state[name+"_std"]
        scores[valid] = base[valid] + z.clip(-5, 5) @ state[name+"_weight"]
    return softmax(scores, axis=1)


def predict(args):
    meta = json.loads((args.bundle/"model.json").read_text())
    classes = meta["classes"]
    if (meta["version"] != 1 or tuple(meta["phases"]) != radar.PHASES or
            classes != ["HCC", "ICC", "Metastasis", "HH"]):
        raise ValueError("Incompatible Expanded2 model")
    paths = {phase: (args.case/(phase+".nii.gz")).resolve() for phase in radar.PHASES}
    for path in paths.values():
        if len(nib.load(path).shape) != 3:
            raise ValueError(f"Expected a 3D CT: {path}")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    radar_root = args.work/"damo-radar/ckpt"
    os.environ.update(MODEL_ROOT=str(radar_root), CONFIGS_ROOT=str(radar_root))
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp)/"results"
        stage.mkdir()
        scans = Path(tmp)/"input"
        scans.mkdir()
        (scans/"case_0000.nii.gz").symlink_to(paths["portal"])
        masks = []
        for f in FOLDS:
            folder = Path(tmp)/f"fold_{f}"
            subprocess.run([args.nn_env/"bin/nnUNetv2_predict_from_modelfolder",
                            "-i", scans, "-o", folder, "-m", args.bundle/"segmenter",
                            "-f", str(f), "-chk", "checkpoint_final.pth", "-npp", "1", "-nps", "1"],
                           check=True, env=dict(os.environ, nnUNet_compile="false"))
            mask = stage/f"mask_fold_{f}.nii.gz"
            (folder/"case.nii.gz").rename(mask)
            masks.append(mask)
        radar.extract(pd.DataFrame([paths], index=["case"]), args.work)
        features = {}
        for phase, path in paths.items():
            vec = np.load(radar.cache_path(args.work, "case", phase, path), allow_pickle=False)
            if vec.shape != (256,) or not np.isfinite(vec).all():
                raise ValueError(f"Invalid RADAR vector for {phase}")
            features[phase] = vec.astype(float)[None]
        portal = features["portal"]
        diff = np.stack([features[p]-portal for p in EXTRA], axis=1)
        probabilities, statuses = [], []
        for f, mask in enumerate(masks):
            matrices, status = local_inputs(paths["portal"], mask)
            with np.load(args.bundle/f"head_{f}.npz", allow_pickle=False) as state:
                probabilities.append(predict_head(state, portal, diff, matrices)[0])
            statuses.append(status)
        mean = np.mean(probabilities, axis=0)
        if not np.isfinite(mean).all():
            raise ValueError("Invalid prediction")
        result = dict(prediction=classes[mean.argmax()], probabilities=dict(zip(classes, mean)),
                      mask_status=statuses, fold_probabilities=np.asarray(probabilities).tolist())
        text = json.dumps(result, indent=2, allow_nan=False)
        (stage/"prediction.json").write_text(text)
        stage.rename(args.output)
        print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "bundle", "case", "output", "nn-env"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        predict(args)
