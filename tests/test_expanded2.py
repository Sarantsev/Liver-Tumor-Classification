"""Synthetic inference with GPU calls replaced."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import json

import nibabel as nib
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import expanded2 as app



class Expanded2Test(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(work=root, bundle=root/"bundle", segmenter=root,
                                   case=root, output=root/"result", nn_env=root)
            args.bundle.mkdir()
            meta = dict(version=1, phases=app.radar.PHASES, classes=["HCC","ICC","Metastasis","HH"])
            (args.bundle/"model.json").write_text(json.dumps(meta))
            state = dict(mean=np.zeros(256), std=np.ones(256), coef=np.zeros((256,4)),
                         bias=np.zeros(4), dmean=np.zeros(768), dstd=np.ones(768),
                         center=np.zeros(768), components=np.zeros((2,768)), phase=np.zeros((2,4)))
            for key, n in (("local",18), ("expanded",26)):
                state[key+"_mean"] = np.zeros(n)
                state[key+"_std"] = np.ones(n)
                state[key+"_weight"] = np.zeros((n,4))
            state["expanded_weight"][0,1] = 10
            for f in app.FOLDS:
                np.savez(args.bundle/f"head_{f}.npz", **state)
            volume = np.zeros((12, 12, 6), dtype=np.float32)
            for phase in app.radar.PHASES:
                nib.save(nib.Nifti1Image(volume, np.eye(4)), root/(phase+".nii.gz"))

            def segment(command, **kwargs):
                out = Path(command[command.index("-o")+1])
                out.mkdir()
                mask = volume.copy()
                if command[command.index("-f")+1] != "0":
                    mask[2:6, 3:6, 2:4] = 1
                nib.save(nib.Nifti1Image(mask, np.eye(4)), out/"case.nii.gz")

            def extract(paths, work):
                (work/"features").mkdir()
                for name, path in paths.loc["case"].items():
                    np.save(app.radar.cache_path(work, "case", name, path), rng.normal(size=256))

            with patch.object(app.subprocess, "run", segment), patch.object(app.radar, "extract", extract):
                app.predict(args)
            result = json.loads((args.output/"prediction.json").read_text())
            self.assertEqual(result["prediction"], "ICC")
            np.testing.assert_allclose(result["fold_probabilities"][0], .25)
            self.assertEqual(result["mask_status"], ["empty"]+["ok"]*4)
            np.testing.assert_allclose(list(result["probabilities"].values()),
                                       np.mean(result["fold_probabilities"], axis=0))
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1)


if __name__ == "__main__":
    unittest.main()
