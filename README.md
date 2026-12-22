# Liver-Tumor-Classification

Research pipeline for four-phase liver CT. The classifier combines frozen RADAR liver features
with portal-phase radiomics from a 3D nnU-Net tumour mask and a 2 mm expansion of the largest lesion.
Classes are HCC, ICC, Metastasis (CRLM + BCLM) and HH.

| MCT-LTDiag, 516 patients | Accuracy | Macro-F1 | AUC |
|---|---:|---:|---:|
| Global RADAR + PCA + L2 | 79.84% | 79.01% | 0.9363 |
| Expanded2 | 81.78% | 81.27% | 0.9396 |

These exploratory results pool held-out predictions from five folds using fixed OOF masks.
New-case inference averages all five folds. Its performance needs independent evaluation.
Use de-identified research scans. [Dataset](https://doi.org/10.1038/s41597-025-06343-4)
and [RADAR code, weights and licence](https://github.com/alibaba-damo-academy/damo-radar).

## Test on a new case

Use Linux with an NVIDIA GPU, a CUDA 12.1 compatible driver, Python 3.10 with venv, Git,
curl, patch and flock. Run commands from the repository root. Obtain the trusted
`expanded2.tar` and checksum from the training server maintainer.
Setup downloads the pinned RADAR code and weights and installs nnU-Net in a separate environment.
The project-specific heads and nnU-Net weights come from the archive.

```bash
export RADAR_WORK="$PWD/work/radar"
bash scripts/run_expanded2.sh setup
bash scripts/run_expanded2.sh test
# Place expanded2.tar and expanded2.tar.sha256 in the project root.
sha256sum -c expanded2.tar.sha256 && tar -xf expanded2.tar -C "$RADAR_WORK"
CUDA_VISIBLE_DEVICES=0 bash scripts/run_expanded2.sh predict data/case01 predictions/case01
```

Prepare four 3D NIfTI files for one patient in CT Hounsfield units with millimetre geometry.
Use the acquisition orientation and slice axis of MCT-LTDiag (axial volumes).
The folder needs only these files:

```text
data/case01/
  non_contrast.nii.gz
  arterial.nii.gz
  portal.nii.gz
  delayed.nii.gz
```

Choose a fresh output folder per run. It receives five portal tumour masks and
`prediction.json` with the predicted class, mean probabilities, per-fold probabilities
(in the class order above) and mask status. An empty mask uses the global branch for that fold.
RADAR caches features under RADAR_WORK. Keep that directory and predictions private.
The CPU test uses synthetic data and substitutes both GPU models.

## Existing installation

Reuse the exported version 1 bundle, RADAR installation and nnU-Net environment.
Skip setup on the training host. Adjust paths to match the installation.

```bash
export RADAR_WORK=/data/$USER/liver-radar
export NNENV=$HOME/workspace/LiverSegCLS/LiverProject/nnunet_env
export EXPANDED2_BUNDLE=$RADAR_WORK/expanded2
bash scripts/run_expanded2.sh test
CUDA_VISIBLE_DEVICES=0 bash scripts/run_expanded2.sh predict data/case01 predictions/case01
```

The bundle must contain `model.json`, five `head_0.npz` through `head_4.npz` files
and a `segmenter/` directory with plans.json, dataset.json and fold_0 through fold_4
containing checkpoint_final.pth. Only load trusted checkpoints. Research use only.
