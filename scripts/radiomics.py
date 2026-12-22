"""Portal tumour descriptors and 2 mm context in training feature order."""
import nibabel as nib
import numpy as np
from scipy import ndimage

STATS = ("mean", "std", "p10", "median", "p90", "entropy", "contrast", "homogeneity")
FIELDS = ("log_volume_ml", "log_components", "largest_fraction", "sphericity_voxel",
          "axis_ratio", "flatness", "hu_mean", "hu_std", "hu_p10", "hu_median",
          "hu_p90", "hu_iqr", "hu_mad", "entropy", "glcm_contrast", "glcm_homogeneity",
          "glcm_energy", "glcm_entropy")


def entropy(prob):
    p = prob[prob > 0]
    return float(-p @ np.log2(p))


def radiomics(image, prediction):
    """Physical burden over all components. Shape and HU on largest 26-connected focus."""
    ct, mask = nib.load(image), nib.load(prediction)
    if (len(ct.shape) != 3 or ct.shape != mask.shape or
            not np.allclose(ct.affine, mask.affine, atol=1e-3, rtol=0)):
        raise ValueError(f"Portal/mask geometry mismatch: {prediction}")
    raw = np.asarray(mask.dataobj)
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError(f"Expected binary nnU-Net prediction: {prediction}")
    if not raw.any():
        return np.full(len(FIELDS), np.nan)
    # Crop before connected components to limit RAM.
    box = ndimage.find_objects(raw.astype(np.uint8), max_label=1)[0]
    labels, n = ndimage.label(raw[box], structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())[1:]
    roi = labels == sizes.argmax() + 1
    mat = ct.affine[:3, :3]
    unit = ct.header.get_xyzt_units()[0]
    if unit not in ("unknown", "mm") or abs(np.linalg.det(mat)) < 1e-8:
        raise ValueError(f"Expected a nonsingular grid in mm: {image}")
    voxel = abs(np.linalg.det(mat))
    vol = voxel * sizes.max()
    area = 0.
    for axis in range(3):
        face = np.linalg.norm(np.cross(mat[:, (axis+1) % 3], mat[:, (axis+2) % 3]))
        area += face * np.count_nonzero(np.diff(roi, axis=axis, prepend=False, append=False))
    coords = np.argwhere(roi) @ mat.T
    coords -= coords.mean(axis=0)
    inertia = (coords.T @ coords) / len(coords) + mat @ mat.T / 12
    axes = np.sqrt(np.maximum(np.linalg.eigvalsh(inertia), 0))
    hu = np.asarray(ct.dataobj[box], dtype=np.float64)[roi]
    if not np.isfinite(hu).all():
        raise ValueError(f"Invalid HU in lesion: {image}")
    p10, q1, median, q3, p90 = np.percentile(hu, [10, 25, 50, 75, 90])
    # Fixed 10 HU bins over [-200,300), clipped tails. Pool symmetric pairs
    # along the two in-plane axes only (portal slices are anisotropic).
    bins = np.clip(np.floor((hu + 200) / 10), 0, 49).astype(np.int32)
    grid = np.full(roi.shape, -1, dtype=np.int32)
    grid[roi] = bins
    counts = np.zeros((50, 50))
    for axis in (0, 1):
        g = np.moveaxis(grid, axis, 0)
        a, b = g[:-1], g[1:]
        valid = (a >= 0) & (b >= 0)
        counts += np.bincount(a[valid]*50 + b[valid], minlength=2500).reshape(50, 50)
    glcm = (counts + counts.T) / max(1, 2 * counts.sum())
    d = np.subtract.outer(np.arange(50), np.arange(50)) ** 2
    return np.array([np.log1p(voxel * sizes.sum() / 1000), np.log1p(n), sizes.max()/sizes.sum(),
                     (36*np.pi*vol**2)**(1/3)/area, axes[1]/axes[2], axes[0]/axes[2],
                     hu.mean(), hu.std(), p10, median, p90, q3-q1, np.mean(abs(hu-hu.mean())),
                     entropy(np.bincount(bins)/len(bins)), (glcm*d).sum(),
                     (glcm/(1+d)).sum(), (glcm**2).sum(), entropy(glcm)])


def regions(mask, spacing):
    """Distances between voxel centres in mm. Exclude all satellite lesions from shells."""
    mask = np.asarray(mask, dtype=bool)
    labels, n = ndimage.label(mask, structure=np.ones((3,)*3, bool))
    if not n:
        return None
    main = labels == (np.bincount(labels.ravel())[1:].argmax()+1)
    box = ndimage.find_objects(main.astype(np.uint8), max_label=1)[0]
    pad = np.ceil(2 / np.asarray(spacing)).astype(int)
    crop = tuple(slice(max(0, s.start-p), min(size, s.stop+p))
                 for s, p, size in zip(box, pad, mask.shape))
    core = main[crop]
    distance = ndimage.distance_transform_edt(~core, sampling=spacing)
    return crop, core | ((~mask[crop]) & (distance <= 2+1e-6))


def stats(image, roi):
    v = image[roi].astype(float)
    if not len(v) or not np.isfinite(v).all():
        return [np.nan]*len(STATS)
    # 25 HU bin width. Symmetric in-plane GLCM contrast and homogeneity.
    q = np.floor(v/25).astype(np.int32)
    _, freq = np.unique(q, return_counts=True)
    grid = np.zeros(roi.shape, dtype=np.float32)
    grid[roi] = q
    pairs = []
    for axis in (0, 1):
        g, m = np.moveaxis(grid, axis, 0), np.moveaxis(roi, axis, 0)
        pairs.append((g[1:] - g[:-1])[m[1:] & m[:-1]]**2)
    d = np.concatenate(pairs)
    return [v.mean(), v.std(), *np.percentile(v, [10, 50, 90]), entropy(freq/len(v)),
            d.mean() if len(d) else 0., (1/(1+d)).mean() if len(d) else 0.]


def local_inputs(image, pred):
    lesion = radiomics(image, pred)
    ct, lab = nib.load(image), nib.load(pred)
    spacing = nib.affines.voxel_sizes(ct.affine)
    axes = ct.affine[:3, :3]/spacing
    if ct.header.get_xyzt_units()[0] not in ("unknown", "mm") or not np.allclose(
            axes.T @ axes, np.eye(3), atol=1e-4):
        raise ValueError("Expected orthogonal CT grid in millimetres")
    result = regions(np.asarray(lab.dataobj), spacing)
    extra = np.full(len(STATS), np.nan)
    if result is not None:
        crop, roi = result
        extra = stats(np.asarray(ct.dataobj[crop], dtype=np.float32), roi)
    matrices = [lesion[None], np.concatenate([lesion, extra])[None]]
    return matrices, "empty" if result is None else "ok"
