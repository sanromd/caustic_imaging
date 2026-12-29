"""Image comparison metrics (scale-invariant)."""
import numpy as np
from skimage.metrics import structural_similarity


def compare(img, ref):
    """Pearson r, SSIM and relative RMS error after normalising both to mean 1."""
    a = np.asarray(img, float); b = np.asarray(ref, float)
    a = a / a.mean(); b = b / b.mean()
    r = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    rng = float(max(a.max(), b.max()) - min(a.min(), b.min()))
    ssim = float(structural_similarity(a, b, data_range=rng, gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))
    nrmse = float(np.sqrt(((a - b) ** 2).mean()) / b.std())
    return dict(pearson=r, ssim=ssim, nrmse=nrmse)
