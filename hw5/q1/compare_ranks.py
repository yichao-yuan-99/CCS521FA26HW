from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr


here = Path(__file__).resolve().parent
lime_dir = here / "results" / "lime"
smoothgrad_dir = here / "results" / "smoothgrad"

print(f"{'Image':<15}  {'Kendall tau-b':>13}  {'Spearman rho':>12}")
for path in sorted(lime_dir.glob("*_segments.npy")):
    name = path.stem.removesuffix("_segments")
    segments = np.load(path)
    coefficients = np.loadtxt(lime_dir / f"{name}_segment_scores.txt", usecols=1, ndmin=1)
    smooth = np.load(smoothgrad_dir / f"{name}_pixel_scores.npy")

    lime_scores = np.abs(coefficients)
    # sum of scores in the superpixel
    smooth_scores = np.bincount(segments.ravel(), weights=smooth.ravel())
    tau = kendalltau(lime_scores, smooth_scores).statistic
    rho = spearmanr(lime_scores, smooth_scores).statistic
    print(f"{name:<15}  {tau:13.4f}  {rho:12.4f}")
