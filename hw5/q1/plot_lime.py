from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


here = Path(__file__).resolve().parent
score_dir = here / "results" / "lime"

for path in sorted(score_dir.glob("*_pixel_scores.npy")):
    name = path.stem.removesuffix("_pixel_scores")
    scores = np.load(path)
    limit = np.abs(scores).max()
    if limit == 0:
        limit = 1

    heatmap_path = path.with_name(f"{name}_heatmap.png")
    plt.imsave(heatmap_path, scores, cmap="RdBu_r", vmin=-limit, vmax=limit)
