from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


here = Path(__file__).resolve().parent
score_dir = here / "results" / "smoothgrad"

for path in sorted(score_dir.glob("*_pixel_scores.npy")):
    name = path.stem.removesuffix("_pixel_scores")
    scores = np.load(path)
    plain_path = path.with_name(f"{name}_plain_gradient.npy")
    has_plain_gradient = plain_path.exists()

    # Use both score arrays to set the color scale for the mountain bike.
    scores_for_limit = scores
    if has_plain_gradient:
        plain_scores = np.load(plain_path)
        scores_for_limit = np.stack([scores, plain_scores])
    limit = np.quantile(scores_for_limit, 0.995)
    if limit == 0:
        limit = 1

    values = scores / limit
    if has_plain_gradient:
        values = np.sqrt(values)
        plain_values = plain_scores / limit
        plain_values = np.sqrt(plain_values)
        plain_heatmap_path = plain_path.with_name(f"{plain_path.stem}_heatmap.png")
        plt.imsave(plain_heatmap_path, plain_values, cmap="magma", vmin=0, vmax=1)

    heatmap_path = path.with_name(f"{name}_heatmap.png")
    plt.imsave(heatmap_path, values, cmap="magma", vmin=0, vmax=1)
