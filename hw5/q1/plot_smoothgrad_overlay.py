from pathlib import Path

from PIL import Image
from torchvision import transforms


here = Path(__file__).resolve().parent
score_dir = here / "results" / "smoothgrad"
image_dir = here / "imagenet_samples"
resize = transforms.Resize(256)
center_crop = transforms.CenterCrop(224)

images = {}
for image_path in image_dir.iterdir():
    if image_path.suffix.lower() == ".jpeg":
        images[image_path.stem] = image_path

for heatmap_path in sorted(score_dir.glob("*_heatmap.png")):
    name = heatmap_path.stem.removesuffix("_heatmap")
    image_name = name.removesuffix("_plain_gradient")
    image_path = images[image_name]
    with Image.open(image_path) as source:
        rgb = source.convert("RGB")
    rgb = resize(rgb)
    rgb = center_crop(rgb)

    with Image.open(heatmap_path) as heatmap:
        heatmap_rgb = heatmap.convert("RGB")
    overlay = Image.blend(rgb, heatmap_rgb, alpha=0.55)
    overlay_path = heatmap_path.with_name(f"{name}_overlay.png")
    overlay.save(overlay_path)
