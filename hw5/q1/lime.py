import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import json
import os 

# Load the pre-trained ResNet18 model
model = models.resnet18(pretrained=True)
model.eval()  # Set model to evaluation mode

# Define the image preprocessing transformations
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])
# split the normalization out of the original preprocess compose
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

# Load the ImageNet class index mapping
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "imagenet_class_index.json")) as f:
    class_idx = json.load(f)
idx2label = [class_idx[str(k)][1] for k in range(len(class_idx))]
idx2synset = [class_idx[str(k)][0] for k in range(len(class_idx))]
id2label = {v[0]: v[1] for v in class_idx.values()}

imagenet_path = os.path.join(here, "imagenet_samples")

# List of image file paths
image_paths = sorted(name for name in os.listdir(imagenet_path) if name.lower().endswith(".jpeg"))

####### LIME ########

from pathlib import Path

import numpy as np
from skimage.segmentation import slic
from sklearn.linear_model import LinearRegression


N_SEGMENTS = 50
N_MASKS = 1000

## output directory
output_dir = Path(here) / "results" / "lime"
output_dir.mkdir(parents=True, exist_ok=True)
np.random.seed(42)


@torch.no_grad()
def lime(model, image, segments, target):
    # make N_MASKS samples 
    n_segments = int(segments.max()) + 1
    masks = np.random.randint(0, 2, size=(N_MASKS, n_segments))
    masks[0] = 1 # the original input

    # expand each mask to pixels and fill hidden pixels with gray (0.5)
    segment_tensor = torch.from_numpy(segments).to(image.device)
    mask_tensor = torch.from_numpy(masks).to(device=image.device, dtype=torch.bool)
    visible = mask_tensor[:, segment_tensor] # （1000, 224, 224)
    masked = torch.where(visible[:, None], image, 0.5) # (1000, 3, 224, 224)

    # calculate the L2 distance between the masked version
    distances = ((masked - image) ** 2).sum(dim=(1, 2, 3)).sqrt().cpu().numpy()
    weights = np.exp(-(distances / (0.25 * np.sqrt(image.numel()))) ** 2) # here we use 0.25 which is the default value used in the official implementation

    # get the srouce for the masked versions
    output = model(normalize(masked))
    scores = output.softmax(dim=1)[:, target].cpu().numpy()

    # Fit the weighted linear surrogate on all superpixels.
    surrogate = LinearRegression().fit(masks, scores, sample_weight=weights)
    return surrogate.coef_


for img_path in image_paths:
    # Open and preprocess the image
    my_img = os.path.join(imagenet_path, img_path)
    with Image.open(my_img) as input_image:
        input_tensor = preprocess(input_image.convert("RGB"))
    input_batch = input_tensor.unsqueeze(0)  # Create a mini-batch as expected by the model

    # Move the input and model to GPU if available
    if torch.cuda.is_available():
        input_batch = input_batch.to('cuda')
        model.to('cuda')

    # Perform inference
    with torch.no_grad():
        output = model(normalize(input_batch))

    # Get the predicted class index
    _, predicted_idx = torch.max(output, 1)
    predicted_idx = predicted_idx.item()
    predicted_synset = idx2synset[predicted_idx]
    predicted_label = idx2label[predicted_idx]

    print(f"Predicted label: {predicted_synset} ({predicted_label})")

    ###
    # segment the image to super-pixel
    rgb = input_tensor.permute(1, 2, 0).numpy() # convert to skimage's slice's input shape
    segments = slic(rgb, n_segments=N_SEGMENTS, start_label=0) # segment to super pixels； id starts from 0
    coefficients = lime(model, input_batch[0], segments, predicted_idx)

    # Save the two pixel grids and a readable table of superpixel scores.
    name = Path(img_path).stem
    np.save(output_dir / f"{name}_pixel_scores.npy", coefficients[segments])
    np.save(output_dir / f"{name}_segments.npy", segments)
    np.savetxt(
        output_dir / f"{name}_segment_scores.txt",
        np.column_stack((np.arange(len(coefficients)), coefficients)),
        fmt=("%d", "%.17g"), delimiter="\t",
        header="segment_id\tlime_score",
    )
