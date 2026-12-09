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

####### SmoothGrad ########

from pathlib import Path

import numpy as np


N_NOISY = 50
NOISE_STD = 0.1

## output directory
output_dir = Path(here) / "results" / "smoothgrad"
output_dir.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)
model.requires_grad_(False)


def gradients(model, images, target):
    # get the gradient to all images wrt target
    images = images.detach().requires_grad_(True)
    logits = model(normalize(images))
    return torch.autograd.grad(logits[:, target].sum(), images)[0]


def smoothgrad(model, image, target):
    # Add noise and take average over the gradient
    noise = torch.randn((N_NOISY, *image.shape), device=image.device)
    noisy = image + NOISE_STD * noise
    return gradients(model, noisy, target).mean(dim=0)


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
    # get the smoothgrad over the image as score
    smooth_rgb = smoothgrad(model, input_batch[0], predicted_idx)
    name = Path(img_path).stem
    np.save(output_dir / f"{name}_pixel_scores.npy", smooth_rgb.abs().mean(dim=0).cpu().numpy())

    # Save the plain gradient for the mountain bike comparison.
    if name == "mountain_bike":
        plain = gradients(model, input_batch, predicted_idx)[0]
        np.save(output_dir / f"{name}_plain_gradient.npy", plain.abs().mean(dim=0).cpu().numpy())
