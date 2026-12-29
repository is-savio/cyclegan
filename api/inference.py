"""
api/inference.py — Load a trained CycleGAN generator and translate a single image.
"""
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # one level up from api/

sys.path.append(PROJECT_ROOT)  # so "from src.models import Generator" works when run from api/
from src.models import Generator

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load once at import time -- not every request, this is expensive

CHECKPOINT_PATH_AB = os.path.join(PROJECT_ROOT, "outputs/checkpoints/G_AB_epoch20.pth")
CHECKPOINT_PATH_BA = os.path.join(PROJECT_ROOT, "outputs/checkpoints/G_BA_epoch20.pth")
G_AB = Generator().to(DEVICE)
G_AB.load_state_dict(torch.load(CHECKPOINT_PATH_AB, map_location=DEVICE))
G_AB.eval()  # IMPORTANT -- explained below

G_BA = Generator().to(DEVICE)
G_BA.load_state_dict(torch.load(CHECKPOINT_PATH_BA, map_location=DEVICE))
G_BA.eval()

# Same preprocessing as training, MINUS the random augmentation parts
# (you don't want randomness at inference time -- same input should always give same output)
preprocess = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


def translate_image(pil_image: Image.Image, direction: str) -> Image.Image:
    """
    pil_image: a PIL Image (RGB)
    direction: "AtoB" (Russian Blue -> Grumpy) or "BtoA" (Grumpy -> Russian Blue)
    returns: a PIL Image, the translated result
    """
    if direction not in ("AtoB", "BtoA"):
        raise ValueError(f"direction must be 'AtoB' or 'BtoA', got {direction}")

    model = G_AB if direction == "AtoB" else G_BA

    input_tensor = preprocess(pil_image.convert("RGB"))
    input_tensor = input_tensor.unsqueeze(0).to(DEVICE)  # add batch dim: (3,256,256) -> (1,3,256,256)

    with torch.no_grad():
        output_tensor = model(input_tensor)

    output_tensor = output_tensor.squeeze(0).cpu()          # remove batch dim -> (3,256,256)
    output_tensor = output_tensor * 0.5 + 0.5                # denormalize [-1,1] -> [0,1]
    output_tensor = output_tensor.clamp(0, 1)                # safety: force any tiny out-of-range values back in bounds

    output_image = to_pil_image(output_tensor)
    return output_image


if __name__ == "__main__":
    # Quick manual test -- point this at any real image file to check it works
    test_image = Image.open("test_cat.jpg")
    result = translate_image(test_image, direction="AtoB")
    result.save("test_output.png")
    print("Saved test_output.png")