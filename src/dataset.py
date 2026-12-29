"""
src/dataset.py — Unpaired Russian Blue / Grumpy Cat dataset loader.
"""
import os
import random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def get_transforms(image_size=256):
    """Preprocessing + augmentation pipeline, shared by both domains."""
    return transforms.Compose([
        transforms.Resize((image_size + 30, image_size + 30)),
        transforms.RandomCrop((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


class UnpairedCatDataset(Dataset):
    def __init__(self, root_A, root_B, image_size=256):
        self.root_A = root_A
        self.root_B = root_B
        self.transform = get_transforms(image_size)

        # Only keep actual image files, in case stray files (e.g. .DS_Store) exist
        valid_ext = (".jpg", ".jpeg", ".png")
        self.files_A = sorted(f for f in os.listdir(root_A) if f.lower().endswith(valid_ext))
        self.files_B = sorted(f for f in os.listdir(root_B) if f.lower().endswith(valid_ext))

        if len(self.files_A) == 0 or len(self.files_B) == 0:
            raise RuntimeError(f"No images found — check paths: {root_A}, {root_B}")

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))

    def __getitem__(self, idx):
        img_A = Image.open(
            os.path.join(self.root_A, self.files_A[idx % len(self.files_A)])
        ).convert("RGB")

        # Random index for B instead of idx % len(B) -- explained below
        idx_B = random.randint(0, len(self.files_B) - 1)
        img_B = Image.open(
            os.path.join(self.root_B, self.files_B[idx_B])
        ).convert("RGB")

        img_A = self.transform(img_A)
        img_B = self.transform(img_B)

        return {"A": img_A, "B": img_B}


if __name__ == "__main__":
    dataset = UnpairedCatDataset("data/russian_blue", "data/grumpy_cat")
    print("Dataset length:", len(dataset))

    sample = dataset[0]
    print("Image A shape:", sample["A"].shape)   # expect (3, 256, 256)
    print("Image B shape:", sample["B"].shape)
    print("Image A value range:", sample["A"].min().item(), "to", sample["A"].max().item())  # expect ~[-1, 1]