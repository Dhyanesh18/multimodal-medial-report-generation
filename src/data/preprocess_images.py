"""
Preprocess IU X-Ray PNG images:
  - Convert to 3-channel (CXRs are grayscale; replicate channels for ImageNet models)
  - Resize to image_size x image_size
  - Normalize with ImageNet statistics
  - Save each image as a .pt tensor
  - Write data/processed/image_manifest.csv (image_id, tensor_path, split)
"""

import csv
import random
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from omegaconf import OmegaConf


def get_transforms(image_size: int, mean: list, std: list) -> T.Compose:
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.Grayscale(num_output_channels=3),  # replicate single channel -> 3
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def main():
    cfg    = OmegaConf.load("configs/config.yaml")
    params = OmegaConf.load("configs/params.yml")

    raw_images_dir = Path(cfg.data.raw_dir) / "images"
    out_dir        = Path(cfg.data.processed_dir) / "image_tensors"
    out_dir.mkdir(parents=True, exist_ok=True)

    transform = get_transforms(
        params.preprocess.image_size,
        list(params.preprocess.normalize_mean),
        list(params.preprocess.normalize_std),
    )

    all_images = sorted(raw_images_dir.rglob("*.png"))
    print(f"Found {len(all_images)} PNG images.")

    # Deterministic split assignment
    random.seed(params.split.seed)
    shuffled = list(all_images)
    random.shuffle(shuffled)

    n       = len(shuffled)
    n_train = int(n * params.split.train)
    n_val   = int(n * params.split.val)

    split_map = {}
    for i, path in enumerate(shuffled):
        if i < n_train:
            split_map[path.stem] = "train"
        elif i < n_train + n_val:
            split_map[path.stem] = "val"
        else:
            split_map[path.stem] = "test"

    manifest = []
    for img_path in tqdm(all_images, desc="Processing images"):
        image_id = img_path.stem
        try:
            img    = Image.open(img_path).convert("RGB")
            tensor = transform(img)                        # (3, H, W)
            tensor_path = out_dir / f"{image_id}.pt"
            torch.save(tensor, tensor_path)
            manifest.append({
                "image_id":    image_id,
                "tensor_path": str(tensor_path),
                "split":       split_map.get(image_id, "train"),
            })
        except Exception as e:
            print(f"  Skipping {img_path.name}: {e}")

    manifest_path = Path(cfg.data.processed_dir) / "image_manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "tensor_path", "split"])
        writer.writeheader()
        writer.writerows(manifest)

    split_counts = {}
    for row in manifest:
        split_counts[row["split"]] = split_counts.get(row["split"], 0) + 1

    print(f"\nManifest saved: {manifest_path}")
    for s, c in split_counts.items():
        print(f"  {s}: {c}")


if __name__ == "__main__":
    main()