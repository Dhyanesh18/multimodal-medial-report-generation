"""
Download IU X-Ray dataset (NLMCXR) to data/raw/.
  - NLMCXR_png.tgz  : ~1GB chest X-ray PNG images
  - ecgen-radiology.tgz : XML structured reports
"""

import tarfile
import random
from pathlib import Path

import requests
from tqdm import tqdm


RAW_DIR = Path("data/raw")
IMAGES_URL  = "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz"
REPORTS_URL = "https://openi.nlm.nih.gov/imgs/collections/ecgen-radiology.tgz"


def download_file(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"Already downloaded: {dest}")
        return
    print(f"Downloading {url} ...")
    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


def extract_tar(tar_path: Path, extract_to: Path) -> None:
    print(f"Extracting {tar_path} ...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(extract_to)
    print(f"Extracted to {extract_to}")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    images_tar  = RAW_DIR / "NLMCXR_png.tgz"
    reports_tar = RAW_DIR / "ecgen-radiology.tgz"

    download_file(IMAGES_URL, images_tar)
    download_file(REPORTS_URL, reports_tar)

    images_dir  = RAW_DIR / "images"
    reports_dir = RAW_DIR / "reports"
    images_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    if not any(images_dir.iterdir()):
        extract_tar(images_tar, images_dir)
    else:
        print("Images already extracted.")

    if not any(reports_dir.iterdir()):
        extract_tar(reports_tar, reports_dir)
    else:
        print("Reports already extracted.")

    print("\nDownload complete.")
    print(f"  Images:  {len(list(images_dir.rglob('*.png')))} PNG files")
    print(f"  Reports: {len(list(reports_dir.rglob('*.xml')))} XML files")


if __name__ == "__main__":
    main()