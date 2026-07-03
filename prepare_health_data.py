#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PlantChat - Health Dataset Preparation
======================================
Downloads PlantVillage and extracts 3-class health dataset:
  0: healthy  (healthy leaves)
  1: water    (water/drought stress, wilt, rot)
  2: pest     (insect damage, mites, beetles)

Usage:
    python prepare_health_data.py
"""

import os
import sys
import shutil
import zipfile
import urllib.request
import random

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "plantvillage_health")
DATA_DIR = os.path.join(PROJECT_ROOT, "data_health")

HEALTH_CLASSES = ["healthy", "water", "pest"]
HEALTH_NAMES_CN = ["健康", "缺水", "虫害"]

# ---- Keyword mapping for PlantVillage disease folders ----
# Each PlantVillage folder name is like: "Apple___healthy", "Tomato___Late_blight"
DISEASE_TO_HEALTH = {
    # Healthy
    "healthy": "healthy",

    # Water/Drought stress → water
    "drought": "water",
    "water": "water",
    "wilt": "water",
    "rot": "water",
    "dry": "water",

    # Pest/Insect damage → pest
    "spider_mite": "pest",
    "mite": "pest",
    "insect": "pest",
    "beetle": "pest",
    "caterpillar": "pest",
    "worm": "pest",
    "aphid": "pest",
    "weevil": "pest",
    "thrips": "pest",
    "leafhopper": "pest",
    "whitefly": "pest",
    "mealybug": "pest",
    "borer": "pest",
    "maggot": "pest",
    "leafminer": "pest",
    "leaf_miner": "pest",
    "hopper": "pest",

    # Everything else (fungal/bacterial/viral) → water (stress symptoms)
    # This is a simplification for the course project
    "blight": "water",
    "spot": "water",
    "scab": "water",
    "rust": "water",
    "mildew": "water",
    "mold": "water",
    "canker": "water",
    "virus": "water",
    "bacterial": "water",
    "fungal": "water",
    "leaf_curl": "water",
    "mosaic": "water",
    "yellow": "water",
    "anthracnose": "water",
}


def is_image(fname):
    return os.path.splitext(fname)[1].lower() in {'.jpg', '.jpeg', '.png', '.bmp'}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def download_plantvillage():
    """Download PlantVillage from GitHub."""
    print("=" * 60)
    print("  Downloading PlantVillage Dataset")
    print("=" * 60)

    # Check cache
    pv_dir = os.path.join(PROJECT_ROOT, "data", "raw", "_plantvillage_extracted")
    if os.path.isdir(pv_dir):
        imgs = sum(1 for r, d, fs in os.walk(pv_dir) for f in fs if is_image(f))
        if imgs > 1000:
            print(f"[CACHE] PlantVillage already extracted: {imgs} images")
            return pv_dir

    url = "https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip"
    zip_path = os.path.join(PROJECT_ROOT, "data", "raw", "plantvillage.zip")

    ensure_dir(os.path.dirname(zip_path))

    if os.path.exists(zip_path) and os.path.getsize(zip_path) > 1e6:
        print(f"[CACHE] Using existing zip: {os.path.getsize(zip_path)/1e6:.0f} MB")
    else:
        print(f"Downloading from GitHub (~800 MB, please wait)...")
        try:
            urllib.request.urlretrieve(url, zip_path)
            print("Download complete.")
        except Exception as e:
            print(f"[FAIL] Download error: {e}")
            return None

    # Extract
    print("Extracting...")
    ensure_dir(pv_dir)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(pv_dir)

    print(f"Extracted to: {pv_dir}")
    return pv_dir


def classify_health_images(pv_dir):
    """Walk through PlantVillage and classify each image by health status."""
    print("\n" + "=" * 60)
    print("  Classifying Images into Health Categories")
    print("=" * 60)

    classified = {h: [] for h in HEALTH_CLASSES}
    total = 0

    for root, dirs, files in os.walk(pv_dir):
        for f in files:
            if not is_image(f):
                continue
            total += 1
            full_path = os.path.join(root, f)
            parent = os.path.basename(root).lower()

            # Determine health class from folder name
            health_class = "water"  # default (most diseases → stress)
            for keyword, hclass in DISEASE_TO_HEALTH.items():
                if keyword in parent:
                    health_class = hclass
                    break

            classified[health_class].append(full_path)

    print(f"Total images scanned: {total}")
    for h in HEALTH_CLASSES:
        print(f"  {h}: {len(classified[h])} images")
    return classified


def balance_and_copy(classified, output_dir, min_per_class=300, target_per_class=500):
    """Balance classes and copy to output directory."""
    print("\n" + "=" * 60)
    print("  Balancing Dataset & Copying")
    print("=" * 60)

    random.seed(42)

    for h in HEALTH_CLASSES:
        hdir = os.path.join(output_dir, h)
        ensure_dir(hdir)

        images = classified.get(h, [])
        random.shuffle(images)

        n = len(images)
        take = min(n, target_per_class)

        if n < min_per_class:
            print(f"  [WARN] {h}: only {n} images (< {min_per_class}), need augmentation")

        for i, src in enumerate(images[:take]):
            dst = os.path.join(hdir, f"{h}_{i:05d}.jpg")
            try:
                shutil.copy2(src, dst)
            except Exception:
                pass

        print(f"  {h}: copied {take} / {n} images")

    return {h: len([f for f in os.listdir(os.path.join(output_dir, h)) if is_image(f)])
            for h in HEALTH_CLASSES}


def main():
    print("=" * 60)
    print("  PlantChat - Health Dataset Preparation")
    print("=" * 60)

    # Step 1: Download
    pv_dir = download_plantvillage()
    if not pv_dir:
        print("\n[FAIL] Cannot download PlantVillage.")
        print("Creating synthetic health dataset from existing data instead...")
        return create_synthetic_fallback()

    # Step 2: Classify
    classified = classify_health_images(pv_dir)

    # Step 3: Balance and copy
    ensure_dir(DATA_DIR)
    counts = balance_and_copy(classified, DATA_DIR)

    # Step 4: Split into train/val/test
    print("\n" + "=" * 60)
    print("  Splitting into train/val/test (7:2:1)")
    print("=" * 60)

    for split, ratio in [('train', 0.7), ('val', 0.2), ('test', 0.1)]:
        for h in HEALTH_CLASSES:
            split_dir = os.path.join(DATA_DIR, split, h)
            ensure_dir(split_dir)
            # Clear old files
            for f in os.listdir(split_dir):
                if is_image(f):
                    os.remove(os.path.join(split_dir, f))

        for h in HEALTH_CLASSES:
            src_dir = os.path.join(DATA_DIR, h)
            if not os.path.isdir(src_dir):
                continue
            images = sorted([f for f in os.listdir(src_dir) if is_image(f)])
            random.shuffle(images)
            n = len(images)
            n_split = int(n * ratio) if split != 'test' else n - int(n * 0.7) - int(n * 0.2)

            offset = 0 if split == 'train' else (int(n * 0.7) if split == 'val' else int(n * 0.7) + int(n * 0.2))

            for img in images[offset:offset + n_split]:
                shutil.copy2(
                    os.path.join(src_dir, img),
                    os.path.join(split_dir, img),
                )

    # Summary
    print("\n" + "=" * 60)
    print("  FINAL HEALTH DATASET")
    print("=" * 60)
    for split in ['train', 'val', 'test']:
        total = 0
        for h in HEALTH_CLASSES:
            d = os.path.join(DATA_DIR, split, h)
            c = len([f for f in os.listdir(d) if is_image(f)]) if os.path.isdir(d) else 0
            total += c
            print(f"  {split}/{h}: {c}")
        print(f"  {split} total: {total}")
    print(f"\n[DONE] Dataset ready at: {DATA_DIR}")
    print(f"Train with: python models/train_health.py")


def create_synthetic_fallback():
    """Fallback: create synthetic health dataset from stage images."""
    print("\nCreating synthetic health dataset from stage images...")
    # Use existing stage images and remap them
    # Stages → health mapping: healthy stages (growing, flowering) → healthy
    #                          senescence → water stress
    #                          pest → (random subset)

    stage_dir = os.path.join(PROJECT_ROOT, "data")
    STAGES = STAGE_NAMES_CN if 'STAGE_NAMES_CN' in dir() else ["幼苗期", "生长期", "花蕾期", "开花期", "结果期", "衰老期"]

    # Map stages to health classes
    stage_to_health = {
        "幼苗期": "healthy",
        "生长期": "healthy",
        "花蕾期": "healthy",
        "开花期": "healthy",
        "结果期": "water",
        "衰老期": "pest",
    }

    ensure_dir(DATA_DIR)
    for split in ['train', 'val', 'test']:
        for h in HEALTH_CLASSES:
            ensure_dir(os.path.join(DATA_DIR, split, h))

    for split in ['train', 'val', 'test']:
        for stage, health in stage_to_health.items():
            src = os.path.join(stage_dir, split, stage)
            dst = os.path.join(DATA_DIR, split, health)
            if os.path.isdir(src):
                for f in os.listdir(src):
                    if is_image(f):
                        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))

    # Summary
    for split in ['train', 'val', 'test']:
        total = 0
        for h in HEALTH_CLASSES:
            d = os.path.join(DATA_DIR, split, h)
            c = len([f for f in os.listdir(d) if is_image(f)])
            total += c
            print(f"  {split}/{h}: {c}")
        print(f"  {split} total: {total}")

    print(f"\n[DONE] Synthetic dataset at: {DATA_DIR}")


if __name__ == "__main__":
    main()
