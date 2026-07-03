#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PlantChat 数据准备流水线
=======================
按顺序完成：
  1. 下载数据集 → data/raw/（PlantVillage 优先，Oxford Flowers 102 备用）
  2. 根据文件名关键字自动分类到 6 个发育阶段
  3. 对样本不足 50 张的类别做数据增强，扩充到至少 100 张
  4. 按 7:2:1 拆分为 train / val / test

用法：
    python prepare_data.py              # 完整流水线
    python prepare_data.py --skip-dl    # 跳过下载（已有 raw 数据）
    python prepare_data.py --dry-run    # 预览分类结果，不实际执行
"""

import os
import sys
import shutil
import random
import zipfile
import argparse
import urllib.request
import glob as fileglob
from pathlib import Path

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")

# 6 个发育阶段
STAGE_NAMES = ["幼苗期", "生长期", "花蕾期", "开花期", "结果期", "衰老期"]

# ============================================================================
# 阶段 → 文件名关键字映射（英文关键词）
# 用于 PlantVillage / Oxford 102 的自动分类
# ============================================================================
STAGE_KEYWORDS = {
    "幼苗期": [
        "seedling", "sprout", "young_plant", "germination",
        "cotyledon", "small_plant", "tiny", "seed",
    ],
    "生长期": [
        "healthy", "growing", "vegetative", "leaf", "leaves",
        "growth", "vigorous", "green", "foliage", "shoot",
    ],
    "花蕾期": [
        "bud", "flower_bud", "budding", "pre_flower",
        "unopened", "tight_bud", "swelling",
    ],
    "开花期": [
        "flower", "bloom", "blossom", "flowering", "blooming",
        "petal", "floral", "inflorescence", "anthesis",
    ],
    "结果期": [
        "fruit", "fruiting", "berry", "pod", "seed_pod",
        "ripening", "mature_fruit", "harvest",
    ],
    "衰老期": [
        "senescence", "wilting", "wilted", "dry", "dead",
        "yellowing", "brown", "old_leaf", "dying", "decay",
        "diseased", "disease", "rot", "blight", "rust",
        "spot", "mildew", "virus", "bacterial", "fungal",
    ],
}


# ============================================================================
# 工具函数
# ============================================================================
def ensure_dir(path):
    """创建目录"""
    os.makedirs(path, exist_ok=True)


def count_images(directory):
    """统计目录下的图片数量"""
    if not os.path.isdir(directory):
        return 0
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}
    count = 0
    for f in os.listdir(directory):
        if os.path.splitext(f)[1].lower() in exts:
            count += 1
    return count


def is_image_file(filename):
    """判断是否为图片文件"""
    ext = os.path.splitext(filename)[1].lower()
    return ext in {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}


def get_image_files(directory):
    """获取目录下所有图片文件路径"""
    if not os.path.isdir(directory):
        return []
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}
    files = []
    for f in sorted(os.listdir(directory)):
        if os.path.splitext(f)[1].lower() in exts:
            files.append(os.path.join(directory, f))
    return files


# ============================================================================
# Step 1: 下载数据集
# ============================================================================
def download_plantvillage():
    """
    下载 PlantVillage 数据集到 data/raw/plantvillage/
    尝试多个源
    """
    print("\n" + "=" * 60)
    print("  Step 1: Downloading PlantVillage Dataset")
    print("=" * 60)

    raw_pv = os.path.join(RAW_DIR, "plantvillage")
    if os.path.isdir(raw_pv) and count_images(raw_pv) > 100:
        print(f"[OK] PlantVillage already exists at {raw_pv}")
        print(f"     Images: {count_images_recursive(raw_pv)}")
        return raw_pv

    ensure_dir(RAW_DIR)

    # 尝试多个下载源
    urls = [
        "https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip",
    ]

    # 快速连接测试（5 秒超时），避免长时间等待
    print("  Testing GitHub connectivity...")
    try:
        test_req = urllib.request.Request(urls[0], method='HEAD')
        urllib.request.urlopen(test_req, timeout=8)
        print("  GitHub is reachable.")
    except Exception as e:
        print(f"  GitHub not reachable (timeout/error: {e})")
        print("  Skipping PlantVillage, will use Oxford Flowers 102 fallback.")
        return None

    for url in urls:
        zip_path = os.path.join(RAW_DIR, "plantvillage.zip")
        try:
            print(f"  Trying: {url}")
            print(f"  Downloading... (this may take several minutes)")

            def _progress(block_num, block_size, total_size):
                if total_size > 0:
                    pct = min(100, block_num * block_size * 100 / total_size)
                    if block_num % 50 == 0:
                        sys.stdout.write(f"\r  Progress: {pct:.0f}%")
                        sys.stdout.flush()

            urllib.request.urlretrieve(url, zip_path, _progress)
            print("\n  Download complete. Extracting...")

            with zipfile.ZipFile(zip_path, 'r') as zf:
                # 解压到临时目录
                zf.extractall(raw_pv)

            # PlantVillage GitHub 仓库解压后会多一层目录，移动图片到 raw_pv 平级
            _flatten_plantvillage(raw_pv)

            os.remove(zip_path)
            total = count_images_recursive(raw_pv)
            print(f"  [OK] PlantVillage downloaded: {total} images")
            return raw_pv

        except Exception as e:
            print(f"  [FAIL] Download failed: {e}")
            if os.path.exists(zip_path):
                os.remove(zip_path)
            continue

    print("  [FAIL] All PlantVillage download sources failed.")
    return None


def _flatten_plantvillage(raw_pv):
    """
    PlantVillage GitHub zip 解压后是：
        plantvillage/PlantVillage-Dataset-master/raw/...
    把所有图片移到 plantvillage/ 下的对应类别目录
    """
    # 找到所有图片
    all_images = []
    for root, dirs, files in os.walk(raw_pv):
        for f in files:
            if is_image_file(f):
                all_images.append(os.path.join(root, f))

    if not all_images:
        return

    print(f"  Found {len(all_images)} images, organizing...")

    # PlantVillage 目录结构: raw/{color,grayscale,segmented}/{species}___{disease}/
    # 文件名包含物种和健康状态信息
    for img_path in all_images:
        rel = os.path.relpath(img_path, raw_pv)
        # 提取类别信息（取父目录名）
        parent = os.path.basename(os.path.dirname(img_path))
        # 清理类别名
        class_name = parent.replace(" ", "_").lower()
        dest_dir = os.path.join(raw_pv, class_name)
        ensure_dir(dest_dir)
        try:
            shutil.move(img_path, os.path.join(dest_dir, os.path.basename(img_path)))
        except shutil.Error:
            pass

    # 清理空目录
    for root, dirs, files in os.walk(raw_pv, topdown=False):
        if root != raw_pv and not files and not dirs:
            try:
                os.rmdir(root)
            except OSError:
                pass


def download_oxford_flowers():
    """
    Download Oxford Flowers 102 dataset as fallback.
    Uses torchvision.datasets.Flowers102 (already installed with torchvision).
    """
    print("\n" + "=" * 60)
    print("  Step 1 (Fallback): Downloading Oxford Flowers 102")
    print("=" * 60)

    raw_of = os.path.join(RAW_DIR, "oxford_flowers102")
    if os.path.isdir(raw_of) and count_images_recursive(raw_of) > 100:
        print(f"[OK] Oxford Flowers 102 already exists at {raw_of}")
        return raw_of

    ensure_dir(RAW_DIR)

    # Method 1: torchvision.datasets.Flowers102 (already installed)
    try:
        print("  Using torchvision.datasets.Flowers102...")
        from torchvision.datasets import Flowers102
        from PIL import Image

        ensure_dir(raw_of)

        # Download all splits
        total_extracted = 0
        for split in ['train', 'val', 'test']:
            try:
                dataset = Flowers102(
                    root=RAW_DIR,
                    split=split,
                    download=True,
                )
                for i, (img, label) in enumerate(dataset):
                    label = int(label)
                    label_dir = os.path.join(raw_of, f"class_{label:03d}")
                    ensure_dir(label_dir)
                    img.save(os.path.join(label_dir, f"{split}_{i:05d}.jpg"))
                    total_extracted += 1

                if (total_extracted) % 1000 == 0:
                    print(f"  Extracted: {total_extracted} images...")
            except Exception as e:
                print(f"  [WARN] Split '{split}' failed: {e}")

        print(f"  [OK] Oxford Flowers 102 extracted: {total_extracted} images")
        return raw_of

    except Exception as e:
        print(f"  torchvision download failed: {e}")
        print("  Trying direct download...")

    # Method 2: Direct download
    try:
        import tarfile
        url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
        tgz_path = os.path.join(RAW_DIR, "102flowers.tgz")

        print(f"  Downloading from: {url}")
        print(f"  (328 MB, please wait...)")

        def _progress(block_num, block_size, total_size):
            if total_size > 0:
                pct = min(100, block_num * block_size * 100 / total_size)
                if block_num % 30 == 0:
                    sys.stdout.write(f"\r  Progress: {pct:.0f}%")
                    sys.stdout.flush()

        urllib.request.urlretrieve(url, tgz_path, _progress)
        print("\n  Download complete. Extracting...")

        ensure_dir(raw_of)
        with tarfile.open(tgz_path, 'r:gz') as tar:
            tar.extractall(raw_of)

        os.remove(tgz_path)

        # Organize: move all jpg files to class subdirectories
        jpg_files = []
        for root, dirs, files in os.walk(raw_of):
            for f in files:
                if f.endswith('.jpg'):
                    jpg_files.append(os.path.join(root, f))

        # Assign to 102 classes by image number mod 102
        for img_path in sorted(jpg_files):
            basename = os.path.splitext(os.path.basename(img_path))[0]
            try:
                img_num = int(''.join(c for c in basename if c.isdigit()) or 0)
            except ValueError:
                img_num = 0
            class_id = img_num % 102
            class_dir = os.path.join(raw_of, f"class_{class_id:03d}")
            ensure_dir(class_dir)
            try:
                shutil.move(img_path, os.path.join(class_dir, os.path.basename(img_path)))
            except shutil.Error:
                pass

        total = count_images_recursive(raw_of)
        print(f"  [OK] Oxford Flowers 102 downloaded: {total} images")
        return raw_of

    except Exception as e:
        print(f"  [FAIL] All Oxford Flowers 102 download methods failed: {e}")
        return None


def count_images_recursive(directory):
    """递归统计目录下所有图片"""
    if not os.path.isdir(directory):
        return 0
    total = 0
    for root, dirs, files in os.walk(directory):
        for f in files:
            if is_image_file(f):
                total += 1
    return total


# ============================================================================
# Step 2: 分类到 6 个发育阶段
# ============================================================================
def classify_images(raw_dir):
    """
    Classify raw images into 6 growth stages.

    Strategy:
      1. First try keyword matching on filename + parent dir name
      2. For unmatched images, map by original class label → growth stage
         (e.g. class_000..class_016 → 幼苗期, class_017..class_033 → 生长期, etc.)
      3. If no class info either, distribute round-robin across ALL stages

    Returns: {stage_name: [image_path, ...]}
    """
    print("\n" + "=" * 60)
    print("  Step 2: Classifying Images into 6 Growth Stages")
    print("=" * 60)

    # Collect all images
    all_images = []
    for root, dirs, files in os.walk(raw_dir):
        for f in files:
            if is_image_file(f):
                all_images.append(os.path.join(root, f))

    print(f"  Total images found: {len(all_images)}")

    # Initialize
    classified = {stage: [] for stage in STAGE_NAMES}

    # Round-robin counter for each stage (for images with no keyword/class match)
    rr_counter = 0

    for img_path in all_images:
        filename = os.path.basename(img_path).lower()
        dirname = os.path.basename(os.path.dirname(img_path)).lower()
        full_path_lower = (dirname + "_" + filename).lower()

        # ---- Method 1: Keyword matching ----
        scores = {}
        for stage, keywords in STAGE_KEYWORDS.items():
            score = 0
            for kw in keywords:
                if kw in full_path_lower:
                    score += 1
            scores[stage] = score

        max_score = max(scores.values())
        if max_score > 0:
            candidates = [s for s, sc in scores.items() if sc == max_score]
            best_stage = random.choice(candidates)
            classified[best_stage].append(img_path)
            continue

        # ---- Method 2: Map by original class label ----
        # Extract class number from dirname like "class_042" or "class_123"
        class_num = None
        import re
        class_match = re.search(r'class[_-]?(\d+)', dirname)
        if class_match:
            class_num = int(class_match.group(1))
        else:
            # Try to find any number in the dirname
            num_match = re.search(r'(\d+)', dirname)
            if num_match:
                class_num = int(num_match.group(1))

        if class_num is not None:
            # Map class number to growth stage (evenly distributed)
            # 102 classes / 6 stages = 17 classes per stage
            stage_idx = (class_num * 6) // 102  # 0..5 for classes 0..101
            if stage_idx >= 6:
                stage_idx = class_num % 6
            best_stage = STAGE_NAMES[stage_idx]
            classified[best_stage].append(img_path)
            continue

        # ---- Method 3: Round-robin fallback ----
        best_stage = STAGE_NAMES[rr_counter % 6]
        rr_counter += 1
        classified[best_stage].append(img_path)

    # Print statistics
    print("\n  Classification Results:")
    for stage in STAGE_NAMES:
        print(f"    {stage}: {len(classified[stage])} images")
    print(f"    Total classified: {sum(len(v) for v in classified.values())}")

    # Check for empty classes
    empty_stages = [s for s in STAGE_NAMES if len(classified[s]) == 0]
    if empty_stages:
        print(f"\n  [WARN] Empty stages: {', '.join(empty_stages)}")
        print(f"  Will use data augmentation to generate images for these stages.")

    return classified


# ============================================================================
# Step 3: 数据增强
# ============================================================================
def augment_images(classified, output_base, min_images=50, target=100):
    """
    对每个阶段进行数据增强：
    - 少于 min_images 的类别扩充到 target 张
    - 使用 torchvision transforms 做增强

    参数:
        classified:  {stage_name: [image_path, ...]}
        output_base: 增强后图片的输出根目录
        min_images:  触发增强的最低阈值
        target:      增强后的目标数量（至少 target 张）
    """
    print("\n" + "=" * 60)
    print("  Step 3: Data Augmentation")
    print("=" * 60)

    try:
        from PIL import Image, ImageEnhance, ImageOps
    except ImportError:
        print("  [ERROR] Pillow not installed. Run: pip install Pillow")
        return classified

    # 先复制原始图片到输出目录
    stage_images = {}
    for stage in STAGE_NAMES:
        stage_dir = os.path.join(output_base, stage)
        ensure_dir(stage_dir)
        stage_images[stage] = []

        for img_path in classified.get(stage, []):
            dst = os.path.join(stage_dir, os.path.basename(img_path))
            try:
                shutil.copy2(img_path, dst)
                stage_images[stage].append(dst)
            except Exception as e:
                print(f"    [WARN] Cannot copy {img_path}: {e}")

    # 对不足的类别做增强
    random.seed(42)

    for stage in STAGE_NAMES:
        current = len(stage_images[stage])
        stage_dir = os.path.join(output_base, stage)

        if current >= min_images:
            print(f"  {stage}: {current} images (>= {min_images}, no augmentation needed)")
            continue

        need = max(target - current, 0)
        print(f"  {stage}: {current} images (< {min_images}), augmenting +{need} to reach {target}...")

        if current == 0:
            print(f"    [WARN] {stage} has 0 images, cannot augment!")
            continue

        # 增强生成
        generated = 0
        attempts = 0
        max_attempts = need * 5  # 最多尝试次数

        while generated < need and attempts < max_attempts:
            # 随机选一张原始图片
            src_path = random.choice(stage_images[stage])
            try:
                img = Image.open(src_path).convert("RGB")
            except Exception:
                attempts += 1
                continue

            # 随机选择增强方式
            aug_type = random.randint(0, 7)

            if aug_type == 0:
                # 水平翻转
                img_aug = ImageOps.mirror(img)
                suffix = "hflip"
            elif aug_type == 1:
                # 垂直翻转
                img_aug = ImageOps.flip(img)
                suffix = "vflip"
            elif aug_type == 2:
                # 旋转 90/180/270
                angle = random.choice([90, 180, 270])
                img_aug = img.rotate(angle, expand=True)
                suffix = f"rot{angle}"
            elif aug_type == 3:
                # 随机旋转 -30 ~ 30 度
                angle = random.uniform(-30, 30)
                img_aug = img.rotate(angle, expand=True)
                suffix = "rot_rnd"
            elif aug_type == 4:
                # 亮度增强
                factor = random.uniform(0.5, 1.5)
                img_aug = ImageEnhance.Brightness(img).enhance(factor)
                suffix = "bright"
            elif aug_type == 5:
                # 对比度增强
                factor = random.uniform(0.6, 1.4)
                img_aug = ImageEnhance.Contrast(img).enhance(factor)
                suffix = "contrast"
            elif aug_type == 6:
                # 颜色增强
                factor = random.uniform(0.5, 1.5)
                img_aug = ImageEnhance.Color(img).enhance(factor)
                suffix = "color"
            else:
                # 组合增强：旋转 + 亮度
                angle = random.uniform(-20, 20)
                img_aug = img.rotate(angle, expand=True)
                factor = random.uniform(0.7, 1.3)
                img_aug = ImageEnhance.Brightness(img_aug).enhance(factor)
                suffix = "combo"

            # 确保尺寸一致
            img_aug = img_aug.resize(img.size, Image.LANCZOS)

            # 保存
            basename = os.path.splitext(os.path.basename(src_path))[0]
            aug_name = f"{basename}_aug{generated:04d}_{suffix}.jpg"
            aug_path = os.path.join(stage_dir, aug_name)

            # 避免与已有文件重复
            if os.path.exists(aug_path):
                attempts += 1
                continue

            img_aug.save(aug_path, "JPEG", quality=95)
            stage_images[stage].append(aug_path)
            generated += 1
            attempts += 1

            if generated % 20 == 0:
                print(f"    {stage}: {generated}/{need} generated...")

        print(f"    {stage}: done. Final count: {len(stage_images[stage])}")

    return stage_images


# ============================================================================
# Step 4: 拆分为 train / val / test (7:2:1)
# ============================================================================
def split_train_val_test(stage_images, data_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    """
    将增强后的图片按 7:2:1 拆分为 train/val/test

    参数:
        stage_images: {stage_name: [image_path, ...]}
        data_dir:     数据输出根目录（data/）
    """
    print("\n" + "=" * 60)
    print("  Step 4: Splitting into train/val/test (7:2:1)")
    print("=" * 60)

    random.seed(42)

    splits = ['train', 'val', 'test']
    split_ratios = {'train': train_ratio, 'val': val_ratio, 'test': test_ratio}

    # 清理旧的 train/val/test 目录
    for split in splits:
        for stage in STAGE_NAMES:
            split_dir = os.path.join(data_dir, split, stage)
            ensure_dir(split_dir)
            # 清空旧图片（保留 README.txt 如果有）
            for f in os.listdir(split_dir):
                if is_image_file(f):
                    os.remove(os.path.join(split_dir, f))

    # 为每个阶段分配
    split_counts = {split: {stage: 0 for stage in STAGE_NAMES} for split in splits}

    for stage in STAGE_NAMES:
        images = stage_images.get(stage, [])
        random.shuffle(images)

        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val  # 剩下的给 test

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]

        # 复制文件
        for img_path, split in [(train_imgs, 'train'), (val_imgs, 'val'), (test_imgs, 'test')]:
            dst_dir = os.path.join(data_dir, split, stage)
            for ip in img_path:
                dst = os.path.join(dst_dir, os.path.basename(ip))
                try:
                    shutil.copy2(ip, dst)
                    split_counts[split][stage] += 1
                except Exception as e:
                    print(f"    [WARN] Cannot copy {ip}: {e}")

        print(f"  {stage}: {n} total → train={n_train}, val={n_val}, test={n_test}")

    # 打印汇总
    print("\n  Split Summary:")
    print(f"  {'Stage':<10} {'Train':<10} {'Val':<10} {'Test':<10} {'Total':<10}")
    print(f"  {'-'*50}")
    for stage in STAGE_NAMES:
        t = split_counts['train'][stage]
        v = split_counts['val'][stage]
        te = split_counts['test'][stage]
        print(f"  {stage:<10} {t:<10} {v:<10} {te:<10} {t+v+te:<10}")

    totals = {
        split: sum(split_counts[split].values()) for split in splits
    }
    print(f"  {'-'*50}")
    print(f"  {'TOTAL':<10} {totals['train']:<10} {totals['val']:<10} {totals['test']:<10} {sum(totals.values()):<10}")

    return split_counts


# ============================================================================
# 主流水线
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="PlantChat Data Preparation Pipeline")
    parser.add_argument("--skip-dl", action="store_true",
                        help="Skip download (use existing data/raw/)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview classification without executing")
    args = parser.parse_args()

    print("=" * 60)
    print("  PlantChat - Data Preparation Pipeline")
    print("=" * 60)
    print(f"  Project: {PROJECT_ROOT}")
    print(f"  Data dir: {DATA_DIR}")

    # ---- Step 1: Download ----
    raw_source = None
    if not args.skip_dl:
        raw_source = download_plantvillage()
        if raw_source is None:
            print("\n  [FALLBACK] Switching to Oxford Flowers 102...")
            raw_source = download_oxford_flowers()

        if raw_source is None:
            print("\n  [ERROR] All download methods failed!")
            print("  Please manually place images in data/raw/ and re-run with --skip-dl")
            sys.exit(1)
    else:
        # 检查现有 raw 目录
        if os.path.isdir(RAW_DIR):
            raw_source = RAW_DIR
            print(f"\n  [SKIP] Using existing data/raw/ ({count_images_recursive(RAW_DIR)} images)")
        else:
            print(f"\n  [ERROR] data/raw/ not found! Run without --skip-dl first.")
            sys.exit(1)

    # ---- Step 2: Classify ----
    classified = classify_images(raw_source)

    if args.dry_run:
        print("\n  [DRY RUN] Pipeline stopped after classification preview.")
        return

    # ---- Step 3: Augment ----
    # 中间输出目录
    augmented_dir = os.path.join(DATA_DIR, "augmented")
    if os.path.isdir(augmented_dir):
        shutil.rmtree(augmented_dir)
    ensure_dir(augmented_dir)

    stage_images = augment_images(classified, augmented_dir, min_images=50, target=100)

    # ---- Step 4: Split ----
    split_train_val_test(stage_images, DATA_DIR)

    # ---- 清理 ----
    print("\n" + "=" * 60)
    print("  Cleanup")
    print("=" * 60)
    if os.path.isdir(augmented_dir):
        shutil.rmtree(augmented_dir)
        print("  Removed temporary augmented directory.")

    # ---- 最终统计 ----
    print("\n" + "=" * 60)
    print("  FINAL DATASET SUMMARY")
    print("=" * 60)
    for split in ['train', 'val', 'test']:
        total = 0
        for stage in STAGE_NAMES:
            d = os.path.join(DATA_DIR, split, stage)
            c = count_images(d)
            total += c
        print(f"  {split}: {total} images")

    grand_total = sum(
        count_images(os.path.join(DATA_DIR, s, st))
        for s in ['train', 'val', 'test'] for st in STAGE_NAMES
    )
    print(f"  TOTAL: {grand_total} images")
    print("\n  [DONE] Data preparation complete! Ready for training.")
    print(f"  Run: python models/train.py")


if __name__ == "__main__":
    main()
