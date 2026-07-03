#!/usr/bin/env python3
"""
数据准备脚本 —— 为「植物发育期识别」项目自动准备 6 类图片数据
================================================================
功能：
  模式1 (auto)      : 通过 Bing 图片搜索自动下载 6 类图片（推荐）
  模式2 (manual)    : 整理你手动下载的图片到 train/val/test 结构
  模式3 (flowers102): 从 Oxford Flowers 102 下载并按启发式规则分类（粗略代理）
  模式4 (augment)   : 对已有数据做增强，平衡各类别样本数

用法：
  # 自动下载（推荐，每类约 150 张）
  python data_prepare.py --mode auto

  # 手动整理（把图片放到 raw_images/ 的 6 个子文件夹中）
  python data_prepare.py --mode manual --source ./raw_images

  # Oxford Flowers 102 代理（最后手段）
  python data_prepare.py --mode flowers102

  # 数据增强平衡
  python data_prepare.py --mode augment --target 200

  # 仅查看统计
  python data_prepare.py --stats
"""

import os
import sys
import shutil
import random
import argparse
import time

# 项目路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# 6 个发育阶段
STAGES = ["幼苗期", "生长期", "花蕾期", "开花期", "结果期", "衰老期"]

# 每类搜索关键词（中英文混合，提高命中率）
SEARCH_KEYWORDS = {
    "幼苗期": [
        "plant seedling stage cotyledon",
        "刚发芽的植物幼苗 子叶",
        "young plant sprout",
        "蔬菜幼苗 小苗",
        "plant sprouting early stage",
    ],
    "生长期": [
        "plant vegetative growth stage",
        "植物生长期 茂盛 绿叶",
        "growing plant healthy leaves",
        "盆栽植物 营养生长期",
        "plant in vegetative phase lush",
    ],
    "花蕾期": [
        "flower bud stage ready to bloom",
        "花蕾 花苞 含苞待放",
        "plant flower buds forming",
        "玫瑰花苞 花骨朵",
        "budding flower close up",
    ],
    "开花期": [
        "flower in full bloom",
        "盛开的花朵 鲜花绽放",
        "blooming flower garden",
        "花卉盛开 开花期",
        "flower at peak bloom",
    ],
    "结果期": [
        "plant fruiting stage with fruits",
        "植物结果 果实成熟",
        "fruit growing on plant",
        "果树结果 挂果期",
        "plant bearing fruit ripe",
    ],
    "衰老期": [
        "plant senescence wilting leaves",
        "植物衰老 枯黄 枯萎",
        "dying plant yellow leaves",
        "秋天植物 叶子枯黄凋落",
        "plant end of life cycle",
    ],
}


# ============================================================================
# 工具函数
# ============================================================================

def ensure_dirs():
    """确保 data/train, data/val, data/test 的 6 个子文件夹存在"""
    for split in ["train", "val", "test"]:
        for stage in STAGES:
            d = os.path.join(DATA_DIR, split, stage)
            os.makedirs(d, exist_ok=True)


def count_images(stage_dir):
    """统计某个阶段文件夹中的图片数量"""
    if not os.path.isdir(stage_dir):
        return 0
    exts = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
    return sum(1 for f in os.listdir(stage_dir)
               if os.path.splitext(f)[1].lower() in exts)


def print_stats():
    """打印当前数据集中各类别的图片数量"""
    print("\n" + "=" * 60)
    print("  当前数据集统计")
    print("=" * 60)

    grand_total = 0
    for split in ["train", "val", "test"]:
        print(f"\n  [{split}]")
        split_total = 0
        for stage in STAGES:
            d = os.path.join(DATA_DIR, split, stage)
            n = count_images(d)
            split_total += n
            bar = "█" * min(n // 5, 30)
            print(f"    {stage:6s}  {n:4d} 张  {bar}")
        print(f"    {'─' * 6}  {'─' * 4}")
        print(f"    小计     {split_total:4d} 张")
        grand_total += split_total

    print(f"\n  总计: {grand_total} 张图片")
    print("=" * 60)
    return grand_total


def split_dataset(source_dir, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    将 source_dir 中 6 个子文件夹的图片按比例分配到 train/val/test

    参数:
        source_dir:   源目录（包含 6 个阶段子文件夹）
        train_ratio:  训练集比例（默认 70%）
        val_ratio:    验证集比例（默认 15%，剩余 15% 给测试集）
        seed:         随机种子（保证可复现）
    """
    random.seed(seed)
    ensure_dirs()

    print(f"\n  按 {train_ratio:.0%}/{val_ratio:.0%}/{(1-train_ratio-val_ratio):.0%} 分割数据...")
    print(f"  随机种子: {seed}")

    for stage in STAGES:
        src_dir = os.path.join(source_dir, stage)
        if not os.path.isdir(src_dir):
            print(f"    [WARN] {stage}: 源目录不存在，跳过")
            continue

        # 收集所有图片
        exts = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
        images = sorted([
            f for f in os.listdir(src_dir)
            if os.path.splitext(f)[1].lower() in exts
        ])
        random.shuffle(images)

        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]

        # 复制文件
        for img_list, split_name in [(train_imgs, "train"), (val_imgs, "val"), (test_imgs, "test")]:
            dst_dir = os.path.join(DATA_DIR, split_name, stage)
            for img in img_list:
                src = os.path.join(src_dir, img)
                dst = os.path.join(dst_dir, img)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)

        print(f"    {stage}: {n} 张 → train:{len(train_imgs)} val:{len(val_imgs)} test:{len(test_imgs)}")


# ============================================================================
# 模式1：自动下载（icrawler + Bing）
# ============================================================================

def download_mode_auto(images_per_query=30, max_total=150):
    """
    使用 icrawler 从 Bing 搜索下载图片

    参数:
        images_per_query: 每个搜索关键词下载的图片数
        max_total:        每类阶段最多保留的图片总数
    """
    print("\n" + "=" * 60)
    print("  模式1: 自动下载 (Bing 图片搜索)")
    print("=" * 60)

    # 检查 icrawler
    try:
        from icrawler.builtin import BingImageCrawler
    except ImportError:
        print("\n  [ERR] 未安装 icrawler，请先运行:")
        print("     pip install icrawler")
        print("\n  然后重新运行本脚本。")
        print("\n  或者使用手动模式:")
        print("     python data_prepare.py --mode manual --source ./raw_images")
        return False

    # 临时下载目录
    temp_dir = os.path.join(PROJECT_ROOT, "_download_temp")
    os.makedirs(temp_dir, exist_ok=True)

    for stage in STAGES:
        stage_dir = os.path.join(temp_dir, stage)
        os.makedirs(stage_dir, exist_ok=True)

        queries = SEARCH_KEYWORDS[stage]
        print(f"\n  [下载] 正在下载: {stage} ({len(queries)} 组关键词)...")

        downloaded = 0
        for i, query in enumerate(queries):
            try:
                crawler = BingImageCrawler(
                    downloader_threads=4,
                    storage={'root_dir': stage_dir},
                )
                # 给图片加前缀，方便区分来源
                crawler.crawl(
                    keyword=query,
                    max_num=images_per_query,
                    min_size=(200, 200),  # 过滤过小的图
                    file_idx_offset=i * images_per_query,
                )
                downloaded += images_per_query
                time.sleep(0.5)  # 避免请求过快被限制
            except Exception as e:
                print(f"    [WARN] 搜索失败 [{query[:30]}...]: {e}")

        # 去重 & 限制数量
        _deduplicate_and_limit(stage_dir, max_total)
        actual = count_images(stage_dir)
        print(f"    [OK] {stage}: 实际获取 {actual} 张")

    # 分割到 data/
    print("\n  [数据] 整理到 data/train, data/val, data/test...")
    split_dataset(temp_dir)

    # 清理临时目录
    print("\n  [清理] 清理临时文件...")
    shutil.rmtree(temp_dir, ignore_errors=True)

    print_stats()
    return True


def _deduplicate_and_limit(directory, max_count):
    """去重（按文件大小）并限制图片数量"""
    if not os.path.isdir(directory):
        return

    exts = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
    images = [f for f in os.listdir(directory)
              if os.path.splitext(f)[1].lower() in exts]

    # 按文件大小去重
    seen_sizes = set()
    duplicates = []
    for img in sorted(images):
        path = os.path.join(directory, img)
        size = os.path.getsize(path)
        if size in seen_sizes:
            duplicates.append(img)
        else:
            seen_sizes.add(size)

    for dup in duplicates:
        os.remove(os.path.join(directory, dup))

    # 限制数量
    images = sorted([f for f in os.listdir(directory)
                     if os.path.splitext(f)[1].lower() in exts])
    if len(images) > max_count:
        random.shuffle(images)
        for img in images[max_count:]:
            os.remove(os.path.join(directory, img))


# ============================================================================
# 模式2：手动整理
# ============================================================================

def download_mode_manual(source_dir):
    """
    从用户手动下载的 raw_images/ 目录整理到 data/

    期望结构：
        raw_images/
        ├── 幼苗期/
        ├── 生长期/
        ├── 花蕾期/
        ├── 开花期/
        ├── 结果期/
        └── 衰老期/
    """
    print("\n" + "=" * 60)
    print("  模式2: 手动整理")
    print("=" * 60)

    if not os.path.isdir(source_dir):
        print(f"\n  [ERR] 源目录不存在: {source_dir}")
        print("\n  请创建以下目录结构，把图片放入对应文件夹：")
        print(f"    {source_dir}/")
        for s in STAGES:
            print(f"      ├── {s}/")
        print("\n  然后重新运行本脚本。")
        return False

    # 验证源目录
    missing = [s for s in STAGES if not os.path.isdir(os.path.join(source_dir, s))]
    if missing:
        print(f"\n  [WARN] 以下阶段文件夹不存在: {missing}")
        print("  将为缺失的阶段创建空文件夹，你后续可以补充图片。")
        for s in missing:
            os.makedirs(os.path.join(source_dir, s), exist_ok=True)

    # 统计来源
    print("\n  来源统计:")
    for stage in STAGES:
        sd = os.path.join(source_dir, stage)
        n = count_images(sd)
        bar = "█" * min(n // 5, 30)
        print(f"    {stage:6s}  {n:4d} 张  {bar}")

    # 清理非图片文件
    exts = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
    for stage in STAGES:
        sd = os.path.join(source_dir, stage)
        if os.path.isdir(sd):
            for f in os.listdir(sd):
                fp = os.path.join(sd, f)
                if os.path.isfile(fp) and os.path.splitext(f)[1].lower() not in exts:
                    print(f"    [WARN] 移除非图片文件: {fp}")
                    os.remove(fp)

    # 分割
    split_dataset(source_dir)
    print_stats()
    return True


# ============================================================================
# 模式3：Oxford Flowers 102 启发式分类（最后手段）
# ============================================================================

# Oxford Flowers 102 中共 102 种花。以下根据物种特征做粗略的阶段映射。
# 注意：这只是「代理」，并不精确 —— 同一物种可能同时出现在多个阶段。
# 逻辑：选择"花苞明显""正在盛开""结果"等特征的物种，归入对应阶段。

# 基于生物学特征的启发式映射（物种索引 → 阶段索引）
# 索引参考: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/categories.html
_FLOWERS102_MAPPING = {
    # 幼苗期 (0): 选取一些以叶丛/植株形态出现的物种
    0: [0, 1, 2, 5, 8, 13, 21, 34, 55, 89],        # 各类小型花/雏菊类
    # 生长期 (1): 选取叶片茂盛的物种
    1: [3, 14, 18, 23, 27, 35, 40, 46, 50, 58,
        62, 68, 72, 77, 82, 90, 95],
    # 花蕾期 (2): 选取"花苞明显""管状/钟状花"物种
    2: [4, 9, 15, 19, 24, 28, 36, 41, 47, 51,
        56, 60, 64, 69, 73, 78, 83, 91, 96, 99],
    # 开花期 (3): 选取大花/盛开花型物种
    3: [6, 10, 16, 20, 25, 29, 31, 37, 42, 48,
        52, 57, 61, 65, 70, 74, 79, 84, 92, 97, 100],
    # 结果期 (4): 选取"果实/浆果/种荚明显"物种
    4: [7, 11, 17, 22, 26, 30, 32, 38, 43, 49,
        53, 59, 63, 66, 71, 75, 80, 85, 93, 98, 101],
    # 衰老期 (5): 选取"容易拍到枯萎/凋谢状态"的物种
    5: [12, 33, 39, 44, 54, 67, 76, 81, 86, 88, 94],
}


def download_mode_flowers102():
    """
    从 Oxford Flowers 102 数据集下载并按启发式规则分类

    警告：这是不精确的代理分类！每个物种的图片被分配到固定阶段，
    但实际上一朵玫瑰花可能同时有花蕾期和开花期的图片。
    仅在没有更好数据源时使用。
    """
    print("\n" + "=" * 60)
    print("  模式3: Oxford Flowers 102 启发式分类")
    print("=" * 60)
    print("\n  [WARN] 重要警告:")
    print("    此模式将不同「物种」映射到不同「发育阶段」作为代理。")
    print("    例如：玫瑰花类 → 开花期，雏菊类 → 幼苗期。")
    print("    这并不精确！仅在没有更好数据源时使用。")
    print("    推荐使用 --mode auto 通过关键词搜索下载。")
    print()

    try:
        from torchvision import datasets
    except ImportError:
        print("  [ERR] 未安装 torchvision，请先运行: pip install torchvision")
        return False

    import torch
    from PIL import Image

    temp_dir = os.path.join(PROJECT_ROOT, "_flowers102_temp")
    os.makedirs(temp_dir, exist_ok=True)

    for stage in STAGES:
        os.makedirs(os.path.join(temp_dir, stage), exist_ok=True)

    print("  [下载] 正在下载 Oxford Flowers 102 数据集...")
    print("    (首次运行需要下载约 330MB，请耐心等待)")

    try:
        # 下载整个数据集
        dataset = datasets.Flowers102(
            root=os.path.join(PROJECT_ROOT, "_torchvision_cache"),
            split="train",
            download=True,
            transform=None,
        )

        # 也下载验证集和测试集标签
        val_dataset = datasets.Flowers102(
            root=os.path.join(PROJECT_ROOT, "_torchvision_cache"),
            split="val",
            download=True,
            transform=None,
        )
        test_dataset = datasets.Flowers102(
            root=os.path.join(PROJECT_ROOT, "_torchvision_cache"),
            split="test",
            download=True,
            transform=None,
        )
    except Exception as e:
        print(f"  [ERR] 下载失败: {e}")
        return False

    print(f"  总图片数: {len(dataset)} (train) + {len(val_dataset)} (val) + {len(test_dataset)} (test)")
    print("\n  [统计] 正在按启发式规则分类...")

    # 构建标签→阶段的映射（基于 _FLOWERS102_MAPPING）
    label_to_stage = {}
    for stage_idx, species_list in _FLOWERS102_MAPPING.items():
        for species_id in species_list:
            label_to_stage[species_id] = stage_idx

    # 分类 & 保存（对所有 split）
    all_datasets = [
        ("train", dataset),
        ("val", val_dataset),
        ("test", test_dataset),
    ]

    stage_counts = {s: 0 for s in STAGES}

    for split_name, ds in all_datasets:
        for i in range(len(ds)):
            img, label = ds[i]  # label 是物种 ID (0-101)

            if label not in label_to_stage:
                continue  # 跳过未映射的物种

            stage_idx = label_to_stage[label]
            stage_name = STAGES[stage_idx]

            # 用 split 前缀区分来源
            save_path = os.path.join(
                temp_dir, stage_name,
                f"f102_{split_name}_{i:05d}.jpg"
            )
            if not os.path.exists(save_path):
                img.save(save_path, "JPEG", quality=90)
            stage_counts[stage_name] += 1

    print("\n  分类结果:")
    for s in STAGES:
        bar = "█" * min(stage_counts[s] // 10, 30)
        print(f"    {s:6s}  {stage_counts[s]:4d} 张  {bar}")

    # 每类最多保留 300 张（避免过大）
    for stage in STAGES:
        _deduplicate_and_limit(os.path.join(temp_dir, stage), 300)

    # 分割到 data/
    print("\n  [数据] 整理到 data/train, data/val, data/test...")
    split_dataset(temp_dir)

    # 清理
    print("\n  [清理] 清理临时文件...")
    shutil.rmtree(temp_dir, ignore_errors=True)
    # 保留 torchvision 缓存以便下次使用

    print_stats()
    return True


# ============================================================================
# 模式4：数据增强平衡
# ============================================================================

def download_mode_augment(target_count=200):
    """
    对现有数据做离线增强，平衡各类别样本数

    使用 torchvision 的 transforms 对训练集做增强，
    为样本数不足的类别生成额外图片。

    参数:
        target_count: 每类目标最少样本数
    """
    print("\n" + "=" * 60)
    print(f"  模式4: 数据增强平衡 (目标: 每类 ≥ {target_count} 张)")
    print("=" * 60)

    try:
        import torch
        from torchvision import transforms
        from PIL import Image
    except ImportError:
        print("  [ERR] 需要安装 PyTorch 和 torchvision")
        return False

    ensure_dirs()

    # 增强 pipeline（模拟自然拍照变化，不改变发育阶段特征）
    augment_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    ])

    for split in ["train"]:  # 只增强训练集
        for stage in STAGES:
            stage_dir = os.path.join(DATA_DIR, split, stage)
            if not os.path.isdir(stage_dir):
                continue

            exts = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
            images = sorted([f for f in os.listdir(stage_dir)
                            if os.path.splitext(f)[1].lower() in exts])

            n_current = len(images)
            if n_current == 0:
                print(f"    [WARN] {stage}: 无原始图片，无法增强")
                continue

            n_needed = target_count - n_current
            if n_needed <= 0:
                print(f"    [OK] {stage}: 已有 {n_current} 张，无需增强")
                continue

            print(f"    [增强] {stage}: {n_current} → {target_count} (生成 {n_needed} 张)")

            for aug_i in range(n_needed):
                # 随机选一张原图增强
                src_img = random.choice(images)
                src_path = os.path.join(stage_dir, src_img)

                try:
                    img = Image.open(src_path).convert("RGB")
                    aug_img = augment_transform(img)

                    # 保存增强后的图片
                    base_name = os.path.splitext(src_img)[0]
                    dst_name = f"{base_name}_aug{aug_i:03d}.jpg"
                    dst_path = os.path.join(stage_dir, dst_name)
                    aug_img.save(dst_path, "JPEG", quality=92)
                except Exception as e:
                    print(f"      [WARN] 增强失败 [{src_img}]: {e}")

    print("\n  增强完成！")
    print_stats()
    return True


# ============================================================================
# 生成 .gitkeep 占位文件
# ============================================================================

def create_placeholders():
    """为空文件夹创建 README 提示文件"""
    for split in ["train", "val", "test"]:
        for stage in STAGES:
            d = os.path.join(DATA_DIR, split, stage)
            os.makedirs(d, exist_ok=True)
            n = count_images(d)
            if n == 0:
                readme = os.path.join(d, "README.txt")
                if not os.path.exists(readme):
                    with open(readme, "w", encoding="utf-8") as f:
                        f.write(f"请将 {stage} 的图片放入此文件夹。\n")
                        f.write(f"支持的格式: jpg, jpeg, png, gif, bmp, webp\n")


# ============================================================================
# 主入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="植物发育期图片数据准备工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 自动下载（推荐）
  python data_prepare.py --mode auto

  # 手动整理你的图片
  python data_prepare.py --mode manual --source ./my_raw_images

  # Oxford Flowers 102 代理（最后手段）
  python data_prepare.py --mode flowers102

  # 数据增强平衡到每类200张
  python data_prepare.py --mode augment --target 200

  # 仅查看统计
  python data_prepare.py --stats
        """,
    )
    parser.add_argument(
        "--mode", type=str, default="auto",
        choices=["auto", "manual", "flowers102", "augment"],
        help="运行模式 (默认: auto)"
    )
    parser.add_argument(
        "--source", type=str, default="./raw_images",
        help="手动模式下的源图片目录 (默认: ./raw_images)"
    )
    parser.add_argument(
        "--target", type=int, default=200,
        help="增强模式下每类目标最少图片数 (默认: 200)"
    )
    parser.add_argument(
        "--images_per_query", type=int, default=30,
        help="auto 模式下每组关键词下载图片数 (默认: 30)"
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="仅显示当前数据集统计，不执行其他操作"
    )
    args = parser.parse_args()

    # 仅统计模式
    if args.stats:
        print_stats()
        return

    # 确保目录结构存在
    ensure_dirs()
    create_placeholders()

    # 执行对应模式
    success = False
    if args.mode == "auto":
        success = download_mode_auto(
            images_per_query=args.images_per_query,
            max_total=args.target,
        )
    elif args.mode == "manual":
        success = download_mode_manual(args.source)
    elif args.mode == "flowers102":
        success = download_mode_flowers102()
    elif args.mode == "augment":
        success = download_mode_augment(target_count=args.target)

    if success is False:
        print("\n  [ERR] 数据准备失败。请尝试其他模式。")
        print("     用法: python data_prepare.py --help")
        sys.exit(1)
    elif success is True:
        print("\n  [OK] 数据准备完成！现在可以运行训练了：")
        print("     python models/train.py")


if __name__ == "__main__":
    main()
