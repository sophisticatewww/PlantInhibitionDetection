"""
数据集加载模块
从本地文件夹加载植物发育阶段图片（6分类），使用 ImageFolder 方式。
数据增强与归一化策略保持不变。

文件夹结构要求：
    data/
    ├── train/
    │   ├── 幼苗期/
    │   ├── 生长期/
    │   ├── 花蕾期/
    │   ├── 开花期/
    │   ├── 结果期/
    │   └── 衰老期/
    ├── val/    （同上结构）
    └── test/   （同上结构）
"""

import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 6 个植物发育阶段（按发育顺序排列）
STAGE_NAMES = ["幼苗期", "生长期", "花蕾期", "开花期", "结果期", "衰老期"]

# 项目根目录（data/ 的上一级）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def get_data_loaders(batch_size=32, num_workers=0, data_dir=None):
    """
    创建训练、验证、测试数据加载器

    参数:
        batch_size:  批次大小（默认: 32）
        num_workers: 数据加载子进程数（默认: 0，Windows 下建议 0）
        data_dir:    数据集根目录（默认: 项目根目录下的 data/）

    返回:
        train_loader:   训练集 DataLoader
        val_loader:     验证集 DataLoader（用于阶段内验证）
        test_loader:    测试集 DataLoader
        num_classes:    类别数（固定为 6）
    """
    if data_dir is None:
        data_dir = DATA_DIR

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    # 检查目录是否存在
    for dir_path, dir_name in [(train_dir, "train"), (val_dir, "val"), (test_dir, "test")]:
        if not os.path.isdir(dir_path):
            raise FileNotFoundError(
                f"数据目录未找到: {dir_path}\n"
                f"请按以下结构准备数据:\n"
                f"  {dir_name}/\n"
                f"    ├── 幼苗期/\n"
                f"    ├── 生长期/\n"
                f"    ├── 花蕾期/\n"
                f"    ├── 开花期/\n"
                f"    ├── 结果期/\n"
                f"    └── 衰老期/\n"
            )

    # ---- 数据增强策略 ----
    # 训练集：随机增强，提升模型泛化能力
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])

    # 验证集/测试集：仅调整大小 + 归一化（不做增强）
    eval_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])

    # 使用 ImageFolder 从本地文件夹加载图片
    # ImageFolder 会自动将子文件夹名作为类别标签（按字母/笔画排序）
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, transform=eval_transforms)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transforms)

    # 验证类别映射
    print(f"检测到的类别（{len(train_dataset.classes)} 类）:")
    for i, cls_name in enumerate(train_dataset.classes):
        print(f"  {i}: {cls_name}")

    num_classes = len(train_dataset.classes)
    if num_classes != 6:
        print(f"  [WARN] 警告: 期望 6 个类别，实际检测到 {num_classes} 个")

    # 创建 DataLoader
    # Windows 下 num_workers > 0 可能导致 multiprocessing 问题，建议设为 0
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    print(f"数据集加载完成:")
    print(f"  训练集: {len(train_dataset)} 张")
    print(f"  验证集: {len(val_dataset)} 张")
    print(f"  测试集: {len(test_dataset)} 张")

    return train_loader, val_loader, test_loader, num_classes
