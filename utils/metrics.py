"""
指标计算与可视化工具模块
提供6类植物发育阶段分类任务的标准评估指标计算与训练过程可视化功能
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，适用于无GUI环境
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)


def compute_metrics(all_labels, all_preds, num_classes=None):
    """
    计算分类任务的标准评估指标

    参数:
        all_labels:   真实标签列表
        all_preds:    预测标签列表
        num_classes:  类别数（用于宏平均计算）

    返回:
        metrics: 包含各项指标的字典
    """
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision_macro': precision_score(all_labels, all_preds, average='macro', zero_division=0),
        'recall_macro': recall_score(all_labels, all_preds, average='macro', zero_division=0),
        'f1_macro': f1_score(all_labels, all_preds, average='macro', zero_division=0),
        'precision_weighted': precision_score(all_labels, all_preds, average='weighted', zero_division=0),
        'recall_weighted': recall_score(all_labels, all_preds, average='weighted', zero_division=0),
        'f1_weighted': f1_score(all_labels, all_preds, average='weighted', zero_division=0),
    }

    return metrics


def format_metrics(metrics):
    """
    将指标格式化为可读字符串，便于控制台输出或报告展示

    参数:
        metrics: compute_metrics 返回的指标字典

    返回:
        格式化后的多行字符串
    """
    lines = [
        "=" * 50,
        "  模型性能指标",
        "=" * 50,
        f"  准确率 (Accuracy):          {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)",
        f"  宏平均精确率 (Precision):    {metrics['precision_macro']:.4f}",
        f"  宏平均召回率 (Recall):       {metrics['recall_macro']:.4f}",
        f"  宏平均 F1 分数:              {metrics['f1_macro']:.4f}",
        f"  加权精确率 (Precision):      {metrics['precision_weighted']:.4f}",
        f"  加权召回率 (Recall):         {metrics['recall_weighted']:.4f}",
        f"  加权 F1 分数:                {metrics['f1_weighted']:.4f}",
        "=" * 50,
    ]
    return "\n".join(lines)


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path="training_curves.png"):
    """
    绘制训练与验证的损失-准确率曲线

    参数:
        train_losses: 训练损失历史列表
        val_losses:   验证损失历史列表
        train_accs:   训练准确率历史列表
        val_accs:     验证准确率历史列表
        save_path:    图像保存路径
    """
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 损失曲线
    ax1.plot(epochs, train_losses, 'b-o', label='训练损失', linewidth=2, markersize=4)
    ax1.plot(epochs, val_losses, 'r-s', label='验证损失', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('训练与验证损失曲线', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # 准确率曲线
    ax2.plot(epochs, train_accs, 'b-o', label='训练准确率', linewidth=2, markersize=4)
    ax2.plot(epochs, val_accs, 'r-s', label='验证准确率', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('训练与验证准确率曲线', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"训练曲线图已保存至: {save_path}")


def plot_confusion_matrix(all_labels, all_preds, class_names=None,
                          save_path="confusion_matrix.png"):
    """
    绘制混淆矩阵（仅展示部分类别以避免过于拥挤）

    参数:
        all_labels:  真实标签列表
        all_preds:   预测标签列表
        class_names: 类别名称列表
        save_path:   图像保存路径
    """
    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap='Blues', aspect='auto')

    ax.set_xlabel('预测标签', fontsize=12)
    ax.set_ylabel('真实标签', fontsize=12)
    ax.set_title('混淆矩阵 (Confusion Matrix)', fontsize=14)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"混淆矩阵图已保存至: {save_path}")
