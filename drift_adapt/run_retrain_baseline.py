"""
run_retrain_baseline.py
-----------------------
补充实验：重训基线（Oracle Upper Bound）

实验设计：
  把原始训练数据（旧工况）和注入漂移后的测试数据（新工况）合并，
  重新从头训练一个静态 GCN-TCN，作为"如果你有足够数据和时间"的上界。

对比意义：
  ┌──────────────────────────────────────────────────────────────┐
  │  无适应基线   : 原始模型直接预测漂移数据，RMSE=3.876         │
  │  在线自适应   : D 组完整方案，RMSE=2.909                     │
  │  重训基线     : 本实验，合并数据从头训练，理论上界            │
  └──────────────────────────────────────────────────────────────┘

  重训基线回答：我们的在线自适应方案（RMSE=2.909）离"给你所有数据
  重新训练"的最优解还差多远？差距越小，说明在线方案越接近理想上界。

数据构成：
  训练集 = 原始 train_data（旧工况）+ 漂移后 test_data 的前 80%（新工况）
  验证集 = 漂移后 test_data 的 80%~90%
  测试集 = 漂移后 test_data 的后 10%（与其他实验相同的评估集）

  注：漂移数据只用前 80% 作为训练，保留后 20% 作为测试，
  确保评估集与其他实验完全一致，对比公平。

运行：
    python drift_adapt/run_retrain_baseline.py --config drift_adapt/adapt_config.yaml
"""

import os
import sys
import copy
import json
import yaml
import logging
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gcntcn import GCNTCN, GCNTCNDataSet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("retrain")

OUTPUT_DIR = "retrain_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────
def inject_drift(data_list, shift=0.15, noise_std=0.05, seed=42):
    """对数据列表注入系统性偏移 + 高斯噪声，模拟季节/原料变化"""
    rng = np.random.default_rng(seed)
    drifted = []
    for sequence, label in data_list:
        new_seq = []
        for graph in sequence:
            noise = torch.tensor(
                rng.normal(0, noise_std, graph.x.shape), dtype=torch.float32)
            new_seq.append(Data(
                x=graph.x.clone() + shift + noise,
                edge_index=graph.edge_index))
        drifted.append((new_seq, label))
    return drifted


def load_config(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def evaluate_rmse(model, loader, edge_index, device, target_min, target_max):
    model.eval()
    preds_all, actuals_all = [], []
    with torch.no_grad():
        for batch in loader:
            sequences, labels = zip(*batch)
            labels = torch.cat(labels, dim=0).to(device).squeeze(-1)
            seqs   = [[Data(x=g.x.to(device),
                            edge_index=g.edge_index.to(device))
                       for g in s] for s in sequences]
            out = model(seqs, edge_index.to(device))
            preds_all.extend(out.cpu().numpy())
            actuals_all.extend(labels.cpu().numpy())

    scale   = target_max - target_min
    preds   = np.array(preds_all)   * scale + target_min
    actuals = np.array(actuals_all) * scale + target_min

    return {
        "rmse": float(np.sqrt(mean_squared_error(actuals, preds))),
        "mae":  float(mean_absolute_error(actuals, preds)),
        "r2":   float(r2_score(actuals, preds)),
    }


# ─────────────────────────────────────────────
# 重训函数
# ─────────────────────────────────────────────
def retrain(model, train_loader, val_loader, edge_index,
            device, cfg, save_path) -> dict:
    """
    从头训练（完整 epoch 循环），与原始 gcntcn.py 的 train_model() 完全一致。
    唯一区别是训练数据包含了漂移后数据。
    """
    criterion   = nn.MSELoss()
    optimizer   = torch.optim.Adam(
        model.parameters(), lr=cfg.get("learning_rate", 8e-3))
    scheduler   = ReduceLROnPlateau(optimizer, 'min', patience=5)

    best_loss        = float("inf")
    epochs_no_improve= 0
    early_patience   = cfg.get("early_stop_patience", 20)
    num_epochs       = cfg.get("num_epochs", 200)

    train_losses, val_losses = [], []

    for epoch in range(1, num_epochs + 1):
        # ── 训练 ────────────────────────────────
        model.train()
        epoch_train_loss = 0.0
        for batch in train_loader:
            sequences, labels = zip(*batch)
            labels = torch.cat(labels, dim=0).to(device).squeeze(-1)
            seqs   = [[Data(x=g.x.to(device),
                            edge_index=g.edge_index.to(device))
                       for g in s] for s in sequences]
            loss = criterion(model(seqs, edge_index.to(device)), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        train_loss = epoch_train_loss / len(train_loader)

        # ── 验证 ────────────────────────────────
        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                sequences, labels = zip(*batch)
                labels = torch.cat(labels, dim=0).to(device).squeeze(-1)
                seqs   = [[Data(x=g.x.to(device),
                                edge_index=g.edge_index.to(device))
                           for g in s] for s in sequences]
                loss = criterion(model(seqs, edge_index.to(device)), labels)
                epoch_val_loss += loss.item()
        val_loss = epoch_val_loss / len(val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), save_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_patience:
                logger.info(f"早停触发（epoch={epoch}，验证损失连续 "
                            f"{early_patience} 轮未提升）")
                break

        logger.info(f"Epoch {epoch}/{num_epochs} | "
                    f"Train={train_loss:.4f} | Val={val_loss:.4f} | "
                    f"Best={best_loss:.4f}")

    # 加载最优参数
    model.load_state_dict(torch.load(save_path, map_location=device,
                                     weights_only=False))
    return {"train_losses": train_losses, "val_losses": val_losses,
            "best_val_loss": best_loss, "epochs": len(train_losses)}


# ─────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────
def main(args):
    cfg    = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")

    # ── 加载原始数据 ──────────────────────────
    # 原始数据目录（用于无适应基线评估）
    orig_data_dir = cfg.get("output_dir",      "./data/processed_data")
    model_path    = cfg.get("model_save_path", "gcntcn_best.pth")

    # 重训专用数据目录（由 run_retrain_data_processing.py 生成）
    retrain_data_dir = cfg.get("retrain_data_dir", "./data/retrain_processed_data")  # RFT/data/retrain_processed_data/
    if not os.path.exists(f"{retrain_data_dir}/train_dataset.pt"):
        logger.error(f"未找到重训数据: {retrain_data_dir}/train_dataset.pt")
        logger.error("请先运行: python data_processing_retrain.py  （在 RFT/data/ 目录下）")
        return

    train_data   = torch.load(f"{retrain_data_dir}/train_dataset.pt",
                              map_location=device, weights_only=False)
    test_data    = torch.load(f"{retrain_data_dir}/test_dataset.pt",
                              map_location=device, weights_only=False)
    edge_index   = torch.load(f"{retrain_data_dir}/edge_index.pt",
                              map_location=device, weights_only=False)
    target_range = torch.load(f"{retrain_data_dir}/target_range.pt",
                              weights_only=False)
    target_min   = float(target_range["min"])
    target_max   = float(target_range["max"])

    # 同时加载原始测试数据（用于无适应基线的评估，保持与其他实验一致）
    orig_test_data = torch.load(f"{orig_data_dir}/test_dataset.pt",
                                map_location=device, weights_only=False)

    feature_dim  = GCNTCNDataSet(train_data)[0][0][0].x.size(1)
    hidden_dim   = cfg.get("hidden_dim",  128)
    window_size  = cfg.get("window_size",  16)
    dropout      = cfg.get("dropout",    0.13)
    batch_size   = cfg.get("batch_size",  32)

    # 数据划分已在 run_retrain_data_processing.py 完成
    # train_data / test_data 已经是合并+划分后的重训数据
    # orig_test_data 是原始旧工况测试集（用于评估遗忘率）
    drift_shift     = cfg.get("drift_shift",     0.15)
    drift_noise_std = cfg.get("drift_noise_std", 0.05)
    logger.info(f"重训数据: train={len(train_data)} test={len(test_data)}")
    logger.info(f"(数据已包含漂移注入 shift={drift_shift} noise={drift_noise_std})")

    # ── 原始模型在纯漂移测试集上的性能（无适应基线）──
    model_orig = GCNTCN(feature_dim, hidden_dim, window_size,
                        dropout=dropout).to(device)
    model_orig.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=False))

    test_loader_drifted = DataLoader(
        GCNTCNDataSet(test_data), batch_size=batch_size,
        shuffle=False, collate_fn=lambda x: x)
    no_adapt = evaluate_rmse(model_orig, test_loader_drifted,
                             edge_index, device, target_min, target_max)
    logger.info(f"【无适应基线】RMSE={no_adapt['rmse']:.4f} "
                f"R²={no_adapt['r2']:.4f}")

    # ── 构建合并训练集：原始训练数据 + 漂移后训练数据 ──
    # combined_train 已由预处理脚本生成，直接使用 train_data
    logger.info(f"训练集: {len(train_data)} 条（已含旧工况+新工况）")

    # 验证集使用漂移后验证数据
    # （原始验证集也可以加入，但为了公平比较，只用漂移域的验证集来做早停）
    # val_data 已由预处理脚本生成

    train_loader = DataLoader(
        GCNTCNDataSet(train_data), batch_size=batch_size,
        shuffle=True, collate_fn=lambda x: x)
    val_loader = DataLoader(
        GCNTCNDataSet(list(torch.load(f"{retrain_data_dir}/val_dataset.pt", map_location=device, weights_only=False))), batch_size=batch_size,
        shuffle=False, collate_fn=lambda x: x)

    # ── 重新初始化模型并从头训练 ──────────────
    logger.info("=" * 60)
    logger.info("开始重训（Oracle 基线）")
    logger.info("=" * 60)

    model_retrain = GCNTCN(feature_dim, hidden_dim, window_size,
                           dropout=dropout).to(device)
    # 随机初始化，不加载任何预训练权重
    save_path = f"{OUTPUT_DIR}/gcntcn_retrained.pth"

    train_stats = retrain(
        model_retrain, train_loader, val_loader,
        edge_index, device, cfg, save_path)

    logger.info(f"重训完成: {train_stats['epochs']} epochs, "
                f"最优验证损失={train_stats['best_val_loss']:.6f}")

    # ── 最终评估 ──────────────────────────────
    retrain_metrics = evaluate_rmse(
        model_retrain, test_loader_drifted,
        edge_index, device, target_min, target_max)

    # 旧工况遗忘测试：使用原始预处理目录的纯旧工况测试集（无漂移）
    orig_test_loader = DataLoader(
        GCNTCNDataSet(orig_test_data),
        batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)

    orig_metrics_orig    = evaluate_rmse(model_orig, orig_test_loader,
                                         edge_index, device, target_min, target_max)
    orig_metrics_retrain = evaluate_rmse(model_retrain, orig_test_loader,
                                         edge_index, device, target_min, target_max)
    forget_rate = ((orig_metrics_retrain["rmse"] - orig_metrics_orig["rmse"])
                   / orig_metrics_orig["rmse"])

    # ── 汇总对比 ──────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("【补充实验：重训基线对比汇总】")
    logger.info("=" * 60)
    logger.info(f"  测试集构成: 漂移后数据后 {len(test_data)} 条")
    logger.info(f"  {'─'*52}")
    logger.info(f"  无适应基线（原始模型直接预测）")
    logger.info(f"    RMSE={no_adapt['rmse']:.4f}  "
                f"R²={no_adapt['r2']:.4f}")
    logger.info(f"  在线自适应 D 组（动态冻结+归因加权）")
    logger.info(f"    RMSE=2.9089  R²=0.8282  【参考值，来自实验三】")
    logger.info(f"  重训基线（合并数据从头训练）← 本实验")
    logger.info(f"    RMSE={retrain_metrics['rmse']:.4f}  "
                f"R²={retrain_metrics['r2']:.4f}")
    logger.info(f"  {'─'*52}")

    gap_adapt_vs_retrain = ((retrain_metrics['rmse'] - 2.9089)
                            / retrain_metrics['rmse'] * 100)
    gap_noadapt_vs_retrain = ((no_adapt['rmse'] - retrain_metrics['rmse'])
                              / no_adapt['rmse'] * 100)

    logger.info(f"  无适应基线 vs 重训基线: "
                f"RMSE 差距 {gap_noadapt_vs_retrain:+.1f}%")
    logger.info(f"  在线自适应 vs 重训基线: "
                f"RMSE 差距 {gap_adapt_vs_retrain:+.1f}%")
    logger.info(f"  重训后旧工况遗忘率: {forget_rate*100:.1f}% "
                f"({'✓ PASS' if forget_rate<=0.05 else '✗ FAIL'})")
    logger.info("=" * 60)

    # ── 保存结果 ──────────────────────────────
    results = {
        "experiment": "retrain_baseline",
        "data_config": {
            "drift_shift":     drift_shift,
            "drift_noise_std": drift_noise_std,
            "combined_train_size": len(combined_train),
            "drifted_test_size":   len(test_data),
        },
        "no_adapt_baseline": no_adapt,
        "online_adapt_D":    {"rmse": 2.9089, "r2": 0.8282},
        "retrain_baseline":  retrain_metrics,
        "forgetting_rate":   forget_rate,
        "gap_noadapt_vs_retrain_pct": gap_noadapt_vs_retrain,
        "gap_adapt_vs_retrain_pct":   gap_adapt_vs_retrain,
        "train_stats": {
            "epochs":         train_stats["epochs"],
            "best_val_loss":  train_stats["best_val_loss"],
        },
    }

    out_path = f"{OUTPUT_DIR}/retrain_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        import json
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"结果已保存: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="补充实验：重训基线")
    parser.add_argument("--config", default="drift_adapt/adapt_config.yaml")
    args = parser.parse_args()
    main(args)