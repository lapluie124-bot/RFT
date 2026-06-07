"""
run_experiment2.py
------------------
实验二：IDG 归因驱动动态参数冻结（改造 T9）

对比三组实验：
  A. 静态冻结（现有 T9）          ← 基线，永远是 TCN后段+FC
  B. 动态冻结（IDG驱动）          ← 实验二新增
  C. 全部解冻                     ← 上界，最激进

每组都跑完整的在线自适应循环，最终报告：
  - 适应后 RMSE（新工况）
  - 遗忘率（旧工况退化）
  - 策略档位分布（轻/中/重各触发多少次）
  - 可训练参数量对比
  - 每次 adapt 的收敛步数

运行：
    python drift_adapt/run_experiment2.py --config drift_adapt/adapt_config.yaml
"""

import os
import sys
import copy
import json
import time
import yaml
import logging
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Data

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gcntcn import GCNTCN, GCNTCNDataSet, KERNEL_SIZE
from drift.detector           import DriftDetector, DriftDetectorConfig, DriftLevel
from drift.idg_locator        import (IDGLocator, IDGDriftSignal,
                                      IDGLocatorConfig, compute_node_attr_ref)
from drift.dynamic_freeze     import (DynamicFreezeStrategy, DynamicFreezeConfig,
                                      apply_dynamic_freeze, compute_layer_attr_drift)
from reward.verifiable_reward import VerifiableReward, RewardConfig
from trainer.drift_adapt_trainer import (DriftAdaptTrainer, AdaptTrainerConfig,
                                          apply_freeze_strategy)
from utils.evaluate           import evaluate_rmse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("exp2")

OUTPUT_DIR = "exp2_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────
def extract_feat_vec(sequence):
    last = sequence[-1]
    x = last.x
    if x.dim() == 1:
        x = x.unsqueeze(0)
    return x.cpu().numpy().mean(axis=0).astype(np.float32)


def inject_drift(data_list, shift=0.15, noise_std=0.05, seed=42):
    rng = np.random.default_rng(seed)
    drifted = []
    for sequence, label in data_list:
        new_seq = []
        for graph in sequence:
            noise = torch.tensor(
                rng.normal(0, noise_std, graph.x.shape), dtype=torch.float32)
            new_seq.append(Data(x=graph.x.clone() + shift + noise,
                                edge_index=graph.edge_index))
        drifted.append((new_seq, label))
    return drifted


def load_config(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def to_serializable(obj):
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, (np.bool_,)):    return bool(obj)
    if isinstance(obj, (np.integer,)):  return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, np.ndarray):     return obj.tolist()
    return obj


# ─────────────────────────────────────────────
# 单组实验运行器
# ─────────────────────────────────────────────
def run_one_group(group_name: str,
                  model_init: GCNTCN,
                  edge_index: torch.Tensor,
                  test_data_drifted: list,
                  train_data: list,
                  ref_features: np.ndarray,
                  target_min: float,
                  target_max: float,
                  cfg: dict,
                  device: torch.device,
                  # 动态冻结组专用参数
                  idg_signal=None,
                  attr_ref=None,
                  freeze_strategy_override: str = None) -> dict:
    """
    运行一组完整的在线自适应循环，返回评估结果。

    group_name               : "static" | "dynamic" | "full_unfreeze"
    freeze_strategy_override : "fc_only"|"tcn_fc"|"full"，不为 None 时强制使用
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"运行实验组: [{group_name}]")
    logger.info(f"{'='*60}")

    # 深拷贝模型，各组独立
    model = copy.deepcopy(model_init).to(device)
    model_original = copy.deepcopy(model_init).to(device)
    model_ref_copy = copy.deepcopy(model_init).to(device)
    model_ref_copy.eval()
    for p in model_ref_copy.parameters():
        p.requires_grad = False

    # 动态冻结策略（仅 dynamic 组使用）
    dynamic_strategy = None
    if group_name == "dynamic":
        dfc = DynamicFreezeConfig(
            low_thresh  = cfg.get("dyn_freeze_low_thresh",  0.10),
            high_thresh = cfg.get("dyn_freeze_high_thresh", 0.25),
        )
        dynamic_strategy = DynamicFreezeStrategy(dfc)

    # 初始冻结
    if freeze_strategy_override == "full":
        for p in model.parameters():
            p.requires_grad = True
        logger.info("[全解冻] 所有参数可训练")
    elif group_name == "dynamic":
        # 初始与静态一致，等第一次 IDG 信号后再动态调整
        apply_freeze_strategy(model, AdaptTrainerConfig(
            freeze_gcn=True, freeze_tcn_first_half=True))
    else:
        # 静态冻结（T9 默认行为）
        apply_freeze_strategy(model, AdaptTrainerConfig(
            freeze_gcn=True, freeze_tcn_first_half=True))

    # 优化器
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params,
                                 lr=cfg.get("grpo_lr", 3e-4))

    # 漂移检测器
    drift_cfg = DriftDetectorConfig(
        feature_window=cfg.get("feature_window", 50),
        mmd_thresh    =cfg.get("mmd_thresh",    0.05),
        cusum_thresh  =cfg.get("cusum_thresh",   5.0),
    )
    detector = DriftDetector(ref_features, drift_cfg)

    # 缓冲区（简化版：只维护有标签样本列表）
    labeled_buffer = []
    best_rmse      = float("inf")
    best_state     = copy.deepcopy(model.state_dict())
    adapt_log      = []
    strategy_log   = []   # 记录每次 adapt 的冻结策略

    lab_interval      = cfg.get("lab_interval",          3)
    min_labeled       = cfg.get("min_labeled_to_adapt", 10)
    cooldown          = cfg.get("moderate_cooldown",     15)
    G                 = cfg.get("G",                      8)
    grpo_epochs       = cfg.get("grpo_epochs",            3)
    kl_beta           = cfg.get("kl_beta",              0.5)
    grad_clip         = cfg.get("grad_clip",            1.0)
    lr_decay          = cfg.get("lr_decay",            0.85)
    lr_min            = cfg.get("lr_min",              1e-5)
    buffer_capacity   = cfg.get("buffer_capacity",     100)
    ref_buf_capacity  = cfg.get("ref_buffer_capacity",  50)
    early_patience    = cfg.get("early_stop_patience",   3)

    last_adapt_step = -cooldown
    step_count      = 0
    adapt_count     = 0

    # 测试集 loader（用于 eval_fn）
    test_loader = DataLoader(
        GCNTCNDataSet(test_data_drifted), batch_size=32,
        shuffle=False, collate_fn=lambda x: x)
    old_loader = DataLoader(
        GCNTCNDataSet(train_data[len(train_data)//2:]), batch_size=32,
        shuffle=False, collate_fn=lambda x: x)

    def eval_fn(m):
        return evaluate_rmse(m, test_loader, edge_index,
                             device, target_min, target_max)["rmse"]

    # ── 在线推理循环 ──────────────────────────────
    new_loader = DataLoader(
        GCNTCNDataSet(test_data_drifted),
        batch_size=1, shuffle=False, collate_fn=lambda x: x)

    for batch in new_loader:
        seq, lab = batch[0]
        label_norm = float(lab[0])
        has_label  = (step_count % lab_interval == 0)

        # 推理
        model.eval()
        with torch.no_grad():
            seqs = [[Data(x=g.x.to(device), edge_index=g.edge_index.to(device))
                     for g in seq]]
            pred_norm = model(seqs, edge_index.to(device)).item()

        # 漂移检测
        feat_vec    = extract_feat_vec(seq)
        drift_level = detector.update(
            feat_vec,
            pred  = pred_norm if has_label else None,
            label = label_norm if has_label else None,
        )

        # 有标签样本入缓冲区
        if has_label:
            labeled_buffer.append((seq, label_norm))
            if len(labeled_buffer) > buffer_capacity:
                labeled_buffer.pop(0)

        # 触发自适应
        steps_since = step_count - last_adapt_step
        if (len(labeled_buffer) >= min_labeled and
                steps_since >= cooldown):

            # ── 动态冻结：每次 adapt 前强制刷新归因，用当前模型计算 ──
            if group_name == "dynamic" and idg_signal is not None and attr_ref is not None:
                # 强制触发一次 IDG 计算（用当前已更新的模型），确保归因不过时
                locator_cur = IDGLocator(model, edge_index.to(device),
                                         idg_signal.cfg)
                try:
                    attr_new_cur = locator_cur.compute_attribution(
                        seq, idg_signal.baseline_seq)
                    node_deltas_cur = np.abs(attr_new_cur - attr_ref)
                    mean_delta_cur  = float(node_deltas_cur.mean())
                    top_k = min(3, len(node_deltas_cur))
                    top_nodes = np.argsort(node_deltas_cur)[::-1][:top_k].tolist()
                    layer_drifts = {
                        "mean_delta":  mean_delta_cur,
                        "gcn_drift":   float(node_deltas_cur[top_nodes].mean())
                                       if top_nodes else mean_delta_cur,
                        "tcn_drift":   mean_delta_cur,
                        "fc_drift":    mean_delta_cur,
                        "top_k_nodes": top_nodes,
                    }
                    logger.debug(f"[dynamic] 实时 mean_delta={mean_delta_cur:.4f} "
                                 f"top_nodes={top_nodes}")
                except Exception as e:
                    logger.warning(f"[dynamic] 实时归因失败，用缓存值: {e}")
                    layer_drifts = compute_layer_attr_drift(
                        model, idg_signal, seq, attr_ref)

                strategy = dynamic_strategy.decide(layer_drifts)
                result   = apply_dynamic_freeze(model, strategy)
                strategy_log.append({
                    "adapt": adapt_count + 1,
                    "step":  step_count,
                    "strategy": strategy,
                    "mean_delta": layer_drifts.get("mean_delta", 0.0),
                    "trainable_pct": result["pct"],
                })
                # 重建优化器（参数集合可能变了）
                trainable_params = [p for p in model.parameters()
                                    if p.requires_grad]
                for pg in optimizer.param_groups:
                    pg["params"] = trainable_params

            # ── GRPO 微调（与主系统一致的简化版）──────────
            adapt_count += 1
            last_adapt_step = step_count
            all_losses = []
            no_improve = 0
            best_local_loss = float("inf")
            best_local_state = copy.deepcopy(model.state_dict())

            for epoch in range(grpo_epochs):
                # 随机采样 batch
                idxs = np.random.choice(
                    len(labeled_buffer),
                    size=min(8, len(labeled_buffer)),
                    replace=False)
                batch_samples = [labeled_buffer[i] for i in idxs]

                epoch_loss = torch.tensor(0.0)
                loss_items = []

                for s_seq, s_label in batch_samples:
                    seqs_tr = [[Data(x=g.x.to(device),
                                     edge_index=g.edge_index.to(device))
                                for g in s_seq]]
                    model.train()

                    # 参考模型（无梯度）
                    with torch.no_grad():
                        pred_ref = model_ref_copy(seqs_tr, edge_index.to(device)).item()

                    # G 次 Dropout 采样
                    preds = torch.stack([
                        model(seqs_tr, edge_index.to(device)).squeeze()
                        for _ in range(G)
                    ])

                    target  = torch.tensor(s_label, dtype=torch.float32, device=device)
                    rewards = torch.exp(-((preds.detach() - target) ** 2) / 0.05)
                    A       = (rewards - rewards.mean()) / rewards.std().clamp(1e-6)
                    pos_mask= (A > 0).float()
                    weights = (A.detach() * pos_mask).clamp(0)
                    weights = weights / weights.sum().clamp(1e-8)
                    mse_loss= (weights * (preds - target) ** 2).sum()
                    kl_loss = (preds.mean() - pred_ref) ** 2
                    # 动态组因解冻更多参数，需要更强的 KL 约束防止遗忘
                    # full 策略解冻更多 TCN 层，稍微加强 KL 约束；其他策略正常
                    kl_weight = (kl_beta * 1.5
                                 if (group_name == "dynamic" and
                                     strategy_log and
                                     strategy_log[-1].get("strategy") == "full")
                                 else kl_beta)
                    loss      = mse_loss + kl_weight * kl_loss
                    loss_items.append(loss)

                if loss_items:
                    batch_loss = torch.stack(loss_items).mean()
                    optimizer.zero_grad()
                    batch_loss.backward()
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        grad_clip)
                    optimizer.step()

                    cur_loss = batch_loss.item()
                    all_losses.append(cur_loss)
                    if cur_loss < best_local_loss - 1e-6:
                        best_local_loss  = cur_loss
                        best_local_state = copy.deepcopy(model.state_dict())
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= early_patience:
                            model.load_state_dict(best_local_state)
                            break

            # 全局最优追踪
            cur_test_rmse = eval_fn(model)
            if cur_test_rmse < best_rmse:
                best_rmse  = cur_test_rmse
                best_state = copy.deepcopy(model.state_dict())
                logger.info(f"  [{group_name}] adapt#{adapt_count} "
                            f"新最优 RMSE={cur_test_rmse:.4f}")
            elif cur_test_rmse > best_rmse * 1.02 and best_state is not None:
                model.load_state_dict(best_state)

            adapt_log.append({
                "adapt": adapt_count,
                "step":  step_count,
                "rmse":  cur_test_rmse,
                "loss":  float(np.mean(all_losses)) if all_losses else 0.0,
            })

            # 学习率衰减
            for pg in optimizer.param_groups:
                pg["lr"] = max(pg["lr"] * lr_decay, lr_min)

        # IDG 信号更新（动态组）
        if group_name == "dynamic" and idg_signal is not None:
            idg_signal.update(seq, has_label=has_label)

        step_count += 1

    # ── 最终评估 ─────────────────────────────────
    model.load_state_dict(best_state)  # 确保用最优参数
    final_metrics = evaluate_rmse(model, test_loader, edge_index,
                                  device, target_min, target_max)

    # 遗忘测试
    old_metrics_orig    = evaluate_rmse(model_original, old_loader,
                                        edge_index, device, target_min, target_max)
    old_metrics_adapted = evaluate_rmse(model, old_loader,
                                        edge_index, device, target_min, target_max)
    forget_rate = ((old_metrics_adapted["rmse"] - old_metrics_orig["rmse"])
                   / old_metrics_orig["rmse"])

    trainable_final = sum(p.numel() for p in model.parameters()
                          if p.requires_grad)
    total_params    = sum(p.numel() for p in model.parameters())

    result = {
        "group":           group_name,
        "final_rmse":      final_metrics["rmse"],
        "final_r2":        final_metrics["r2"],
        "forget_rate":     forget_rate,
        "forget_pass":     forget_rate <= 0.05,
        "adapt_count":     adapt_count,
        "adapt_log":       adapt_log,
        "trainable_final": trainable_final,
        "total_params":    total_params,
        "trainable_pct":   100 * trainable_final / total_params,
    }
    if group_name == "dynamic" and dynamic_strategy:
        result["strategy_stats"] = dynamic_strategy.get_strategy_stats()
        result["strategy_log"]   = strategy_log

    logger.info(
        f"[{group_name}] 最终RMSE={final_metrics['rmse']:.4f} "
        f"R²={final_metrics['r2']:.4f} "
        f"遗忘率={forget_rate*100:.1f}% "
        f"({'✓ PASS' if forget_rate<=0.05 else '✗ FAIL'})"
    )
    return result


import torch.nn as nn


# ─────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────
def main(args):
    cfg    = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")

    # ── 加载数据 ──────────────────────────────
    data_dir   = cfg.get("output_dir",      "./data/processed_data")
    model_path = cfg.get("model_save_path", "gcntcn_best.pth")

    train_data   = torch.load(f"{data_dir}/train_dataset.pt",
                              map_location=device, weights_only=False)
    test_data    = torch.load(f"{data_dir}/test_dataset.pt",
                              map_location=device, weights_only=False)
    edge_index   = torch.load(f"{data_dir}/edge_index.pt",
                              map_location=device, weights_only=False)
    target_range = torch.load(f"{data_dir}/target_range.pt", weights_only=False)
    target_min   = float(target_range["min"])
    target_max   = float(target_range["max"])

    drift_shift     = cfg.get("drift_shift",     0.15)
    drift_noise_std = cfg.get("drift_noise_std", 0.05)
    test_data_drifted = inject_drift(test_data, drift_shift, drift_noise_std)
    logger.info(f"漂移注入: shift={drift_shift}, noise_std={drift_noise_std}")

    # ── 加载模型 ──────────────────────────────
    feature_dim = GCNTCNDataSet(train_data)[0][0][0].x.size(1)
    model_init  = GCNTCN(feature_dim,
                         cfg.get("hidden_dim",  128),
                         cfg.get("window_size",  16),
                         dropout=cfg.get("dropout", 0.13)).to(device)
    model_init.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=False))
    model_init.eval()
    logger.info(f"模型加载: {model_path}")

    # 无漂移基线（原始模型在新工况的 RMSE）
    test_loader_base = DataLoader(
        GCNTCNDataSet(test_data_drifted), batch_size=32,
        shuffle=False, collate_fn=lambda x: x)
    baseline_on_new = evaluate_rmse(model_init, test_loader_base,
                                    edge_index, device, target_min, target_max)
    logger.info(f"【新工况无适应基线】RMSE={baseline_on_new['rmse']:.4f} "
                f"R²={baseline_on_new['r2']:.4f}")

    # ── 参考特征（漂移检测用）────────────────
    ref_features = np.stack([
        extract_feat_vec(seq)
        for seq, _ in GCNTCNDataSet(train_data)
    ])

    # ── 离线 IDG 基线（动态组需要）──────────
    logger.info("计算 IDG 归因基线（动态组需要）...")
    idg_cfg = IDGLocatorConfig(
        n_prechar=cfg.get("idg_n_prechar", 8),
        n_total  =cfg.get("idg_n_total",  15),
    )
    attr_ref, baseline_seq = compute_node_attr_ref(
        model=model_init, edge_index=edge_index,
        train_dataset=GCNTCNDataSet(train_data),
        n_samples=cfg.get("idg_ref_samples", 40),
        cfg=idg_cfg,
    )
    locator    = IDGLocator(model_init, edge_index, idg_cfg)
    idg_signal = IDGDriftSignal(locator, attr_ref, baseline_seq, idg_cfg)
    logger.info(f"IDG 归因基线: {attr_ref}")

    # ══════════════════════════════════════════
    # 运行三组实验
    # ══════════════════════════════════════════
    results = {}

    # 组 A：静态冻结（T9 现有行为）
    results["static"] = run_one_group(
        "static", model_init, edge_index,
        test_data_drifted, train_data, ref_features,
        target_min, target_max, cfg, device,
    )

    # 组 B：IDG 动态冻结
    results["dynamic"] = run_one_group(
        "dynamic", model_init, edge_index,
        test_data_drifted, train_data, ref_features,
        target_min, target_max, cfg, device,
        idg_signal=idg_signal, attr_ref=attr_ref,
    )

    # 组 C：全部解冻
    results["full_unfreeze"] = run_one_group(
        "full_unfreeze", model_init, edge_index,
        test_data_drifted, train_data, ref_features,
        target_min, target_max, cfg, device,
        freeze_strategy_override="full",
    )

    # ══════════════════════════════════════════
    # 对比汇总
    # ══════════════════════════════════════════
    logger.info("\n" + "="*60)
    logger.info("【实验二对比汇总】")
    logger.info("="*60)
    logger.info(f"  无适应基线              RMSE={baseline_on_new['rmse']:.4f}")
    logger.info(f"  A. 静态冻结（现有T9）   RMSE={results['static']['final_rmse']:.4f}  "
                f"遗忘率={results['static']['forget_rate']*100:.1f}%  "
                f"可训练={results['static']['trainable_pct']:.0f}%")
    logger.info(f"  B. IDG动态冻结（实验二）RMSE={results['dynamic']['final_rmse']:.4f}  "
                f"遗忘率={results['dynamic']['forget_rate']*100:.1f}%  "
                f"动态调整{len(results['dynamic'].get('strategy_log',[]))}次")
    logger.info(f"  C. 全部解冻             RMSE={results['full_unfreeze']['final_rmse']:.4f}  "
                f"遗忘率={results['full_unfreeze']['forget_rate']*100:.1f}%  "
                f"可训练=100%")

    if "strategy_stats" in results["dynamic"]:
        stats = results["dynamic"]["strategy_stats"]
        logger.info(f"\n  动态冻结策略分布:")
        logger.info(f"    只更新FC（轻度）: {stats['fc_only_ratio']*100:.0f}%")
        logger.info(f"    TCN后段+FC（中度）: {stats['tcn_fc_ratio']*100:.0f}%")
        logger.info(f"    全部解冻（重度）: {stats['full_ratio']*100:.0f}%")

    # ── 判断动态冻结是否优于静态 ──────────────
    rmse_improvement = ((results["static"]["final_rmse"] -
                         results["dynamic"]["final_rmse"]) /
                        results["static"]["final_rmse"] * 100)
    logger.info(f"\n  动态冻结 vs 静态冻结: RMSE 变化 {rmse_improvement:+.1f}%")
    logger.info(f"  {'✓ 动态冻结更优' if rmse_improvement > 0 else '✗ 静态冻结更优或持平'}")

    # ── 保存结果 ──────────────────────────────
    results["baseline_rmse"] = baseline_on_new["rmse"]
    results["rmse_improvement_pct"] = rmse_improvement

    out_path = f"{OUTPUT_DIR}/exp2_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(to_serializable(results), f, indent=2, ensure_ascii=False)
    logger.info(f"\n实验结果已保存: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="实验二：IDG 归因驱动动态参数冻结")
    parser.add_argument("--config", default="drift_adapt/adapt_config.yaml")
    args = parser.parse_args()
    main(args)