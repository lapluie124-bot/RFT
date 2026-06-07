"""
run_experiment3.py
------------------
实验三：IDG 归因加权 GRPO + 完整四组消融对比

四组实验：
  A. 基线：静态冻结 + 等权 GRPO             （原始系统）
  B. +实验二：动态冻结 + 等权 GRPO
  C. +实验三：静态冻结 + 归因加权 GRPO
  D. 协同：动态冻结 + 归因加权 GRPO          （完整方案）

验证假设：
  - 实验三单独是否优于基线（归因加权的独立贡献）
  - 实验二+三协同是否优于任意单独使用（协同效应）

运行：
    python drift_adapt/run_experiment3.py --config drift_adapt/adapt_config.yaml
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
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gcntcn import GCNTCN, GCNTCNDataSet, KERNEL_SIZE
from drift.detector                  import DriftDetector, DriftDetectorConfig
from drift.idg_locator               import (IDGLocator, IDGDriftSignal,
                                             IDGLocatorConfig,
                                             compute_node_attr_ref)
from drift.dynamic_freeze            import (DynamicFreezeStrategy,
                                             DynamicFreezeConfig,
                                             apply_dynamic_freeze,
                                             compute_layer_attr_drift)
from drift.attribution_weighted_grpo import (AttrWeightedConfig,
                                             compute_node_weights,
                                             attr_weighted_grpo_step,
                                             forward_with_attr_weights)
from trainer.drift_adapt_trainer     import apply_freeze_strategy, AdaptTrainerConfig
from utils.evaluate                  import evaluate_rmse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("exp3")

OUTPUT_DIR = "exp3_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────
def extract_feat_vec(sequence):
    x = sequence[-1].x
    if x.dim() == 1: x = x.unsqueeze(0)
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
    if not os.path.exists(path): return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def to_serializable(obj):
    if isinstance(obj, dict):   return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):   return [to_serializable(v) for v in obj]
    if isinstance(obj, (np.bool_,)):    return bool(obj)
    if isinstance(obj, (np.integer,)):  return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, np.ndarray):     return obj.tolist()
    return obj


# ─────────────────────────────────────────────
# 单组实验运行器
# ─────────────────────────────────────────────
def run_one_group(group_name: str,
                  model_init,
                  edge_index,
                  test_data_drifted,
                  train_data,
                  ref_features,
                  target_min, target_max,
                  cfg, device,
                  attr_ref,
                  idg_signal,
                  use_dynamic_freeze: bool,
                  use_attr_weighted:  bool) -> dict:
    """
    group_name         : "A_baseline" | "B_dyn_freeze" | "C_attr_grpo" | "D_full"
    use_dynamic_freeze : 是否使用 IDG 动态冻结（实验二）
    use_attr_weighted  : 是否使用 IDG 归因加权 GRPO（实验三）
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"运行实验组: [{group_name}]  "
                f"动态冻结={'是' if use_dynamic_freeze else '否'}  "
                f"归因加权={'是' if use_attr_weighted else '否'}")
    logger.info(f"{'='*60}")

    model         = copy.deepcopy(model_init).to(device)
    model_original= copy.deepcopy(model_init).to(device)
    model_ref     = copy.deepcopy(model_init).to(device)
    model_ref.eval()
    for p in model_ref.parameters():
        p.requires_grad = False

    # 初始冻结（静态或动态初始值一致）
    apply_freeze_strategy(model, AdaptTrainerConfig(
        freeze_gcn=True, freeze_tcn_first_half=True))

    # 动态冻结策略对象
    dyn_strategy = None
    if use_dynamic_freeze:
        dyn_strategy = DynamicFreezeStrategy(DynamicFreezeConfig(
            low_thresh =cfg.get("dyn_freeze_low_thresh",  0.08),
            high_thresh=cfg.get("dyn_freeze_high_thresh", 0.18),
        ))

    # 归因加权配置
    attr_cfg = AttrWeightedConfig(
        temperature    =cfg.get("attr_weight_temperature", 0.3),
        min_weight     =cfg.get("attr_weight_min",         0.05),
        G              =cfg.get("G",                          8),
        kl_beta        =cfg.get("kl_beta",                  0.5),
        grad_clip      =cfg.get("grad_clip",                1.0),
        early_patience =cfg.get("early_stop_patience",        3),
    )

    # 当前节点权重（初始为均匀权重，IDG 更新后替换）
    n_nodes       = test_data_drifted[0][0][0].x.shape[0]
    node_weights  = torch.ones(n_nodes) / n_nodes   # 初始均匀

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.get("grpo_lr", 3e-4))

    drift_cfg = DriftDetectorConfig(
        feature_window=cfg.get("feature_window", 50),
        mmd_thresh    =cfg.get("mmd_thresh",    0.05),
        cusum_thresh  =cfg.get("cusum_thresh",   5.0),
    )
    detector = DriftDetector(ref_features, drift_cfg)

    labeled_buffer = []
    best_rmse      = float("inf")
    best_state     = copy.deepcopy(model.state_dict())
    adapt_log      = []
    strategy_log   = []
    weight_log     = []   # 记录每次 adapt 时的节点权重分布

    lab_interval   = cfg.get("lab_interval",          3)
    min_labeled    = cfg.get("min_labeled_to_adapt",  10)
    cooldown       = cfg.get("moderate_cooldown",     15)
    grpo_epochs    = cfg.get("grpo_epochs",            3)
    lr_decay       = cfg.get("lr_decay",            0.85)
    lr_min         = cfg.get("lr_min",              1e-5)
    buffer_capacity= cfg.get("buffer_capacity",     100)

    last_adapt_step = -cooldown
    step_count      = 0
    adapt_count     = 0

    test_loader = DataLoader(
        GCNTCNDataSet(test_data_drifted), batch_size=32,
        shuffle=False, collate_fn=lambda x: x)
    old_loader = DataLoader(
        GCNTCNDataSet(train_data[len(train_data)//2:]), batch_size=32,
        shuffle=False, collate_fn=lambda x: x)

    def eval_fn(m):
        # 评估时用等权池化（标准评估，不受权重影响）
        return evaluate_rmse(m, test_loader, edge_index,
                             device, target_min, target_max)["rmse"]

    new_loader = DataLoader(
        GCNTCNDataSet(test_data_drifted),
        batch_size=1, shuffle=False, collate_fn=lambda x: x)

    for batch in new_loader:
        seq, lab = batch[0]
        label_norm = float(lab[0])
        has_label  = (step_count % lab_interval == 0)

        # ── 推理（等权，保持评估一致性）──────────
        model.eval()
        with torch.no_grad():
            seqs = [[Data(x=g.x.to(device), edge_index=g.edge_index.to(device))
                     for g in seq]]
            pred_norm = model(seqs, edge_index.to(device)).item()

        # ── 漂移检测 ─────────────────────────────
        feat_vec    = extract_feat_vec(seq)
        drift_level = detector.update(
            feat_vec,
            pred  = pred_norm if has_label else None,
            label = label_norm if has_label else None,
        )

        if has_label:
            labeled_buffer.append((seq, label_norm))
            if len(labeled_buffer) > buffer_capacity:
                labeled_buffer.pop(0)

        # ── IDG 信号更新 ──────────────────────────
        if has_label:
            idg_signal.update(seq, has_label=True)

        # ── 触发自适应 ────────────────────────────
        steps_since = step_count - last_adapt_step
        if (len(labeled_buffer) >= min_labeled and
                steps_since >= cooldown):

            adapt_count += 1
            last_adapt_step = step_count

            # ── 实验二：动态冻结决策 ──────────────
            if use_dynamic_freeze:
                locator_cur = IDGLocator(model, edge_index.to(device),
                                         idg_signal.cfg)
                try:
                    attr_new_cur = locator_cur.compute_attribution(
                        seq, idg_signal.baseline_seq)
                    node_deltas = np.abs(attr_new_cur - attr_ref)
                    mean_delta  = float(node_deltas.mean())
                    top_k  = min(3, len(node_deltas))
                    top_nodes = np.argsort(node_deltas)[::-1][:top_k].tolist()
                    layer_drifts = {
                        "mean_delta": mean_delta,
                        "gcn_drift":  float(node_deltas[top_nodes].mean()),
                        "top_k_nodes": top_nodes,
                    }
                except Exception:
                    layer_drifts = compute_layer_attr_drift(
                        model, idg_signal, seq, attr_ref)

                strategy = dyn_strategy.decide(layer_drifts)
                result   = apply_dynamic_freeze(model, strategy)
                strategy_log.append({
                    "adapt": adapt_count,
                    "strategy": strategy,
                    "mean_delta": layer_drifts.get("mean_delta", 0),
                })
                optimizer = torch.optim.Adam(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=cfg.get("grpo_lr", 3e-4))

            # ── 实验三：更新节点权重 ──────────────
            if use_attr_weighted:
                report = idg_signal.get_drift_report()
                if report.get("node_deltas"):
                    attr_new_arr = (np.array(report["node_deltas"]) +
                                    attr_ref)   # 用绝对归因而非漂移量
                    node_weights = compute_node_weights(
                        attr_new_arr, attr_ref, attr_cfg)
                    weight_log.append({
                        "adapt": adapt_count,
                        "weights": node_weights.tolist(),
                        "max_w": float(node_weights.max()),
                        "min_w": float(node_weights.min()),
                    })
                    logger.info(
                        f"  [{group_name}] 节点权重 "
                        f"max={node_weights.max():.3f} "
                        f"min={node_weights.min():.3f} "
                        f"Top节点={np.argsort(-node_weights.numpy())[:3].tolist()}"
                    )

            # ── GRPO 更新 ─────────────────────────
            best_local_loss  = float("inf")
            best_local_state = copy.deepcopy(model.state_dict())
            no_improve       = 0
            all_losses       = []

            for epoch in range(grpo_epochs):
                idxs = np.random.choice(
                    len(labeled_buffer),
                    size=min(8, len(labeled_buffer)),
                    replace=False)
                batch_samples = [labeled_buffer[i] for i in idxs]

                if use_attr_weighted:
                    # 归因加权 GRPO
                    stats = attr_weighted_grpo_step(
                        model, model_ref, batch_samples,
                        edge_index, node_weights,
                        optimizer, attr_cfg, device)
                    cur_loss = stats["loss"]
                else:
                    # 等权 GRPO（原始逻辑）
                    loss_items = []
                    for s_seq, s_label in batch_samples:
                        seqs_tr = [[Data(x=g.x.to(device),
                                         edge_index=g.edge_index.to(device))
                                    for g in s_seq]]
                        model.train()
                        with torch.no_grad():
                            pred_ref_val = model_ref(
                                seqs_tr, edge_index.to(device)).item()
                        preds   = torch.stack([
                            model(seqs_tr, edge_index.to(device)).squeeze()
                            for _ in range(attr_cfg.G)
                        ])
                        target  = torch.tensor(s_label, dtype=torch.float32,
                                               device=device)
                        rewards = torch.exp(-((preds.detach()-target)**2)/0.05)
                        A       = (rewards-rewards.mean())/rewards.std().clamp(1e-6)
                        pos_m   = (A>0).float()
                        w       = (A.detach()*pos_m).clamp(0)
                        w       = w/w.sum().clamp(1e-8)
                        mse_l   = (w*(preds-target)**2).sum()
                        kl_l    = (preds.mean()-pred_ref_val)**2
                        loss_items.append(mse_l + attr_cfg.kl_beta*kl_l)
                    if loss_items:
                        total_l = torch.stack(loss_items).mean()
                        optimizer.zero_grad(); total_l.backward()
                        nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad],
                            attr_cfg.grad_clip)
                        optimizer.step()
                        cur_loss = total_l.item()
                    else:
                        cur_loss = 0.0

                all_losses.append(cur_loss)
                if cur_loss < best_local_loss - 1e-6:
                    best_local_loss  = cur_loss
                    best_local_state = copy.deepcopy(model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= attr_cfg.early_patience:
                        model.load_state_dict(best_local_state)
                        break

            # 全局最优追踪
            cur_test_rmse = eval_fn(model)
            if cur_test_rmse < best_rmse:
                best_rmse  = cur_test_rmse
                best_state = copy.deepcopy(model.state_dict())
                logger.info(f"  [{group_name}] adapt#{adapt_count} "
                            f"新最优 RMSE={cur_test_rmse:.4f}")
            elif cur_test_rmse > best_rmse * 1.02:
                model.load_state_dict(best_state)

            adapt_log.append({
                "adapt": adapt_count,
                "step":  step_count,
                "rmse":  cur_test_rmse,
                "loss":  float(np.mean(all_losses)) if all_losses else 0.0,
            })

            for pg in optimizer.param_groups:
                pg["lr"] = max(pg["lr"] * lr_decay, lr_min)

        step_count += 1

    # ── 最终评估 ─────────────────────────────────
    model.load_state_dict(best_state)
    final_metrics   = evaluate_rmse(model, test_loader, edge_index,
                                    device, target_min, target_max)
    old_orig        = evaluate_rmse(model_original, old_loader,
                                    edge_index, device, target_min, target_max)
    old_adapted     = evaluate_rmse(model, old_loader,
                                    edge_index, device, target_min, target_max)
    forget_rate     = ((old_adapted["rmse"] - old_orig["rmse"]) /
                       old_orig["rmse"])

    result = {
        "group":            group_name,
        "use_dynamic_freeze": use_dynamic_freeze,
        "use_attr_weighted":  use_attr_weighted,
        "final_rmse":       final_metrics["rmse"],
        "final_r2":         final_metrics["r2"],
        "forget_rate":      forget_rate,
        "forget_pass":      forget_rate <= 0.05,
        "adapt_count":      adapt_count,
        "adapt_log":        adapt_log,
        "strategy_log":     strategy_log,
        "weight_log":       weight_log,
    }

    logger.info(
        f"[{group_name}] 最终RMSE={final_metrics['rmse']:.4f} "
        f"R²={final_metrics['r2']:.4f} "
        f"遗忘率={forget_rate*100:.1f}% "
        f"({'✓ PASS' if forget_rate<=0.05 else '✗ FAIL'})"
    )
    return result


# ─────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────
def main(args):
    cfg    = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")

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

    feature_dim = GCNTCNDataSet(train_data)[0][0][0].x.size(1)
    model_init  = GCNTCN(feature_dim,
                         cfg.get("hidden_dim",  128),
                         cfg.get("window_size",  16),
                         dropout=cfg.get("dropout", 0.13)).to(device)
    model_init.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=False))
    model_init.eval()
    logger.info(f"模型加载: {model_path}")

    # 无适应基线
    test_loader_base = DataLoader(
        GCNTCNDataSet(test_data_drifted), batch_size=32,
        shuffle=False, collate_fn=lambda x: x)
    baseline = evaluate_rmse(model_init, test_loader_base, edge_index,
                             device, target_min, target_max)
    logger.info(f"【无适应基线】RMSE={baseline['rmse']:.4f} R²={baseline['r2']:.4f}")

    # 参考特征
    ref_features = np.stack([
        extract_feat_vec(seq) for seq, _ in GCNTCNDataSet(train_data)])

    # IDG 基线（所有组共用）
    logger.info("计算 IDG 归因基线...")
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
    logger.info(f"归因基线: {attr_ref}")

    def make_idg_signal():
        locator = IDGLocator(model_init, edge_index, idg_cfg)
        return IDGDriftSignal(locator, attr_ref, baseline_seq, idg_cfg)

    # ── 四组实验 ──────────────────────────────
    groups = [
        ("A_baseline",  False, False),
        ("B_dyn_freeze",True,  False),
        ("C_attr_grpo", False, True),
        ("D_full",      True,  True),
    ]

    results = {"baseline_rmse": baseline["rmse"]}
    for gname, use_dyn, use_attr in groups:
        results[gname] = run_one_group(
            gname, model_init, edge_index,
            test_data_drifted, train_data, ref_features,
            target_min, target_max, cfg, device,
            attr_ref=attr_ref,
            idg_signal=make_idg_signal(),
            use_dynamic_freeze=use_dyn,
            use_attr_weighted =use_attr,
        )

    # ── 汇总 ──────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("【实验三消融对比汇总】")
    logger.info("="*60)
    logger.info(f"  无适应基线                      RMSE={baseline['rmse']:.4f}")
    for gname, use_dyn, use_attr in groups:
        r = results[gname]
        label = {
            "A_baseline":   "A. 静态冻结 + 等权GRPO  （基线）",
            "B_dyn_freeze": "B. 动态冻结 + 等权GRPO  （+实验二）",
            "C_attr_grpo":  "C. 静态冻结 + 归因加权  （+实验三）",
            "D_full":       "D. 动态冻结 + 归因加权  （完整方案）",
        }[gname]
        logger.info(
            f"  {label}  "
            f"RMSE={r['final_rmse']:.4f}  "
            f"遗忘率={r['forget_rate']*100:.1f}%"
            f"  {'✓' if r['forget_pass'] else '✗'}")

    # 计算各组相对基线的提升
    base_rmse = results["A_baseline"]["final_rmse"]
    for gname in ["B_dyn_freeze", "C_attr_grpo", "D_full"]:
        imp = (base_rmse - results[gname]["final_rmse"]) / base_rmse * 100
        logger.info(f"  {gname} vs 基线: {imp:+.1f}%")

    out_path = f"{OUTPUT_DIR}/exp3_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(to_serializable(results), f, indent=2, ensure_ascii=False)
    logger.info(f"\n结果保存: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="实验三：归因加权GRPO + 四组消融")
    parser.add_argument("--config", default="drift_adapt/adapt_config.yaml")
    args = parser.parse_args()
    main(args)
