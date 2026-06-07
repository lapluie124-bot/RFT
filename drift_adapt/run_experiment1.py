"""
run_experiment1.py
------------------
实验一：IDG 归因驱动漂移定位

在 run_adapt.py 的基础上新增：
  1. 离线阶段：compute_node_attr_ref()  计算旧工况节点归因基线
  2. 在线阶段：IDGDriftSignal.update()  实时计算归因漂移，输出 T1_IDG 信号
  3. 评估阶段：对比 T1_IDG 与 T1/T2/T3 三路信号的一致性

新增输出指标：
  - 每个节点的归因漂移量热图（保存到 exp1_output/）
  - T1_IDG 信号与其他信号的触发一致性矩阵
  - Top-K 漂移节点列表（用于验证：漂移注入后哪些节点应该排名靠前）
  - IDG 计算耗时统计（衡量在线场景的可行性）

运行：
    python run_experiment1.py --config drift_adapt/adapt_config.yaml
"""

import os
import sys
import time
import json
import yaml
import logging
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Data

# 把当前文件目录（drift_adapt/）和上级目录（gcntcn.py 所在位置）都加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gcntcn import GCNTCN, GCNTCNDataSet, KERNEL_SIZE
from drift.detector        import DriftDetector, DriftDetectorConfig, DriftLevel
from drift.idg_locator     import (IDGLocator, IDGDriftSignal,
                                   IDGLocatorConfig, compute_node_attr_ref)
from reward.verifiable_reward import VerifiableReward, RewardConfig
from trainer.drift_adapt_trainer import DriftAdaptTrainer, AdaptTrainerConfig
from utils.evaluate        import evaluate_rmse, DriftEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("exp1")

OUTPUT_DIR = "exp1_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 辅助函数（与 run_adapt.py 保持一致）
# ─────────────────────────────────────────────
def extract_feat_vec(sequence: list) -> np.ndarray:
    last_graph = sequence[-1]
    x = last_graph.x
    if x.dim() == 1:
        x = x.unsqueeze(0)
    return x.cpu().numpy().mean(axis=0).astype(np.float32)


def inject_drift(data_list: list, shift: float = 0.15,
                 noise_std: float = 0.05, seed: int = 42) -> list:
    rng = np.random.default_rng(seed)
    drifted = []
    for sequence, label in data_list:
        new_seq = []
        for graph in sequence:
            x_orig = graph.x.clone()
            noise  = torch.tensor(
                rng.normal(0, noise_std, x_orig.shape), dtype=torch.float32)
            x_new  = x_orig + shift + noise
            new_seq.append(Data(x=x_new, edge_index=graph.edge_index))
        drifted.append((new_seq, label))
    return drifted


def load_adapt_config(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ─────────────────────────────────────────────
# 实验一主函数
# ─────────────────────────────────────────────
def main(args):
    cfg = load_adapt_config(args.config)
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

    # ── 注入漂移 ──────────────────────────────
    drift_shift     = cfg.get("drift_shift",     0.15)
    drift_noise_std = cfg.get("drift_noise_std", 0.05)
    logger.info(f"注入漂移: shift={drift_shift}, noise_std={drift_noise_std}")
    test_data_drifted = inject_drift(test_data, drift_shift, drift_noise_std)

    # ── 加载模型 ──────────────────────────────
    feature_dim = GCNTCNDataSet(train_data)[0][0][0].x.size(1)
    hidden_dim  = cfg.get("hidden_dim",  128)
    window_size = cfg.get("window_size",  16)
    dropout     = cfg.get("dropout",    0.13)
    batch_size  = cfg.get("batch_size",  32)

    model = GCNTCN(feature_dim, hidden_dim, window_size, dropout=dropout).to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=False))
    model.eval()
    logger.info(f"模型加载完毕: {model_path}")

    # ── IDG 配置 ──────────────────────────────
    idg_cfg = IDGLocatorConfig(
        n_prechar          = cfg.get("idg_n_prechar",          20),
        n_total            = cfg.get("idg_n_total",            50),
        attr_drift_thresh  = cfg.get("idg_attr_drift_thresh", 0.15),
        top_k_nodes        = cfg.get("idg_top_k_nodes",          3),
        drift_ratio_thresh = cfg.get("idg_drift_ratio_thresh", 0.3),
        update_every       = cfg.get("idg_update_every",         5),
        history_len        = cfg.get("idg_history_len",         10),
    )

    # ══════════════════════════════════════════
    # 离线阶段：计算旧工况归因基线
    # ══════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("【离线阶段】计算旧工况 IDG 归因基线")
    logger.info("=" * 60)

    train_dataset = GCNTCNDataSet(train_data)
    n_ref_samples = cfg.get("idg_ref_samples", 80)

    t0 = time.time()
    attr_ref, baseline_seq = compute_node_attr_ref(
        model       = model,
        edge_index  = edge_index,
        train_dataset = train_dataset,
        n_samples   = n_ref_samples,
        cfg         = idg_cfg,
    )
    offline_time = time.time() - t0
    logger.info(f"离线归因基线计算耗时: {offline_time:.1f}s "
                f"（{n_ref_samples} 个样本，每样本 {offline_time/n_ref_samples:.2f}s）")

    # 保存旧工况归因基线
    np.save(f"{OUTPUT_DIR}/attr_ref.npy", attr_ref)
    logger.info(f"旧工况归因基线已保存: {OUTPUT_DIR}/attr_ref.npy")
    logger.info(f"节点归因基线: {attr_ref}")

    # ══════════════════════════════════════════
    # 在线阶段：T1_IDG 实时漂移检测
    # ══════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("【在线阶段】T1_IDG 实时漂移检测 + 信号一致性记录")
    logger.info("=" * 60)

    locator   = IDGLocator(model, edge_index, idg_cfg)
    idg_signal = IDGDriftSignal(locator, attr_ref, baseline_seq, idg_cfg)

    # 同时运行原有的 T1/T2/T3 漂移检测器作为对照
    ref_features = np.stack([
        extract_feat_vec(seq)
        for seq, _ in GCNTCNDataSet(train_data)
    ])
    drift_cfg = DriftDetectorConfig(
        feature_window  = cfg.get("feature_window",  50),
        stat_z_thresh   = cfg.get("stat_z_thresh",  3.0),
        mmd_window      = cfg.get("mmd_window",      80),
        mmd_thresh      = cfg.get("mmd_thresh",    0.05),
        residual_window = cfg.get("residual_window", 30),
        cusum_thresh    = cfg.get("cusum_thresh",   5.0),
        cusum_slack     = cfg.get("cusum_slack",    0.5),
    )
    detector = DriftDetector(ref_features, drift_cfg)

    # 记录各信号触发情况
    signal_log = []     # 每步的信号记录
    attr_history = []   # 每次 IDG 更新时的节点归因快照
    timing_log   = []   # IDG 计算耗时

    lab_interval = cfg.get("lab_interval", 3)

    new_loader = DataLoader(
        GCNTCNDataSet(test_data_drifted),
        batch_size=1, shuffle=False, collate_fn=lambda x: x
    )

    for step, batch in enumerate(new_loader):
        seq, lab = batch[0]
        label_norm  = float(lab[0])
        feat_vec    = extract_feat_vec(seq)
        has_label   = (step % lab_interval == 0)

        # 原始模型推理
        with torch.no_grad():
            seqs_fwd = [[Data(x=g.x.to(device), edge_index=g.edge_index.to(device))
                         for g in seq]]
            pred_norm = model(seqs_fwd, edge_index.to(device)).item()

        # T1/T2/T3 信号（原有系统）
        drift_level = detector.update(
            feat_vec,
            pred  = pred_norm if has_label else None,
            label = label_norm if has_label else None,
        )
        t1_triggered = any("T1_feat" in r["signals"]
                           for r in detector.history[-1:])
        t2_triggered = any("T2_mmd"  in r["signals"]
                           for r in detector.history[-1:])
        t3_triggered = (has_label and
                        any("T3_cusum" in r["signals"]
                            for r in detector.history[-1:]))

        # T1_IDG 信号（实验一新增）
        t_idg_start = time.time()
        idg_triggered, drift_nodes, node_deltas = idg_signal.update(
            seq, has_label=has_label)
        t_idg_elapsed = time.time() - t_idg_start

        if t_idg_elapsed > 0.01:   # 只记录实际触发了计算的步骤
            timing_log.append(t_idg_elapsed)

        # 记录归因快照（每次 IDG 实际更新时）
        if has_label and (idg_signal._labeled_count % idg_cfg.update_every == 0):
            attr_history.append({
                "step":        step,
                "node_deltas": node_deltas.tolist(),
                "drift_nodes": drift_nodes,
                "triggered":   idg_triggered,
            })

        # 汇总当前步的所有信号
        record = {
            "step":          step,
            "has_label":     has_label,
            "drift_level":   drift_level.name,
            "T1_feat":       t1_triggered,
            "T2_mmd":        t2_triggered,
            "T3_cusum":      t3_triggered,
            "T1_IDG":        idg_triggered,
            "idg_top_nodes": drift_nodes,
            "idg_max_delta": float(node_deltas.max()) if len(node_deltas) else 0.0,
        }
        signal_log.append(record)

        if step % 20 == 0:
            logger.info(
                f"Step {step:3d} | drift={drift_level.name:8s} | "
                f"T1={int(t1_triggered)} T2={int(t2_triggered)} "
                f"T3={int(t3_triggered)} IDG={int(idg_triggered)} | "
                f"IDG_max_delta={node_deltas.max():.3f}"
                if len(node_deltas) else
                f"Step {step:3d} | drift={drift_level.name:8s} | "
                f"T1={int(t1_triggered)} T2={int(t2_triggered)} T3={int(t3_triggered)}"
            )

    # ══════════════════════════════════════════
    # 评估阶段：信号一致性分析
    # ══════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("【评估阶段】信号一致性分析")
    logger.info("=" * 60)

    # 只在有标签步骤做一致性分析（T3 只在有标签时有效）
    labeled_logs = [r for r in signal_log if r["has_label"]]
    n = len(labeled_logs)

    if n > 0:
        # 各信号触发率
        rates = {sig: sum(r[sig] for r in labeled_logs) / n
                 for sig in ["T1_feat", "T2_mmd", "T3_cusum", "T1_IDG"]}

        # 信号两两一致性（触发状态相同的比例）
        signals = ["T1_feat", "T2_mmd", "T3_cusum", "T1_IDG"]
        consistency = {}
        for i, s1 in enumerate(signals):
            for s2 in signals[i+1:]:
                agree = sum(r[s1] == r[s2] for r in labeled_logs) / n
                consistency[f"{s1}_vs_{s2}"] = agree

        # IDG 特有价值：IDG 触发而其他信号均未触发的比例（独特检测）
        idg_unique = sum(
            r["T1_IDG"] and not r["T1_feat"] and not r["T2_mmd"] and not r["T3_cusum"]
            for r in labeled_logs
        ) / n

        # IDG 漏报：其他三路都触发但 IDG 未触发
        idg_miss = sum(
            not r["T1_IDG"] and r["T1_feat"] and r["T2_mmd"] and r["T3_cusum"]
            for r in labeled_logs
        ) / n

        logger.info(f"有标签步骤数: {n}")
        logger.info(f"各信号触发率: {rates}")
        logger.info(f"信号两两一致性: {consistency}")
        logger.info(f"IDG 独特检测率（其他信号未触发）: {idg_unique:.3f}")
        logger.info(f"IDG 漏报率（其他三路均触发）: {idg_miss:.3f}")

        # IDG 的漂移节点定位分析
        # 由于使用 inject_drift(shift=0.15)，所有节点均被注入漂移
        # 检查 IDG Top-K 节点是否稳定（多次触发时排名是否一致）
        triggered_logs = [r for r in labeled_logs if r["T1_IDG"]]
        if triggered_logs:
            all_drift_nodes = [r["idg_top_nodes"] for r in triggered_logs]
            node_freq = {}
            for nodes in all_drift_nodes:
                for n_id in nodes:
                    node_freq[n_id] = node_freq.get(n_id, 0) + 1
            sorted_nodes = sorted(node_freq.items(), key=lambda x: -x[1])
            logger.info(f"IDG 触发次数: {len(triggered_logs)}")
            logger.info(f"漂移节点出现频次排名: {sorted_nodes}")
    else:
        rates = consistency = {}
        idg_unique = idg_miss = 0.0

    # IDG 计算耗时统计
    if timing_log:
        logger.info(f"IDG 计算耗时: 均值={np.mean(timing_log):.3f}s, "
                    f"最大={np.max(timing_log):.3f}s, "
                    f"总计={sum(timing_log):.1f}s")
    else:
        logger.info("IDG 计算未在本次循环中被触发")

    # ══════════════════════════════════════════
    # 保存实验结果
    # ══════════════════════════════════════════
    results = {
        "experiment":       "exp1_idg_drift_localization",
        "config": {
            "drift_shift":     drift_shift,
            "drift_noise_std": drift_noise_std,
            "idg_n_prechar":   idg_cfg.n_prechar,
            "idg_n_total":     idg_cfg.n_total,
            "idg_update_every":idg_cfg.update_every,
            "n_ref_samples":   n_ref_samples,
        },
        "offline": {
            "attr_ref":      attr_ref.tolist(),
            "compute_time_s": offline_time,
            "per_sample_s":   offline_time / n_ref_samples,
        },
        "online": {
            "total_steps":   len(signal_log),
            "labeled_steps": n,
            "signal_rates":  rates,
            "consistency":   consistency,
            "idg_unique_rate": idg_unique,
            "idg_miss_rate":   idg_miss,
        },
        "timing": {
            "mean_s":  float(np.mean(timing_log)) if timing_log else 0,
            "max_s":   float(np.max(timing_log))  if timing_log else 0,
            "total_s": float(sum(timing_log))     if timing_log else 0,
            "n_calls": len(timing_log),
        },
        "attr_history": attr_history,
        "signal_log":   signal_log,
    }

    def _to_serializable(obj):
        """递归把 numpy 标量转为 Python 原生类型，避免 JSON 序列化报错"""
        import numpy as np
        if isinstance(obj, dict):
            return {k: _to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_serializable(v) for v in obj]
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    out_path = f"{OUTPUT_DIR}/exp1_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_to_serializable(results), f, indent=2, ensure_ascii=False)
    logger.info(f"实验结果已保存: {out_path}")

    # 打印最终摘要
    logger.info("=" * 60)
    logger.info("【实验一摘要】")
    logger.info(f"  离线归因基线耗时: {offline_time:.1f}s ({n_ref_samples} 样本)")
    logger.info(f"  在线 IDG 单次耗时: "
                f"{np.mean(timing_log):.3f}s" if timing_log else "  在线 IDG 未触发")
    logger.info(f"  T1_IDG 触发率: {rates.get('T1_IDG', 0):.3f}")
    logger.info(f"  T2_mmd  触发率: {rates.get('T2_mmd', 0):.3f}")
    logger.info(f"  T3_cusum触发率: {rates.get('T3_cusum', 0):.3f}")
    logger.info(f"  IDG 与 T2 一致性: "
                f"{consistency.get('T2_mmd_vs_T1_IDG', 0):.3f}")
    logger.info(f"  IDG 独特检测率: {idg_unique:.3f}")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="实验一：IDG 归因驱动漂移定位")
    parser.add_argument("--config", default="drift_adapt/adapt_config.yaml")
    args = parser.parse_args()
    main(args)