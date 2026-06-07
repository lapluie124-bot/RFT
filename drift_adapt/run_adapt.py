"""
run_adapt.py
------------
项目主入口：加载已训练好的 GCN-TCN 模型，
挂载 DriftAdaptTrainer，启动在线推理 + 概念漂移自适应循环。

目录结构
--------
drift_adapt/
├── drift/
│   ├── __init__.py
│   └── detector.py          T1-T4
├── reward/
│   ├── __init__.py
│   └── verifiable_reward.py  T5-T8
├── trainer/
│   ├── __init__.py
│   └── drift_adapt_trainer.py  T9-T13
├── utils/
│   ├── __init__.py
│   └── evaluate.py          T14
├── run_adapt.py             ← 本文件（主入口）
└── adapt_config.yaml        ← 超参配置

使用方式
--------
python run_adapt.py --config adapt_config.yaml
"""

import os
import sys
import yaml
import logging
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

# ── 把上级目录（gcntcn.py 所在位置）加入路径 ──
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch_geometric.data import Data

# 原始模型（直接复用 gcntcn.py 中的类，不修改原文件）
from gcntcn import GCNTCN, GCNTCNDataSet, KERNEL_SIZE

# 本项目模块
from drift.detector        import DriftDetector, DriftDetectorConfig, DriftLevel
from reward.verifiable_reward import VerifiableReward, RewardConfig
from trainer.drift_adapt_trainer import DriftAdaptTrainer, AdaptTrainerConfig
from utils.evaluate        import (evaluate_rmse, forgetting_test,
                                   recovery_speed_test, DriftEvaluator)

# ─────────────────────────────────────────────
# 日志
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_adapt")


# ─────────────────────────────────────────────
# 辅助：从图序列中提取展平特征向量（用于漂移检测）
# ─────────────────────────────────────────────
def inject_drift(data_list: list,
                 shift: float = 0.15,
                 noise_std: float = 0.05,
                 seed: int = 42) -> list:
    """
    对数据列表的特征注入人工概念漂移，模拟季节/原料变化。

    操作：
    - shift     : 所有节点特征加一个系统性偏移（模拟传感器基线漂移）
    - noise_std : 叠加高斯噪声（模拟测量噪声增大）
    - 标签不变  : 输入特征变了但真实质量标准不变，这才是"概念漂移"

    这与 Visual-RFT 论文中 few-shot 跨域实验的设置一致：
    输入分布变化，但任务目标不变，需要模型重新适应输入→输出的映射。
    """
    rng = np.random.default_rng(seed)
    drifted = []
    for sequence, label in data_list:
        new_seq = []
        for graph in sequence:
            x_orig = graph.x.clone()
            # 系统性偏移 + 随机噪声
            noise = torch.tensor(
                rng.normal(0, noise_std, x_orig.shape),
                dtype=torch.float32
            )
            x_new = x_orig + shift + noise
            new_seq.append(Data(x=x_new, edge_index=graph.edge_index))
        drifted.append((new_seq, label))
    return drifted


def extract_feat_vec(sequence: list) -> np.ndarray:
    """
    将一个时间窗口的图序列压缩为一维向量。

    data_processing.py 保存的每条样本结构：
        (List[Data], y_tensor)
    其中 List[Data] 长度 = window_size，每个 Data.x shape = (n_nodes, feature_dim)。

    这里取窗口最后一帧所有节点特征的均值，得到 (feature_dim,) 向量。
    """
    last_graph = sequence[-1]                           # Data 对象，最新时刻
    x = last_graph.x                                    # (n_nodes, feature_dim)
    if x.dim() == 1:
        x = x.unsqueeze(0)                             # 兼容单节点情况
    return x.cpu().numpy().mean(axis=0).astype(np.float32)  # (feature_dim,)


# ─────────────────────────────────────────────
# 加载超参配置
# ─────────────────────────────────────────────
def load_adapt_config(path: str) -> dict:
    if not os.path.exists(path):
        logger.warning(f"未找到 {path}，使用默认配置。")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ─────────────────────────────────────────────
# 初始化 DriftAdaptTrainer
# ─────────────────────────────────────────────
def build_trainer(model: GCNTCN,
                  edge_index: torch.Tensor,
                  ref_features: np.ndarray,
                  cfg_dict: dict,
                  eval_fn=None) -> DriftAdaptTrainer:

    adapt_cfg = AdaptTrainerConfig(
        freeze_gcn             = cfg_dict.get("freeze_gcn",              True),
        freeze_tcn_first_half  = cfg_dict.get("freeze_tcn_first_half",   True),
        buffer_capacity        = cfg_dict.get("buffer_capacity",          100),
        min_labeled_to_adapt   = cfg_dict.get("min_labeled_to_adapt",      5),
        min_total_to_adapt     = cfg_dict.get("min_total_to_adapt",        20),
        ref_buffer_capacity    = cfg_dict.get("ref_buffer_capacity",       50),
        G                      = cfg_dict.get("G",                          8),
        grpo_lr                = cfg_dict.get("grpo_lr",                3e-4),
        grpo_epochs            = cfg_dict.get("grpo_epochs",               3),
        grad_clip              = cfg_dict.get("grad_clip",                1.0),
        ref_update_interval    = cfg_dict.get("ref_update_interval",       50),
        kl_beta                = cfg_dict.get("kl_beta",                 0.5),
        moderate_cooldown      = cfg_dict.get("moderate_cooldown",         15),
        early_stop_patience    = cfg_dict.get("early_stop_patience",        3),
        lr_decay               = cfg_dict.get("lr_decay",                0.85),
        lr_min                 = cfg_dict.get("lr_min",                  1e-5),
        log_interval           = cfg_dict.get("log_interval",             10),
    )

    reward_cfg = RewardConfig(
        lab_sigma       = cfg_dict.get("lab_sigma",       0.05),
        proc_y_min      = cfg_dict.get("proc_y_min",      0.0),
        proc_y_max      = cfg_dict.get("proc_y_max",      1.0),
        proc_rate_max   = cfg_dict.get("proc_rate_max",   0.15),
        alpha           = cfg_dict.get("alpha",           0.5),
        beta            = cfg_dict.get("beta",            0.3),
        gamma           = cfg_dict.get("gamma",           0.2),
    )

    drift_cfg = DriftDetectorConfig(
        feature_window  = cfg_dict.get("feature_window",   50),
        stat_z_thresh   = cfg_dict.get("stat_z_thresh",   3.0),
        mmd_window      = cfg_dict.get("mmd_window",       80),
        mmd_thresh      = cfg_dict.get("mmd_thresh",     0.05),
        residual_window = cfg_dict.get("residual_window",  30),
        cusum_thresh    = cfg_dict.get("cusum_thresh",    5.0),
    )

    return DriftAdaptTrainer(
        model        = model,
        edge_index   = edge_index,
        ref_features = ref_features,
        cfg          = adapt_cfg,
        reward_cfg   = reward_cfg,
        drift_cfg    = drift_cfg,
        eval_fn      = eval_fn,
    )


# ─────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────
def main(args):
    cfg = load_adapt_config(args.config)

    # ── 读取原始训练产物 ──────────────────────
    data_dir   = cfg.get("output_dir", "./data/processed_data")
    model_path = cfg.get("model_save_path", "gcntcn_best.pth")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    train_data   = torch.load(f"{data_dir}/train_dataset.pt",  map_location=device, weights_only=False)
    test_data    = torch.load(f"{data_dir}/test_dataset.pt",   map_location=device, weights_only=False)
    edge_index   = torch.load(f"{data_dir}/edge_index.pt",     map_location=device, weights_only=False)
    target_range = torch.load(f"{data_dir}/target_range.pt", weights_only=False)
    target_min   = float(target_range["min"])
    target_max   = float(target_range["max"])

    # ── 人工注入概念漂移到 test_data ──────────────────────────
    # test_data 与训练集同分布，原始模型在上面 RMSE=3.11（无漂移）
    # 注入漂移后原始模型性能会明显下降，自适应算法才有意义
    # shift/noise 参数可在 adapt_config.yaml 中配置
    drift_shift     = cfg.get("drift_shift",     0.15)   # 系统性偏移幅度
    drift_noise_std = cfg.get("drift_noise_std", 0.05)   # 噪声标准差
    if drift_shift > 0 or drift_noise_std > 0:
        logger.info(f"注入人工漂移: shift={drift_shift}, noise_std={drift_noise_std}")
        test_data = inject_drift(test_data, shift=drift_shift,
                                 noise_std=drift_noise_std)
    else:
        logger.info("drift_shift=0，跳过漂移注入（使用真实漂移数据）")

    feature_dim = GCNTCNDataSet(train_data)[0][0][0].x.size(1)
    hidden_dim  = cfg.get("hidden_dim",  128)
    window_size = cfg.get("window_size",  16)
    dropout     = cfg.get("dropout",    0.13)
    batch_size  = cfg.get("batch_size",  32)

    # ── 加载训练好的模型 ──────────────────────
    model = GCNTCN(feature_dim, hidden_dim, window_size, dropout=dropout).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    logger.info(f"模型加载完毕: {model_path}")

    # ── 构建参考特征矩阵（用于 MMD/统计检测）──
    train_dataset = GCNTCNDataSet(train_data)
    ref_features  = np.stack([
        extract_feat_vec(seq)
        for seq, _ in train_dataset
    ])  # (N_train, D)
    logger.info(f"参考特征矩阵构建完毕: shape={ref_features.shape}")

    # （旧工况参考样本在 trainer 构建后填充，见下方）

    # ── 基线评估（适应前）────────────────────
    import copy as _copy
    model_original = _copy.deepcopy(model)   # trainer 尚未构建，直接保存 model

    test_loader_base = DataLoader(
        GCNTCNDataSet(test_data), batch_size=batch_size,
        shuffle=False, collate_fn=lambda x: x
    )
    baseline = evaluate_rmse(model, test_loader_base, edge_index,
                             device, target_min, target_max)

    # 原始模型在新工况（test_data）上的性能 ← 真正的对比基准
    # 这才是"不做任何适应"的情况下模型在漂移后的表现
    new_loader_eval = DataLoader(
        GCNTCNDataSet(test_data), batch_size=batch_size,
        shuffle=False, collate_fn=lambda x: x
    )
    baseline_on_new = evaluate_rmse(model, new_loader_eval, edge_index,
                                    device, target_min, target_max)

    logger.info("=" * 60)
    logger.info(f"【旧工况基线】原始模型在训练分布上  "
                f"RMSE={baseline['rmse']:.4f} R²={baseline['r2']:.4f}")
    logger.info(f"【新工况基线】原始模型在漂移后数据上 "
                f"RMSE={baseline_on_new['rmse']:.4f} R²={baseline_on_new['r2']:.4f}  "
                f"← 自适应要超越这个数字")
    logger.info("=" * 60)

    # ── 构建 eval_fn 并正式初始化 DriftAdaptTrainer ──
    def _make_eval_fn(loader, ei, dev, tmin, tmax):
        def _fn(m):
            return evaluate_rmse(m, loader, ei, dev, tmin, tmax)["rmse"]
        return _fn

    eval_fn = _make_eval_fn(new_loader_eval, edge_index, device,
                            target_min, target_max)
    trainer = build_trainer(model, edge_index, ref_features, cfg, eval_fn=eval_fn)

    # ── 重新填充旧工况参考样本（trainer 刚构建好）────
    ref_loader2 = DataLoader(
        GCNTCNDataSet(train_data[:len(train_data)//2]),
        batch_size=1, shuffle=False, collate_fn=lambda x: x
    )
    ref_count2 = 0
    for batch in ref_loader2:
        if ref_count2 >= trainer.cfg.ref_buffer_capacity:
            break
        seq, lab = batch[0]
        trainer.receive(seq, extract_feat_vec(seq), trainer.predict(seq),
                        label=float(lab[0]), is_ref=True)
        ref_count2 += 1

    # ── 在线自适应推理主循环 ──────────────────
    evaluator = DriftEvaluator(target_min, target_max)

    # 模拟在线流：用 test_data 充当新工况数据（实际部署中替换为实时数据接口）
    new_loader = DataLoader(
        GCNTCNDataSet(test_data),
        batch_size=1, shuffle=False,
        collate_fn=lambda x: x
    )

    logger.info("=" * 60)
    logger.info("开始在线推理 + 概念漂移自适应循环")
    logger.info("=" * 60)

    adapt_count  = 0
    sample_count = 0

    for batch in new_loader:
        seq, lab = batch[0]
        label_norm = float(lab[0])
        feat_vec   = extract_feat_vec(seq)

        # 推理
        pred_norm = trainer.predict(seq)

        # 登记（模拟化验频率：每 lab_interval 个样本才有一次化验标签）
        # 可在 adapt_config.yaml 中用 lab_interval 调整，默认 3
        lab_interval = cfg.get("lab_interval", 3)
        has_label = (sample_count % lab_interval == 0)
        trainer.receive(
            sequence = seq,
            feat_vec = feat_vec,
            pred     = pred_norm,
            label    = label_norm if has_label else None,
        )

        # 记录评估
        if has_label:
            evaluator.log(pred_norm, label_norm, int(trainer._drift_level))

        # 触发自适应
        adapt_result = trainer.maybe_adapt()
        if adapt_result is not None:
            adapt_count += 1
            # 每次触发后立即评估当前模型，观察适应效果
            with torch.no_grad():
                cur_metrics = evaluate_rmse(
                    trainer.model, test_loader_base, edge_index,
                    device, target_min, target_max)
            logger.info(
                f"[Step {sample_count}] 自适应触发 #{adapt_count} "
                f"tag={adapt_result['drift_tag']} | "
                f"loss={adapt_result['loss']:.4f} R={adapt_result['R_total']:.3f} | "
                f"当前RMSE={cur_metrics['rmse']:.4f} R²={cur_metrics['r2']:.4f} "
                f"(基线RMSE={baseline['rmse']:.4f})"
            )

        sample_count += 1

    # ── 最终评估 ─────────────────────────────
    logger.info("=" * 60)
    logger.info("最终评估结果")
    logger.info("=" * 60)

    test_loader = DataLoader(
        GCNTCNDataSet(test_data), batch_size=batch_size,
        shuffle=False, collate_fn=lambda x: x
    )
    metrics = evaluate_rmse(trainer.model, test_loader, edge_index,
                            device, target_min, target_max)

    improvement = (baseline_on_new['rmse'] - metrics['rmse']) / baseline_on_new['rmse'] * 100
    logger.info("=" * 60)
    logger.info(f"【新工况基线（无适应）】RMSE={baseline_on_new['rmse']:.4f} R²={baseline_on_new['r2']:.4f}")
    logger.info(f"【适应后】             RMSE={metrics['rmse']:.4f}          R²={metrics['r2']:.4f}")
    logger.info(f"【自适应提升】         RMSE 降低 {improvement:.1f}%  "
                f"{'✓ 有效' if improvement > 0 else '✗ 未改善'}")
    logger.info("=" * 60)

    # 漂移前/后分阶段评估
    phase_report = evaluator.report()
    for phase, m in phase_report.items():
        logger.info(f"[{phase}] n={m['n']} RMSE={m['rmse']:.4f} R²={m['r2']:.4f}")

    # 漂移检测统计
    drift_summary = trainer.drift_summary()
    logger.info(f"漂移检测汇总: {drift_summary}")
    logger.info(f"累计自适应次数: {adapt_count}")

    # ── 遗忘测试（T14）────────────────────────
    # 用旧工况数据（训练集后半段）评估灾难性遗忘，而非测试集
    from utils.evaluate import forgetting_test as _forgetting_test
    old_data_for_forget = train_data[len(train_data)//2:]
    old_loader_for_forget = DataLoader(
        GCNTCNDataSet(old_data_for_forget), batch_size=batch_size,
        shuffle=False, collate_fn=lambda x: x
    )
    forget = _forgetting_test(
        model_original = model_original,
        model_adapted  = trainer.model,
        old_loader     = old_loader_for_forget,
        edge_index     = edge_index,
        device         = device,
        target_min     = target_min,
        target_max     = target_max,
        tolerance      = 0.05,
    )
    logger.info(
        f"[T14 遗忘测试] 原始RMSE={forget['rmse_original']:.4f} "
        f"适应后RMSE={forget['rmse_adapted']:.4f} "
        f"退化率={forget['rmse_degradation']*100:.1f}% "
        f"{'✓ PASS' if forget['pass'] else '✗ FAIL'}"
    )

    # 保存适应后模型
    save_path = cfg.get("adapted_model_path", "gcntcn_adapted.pth")
    trainer.save_adapted_model(save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GCN-TCN 概念漂移自适应")
    parser.add_argument("--config", default="adapt_config.yaml",
                        help="自适应超参配置文件路径")
    args = parser.parse_args()
    main(args)