"""
utils/evaluate.py
-----------------
T14 评估与验收标准

提供：
1. evaluate_rmse()        — 模型在任意 loader 上的 RMSE/MAE/R²
2. forgetting_test()      — 灾难性遗忘评估（旧工况性能退化率）
3. recovery_speed_test()  — 漂移恢复速度（到达目标 RMSE 所需样本数）
4. ablation_report()      — 消融实验（依次去掉 R_lab / R_proc / R_kl）
5. DriftEvaluator         — 在线评估管理器（流式记录漂移前后指标）
"""

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Callable
import torch
from torch_geometric.data import Data
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 基础评估函数
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate_rmse(model,
                  loader,
                  edge_index: torch.Tensor,
                  device: torch.device,
                  target_min: float,
                  target_max: float) -> Dict[str, float]:
    """
    在 loader 上评估模型性能，返回真实尺度的 RMSE/MAE/R²。

    参数与 gcntcn.py 中的 evaluate_model() 完全兼容。
    """
    model.eval()
    preds_norm, actuals_norm = [], []

    for batch in loader:
        sequences, labels = zip(*batch)
        labels = torch.cat(labels, dim=0).to(device).squeeze(-1)
        seqs = [[Data(x=g.x.to(device), edge_index=g.edge_index.to(device))
                 for g in s] for s in sequences]
        out = model(seqs, edge_index.to(device))
        preds_norm.extend(out.cpu().numpy())
        actuals_norm.extend(labels.cpu().numpy())

    preds_norm   = np.array(preds_norm)
    actuals_norm = np.array(actuals_norm)

    # 反归一化
    scale = target_max - target_min
    preds   = preds_norm   * scale + target_min
    actuals = actuals_norm * scale + target_min

    rmse = float(np.sqrt(mean_squared_error(actuals, preds)))
    mae  = float(mean_absolute_error(actuals, preds))
    r2   = float(r2_score(actuals, preds))

    return {"rmse": rmse, "mae": mae, "r2": r2}


# ─────────────────────────────────────────────
# 灾难性遗忘测试
# ─────────────────────────────────────────────
def forgetting_test(model_original,
                    model_adapted,
                    old_loader,
                    edge_index: torch.Tensor,
                    device: torch.device,
                    target_min: float,
                    target_max: float,
                    tolerance: float = 0.05) -> Dict[str, float]:
    """
    对比原始模型和适应后模型在旧工况测试集上的性能退化。

    验收标准：适应后 RMSE 相比原始模型增幅 < tolerance（默认 5%）。

    返回
    ----
    {
        "rmse_original"  : float,
        "rmse_adapted"   : float,
        "rmse_degradation": float,   # 退化率 (adapted - original) / original
        "pass"           : bool,     # 是否通过验收
    }
    """
    orig = evaluate_rmse(model_original, old_loader, edge_index,
                         device, target_min, target_max)
    adap = evaluate_rmse(model_adapted,  old_loader, edge_index,
                         device, target_min, target_max)

    degradation = (adap["rmse"] - orig["rmse"]) / (orig["rmse"] + 1e-8)
    passed = degradation <= tolerance

    result = {
        "rmse_original":   orig["rmse"],
        "rmse_adapted":    adap["rmse"],
        "rmse_degradation": degradation,
        "tolerance":       tolerance,
        "pass":            passed,
    }
    status = "✓ PASS" if passed else "✗ FAIL"
    logger.info(
        f"[T14 遗忘测试] {status} | "
        f"原始={orig['rmse']:.4f} 适应后={adap['rmse']:.4f} "
        f"退化率={degradation*100:.1f}% (容忍{tolerance*100:.0f}%)"
    )
    return result


# ─────────────────────────────────────────────
# 漂移恢复速度测试
# ─────────────────────────────────────────────
@dataclass
class RecoveryResult:
    target_rmse:    float
    samples_to_recover: Optional[int]  # None = 未恢复
    rmse_trajectory: List[float] = field(default_factory=list)
    recovered: bool = False


def recovery_speed_test(trainer,
                        new_stream,
                        edge_index: torch.Tensor,
                        target_min: float,
                        target_max: float,
                        target_rmse: float,
                        max_samples: int = 200) -> RecoveryResult:
    """
    模拟在线流式场景，记录适应后 RMSE 降至 target_rmse 所需的样本数。

    参数
    ----
    trainer    : DriftAdaptTrainer 实例（已触发漂移状态）
    new_stream : 可迭代，每个元素为 (sequence, feat_vec, label)
    target_rmse: 验收 RMSE 目标（真实尺度）
    max_samples: 最多观测多少样本

    返回
    ----
    RecoveryResult
    """
    result = RecoveryResult(target_rmse=target_rmse)
    scale  = target_max - target_min

    preds_window, labels_window = [], []

    for i, (sequence, feat_vec, label) in enumerate(new_stream):
        if i >= max_samples:
            break

        pred_norm = trainer.predict(sequence)
        trainer.receive(sequence, feat_vec, pred_norm, label)
        trainer.maybe_adapt()

        # 累积最近 20 个样本计算滑动 RMSE
        pred_real  = pred_norm * scale + target_min
        label_real = label     * scale + target_min
        preds_window.append(pred_real)
        labels_window.append(label_real)

        if len(preds_window) > 20:
            preds_window.pop(0)
            labels_window.pop(0)

        if len(preds_window) >= 10:
            window_rmse = float(np.sqrt(mean_squared_error(
                labels_window, preds_window)))
            result.rmse_trajectory.append(window_rmse)

            if window_rmse <= target_rmse and not result.recovered:
                result.samples_to_recover = i + 1
                result.recovered = True
                logger.info(f"[T14 恢复速度] 在第 {i+1} 个样本后恢复，"
                            f"RMSE={window_rmse:.4f} ≤ 目标{target_rmse:.4f}")
                break
        else:
            result.rmse_trajectory.append(float("nan"))

    if not result.recovered:
        logger.warning(f"[T14 恢复速度] {max_samples} 个样本内未恢复至目标 RMSE")

    return result


# ─────────────────────────────────────────────
# 消融实验
# ─────────────────────────────────────────────
def ablation_report(build_trainer_fn: Callable,
                    new_loader,
                    old_loader,
                    edge_index: torch.Tensor,
                    target_min: float,
                    target_max: float,
                    n_adapt_steps: int = 30) -> Dict[str, Dict]:
    """
    消融实验：依次去掉 R_lab / R_proc / R_kl，对比适应性能。

    参数
    ----
    build_trainer_fn : 工厂函数，接收 reward_cfg_overrides: dict，
                       返回已初始化的 DriftAdaptTrainer。
    n_adapt_steps    : 每个 ablation 组运行多少步在线样本。

    返回
    ----
    {
        "full"     : {"new_rmse": ..., "old_rmse": ...},
        "no_R_lab" : {...},
        "no_R_proc": {...},
        "no_R_kl"  : {...},
    }
    """
    configs = {
        "full":      {},
        "no_R_lab":  {"alpha": 0.0, "beta": 0.5, "gamma": 0.5},
        "no_R_proc": {"alpha": 0.7, "beta": 0.0, "gamma": 0.3},
        "no_R_kl":   {"alpha": 0.7, "beta": 0.3, "gamma": 0.0},
    }

    report = {}
    for name, overrides in configs.items():
        logger.info(f"[T14 消融] 运行配置: {name} | 覆盖: {overrides}")
        trainer = build_trainer_fn(overrides)

        # 简单运行 n_adapt_steps 步
        for batch in new_loader:
            if n_adapt_steps <= 0:
                break
            sequences, labels = zip(*batch)
            for seq, lab in zip(sequences, labels):
                feat_vec = np.zeros(10)  # 占位，实际应传入真实特征
                pred = trainer.predict(seq)
                trainer.receive(seq, feat_vec, pred, float(lab[0]))
                trainer.maybe_adapt()
                n_adapt_steps -= 1

        # 评估
        new_metrics = evaluate_rmse(trainer.model, new_loader,
                                    edge_index, trainer.device,
                                    target_min, target_max)
        old_metrics = evaluate_rmse(trainer.model, old_loader,
                                    edge_index, trainer.device,
                                    target_min, target_max)
        report[name] = {
            "new_rmse": new_metrics["rmse"],
            "old_rmse": old_metrics["rmse"],
        }
        logger.info(f"[T14 消融] {name}: new_RMSE={new_metrics['rmse']:.4f} "
                    f"old_RMSE={old_metrics['rmse']:.4f}")

    return report


# ─────────────────────────────────────────────
# 在线评估管理器（流式场景专用）
# ─────────────────────────────────────────────
class DriftEvaluator:
    """
    在推理循环中实时记录预测质量，自动区分漂移前/后两个阶段。

    用法：
        evaluator = DriftEvaluator(target_min, target_max)
        evaluator.log(pred_norm, label_norm, drift_level)
        metrics = evaluator.report()
    """

    def __init__(self, target_min: float, target_max: float):
        self.target_min = target_min
        self.target_max = target_max
        self._records: List[dict] = []

    def log(self, pred_norm: float, label_norm: float, drift_level: int):
        """每个有标签样本调用一次"""
        scale = self.target_max - self.target_min
        self._records.append({
            "pred":  pred_norm  * scale + self.target_min,
            "label": label_norm * scale + self.target_min,
            "drift_level": drift_level,
        })

    def report(self) -> Dict[str, Dict]:
        """按漂移阶段分组输出 RMSE/MAE/R²"""
        if not self._records:
            return {}

        groups = {"pre_drift": [], "post_drift": []}
        for r in self._records:
            key = "pre_drift" if r["drift_level"] == 0 else "post_drift"
            groups[key].append(r)

        result = {}
        for phase, records in groups.items():
            if len(records) < 2:
                continue
            preds  = [r["pred"]  for r in records]
            labels = [r["label"] for r in records]
            result[phase] = {
                "n":    len(records),
                "rmse": float(np.sqrt(mean_squared_error(labels, preds))),
                "mae":  float(mean_absolute_error(labels, preds)),
                "r2":   float(r2_score(labels, preds)),
            }
        return result
