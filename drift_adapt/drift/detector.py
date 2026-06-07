"""
drift/detector.py
-----------------
T1 特征统计监控 + T2 MMD漂移检验 + T3 残差漂移检测 + T4 漂移报警与触发器

用法示例：
    detector = DriftDetector(ref_features=train_features, config=drift_cfg)
    level = detector.update(new_features, pred=pred, label=label)  # label 可为 None
    if level >= DriftLevel.MODERATE:
        trainer.trigger()
"""

import numpy as np
from collections import deque
from enum import IntEnum
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 漂移等级枚举
# ─────────────────────────────────────────────
class DriftLevel(IntEnum):
    NONE     = 0   # 正常
    MILD     = 1   # 轻度：输入特征轻微偏移，仅记录
    MODERATE = 2   # 中度：预测残差系统性偏移，触发约束驱动微调
    SEVERE   = 3   # 重度：化验结果明显偏离，触发完整 GRPO 微调


# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
@dataclass
class DriftDetectorConfig:
    # T1：特征统计监控
    feature_window: int   = 50    # 滑动窗口长度（样本数）
    stat_z_thresh:  float = 3.0   # 均值偏移触发阈值（标准差倍数）

    # T2：MMD 检验
    mmd_window:     int   = 80    # 参与 MMD 计算的最近样本数
    mmd_thresh:     float = 0.05  # MMD² 阈值（视特征量纲调整）
    mmd_gamma:      float = 1.0   # RBF 核带宽参数

    # T3：残差漂移（CUSUM）
    residual_window: int   = 30   # 残差滑动窗口
    cusum_thresh:    float = 5.0  # CUSUM 触发阈值（单位：归一化残差标准差）
    cusum_slack:     float = 0.5  # CUSUM slack 参数 k

    # T4：综合触发
    mild_min_signals:     int = 1  # 触发 MILD 所需最少信号数
    moderate_min_signals: int = 2  # 触发 MODERATE 所需最少信号数
    severe_min_signals:   int = 3  # 触发 SEVERE 所需最少信号数（三路同时报警）

    # 日志与历史
    log_every: int = 20  # 每隔多少步打印一次状态


# ─────────────────────────────────────────────
# T1：特征统计监控
# ─────────────────────────────────────────────
class FeatureStatMonitor:
    """
    维护训练期间的基线均值/方差，
    对新到特征做 z-score 检验，判断是否存在系统性偏移。
    """

    def __init__(self, ref_features: np.ndarray, window: int, z_thresh: float):
        # ref_features: (N, D)  训练集特征
        self.ref_mean = ref_features.mean(axis=0)          # (D,)
        self.ref_std  = ref_features.std(axis=0) + 1e-8    # (D,)
        self.window   = window
        self.z_thresh = z_thresh
        self._buf: deque = deque(maxlen=window)            # 存最近特征向量

    def update(self, feat: np.ndarray) -> bool:
        """feat: (D,)；返回 True 表示检测到显著偏移"""
        self._buf.append(feat)
        if len(self._buf) < self.window // 2:
            return False
        recent = np.stack(self._buf)                       # (W, D)
        recent_mean = recent.mean(axis=0)                  # (D,)
        z = np.abs((recent_mean - self.ref_mean) / self.ref_std)
        n_shifted = (z > self.z_thresh).sum()
        ratio = n_shifted / len(self.ref_mean)
        triggered = ratio > 0.2                            # 超过 20% 特征维度偏移
        if triggered:
            logger.debug(f"[T1] 特征偏移：{n_shifted}/{len(self.ref_mean)} 维超阈值, "
                         f"最大z={z.max():.2f}")
        return triggered


# ─────────────────────────────────────────────
# T2：MMD 漂移检验
# ─────────────────────────────────────────────
class MMDDriftDetector:
    """
    使用 RBF 核的最大均值差异（MMD²）检验。
    不需要任何标签，纯粹基于特征分布。
    时间复杂度 O(n²)，窗口不宜超过 200。
    """

    def __init__(self, ref_features: np.ndarray, window: int,
                 thresh: float, gamma: float):
        idx = np.random.choice(len(ref_features),
                               size=min(window, len(ref_features)),
                               replace=False)
        self.ref   = ref_features[idx].astype(np.float32)  # (W_ref, D)
        self.window = window
        self.thresh = thresh
        self.gamma  = gamma
        self._buf: deque = deque(maxlen=window)

    @staticmethod
    def _rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
        # X: (m, D), Y: (n, D) → (m, n)
        diff = X[:, None, :] - Y[None, :, :]               # (m, n, D)
        sq   = (diff ** 2).sum(axis=-1)                     # (m, n)
        return np.exp(-gamma * sq)

    def _mmd2(self, X: np.ndarray, Y: np.ndarray) -> float:
        kxx = self._rbf_kernel(X, X, self.gamma).mean()
        kyy = self._rbf_kernel(Y, Y, self.gamma).mean()
        kxy = self._rbf_kernel(X, Y, self.gamma).mean()
        return float(kxx + kyy - 2 * kxy)

    def update(self, feat: np.ndarray) -> bool:
        """feat: (D,)；返回 True 表示分布差异显著"""
        self._buf.append(feat.astype(np.float32))
        if len(self._buf) < self.window // 2:
            return False
        recent = np.stack(self._buf)
        mmd2   = self._mmd2(self.ref, recent)
        triggered = mmd2 > self.thresh
        if triggered:
            logger.debug(f"[T2] MMD²={mmd2:.4f} > 阈值{self.thresh}")
        return triggered


# ─────────────────────────────────────────────
# T3：残差漂移检测（CUSUM）
# ─────────────────────────────────────────────
class ResidualCUSUM:
    """
    CUSUM（累积和控制图）检验预测残差是否出现系统性漂移。
    只有在化验标签到来时才调用 update_labeled()。
    """

    def __init__(self, window: int, thresh: float, slack: float):
        self.window = window
        self.thresh = thresh
        self.slack  = slack
        self._residuals: deque = deque(maxlen=window)
        self._cusum_pos = 0.0   # 正向累积和（检测均值上移）
        self._cusum_neg = 0.0   # 反向累积和（检测均值下移）
        self._ref_std: Optional[float] = None

    def update_labeled(self, pred: float, label: float) -> bool:
        """
        接收一个有标签样本，更新 CUSUM。
        返回 True 表示检测到残差系统性漂移。
        """
        residual = pred - label
        self._residuals.append(residual)

        if len(self._residuals) < 5:
            return False

        # 用历史残差估计参考标准差（前半段作为参考）
        if self._ref_std is None:
            self._ref_std = float(np.std(self._residuals)) + 1e-8

        # 归一化残差
        z = residual / self._ref_std

        # CUSUM 更新（Page's test）
        self._cusum_pos = max(0, self._cusum_pos + z - self.slack)
        self._cusum_neg = max(0, self._cusum_neg - z - self.slack)

        triggered = (self._cusum_pos > self.thresh or
                     self._cusum_neg > self.thresh)
        if triggered:
            logger.debug(f"[T3] CUSUM 触发: pos={self._cusum_pos:.2f}, "
                         f"neg={self._cusum_neg:.2f}, 残差={residual:.4f}")
        return triggered

    def reset(self):
        """漂移被消解后重置累积和"""
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._ref_std   = None
        self._residuals.clear()


# ─────────────────────────────────────────────
# T4：漂移报警与触发器（总入口）
# ─────────────────────────────────────────────
class DriftDetector:
    """
    综合 T1/T2/T3 三路信号，输出 DriftLevel，
    并维护历史记录供诊断使用。

    参数
    ----
    ref_features : np.ndarray, shape (N, D)
        训练集特征矩阵，用于建立参考分布。
    config : DriftDetectorConfig
    """

    def __init__(self, ref_features: np.ndarray,
                 config: DriftDetectorConfig = DriftDetectorConfig()):
        self.cfg = config
        self._step = 0

        # 三个子检测器
        self._feat_monitor = FeatureStatMonitor(
            ref_features, config.feature_window, config.stat_z_thresh)
        self._mmd = MMDDriftDetector(
            ref_features, config.mmd_window, config.mmd_thresh, config.mmd_gamma)
        self._cusum = ResidualCUSUM(
            config.residual_window, config.cusum_thresh, config.cusum_slack)

        # 历史记录
        self.history: list[dict] = []

    # ── 主接口 ──────────────────────────────
    def update(self,
               feat: np.ndarray,
               pred: Optional[float] = None,
               label: Optional[float] = None) -> DriftLevel:
        """
        每收到一个新样本调用一次。

        参数
        ----
        feat  : (D,) 该时间步的输入特征向量（所有节点特征拼接或均值）
        pred  : 模型预测值（归一化尺度）
        label : 化验真值（归一化尺度），可为 None（无标签时刻）

        返回
        ----
        DriftLevel
        """
        self._step += 1
        signals = []

        # T1
        if self._feat_monitor.update(feat):
            signals.append("T1_feat")

        # T2
        if self._mmd.update(feat):
            signals.append("T2_mmd")

        # T3（只有化验标签到来时才能计算）
        if pred is not None and label is not None:
            if self._cusum.update_labeled(pred, label):
                signals.append("T3_cusum")

        # T4：综合判断
        n = len(signals)
        if n >= self.cfg.severe_min_signals:
            level = DriftLevel.SEVERE
        elif n >= self.cfg.moderate_min_signals:
            level = DriftLevel.MODERATE
        elif n >= self.cfg.mild_min_signals:
            level = DriftLevel.MILD
        else:
            level = DriftLevel.NONE

        record = {"step": self._step, "level": level,
                  "signals": signals, "pred": pred, "label": label}
        self.history.append(record)

        # 只在等级发生变化，或达到 log_every 周期时打印
        level_changed = (not self.history or
                         self.history[-2]["level"] != level
                         if len(self.history) >= 2 else True)
        if self._step % self.cfg.log_every == 0 or level_changed:
            logger.info(f"[DriftDetector] step={self._step} "
                        f"level={level.name} signals={signals}")

        return level

    def reset_cusum(self):
        """漂移消解后重置 CUSUM（T1/T2 无需重置，窗口会自然滑动）"""
        self._cusum.reset()

    def summary(self) -> dict:
        """返回历史统计摘要"""
        if not self.history:
            return {}
        levels = [r["level"] for r in self.history]
        return {
            "total_steps":    len(self.history),
            "severe_count":   sum(l == DriftLevel.SEVERE   for l in levels),
            "moderate_count": sum(l == DriftLevel.MODERATE for l in levels),
            "mild_count":     sum(l == DriftLevel.MILD     for l in levels),
        }