"""
reward/verifiable_reward.py
---------------------------
T5  化验标签奖励   R_lab   ← 对应 Visual-RFT 的 CLS Reward
T6  工艺约束奖励   R_proc  ← 对应 Visual-RFT 的 IoU Reward（连续评分）
T7  一致性奖励     R_kl    ← 对应 Visual-RFT 的 KL 散度惩罚
T8  总奖励集成     R_total = α·R_lab + β·R_proc + γ·R_kl

所有奖励输出均归一化到 [0, 1]（越高越好）。
KL 奖励是惩罚项，越小越好，取反后归一化为 [0, 1]。
"""

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 奖励配置
# ─────────────────────────────────────────────
@dataclass
class RewardConfig:
    # T5：化验标签奖励
    lab_sigma: float = 0.05       # 误差衰减尺度（归一化空间，约对应真实误差 ±2%）

    # T6：工艺约束奖励
    proc_y_min: float = 0.0       # TFE 归一化预测下界（归一化空间）
    proc_y_max: float = 1.0       # TFE 归一化预测上界
    proc_rate_max: float = 0.15   # 相邻时刻预测值允许的最大变化幅度（归一化空间）
    proc_smooth_window: int = 5   # 用于计算变化率的历史预测窗口长度

    # T7：KL 一致性奖励
    kl_scale: float = 1.0         # KL 惩罚缩放系数（越大惩罚越重）
    kl_clip: float = 10.0         # KL 值截断上限（防止数值爆炸）

    # T8：总奖励权重
    alpha: float = 0.5            # R_lab 权重（有标签时生效）
    beta:  float = 0.3            # R_proc 权重
    gamma: float = 0.2            # R_kl 权重


# ─────────────────────────────────────────────
# T5：化验标签奖励
# ─────────────────────────────────────────────
class LabReward:
    """
    R_lab = exp(-|ŷ - y_lab| / σ)

    当化验标签到来时才计算，稀疏但权威。
    归一化空间下操作，σ 建议设为训练集残差标准差的 1~2 倍。
    """

    def __init__(self, sigma: float):
        self.sigma = sigma

    def __call__(self,
                 preds: torch.Tensor,
                 label: float) -> torch.Tensor:
        """
        参数
        ----
        preds : (G,) G 个采样预测值（归一化空间）
        label : 化验真值（归一化空间）

        返回
        ----
        (G,) 每个预测对应的 R_lab ∈ [0, 1]
        """
        err = (preds - label).abs()
        return torch.exp(-err / self.sigma)


# ─────────────────────────────────────────────
# T6：工艺约束奖励
# ─────────────────────────────────────────────
class ProcessConstraintReward:
    """
    R_proc 由三部分组成，每部分均为 [0, 1]，等权平均：

    1. 可行域惩罚 r_bound  ← 预测是否在 [y_min, y_max] 内
    2. 变化率惩罚 r_rate   ← 预测变化是否违背过程惯性
    3. 预测一致性 r_agree  ← G 个预测的内部一致性（方差越小越好）

    r_bound 和 r_rate 体现物理约束（对应 IoU 的连续评分思想）；
    r_agree 鼓励模型对当前工况给出稳定判断，抑制漂移期间的随机游走。
    """

    def __init__(self, cfg: RewardConfig):
        self.cfg = cfg
        self._pred_history: list = []  # 记录历史预测均值用于计算变化率

    def __call__(self, preds: torch.Tensor) -> torch.Tensor:
        """
        参数
        ----
        preds : (G,) G 个采样预测值（归一化空间）

        返回
        ----
        (G,) R_proc ∈ [0, 1]
        """
        cfg = self.cfg

        # ① 可行域约束：超出边界的惩罚随超出距离指数衰减
        viol_low  = torch.clamp(cfg.proc_y_min - preds, min=0)  # 低于下界的量
        viol_high = torch.clamp(preds - cfg.proc_y_max, min=0)  # 超出上界的量
        violation = viol_low + viol_high
        r_bound = torch.exp(-10.0 * violation)                  # (G,)

        # ② 变化率约束：与上一时刻均值预测的差异
        if len(self._pred_history) >= 1:
            last_pred = self._pred_history[-1]
            rate = (preds - last_pred).abs()                    # (G,)
            # 超出允许速率的部分线性惩罚
            excess = torch.clamp(rate - cfg.proc_rate_max, min=0)
            r_rate = torch.exp(-5.0 * excess)                   # (G,)
        else:
            r_rate = torch.ones_like(preds)

        # ③ G 个预测内部一致性（方差越小，r_agree 越高）
        pred_std = preds.std()
        r_agree = torch.exp(-10.0 * pred_std).expand_as(preds)  # 广播到 (G,)

        r_proc = (r_bound + r_rate + r_agree) / 3.0

        # 更新历史（用本次 G 个预测的均值作为代表）
        self._pred_history.append(preds.mean().item())
        if len(self._pred_history) > cfg.proc_smooth_window:
            self._pred_history.pop(0)

        return r_proc

    def reset_history(self):
        self._pred_history.clear()


# ─────────────────────────────────────────────
# T7：KL 一致性奖励（防遗忘惩罚）
# ─────────────────────────────────────────────
class KLConsistencyReward:
    """
    R_kl 衡量当前模型与参考模型（旧工况模型）的预测一致性。

    实现方式：
    - 将 G 个预测视为一个离散分布（softmax 温度归一化）
    - 计算与参考模型在同一输入上的预测分布之间的 KL 散度
    - R_kl = exp(-scale * KL)，约束越松则 γ 越小

    注意：这里不需要真正的概率分布，
    用预测值的高斯近似（均值+方差）即可估计 KL。
    """

    def __init__(self, scale: float, clip: float):
        self.scale = scale
        self.clip  = clip

    def __call__(self,
                 preds_new: torch.Tensor,
                 preds_ref: torch.Tensor) -> torch.Tensor:
        """
        参数
        ----
        preds_new : (G,) 当前策略模型的 G 个采样预测
        preds_ref : (G,) 参考模型（πref）的 G 个采样预测

        返回
        ----
        (G,) R_kl ∈ [0, 1]，越高说明与参考模型越一致
        """
        # 用高斯近似：KL(N(μ1,σ1²) ‖ N(μ2,σ2²))
        mu1, s1 = preds_new.mean(), preds_new.std().clamp(min=1e-6)
        mu2, s2 = preds_ref.mean(), preds_ref.std().clamp(min=1e-6)

        kl = (torch.log(s2 / s1)
              + (s1**2 + (mu1 - mu2)**2) / (2 * s2**2)
              - 0.5)
        kl = kl.clamp(0, self.clip)

        # 转为奖励：KL 越小，奖励越高
        r_kl = torch.exp(-self.scale * kl).expand_as(preds_new)
        return r_kl


# ─────────────────────────────────────────────
# T8：总奖励集成
# ─────────────────────────────────────────────
class VerifiableReward:
    """
    R_total = α·R_lab + β·R_proc + γ·R_kl

    当 label=None 时（无化验值），α 自动降为 0，
    β 和 γ 的权重等比放大填满总权重，确保奖励始终有效。

    这是 GRPO 微调中每个采样响应打分的唯一入口。
    """

    def __init__(self, cfg: RewardConfig = RewardConfig()):
        self.cfg  = cfg
        self._lab  = LabReward(cfg.lab_sigma)
        self._proc = ProcessConstraintReward(cfg)
        self._kl   = KLConsistencyReward(cfg.kl_scale, cfg.kl_clip)

    def __call__(self,
                 preds_new: torch.Tensor,
                 preds_ref: torch.Tensor,
                 label: Optional[float] = None) -> torch.Tensor:
        """
        参数
        ----
        preds_new : (G,) 当前策略模型的 G 个采样预测（归一化空间）
        preds_ref : (G,) 参考模型的 G 个采样预测（归一化空间）
        label     : 化验真值（归一化空间），无化验时为 None

        返回
        ----
        rewards : (G,) 每个采样的总奖励 ∈ [0, 1]
        breakdown : dict 各分项奖励（用于日志/调试）
        """
        cfg = self.cfg

        r_proc = self._proc(preds_new)             # (G,)，始终计算
        r_kl   = self._kl(preds_new, preds_ref)    # (G,)，始终计算

        if label is not None:
            r_lab = self._lab(preds_new, label)    # (G,)
            alpha, beta, gamma = cfg.alpha, cfg.beta, cfg.gamma
        else:
            # 无化验标签：α=0，β 和 γ 等比扩张
            r_lab = torch.zeros_like(preds_new)
            total = cfg.beta + cfg.gamma + 1e-8
            alpha = 0.0
            beta  = cfg.beta  / total
            gamma = cfg.gamma / total

        rewards = alpha * r_lab + beta * r_proc + gamma * r_kl

        breakdown = {
            "R_lab":   r_lab.mean().item(),
            "R_proc":  r_proc.mean().item(),
            "R_kl":    r_kl.mean().item(),
            "R_total": rewards.mean().item(),
            "alpha": alpha, "beta": beta, "gamma": gamma,
            "has_label": label is not None,
        }
        logger.debug(f"[Reward] {breakdown}")
        return rewards, breakdown

    def reset_proc_history(self):
        """工况切换后重置工艺约束的历史预测队列"""
        self._proc.reset_history()
