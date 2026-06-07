"""
drift/dynamic_freeze.py
-----------------------
实验二：IDG 归因驱动动态参数冻结（改造 T9）

核心思想：
  实验一（静态冻结）永远冻结 GCN、永远解冻 TCN 后半段+FC，
  这是基于先验假设，不随实际漂移状况调整。

  实验二用 IDG 归因漂移量作为信号，动态决定每次 adapt 时解冻哪些层：

  漂移强度 → 解冻层级
  ─────────────────────────────────────────────────────────
  轻度（mean_delta ≤ low_thresh）  → 只更新 FC（最保守）
  中度（low_thresh < mean_delta ≤ high_thresh）→ TCN block[1:] + FC
  重度（mean_delta > high_thresh）  → TCN 全部 + FC（GCN 始终冻结）
  ─────────────────────────────────────────────────────────

  每次 adapt 结束后自动重新计算归因漂移量，决定下一次的冻结策略，
  实现真正的"随漂移程度动态调整"。

对外接口：
  DynamicFreezeStrategy          — 动态冻结策略类
  apply_dynamic_freeze()         — 每次 adapt 前调用，设置 requires_grad
  compute_layer_attr_drift()     — 计算各层归因漂移量（用于决策依据）
"""

import copy
import logging
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
@dataclass
class DynamicFreezeConfig:
    # IDG 归因漂移量阈值（归一化空间，与 IDGLocatorConfig.attr_drift_thresh 量纲一致）
    low_thresh:  float = 0.10   # 低于此值：只更新 FC
    high_thresh: float = 0.25   # 高于此值：GCN + TCN全部 + FC

    # 策略名称（用于日志）
    strategy_names = {
        "fc_only":    "只更新FC（轻度漂移）",
        "tcn_fc":     "TCN后段+FC（中度漂移）",
        "full":       "全部解冻（重度漂移）",
    }

    # 是否打印每次冻结决策的详细日志
    verbose: bool = True


# ─────────────────────────────────────────────
# 计算各层归因漂移量
# ─────────────────────────────────────────────
def compute_layer_attr_drift(model: nn.Module,
                              idg_signal,
                              sequence: list,
                              attr_ref: np.ndarray) -> Dict[str, float]:
    """
    利用 IDGDriftSignal 的最新归因结果，映射到各层的漂移量。

    GCN-TCN 的信息流：
      节点特征 → GCN（节点级变换）→ mean pooling → TCN（时序建模）→ FC（输出）

    映射策略：
      - 高归因漂移的节点 → GCN 层需要更新（节点变换失效）
      - 归因均值漂移     → TCN/FC 层需要更新（时序模式变化）

    返回
    ----
    {
        "gcn_drift"  : float,   节点级归因漂移量（Top-K 节点的均值）
        "tcn_drift"  : float,   全局归因漂移量（所有节点均值）
        "fc_drift"   : float,   与 tcn_drift 相同（FC 是 TCN 的直接下游）
        "mean_delta" : float,   总体漂移严重程度（用于档位判断）
    }
    """
    report = idg_signal.get_drift_report()
    node_deltas = np.array(report["node_deltas"]) if report["node_deltas"] else np.zeros_like(attr_ref)

    if len(node_deltas) == 0:
        return {"gcn_drift": 0.0, "tcn_drift": 0.0,
                "fc_drift": 0.0, "mean_delta": 0.0}

    # Top-K 节点的归因漂移量代表 GCN 层的压力
    top_k = min(3, len(node_deltas))
    top_k_indices = np.argsort(node_deltas)[::-1][:top_k]
    gcn_drift = float(node_deltas[top_k_indices].mean())

    # 全局均值代表 TCN/FC 层的压力
    tcn_drift = float(node_deltas.mean())
    mean_delta = float(report.get("mean_delta", tcn_drift))

    return {
        "gcn_drift":  gcn_drift,
        "tcn_drift":  tcn_drift,
        "fc_drift":   tcn_drift,
        "mean_delta": mean_delta,
        "top_k_nodes": report.get("drift_nodes", []),
    }


# ─────────────────────────────────────────────
# 动态冻结策略
# ─────────────────────────────────────────────
class DynamicFreezeStrategy:
    """
    根据 IDG 归因漂移量动态决定每次 adapt 的冻结策略。

    三档策略：
    ┌──────────────────────────────────────────────────────┐
    │ mean_delta ≤ low_thresh  → FC only                  │
    │ low_thresh < mean_delta ≤ high_thresh → TCN[1:] + FC│
    │ mean_delta > high_thresh → GCN + TCN + FC (全解冻)  │
    └──────────────────────────────────────────────────────┘

    与实验一（静态冻结）的对比：
      静态冻结：永远是 "TCN后段+FC"，不管漂移轻重
      动态冻结：随漂移程度升降，轻度时更保守，重度时更激进
    """

    def __init__(self, cfg: DynamicFreezeConfig = DynamicFreezeConfig()):
        self.cfg            = cfg
        self._current_strategy = "tcn_fc"   # 初始默认与静态冻结一致
        self._strategy_history: list = []   # 记录每次决策

    def decide(self, layer_drifts: Dict[str, float]) -> str:
        """
        根据归因漂移量决定冻结档位。

        返回 strategy_name: "fc_only" | "tcn_fc" | "full"
        """
        mean_delta = layer_drifts.get("mean_delta", 0.0)

        if mean_delta <= self.cfg.low_thresh:
            strategy = "fc_only"
        elif mean_delta <= self.cfg.high_thresh:
            strategy = "tcn_fc"
        else:
            strategy = "full"

        if self.cfg.verbose and strategy != self._current_strategy:
            logger.info(
                f"[DynamicFreeze] 策略变更: {self._current_strategy} → {strategy} "
                f"| mean_delta={mean_delta:.4f} "
                f"(阈值: low={self.cfg.low_thresh}, high={self.cfg.high_thresh})"
            )
        elif self.cfg.verbose:
            logger.debug(
                f"[DynamicFreeze] 保持策略: {strategy} "
                f"| mean_delta={mean_delta:.4f}"
            )

        self._current_strategy = strategy
        self._strategy_history.append({
            "strategy":   strategy,
            "mean_delta": mean_delta,
            "gcn_drift":  layer_drifts.get("gcn_drift", 0.0),
            "top_nodes":  layer_drifts.get("top_k_nodes", []),
        })
        return strategy

    def get_strategy_stats(self) -> Dict:
        """返回策略使用统计"""
        if not self._strategy_history:
            return {}
        total = len(self._strategy_history)
        return {
            "total_decisions": total,
            "fc_only_ratio":  sum(1 for r in self._strategy_history
                                  if r["strategy"] == "fc_only") / total,
            "tcn_fc_ratio":   sum(1 for r in self._strategy_history
                                  if r["strategy"] == "tcn_fc") / total,
            "full_ratio":     sum(1 for r in self._strategy_history
                                  if r["strategy"] == "full") / total,
            "history": self._strategy_history,
        }


# ─────────────────────────────────────────────
# 执行冻结（在 DriftAdaptTrainer._run_adapt 前调用）
# ─────────────────────────────────────────────
def apply_dynamic_freeze(model: nn.Module, strategy: str) -> Dict[str, int]:
    """
    根据策略名称设置模型各层的 requires_grad。

    设计原则：GCN 层永远冻结（传感器拓扑由物理结构决定，漂移不改变因果关系）。
    动态性体现在 TCN 内部的层级控制：

    策略          解冻内容                          可训练参数占比（约）
    ──────────────────────────────────────────────────────────────────
    fc_only     只解冻 FC                           ~1%   （最保守）
    tcn_fc      TCN block[1] + FC                  ~50%  （与静态T9一致）
    full        TCN 全部(block[0]+block[1]) + FC   ~75%  （最激进，但仍冻GCN）
    ──────────────────────────────────────────────────────────────────

    说明：实验发现解冻 GCN 在少量样本下反而破坏旧工况知识（遗忘率超标），
    原因是 GCN 编码传感器拓扑先验，与漂移类型无关，不应被触动。
    """
    # 先全部冻结
    for p in model.parameters():
        p.requires_grad = False

    # GCN 永远冻结（所有策略共同遵守）
    # （已在上方全部冻结，这里只需解冻需要的层）

    tcn_blocks = list(model.temporal_model.impl.net.children())

    if strategy == "fc_only":
        # 只解冻 FC：漂移轻微时最保守，只调整输出映射
        for p in model.fc.parameters():
            p.requires_grad = True

    elif strategy == "tcn_fc":
        # 解冻 TCN block[1:] + FC（与静态冻结 T9 完全一致）
        for p in model.fc.parameters():
            p.requires_grad = True
        for block in tcn_blocks[1:]:
            for p in block.parameters():
                p.requires_grad = True

    elif strategy == "full":
        # 解冻 TCN 所有 block + FC（GCN 仍冻结）
        # 漂移严重时开放 TCN 第一个 block（低层时序特征也需要适应）
        for p in model.fc.parameters():
            p.requires_grad = True
        for block in tcn_blocks:   # 全部 TCN block，包括 block[0]
            for p in block.parameters():
                p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    pct       = 100 * trainable / total

    logger.info(
        f"[DynamicFreeze] 策略={strategy} | "
        f"可训练参数: {trainable:,}/{total:,} ({pct:.1f}%) | GCN 始终冻结"
    )
    return {"trainable": trainable, "total": total, "pct": pct}