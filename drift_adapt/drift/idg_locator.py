"""
drift/idg_locator.py
--------------------
实验一：IDG 归因驱动漂移定位

核心思想（来自 IDG 论文 AAAI-24）：
  传统 IG 对路径上所有梯度等权求和，包括输出 logit 几乎不变的"饱和区域"，
  导致归因质量差。IDG 在每个梯度上乘以 importance factor IF(α) = ∂F/∂α，
  只让"模型真正做决策的区域"贡献归因。

本文件将 IDG 思想从图像域迁移到 GCN-TCN 时序图模型：
  - 积分路径：从"旧工况均值输入"（baseline）到当前输入
  - 归因对象：每个传感器节点的特征向量（节点级归因）
  - importance factor：∂(output_logit)/∂α，即 logit-α 曲线的斜率

主要对外接口：
  IDGLocator               — 完整的 IDG 归因计算器，含自适应采样
  IDGDriftSignal           — 实时漂移信号，对接 DriftDetector（T4）
  compute_node_attr_ref()  — 离线阶段：计算旧工况归因基线
"""

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────────────────
@dataclass
class IDGLocatorConfig:
    # 积分步数（自适应采样）
    # 速度/精度权衡：n_prechar=8, n_total=15 约 0.3s/样本（推荐在线使用）
    #               n_prechar=20, n_total=50 约 1.9s/样本（高精度离线使用）
    n_prechar: int  = 8     # 预表征步数 N：先用 N 步均匀采样估计 logit-α 曲线形状
    n_total:   int  = 15    # 总采样步数 M：在决策区域集中分配，与 IDG 论文 Fig.5(f) 对应

    # 漂移检测阈值
    attr_drift_thresh: float = 0.15   # 节点归因漂移量阈值（归一化空间）
    top_k_nodes:       int   = 3      # 每次报告漂移最严重的 Top-K 传感器节点
    drift_ratio_thresh: float = 0.3   # 超过阈值的节点比例超过此值才触发 T1_IDG 信号

    # 滑动窗口（在线更新频率）
    update_every:  int = 5    # 每隔多少个有标签样本更新一次归因
    history_len:   int = 10   # 保留最近多少次的归因结果做平滑

    # 性能控制
    max_nodes_per_step: int = 50   # 每步最多处理的节点数（节点多时随机采样）


# ─────────────────────────────────────────────────────────
# 核心：IDG 归因计算（节点级）
# ─────────────────────────────────────────────────────────
class IDGLocator:
    """
    对 GCN-TCN 模型计算节点级 IDG 归因。

    归因含义：
      attr[i] 表示第 i 个传感器节点的特征对当前预测输出的贡献大小。
      漂移后若某节点的 attr 与旧工况基线差异大，说明该节点是漂移的"主战场"。

    路径定义：
      baseline x' = 旧工况所有节点特征的均值（或显式传入的参考输入）
      input    x  = 当前时间步的节点特征
      插值：x(α) = x' + α·(x - x')，α ∈ [0, 1]

    IDG 公式（对应论文 Eq.3）：
      IDG_i = (x_i - x'_i) × ∫₀¹ [∂F/∂x_i × ∂F/∂α] dα

    自适应采样（对应论文 Algorithm 1）：
      1. 先用 N 步均匀采样估计 logit-α 曲线
      2. 按每段 logit 变化量分配剩余 M 步采样点，决策区域获得更多采样
    """

    def __init__(self, model: nn.Module, edge_index: torch.Tensor,
                 cfg: IDGLocatorConfig = IDGLocatorConfig()):
        self.model      = model
        self.edge_index = edge_index
        self.cfg        = cfg
        self._device    = next(model.parameters()).device

    # ── 主接口 ──────────────────────────────────────────
    def compute_attribution(self,
                             sequence: list,
                             baseline_sequence: list) -> np.ndarray:
        """
        计算当前输入相对于 baseline 的节点级 IDG 归因。

        加速策略（相比原始实现 ~5x）：
          - alpha 标量设为 requires_grad=True，一次 backward 同时得到
            ∂F/∂x 和 ∂F/∂alpha，不再需要有限差分的额外两次 forward
          - 减少默认步数（n_prechar=10, n_total=20）
          - baseline 特征预先缓存为 tensor，避免重复 .to(device)
        """
        self.model.eval()

        dev = self._device
        n_nodes = sequence[0].x.shape[0]
        n_feat  = sequence[0].x.shape[1]

        # 预缓存 baseline 和 delta_x tensor，避免循环内重复构造
        baseline_x = [g.x.to(dev) for g in baseline_sequence]   # List[(n,d)]
        seq_x      = [g.x.to(dev) for g in sequence]
        delta_x_t  = [seq_x[t] - baseline_x[t]
                      for t in range(len(sequence))]              # List[(n,d)]

        # ── Step 1：自适应采样 ────────────────────────────
        alphas = self._adaptive_sampling_fast(
            baseline_x, delta_x_t, sequence, baseline_sequence)

        # ── Step 2：单次 backward 同时计算 grad_x 和 IF(α) ─
        idg_accum = np.zeros((n_nodes, n_feat), dtype=np.float32)

        for k in range(len(alphas) - 1):
            alpha_val  = float(alphas[k])
            d_alpha    = float(alphas[k + 1] - alphas[k])

            # alpha 作为可微变量
            alpha_t = torch.tensor(alpha_val, dtype=torch.float32,
                                   device=dev, requires_grad=True)

            # 构造插值图序列（x_t = x' + alpha*(x-x')）
            # 关键：最后一帧的 x_interp 必须显式 retain_grad()，
            # 否则中间节点的 .grad 在 backward 后不会被保留
            new_seq    = []
            x_last_ref = None    # 保存最后一帧的插值 tensor，用于取梯度
            for t in range(len(sequence)):
                x_interp = baseline_x[t] + alpha_t * delta_x_t[t]
                if t == len(sequence) - 1:
                    # retain_grad()：不截断计算图，但让 PyTorch 保留此中间节点的梯度
                    # 注意：不能用 requires_grad_(True)，那会截断 alpha_t 的计算图
                    x_interp.retain_grad()
                    x_last_ref = x_interp
                new_seq.append(Data(
                    x=x_interp,
                    edge_index=sequence[t].edge_index.to(dev)
                ))

            # 一次 forward + backward，同时计算两个梯度
            logit = self.model([new_seq], self.edge_index.to(dev)).squeeze()
            logit.backward()

            # ∂F/∂alpha（importance factor）
            if alpha_t.grad is not None:
                if_alpha = alpha_t.grad.item()
            else:
                if_alpha = 0.0

            # ∂F/∂x（最后一帧节点特征的梯度）
            if x_last_ref is not None and x_last_ref.grad is not None:
                grad_x = x_last_ref.grad.detach().cpu().numpy()
            else:
                grad_x = np.zeros((n_nodes, n_feat), dtype=np.float32)

            idg_accum += grad_x * if_alpha * d_alpha

        # ── Step 3：乘以 (x - x') ─────────────────────────
        delta_x_np = (seq_x[-1] - baseline_x[-1]).detach().cpu().numpy()
        idg_full   = idg_accum * delta_x_np                       # (n_nodes, n_feat)

        attr    = np.linalg.norm(idg_full, axis=1)                # (n_nodes,)
        max_val = attr.max()
        if max_val > 1e-8:
            attr = attr / max_val

        return attr

    # ── 自适应采样（IDG 论文 Algorithm 1，快速版）──────
    def _adaptive_sampling_fast(self,
                                 baseline_x: list,
                                 delta_x_t:  list,
                                 sequence:   list,
                                 baseline_sequence: list) -> np.ndarray:
        """
        快速自适应采样：预表征阶段使用缓存好的 tensor，减少重复 .to(device) 调用。
        N 次预表征前向传播全部在 no_grad 下批量执行。
        """
        N   = self.cfg.n_prechar
        M   = self.cfg.n_total
        dev = self._device

        alphas_uniform = np.linspace(0, 1, N + 1)
        logits = []

        with torch.no_grad():
            for alpha_val in alphas_uniform:
                new_seq = []
                for t in range(len(sequence)):
                    x_interp = baseline_x[t] + alpha_val * delta_x_t[t]
                    new_seq.append(Data(
                        x=x_interp,
                        edge_index=sequence[t].edge_index.to(dev)
                    ))
                logit = self.model([new_seq], self.edge_index.to(dev)).squeeze()
                logits.append(logit.item())

        segment_growth  = [abs(logits[i+1] - logits[i]) for i in range(N)]
        total_growth    = sum(segment_growth) + 1e-8
        counts          = [max(1, round(g / total_growth * M))
                           for g in segment_growth]

        alphas_adaptive = [0.0]
        for i, cnt in enumerate(counts):
            sub = np.linspace(alphas_uniform[i], alphas_uniform[i+1], cnt+1)[1:]
            alphas_adaptive.extend(sub.tolist())

        return np.clip(np.array(alphas_adaptive), 0.0, 1.0)

    # ── 保留旧接口（兼容 compute_attribution 外部调用）──
    def _adaptive_sampling(self,
                            sequence: list,
                            baseline_sequence: list) -> np.ndarray:
        """兼容旧调用，内部转发到快速版本"""
        dev = self._device
        baseline_x = [g.x.to(dev) for g in baseline_sequence]
        seq_x      = [g.x.to(dev) for g in sequence]
        delta_x_t  = [seq_x[t] - baseline_x[t] for t in range(len(sequence))]
        return self._adaptive_sampling_fast(
            baseline_x, delta_x_t, sequence, baseline_sequence)

    # ── 工具函数 ────────────────────────────────────────
    def _interpolate(self, seq: list, baseline: list, alpha: float) -> list:
        """线性插值：x(α) = x' + α·(x - x')"""
        interp = []
        for g, b in zip(seq, baseline):
            x_interp = b.x.to(self._device) + alpha * (
                g.x.to(self._device) - b.x.to(self._device))
            interp.append(Data(x=x_interp,
                               edge_index=g.edge_index.to(self._device)))
        return interp

    def _forward(self, seq: list) -> torch.Tensor:
        """单次前向推理，返回标量 logit"""
        return self.model([seq], self.edge_index.to(self._device)).squeeze()

    def _compute_grad_x(self, interp_seq: list) -> np.ndarray:
        """
        计算 ∂F/∂x_i —— 输出 logit 对每个节点特征的梯度（保留兼容性）。
        新版 compute_attribution 不再调用此方法，保留供外部调试使用。
        返回 (n_nodes, n_feat)
        """
        x_tensors = []
        new_seq = []
        for g in interp_seq:
            x = g.x.clone().detach().requires_grad_(True)
            x_tensors.append(x)
            new_seq.append(Data(x=x, edge_index=g.edge_index))

        logit = self.model([new_seq], self.edge_index.to(self._device)).squeeze()
        logit.backward()

        grad = x_tensors[-1].grad
        if grad is None:
            return np.zeros_like(interp_seq[-1].x.cpu().numpy())
        return grad.detach().cpu().numpy()

    def _compute_if_alpha(self,
                           sequence: list,
                           baseline: list,
                           alpha: float,
                           delta: float = 1e-3) -> float:
        """
        数值计算 importance factor：IF(α) = ∂F/∂α ≈ [F(α+δ) - F(α-δ)] / (2δ)

        这是 logit-α 曲线在 alpha 处的斜率，代表模型"正在做决策"的程度。
        斜率大 = 决策区域，梯度权重高；斜率小 = 饱和区域，梯度权重低。
        """
        alpha_lo = max(0.0, alpha - delta)
        alpha_hi = min(1.0, alpha + delta)

        with torch.no_grad():
            f_hi = self._forward(
                self._interpolate(sequence, baseline, alpha_hi)).item()
            f_lo = self._forward(
                self._interpolate(sequence, baseline, alpha_lo)).item()

        return (f_hi - f_lo) / (alpha_hi - alpha_lo + 1e-12)

    def _get_delta_x(self,
                      sequence: list,
                      baseline: list) -> np.ndarray:
        """
        计算 (x - x')：最后一帧输入与 baseline 的差值。
        返回 (n_nodes, n_feat)
        """
        x     = sequence[-1].x.cpu().numpy()
        x_ref = baseline[-1].x.cpu().numpy()
        return x - x_ref


# ─────────────────────────────────────────────────────────
# 离线阶段：计算旧工况归因基线
# ─────────────────────────────────────────────────────────
def compute_node_attr_ref(model: nn.Module,
                           edge_index: torch.Tensor,
                           train_dataset: list,
                           n_samples: int = 100,
                           cfg: IDGLocatorConfig = IDGLocatorConfig()
                           ) -> Tuple[np.ndarray, list]:
    """
    离线阶段：从训练集中采样，计算每个节点的旧工况归因均值作为基线。

    参数
    ----
    model        : 已训练好的 GCNTCN
    edge_index   : 图结构
    train_dataset: GCNTCNDataSet 里的原始数据列表，每个元素是 (List[Data], label)
    n_samples    : 采样数量（越多越稳定，越慢）

    返回
    ----
    attr_ref      : np.ndarray, shape (n_nodes,)，旧工况节点归因均值
    baseline_seqs : list，每个样本最后一帧节点特征的均值构成的 baseline 序列
                    （供在线阶段复用）
    """
    logger.info(f"[IDG] 开始计算旧工况归因基线，采样 {n_samples} 条...")
    locator = IDGLocator(model, edge_index, cfg)

    # 构造 baseline：训练集所有样本的节点特征均值
    # 对每个时间步分别求均值
    n_samples = min(n_samples, len(train_dataset))
    indices   = np.random.choice(len(train_dataset), n_samples, replace=False)
    samples   = [train_dataset[i] for i in indices]

    # 计算节点特征均值（按时间步）
    window_size = len(samples[0][0])
    n_nodes     = samples[0][0][0].x.shape[0]
    n_feat      = samples[0][0][0].x.shape[1]

    mean_x = np.zeros((window_size, n_nodes, n_feat), dtype=np.float32)
    for seq, _ in samples:
        for t, graph in enumerate(seq):
            mean_x[t] += graph.x.cpu().numpy()
    mean_x /= n_samples

    # 构造 baseline 序列（固定的参考输入）
    device = next(model.parameters()).device
    baseline_seq = []
    for t in range(window_size):
        x_mean = torch.tensor(mean_x[t], dtype=torch.float32, device=device)
        # edge_index 取第一个样本的
        ei = samples[0][0][t].edge_index.to(device)
        baseline_seq.append(Data(x=x_mean, edge_index=ei))

    # 对采样样本计算归因，取均值作为基线
    attr_list = []
    for i, (seq, _) in enumerate(samples):
        try:
            attr = locator.compute_attribution(seq, baseline_seq)
            attr_list.append(attr)
        except Exception as e:
            logger.warning(f"[IDG] 第 {i} 个样本归因失败: {e}")
            continue

    if not attr_list:
        raise RuntimeError("[IDG] 所有样本归因均失败，请检查模型和数据")

    attr_ref = np.mean(attr_list, axis=0)   # (n_nodes,)
    logger.info(f"[IDG] 旧工况归因基线计算完毕，"
                f"节点数={n_nodes}, 均值={attr_ref.mean():.4f}, "
                f"最大={attr_ref.max():.4f}")

    return attr_ref, baseline_seq


# ─────────────────────────────────────────────────────────
# 在线阶段：实时漂移信号（对接 DriftDetector T4）
# ─────────────────────────────────────────────────────────
class IDGDriftSignal:
    """
    在线阶段：每隔 update_every 个有标签样本，重新计算当前工况归因，
    与旧工况基线 attr_ref 对比，输出：
      1. triggered (bool)          — 是否触发 T1_IDG 漂移信号
      2. drift_nodes (List[int])   — Top-K 漂移最严重的传感器节点索引
      3. node_deltas (np.ndarray)  — 每个节点的归因漂移量

    使用方式：
        signal = IDGDriftSignal(locator, attr_ref, baseline_seq, cfg)
        triggered, drift_nodes, deltas = signal.update(new_seq, has_label=True)
        if triggered:
            detector.receive_idg_signal(drift_nodes)
    """

    def __init__(self,
                 locator: IDGLocator,
                 attr_ref: np.ndarray,
                 baseline_seq: list,
                 cfg: IDGLocatorConfig = IDGLocatorConfig()):
        self.locator      = locator
        self.attr_ref     = attr_ref        # (n_nodes,)，旧工况基线
        self.baseline_seq = baseline_seq    # 固定 baseline 图序列
        self.cfg          = cfg

        self._labeled_count  = 0            # 已收到的有标签样本计数
        self._recent_attrs   = deque(maxlen=cfg.history_len)  # 最近归因历史（平滑用）
        self._last_triggered = False
        self._last_deltas    = np.zeros_like(attr_ref)
        self._last_drift_nodes: List[int] = []

    def update(self, sequence: list, has_label: bool = False
               ) -> Tuple[bool, List[int], np.ndarray]:
        """
        更新信号。每隔 update_every 个有标签样本触发一次归因计算。

        参数
        ----
        sequence  : List[Data]，当前时间步图序列
        has_label : 该样本是否有化验标签（只有有标签时才计入计数）

        返回
        ----
        triggered   : 是否检测到显著漂移
        drift_nodes : Top-K 漂移节点索引列表
        node_deltas : (n_nodes,) 每节点归因漂移量
        """
        if has_label:
            self._labeled_count += 1

        # 未达到更新频率，返回上次结果
        if self._labeled_count == 0 or \
                self._labeled_count % self.cfg.update_every != 0:
            return self._last_triggered, self._last_drift_nodes, self._last_deltas

        # 计算当前归因
        try:
            attr_new = self.locator.compute_attribution(sequence, self.baseline_seq)
        except Exception as e:
            logger.warning(f"[IDGDriftSignal] 归因计算失败: {e}")
            return self._last_triggered, self._last_drift_nodes, self._last_deltas

        self._recent_attrs.append(attr_new)

        # 平滑：取最近 history_len 次归因的均值
        attr_smooth = np.mean(self._recent_attrs, axis=0)   # (n_nodes,)

        # 计算节点级漂移量
        deltas  = np.abs(attr_smooth - self.attr_ref)       # (n_nodes,)
        n_nodes = len(deltas)

        # 判断是否触发：超过阈值的节点比例
        n_drifted = (deltas > self.cfg.attr_drift_thresh).sum()
        triggered = (n_drifted / n_nodes) > self.cfg.drift_ratio_thresh

        # Top-K 漂移节点
        top_k = min(self.cfg.top_k_nodes, n_nodes)
        drift_nodes = np.argsort(deltas)[::-1][:top_k].tolist()

        if triggered:
            logger.info(
                f"[T1_IDG] 归因漂移检测触发 | "
                f"漂移节点比例={n_drifted}/{n_nodes} | "
                f"Top-{top_k} 漂移节点={drift_nodes} | "
                f"最大漂移量={deltas.max():.4f}"
            )
        else:
            logger.debug(
                f"[T1_IDG] 归因漂移正常 | "
                f"最大漂移量={deltas.max():.4f} < 阈值{self.cfg.attr_drift_thresh}"
            )

        self._last_triggered  = triggered
        self._last_drift_nodes = drift_nodes
        self._last_deltas      = deltas

        return triggered, drift_nodes, deltas

    def get_drift_report(self) -> dict:
        """返回当前漂移状态的诊断报告"""
        return {
            "triggered":    self._last_triggered,
            "drift_nodes":  self._last_drift_nodes,
            "node_deltas":  self._last_deltas.tolist(),
            "max_delta":    float(self._last_deltas.max()),
            "mean_delta":   float(self._last_deltas.mean()),
            "labeled_count": self._labeled_count,
        }