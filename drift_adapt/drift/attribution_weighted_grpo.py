"""
drift/attribution_weighted_grpo.py
------------------------------------
实验三：IDG 归因驱动的节点加权 GRPO

核心思想：
  GCNTCN.forward() 里有一步关键操作：
    pooled = torch.mean(gcn_out, dim=0)   # (n_nodes, hidden) → (hidden,)
  这一步把所有节点的 GCN 嵌入等权平均，节点信息在这里被混合。
  之后的 TCN 和 FC 看到的只是全局平均，无法区分哪个节点贡献了多少。

  IDG 归因告诉我们节点 1、6、2 的漂移最严重——意味着这些节点在
  旧工况和新工况之间的映射关系变化最大，需要更多的梯度去修正。

  改造方案：把等权平均池化替换为归因加权池化：
    pooled = Σ w_i * gcn_out[i]   其中 w_i ∝ attr_new[i]

  这样高漂移节点的嵌入在池化后贡献更大，梯度反向传播时也流向
  这些节点更多，相当于让优化过程自动聚焦在需要修正的地方。

  与 IDG importance factor 的对应关系：
    IDG 论文的 IF(α) = ∂F/∂α，用来对路径上不同位置的梯度加权。
    这里的 w_i = softmax(attr_new / τ)，用来对不同节点的梯度加权。
    两者都是"按对输出的实际贡献来分配梯度权重"的同一思想。

对外接口：
  AttributionWeightedForward  — 替换 GCNTCN.forward 中的池化逻辑
  AttrWeightedGRPOStep        — 完整的归因加权 GRPO 更新步骤
  compute_node_weights()      — 把归因值转为池化权重
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, List
from torch_geometric.data import Data
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
@dataclass
class AttrWeightedConfig:
    # 归因权重温度参数：τ 越小权重越集中在高归因节点，越大越接近均匀
    temperature: float = 0.3

    # 最小权重下限：防止低归因节点被完全忽略（数值稳定性）
    min_weight: float = 0.05

    # GRPO 参数
    G: int = 8                   # 采样次数
    kl_beta: float = 0.5         # KL 正则权重
    grad_clip: float = 1.0       # 梯度裁剪
    early_patience: int = 3      # 早停耐心


# ─────────────────────────────────────────────
# 工具：把归因值转为节点池化权重
# ─────────────────────────────────────────────
def compute_node_weights(attr_new: np.ndarray,
                          attr_ref: np.ndarray,
                          cfg: AttrWeightedConfig) -> torch.Tensor:
    """
    把 IDG 归因漂移量转为节点池化权重。

    步骤：
    1. 计算节点归因漂移量 delta = |attr_new - attr_ref|
    2. 用 softmax(delta / τ) 归一化，τ 控制集中程度
    3. 裁剪到 [min_weight, 1]，再重归一化

    参数
    ----
    attr_new : (n_nodes,) 当前工况归因
    attr_ref : (n_nodes,) 旧工况基线归因
    cfg      : 配置

    返回
    ----
    weights : torch.Tensor, shape (n_nodes,)，归一化到求和=1
    """
    delta = np.abs(attr_new - attr_ref).astype(np.float32)  # (n_nodes,)

    # 归一化 delta 避免数值问题
    delta_max = delta.max()
    if delta_max > 1e-8:
        delta = delta / delta_max

    # softmax 温度加权
    delta_t = torch.tensor(delta, dtype=torch.float32)
    weights  = F.softmax(delta_t / cfg.temperature, dim=0)  # (n_nodes,)

    # 下限裁剪
    weights  = torch.clamp(weights, min=cfg.min_weight)
    weights  = weights / weights.sum()                       # 重归一化

    logger.debug(f"[节点权重] max={weights.max():.3f} "
                 f"min={weights.min():.3f} "
                 f"entropy={-(weights * weights.log()).sum():.3f}")
    return weights


# ─────────────────────────────────────────────
# 归因加权 forward（替换 GCNTCN 的池化步骤）
# ─────────────────────────────────────────────
def forward_with_attr_weights(model: nn.Module,
                               sequences: list,
                               edge_index: torch.Tensor,
                               node_weights: torch.Tensor) -> torch.Tensor:
    """
    用归因加权池化替代等权均值池化的前向传播。

    原始 GCNTCN.forward 中：
        pooled = torch.mean(gcn_out, dim=0)       # 等权平均

    替换为：
        pooled = (gcn_out * w.unsqueeze(1)).sum(0) # 归因加权求和

    其中 w = node_weights，高漂移节点权重更大。

    参数
    ----
    model        : GCNTCN 实例
    sequences    : List[List[Data]]，batch
    edge_index   : (2, E)
    node_weights : (n_nodes,)，已归一化

    返回
    ----
    output : (batch_size,) 预测值
    """
    device = next(model.parameters()).device
    w = node_weights.to(device)          # (n_nodes,)

    graph_embeddings = []
    for t in range(model.window_size):
        x_list     = [seq[t].x for seq in sequences]
        gcn_out_list = [model.gcn(x.to(device), edge_index.to(device))
                        for x in x_list]
        # 归因加权池化：(n_nodes, hidden) × (n_nodes, 1) → (hidden,)
        pooled = [(gcn_out * w.unsqueeze(1)).sum(0)
                  for gcn_out in gcn_out_list]
        graph_embeddings.append(torch.stack(pooled))  # (B, hidden)

    x_seq = torch.stack(graph_embeddings, dim=1)      # (B, T, hidden)
    x_seq = model.temporal_model(x_seq)
    return model.fc(x_seq[:, -1, :]).squeeze(-1)      # (B,)


# ─────────────────────────────────────────────
# 归因加权 GRPO 更新步骤
# ─────────────────────────────────────────────
def attr_weighted_grpo_step(model: nn.Module,
                             model_ref: nn.Module,
                             samples: list,
                             edge_index: torch.Tensor,
                             node_weights: torch.Tensor,
                             optimizer: torch.optim.Optimizer,
                             cfg: AttrWeightedConfig,
                             device: torch.device) -> dict:
    """
    归因加权的 GRPO 更新步骤。

    与原始 grpo_step 的唯一区别：
      forward 时使用 forward_with_attr_weights 替代 model()
      → 高漂移节点的嵌入在池化时权重更大
      → backward 时这些节点的 GCN 权重收到更大梯度

    参数
    ----
    samples      : List[(_Sample 或等价结构)]
    node_weights : (n_nodes,) 归因加权，由 compute_node_weights() 生成

    返回
    ----
    dict: loss, R_total 等指标
    """
    model.train()
    model_ref.eval()

    loss_accum = []
    reward_list = []

    for sample in samples:
        seq, label = sample   # (List[Data], float)
        seqs = [[Data(x=g.x.to(device), edge_index=g.edge_index.to(device))
                 for g in seq]]

        # 参考模型（等权池化，无梯度）
        with torch.no_grad():
            pred_ref = forward_with_attr_weights(
                model_ref, seqs, edge_index, node_weights).item()

        # 当前模型 G 次采样（归因加权池化，保留梯度）
        preds = torch.stack([
            forward_with_attr_weights(model, seqs, edge_index, node_weights)
            for _ in range(cfg.G)
        ])  # (G,)

        # 奖励：化验值误差
        target  = torch.tensor(label, dtype=torch.float32, device=device)
        rewards = torch.exp(-((preds.detach() - target) ** 2) / 0.05)

        # GRPO 相对优势
        A       = (rewards - rewards.mean()) / rewards.std().clamp(min=1e-6)
        pos_mask = (A > 0).float()
        weights  = (A.detach() * pos_mask).clamp(min=0)
        weights  = weights / weights.sum().clamp(min=1e-8)

        # 损失 = 优势加权 MSE + KL 正则
        mse_loss = (weights * (preds - target) ** 2).sum()
        kl_loss  = (preds.mean() - pred_ref) ** 2
        loss     = mse_loss + cfg.kl_beta * kl_loss

        loss_accum.append(loss)
        reward_list.append(rewards.mean().item())

    if not loss_accum:
        return {"loss": 0.0, "R_total": 0.0}

    total_loss = torch.stack(loss_accum).mean()
    optimizer.zero_grad()
    total_loss.backward()
    nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        cfg.grad_clip
    )
    optimizer.step()

    return {
        "loss":    total_loss.item(),
        "R_total": float(np.mean(reward_list)),
    }
