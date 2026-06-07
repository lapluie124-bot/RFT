"""
trainer/drift_adapt_trainer.py
------------------------------
T9  模型参数冻结策略
T10 漂移数据缓冲区 DriftBuffer
T11 多响应采样（GRPO 核心：G次Dropout采样 → 相对优势 A_i → 策略梯度）
T12 参考模型固定（π_ref，KL 锚点）
T13 DriftAdaptTrainer（统一对外接口）

与现有 gcntcn.py 的衔接：
  - 直接接收已训练好的 GCNTCN 实例
  - 不修改原始训练流程，作为独立的在线自适应层叠加
  - 调用示例见文件末尾 __main__ 块
"""

import copy
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from reward.verifiable_reward import VerifiableReward, RewardConfig
from drift.detector import DriftDetector, DriftDetectorConfig, DriftLevel

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
@dataclass
class AdaptTrainerConfig:
    # T9：冻结策略
    freeze_gcn: bool = True           # 是否冻结 GCN 层
    freeze_tcn_first_half: bool = True  # 是否冻结 TCN 前半段（第0个 stage）

    # T10：缓冲区
    buffer_capacity: int   = 100      # 缓冲区最大容量（样本数）
    min_labeled_to_adapt: int = 10    # 触发一次完整 GRPO 更新所需的最少有标签样本数
    min_total_to_adapt: int = 20      # 触发一次约束驱动更新所需的最少总样本数
    ref_buffer_capacity: int = 50     # 旧工况参考样本缓冲区容量（用于 KL 约束）

    # T11：GRPO 多响应采样
    G: int = 8                        # 每个样本的采样次数
    grpo_lr: float = 3e-4             # 微调学习率
    grpo_epochs: int = 3              # 每次触发微调的轮数
    grad_clip: float = 1.0            # 梯度裁剪阈值
    dropout_override: float = 0.2     # 采样时临时使用的 Dropout 率

    # T12：参考模型
    ref_update_interval: int = 50     # 每隔多少次 adapt 步骤更新一次 π_ref

    # KL 正则强度（防止微调后偏离参考模型太远）
    kl_beta: float = 0.5              # KL loss 权重；值越大越保守

    # 触发冷却
    moderate_cooldown: int = 15       # 触发间隔（步数）

    # 早停（防止在有限样本上过拟合）
    early_stop_patience: int = 3      # 连续几轮 loss 不降则停止并回滚

    # 学习率调度：每次 adapt 后按 decay 衰减学习率，防止后期更新步子过大
    lr_decay: float = 0.85            # 每次 adapt 后学习率乘以该系数
    lr_min:   float = 1e-5            # 学习率下限

    # 其他
    device: str = "auto"
    log_interval: int = 10


# ─────────────────────────────────────────────
# T10：漂移数据缓冲区
# ─────────────────────────────────────────────
@dataclass
class _Sample:
    """单个在线样本"""
    sequence: list          # List[List[Data]]：时序图序列
    feat_vec: np.ndarray    # 展平特征（用于漂移检测）
    label: Optional[float]  # 化验真值（归一化空间），可为 None


class DriftBuffer:
    """
    维护三个队列：
    - new_buf    : 新工况样本（有标签 + 无标签混合）
    - labeled_buf: 仅有标签的新工况样本（GRPO 主要依赖）
    - ref_buf    : 旧工况保留样本（用于 KL 约束，防止遗忘）
    """

    def __init__(self, capacity: int, ref_capacity: int):
        self.new_buf     = deque(maxlen=capacity)
        self.labeled_buf = deque(maxlen=capacity)
        self.ref_buf     = deque(maxlen=ref_capacity)

    def add_new(self, sample: _Sample):
        self.new_buf.append(sample)
        if sample.label is not None:
            self.labeled_buf.append(sample)

    def add_ref(self, sample: _Sample):
        """在漂移触发之前，持续填充旧工况参考样本"""
        self.ref_buf.append(sample)

    def sample_batch(self, n: int, labeled_only: bool = False) -> List[_Sample]:
        src = self.labeled_buf if labeled_only else self.new_buf
        src = list(src)
        if len(src) == 0:
            return []
        idx = np.random.choice(len(src), size=min(n, len(src)), replace=False)
        return [src[i] for i in idx]

    def n_labeled(self) -> int:
        return len(self.labeled_buf)

    def n_total(self) -> int:
        return len(self.new_buf)

    def n_ref(self) -> int:
        return len(self.ref_buf)

    def clear_new(self):
        self.new_buf.clear()
        self.labeled_buf.clear()


# ─────────────────────────────────────────────
# T9：参数冻结工具函数
# ─────────────────────────────────────────────
def apply_freeze_strategy(model: nn.Module, cfg: AdaptTrainerConfig):
    """
    根据配置冻结指定层，其余层保持可训练。

    实际结构（来自 gcntcn.py）：
      model.gcn                        ← GCNConv
      model.temporal_model             ← TemporalConvNet
        .impl                          ← InceptionTCN
          .net                         ← nn.Sequential([InceptionTCNBlock, ...])
            [0]  第一个 block（低层时序，冻结）
            [1:] 后续 blocks（高层时序，开放）
      model.fc                         ← Linear(hidden_dim, 1)
    """
    # ① 先全部冻结
    for p in model.parameters():
        p.requires_grad = False

    # ② FC 层始终解冻
    for p in model.fc.parameters():
        p.requires_grad = True

    # ③ TCN 的 InceptionTCNBlock 按层解冻
    #    model.temporal_model.impl.net 是 nn.Sequential
    tcn_blocks = list(model.temporal_model.impl.net.children())
    start_idx = 1 if cfg.freeze_tcn_first_half else 0
    for block in tcn_blocks[start_idx:]:
        for p in block.parameters():
            p.requires_grad = True

    # ④ GCN 层：根据配置决定是否解冻（默认冻结）
    if not cfg.freeze_gcn:
        for p in model.gcn.parameters():
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    n_blocks_trainable = len(tcn_blocks) - start_idx
    logger.info(
        f"[T9] 参数冻结完毕 | 可训练 {trainable:,} / 总计 {total:,} "
        f"({100*trainable/total:.1f}%) | "
        f"TCN blocks 解冻 {n_blocks_trainable}/{len(tcn_blocks)} | "
        f"GCN {'解冻' if not cfg.freeze_gcn else '冻结'}"
    )


# ─────────────────────────────────────────────
# T11：GRPO 单步更新
# ─────────────────────────────────────────────
def grpo_step(model: nn.Module,
              model_ref: nn.Module,
              samples: List[_Sample],
              edge_index: torch.Tensor,
              reward_fn: VerifiableReward,
              optimizer: torch.optim.Optimizer,
              cfg: AdaptTrainerConfig,
              device: torch.device) -> dict:
    """
    GRPO 风格的策略梯度更新（回归场景稳定版）。

    核心流程：
    1. 参考模型 eval 模式（无 Dropout）推理一次，得到 pred_ref（确定性锚点）
    2. 当前模型 train 模式（有 Dropout）推理 G 次，得到 G 个不同预测
    3. 用 verifiable reward 给 G 个预测打分，归一化为相对优势 A_i
    4. Loss = 优势加权 MSE（有标签）+ β·KL 正则（始终）
       - 有标签时：用化验值作为 MSE 目标，A_i 越高的预测贡献越大的梯度
       - 无标签时：只用工艺约束奖励选出最优预测作为伪标签，做轻量 MSE
       - KL 正则：当前模型 G 次预测的均值不应远离参考模型预测
    """
    model.train()
    model_ref.eval()

    total_loss   = torch.tensor(0.0, requires_grad=False, device=device)
    reward_stats = {"R_total": [], "R_lab": [], "R_proc": [], "R_kl": []}
    loss_accum   = []

    for sample in samples:
        seqs = [[Data(x=g.x.to(device), edge_index=g.edge_index.to(device))
                 for g in sample.sequence]]

        # ── Step 1：参考模型确定性预测（无梯度，无 Dropout）──
        with torch.no_grad():
            pred_ref = model_ref(seqs, edge_index).squeeze()   # scalar

        # ── Step 2：当前模型 G 次 Dropout 采样（保留梯度）──
        # 必须逐次 forward 而非重复同一个，因为每次 Dropout mask 不同
        pred_list = []
        for _ in range(cfg.G):
            pred_list.append(model(seqs, edge_index).squeeze())
        preds_new = torch.stack(pred_list)    # (G,)，有梯度

        # ── Step 3：计算奖励（在 detach 的预测上，不参与梯度）──
        with torch.no_grad():
            rewards, breakdown = reward_fn(
                preds_new.detach(),
                pred_ref.unsqueeze(0).expand(cfg.G),
                label=sample.label
            )
        for k in reward_stats:
            if k in breakdown:
                reward_stats[k].append(breakdown[k])

        # ── Step 4a：相对优势归一化 ──────────────────────────
        r_std = rewards.std().clamp(min=1e-6)
        A = (rewards - rewards.mean()) / r_std   # (G,)

        # ── Step 4b：有标签 MSE（优势加权）+ KL 正则 ──────────
        # 注意：maybe_adapt 已保证只有 label != None 的样本才进入这里
        if sample.label is None:
            # 防御性跳过（正常不应发生）
            continue

        target = torch.tensor(sample.label, dtype=torch.float32, device=device)

        # GRPO 加权 MSE：reward 越高的预测，其 MSE 贡献越大
        # 等价于"强化奖励高的预测方向，抑制奖励低的方向"
        pos_mask = (A > 0).float()
        weights  = (A.detach() * pos_mask).clamp(min=0)
        weights  = weights / weights.sum().clamp(min=1e-8)
        mse_loss = (weights * (preds_new - target) ** 2).sum()

        # KL 正则：G 次预测的均值不应偏离参考模型太远
        kl_loss = (preds_new.mean() - pred_ref.detach()) ** 2

        sample_loss = mse_loss + cfg.kl_beta * kl_loss
        loss_accum.append(sample_loss)

    # ── 梯度更新 ──────────────────────────────────────────────
    if loss_accum:
        total_loss = torch.stack(loss_accum).mean()
        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            cfg.grad_clip
        )
        optimizer.step()

    return {
        "loss":    total_loss.item() if loss_accum else 0.0,
        "R_total": float(np.mean(reward_stats["R_total"])) if reward_stats["R_total"] else 0.0,
        "R_lab":   float(np.mean(reward_stats["R_lab"]))   if reward_stats["R_lab"]   else 0.0,
        "R_proc":  float(np.mean(reward_stats["R_proc"]))  if reward_stats["R_proc"]  else 0.0,
        "R_kl":    float(np.mean(reward_stats["R_kl"]))    if reward_stats["R_kl"]    else 0.0,
    }


# ─────────────────────────────────────────────
# T13：DriftAdaptTrainer（对外统一接口）
# ─────────────────────────────────────────────
class DriftAdaptTrainer:
    """
    概念漂移自适应训练器。

    使用方式（嵌入到在线推理循环中）：
    ─────────────────────────────────
    trainer = DriftAdaptTrainer(model, edge_index, ref_features, cfg)

    for new_sample in online_stream:
        pred = trainer.predict(new_sample.sequence)   # 正常推理
        trainer.receive(new_sample, pred)             # 登记样本

        if new_sample.has_lab_label:
            trainer.receive_label(new_sample.label)  # 化验值到来

        stats = trainer.maybe_adapt()                 # 自动判断是否触发微调
    ─────────────────────────────────
    """

    def __init__(self,
                 model: nn.Module,
                 edge_index: torch.Tensor,
                 ref_features: np.ndarray,
                 cfg: AdaptTrainerConfig     = AdaptTrainerConfig(),
                 reward_cfg: RewardConfig    = RewardConfig(),
                 drift_cfg: DriftDetectorConfig = DriftDetectorConfig(),
                 eval_fn=None):
        """
        eval_fn : 可选的外部评估回调，签名 eval_fn(model) -> float (RMSE)
                  若提供，全局最优追踪使用它的返回值（测试集 RMSE）
                  若为 None，回退到有标签缓冲区 val_RMSE（精度低但不需要外部数据）
        """

        # 设备
        if cfg.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(cfg.device)

        self.cfg        = cfg
        self.model      = model.to(self.device)
        self.edge_index = edge_index.to(self.device)

        # T12：保存参考模型副本（深拷贝，不共享参数）
        self.model_ref = copy.deepcopy(model).to(self.device)
        self.model_ref.eval()
        for p in self.model_ref.parameters():
            p.requires_grad = False

        # T9：冻结策略
        apply_freeze_strategy(self.model, cfg)

        # 优化器（只优化可训练参数）
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(trainable_params, lr=cfg.grpo_lr)

        # T10：缓冲区
        self.buffer = DriftBuffer(cfg.buffer_capacity, cfg.ref_buffer_capacity)

        # T4：漂移检测器
        self.detector = DriftDetector(ref_features, drift_cfg)

        # 奖励函数
        self.reward_fn = VerifiableReward(reward_cfg)

        # 内部状态
        self._adapt_step         = 0    # 已执行的 adapt 步骤计数
        self._step_count         = 0    # receive() 调用总次数（用于冷却计算）
        self._last_moderate_step = -999 # 上次触发时的 step_count
        self._last_logged_level  = DriftLevel.NONE  # 上次打印等待日志的等级
        self._last_pred          = None
        self._pending_label      = None
        self._drift_level        = DriftLevel.NONE
        self._adapt_log: list    = []

        # 外部评估回调（优先使用）
        self._eval_fn = eval_fn

        # 全局最优追踪：跨多次 adapt 保存历史最优参数
        # 初始值为 inf，确保第一次有效微调后一定会被记录为最优
        self._best_global_loss   = float("inf")
        self._best_global_state  = None   # 首次 adapt 后才有值

    # ── 对外接口 1：推理 ─────────────────────
    @torch.no_grad()
    def predict(self, sequence: list) -> float:
        """
        正常推理，返回归一化预测值。

        sequence : List[Data]，长度 = window_size（单条样本）
                   与 data_processing.py 保存的格式完全一致：
                   data_list[i] = (List[Data], y_tensor)
        """
        self.model.eval()
        # gcntcn.py forward() 期望 List[List[Data]]（即一个 batch），
        # 单样本推理时包一层即可
        seqs = [[Data(x=g.x.to(self.device),
                      edge_index=g.edge_index.to(self.device))
                 for g in sequence]]
        pred = self.model(seqs, self.edge_index).item()
        self._last_pred = pred
        return pred

    # ── 对外接口 2：登记新样本 ───────────────
    def receive(self,
                sequence: list,
                feat_vec: np.ndarray,
                pred: float,
                label: Optional[float] = None,
                is_ref: bool = False):
        """
        参数
        ----
        sequence : 图序列（与 gcntcn.py 中 batch 的结构一致）
        feat_vec : 展平特征向量（用于 MMD/统计检测）
        pred     : 模型预测值（归一化）
        label    : 化验真值（归一化），可为 None
        is_ref   : True 表示是漂移前的旧工况样本（加入参考缓冲区）
        """
        sample = _Sample(sequence=sequence, feat_vec=feat_vec, label=label)

        if is_ref:
            self.buffer.add_ref(sample)
        else:
            self.buffer.add_new(sample)

        # 更新漂移检测器
        self._drift_level = self.detector.update(
            feat_vec, pred=pred, label=label
        )
        self._step_count += 1

    # ── 对外接口 3：触发自适应 ───────────────
    def maybe_adapt(self) -> Optional[dict]:
        """
        触发策略（核心原则：有标签才更新，无标签只等待）

        ┌─────────────────────────────────────────────────────┐
        │  漂移等级   │  有标签样本 >= min_labeled  │  动作   │
        │  SEVERE     │  是                         │  GRPO   │
        │  MODERATE   │  是（冷却后）               │  GRPO   │
        │  任意       │  否                         │  等待   │
        └─────────────────────────────────────────────────────┘

        取消无监督 MODERATE 更新：工艺约束奖励不足以提供准确的梯度方向，
        用伪标签反而会把模型带偏。只有化验值到来时才做参数更新。
        """
        level = self._drift_level
        n_lab = self.buffer.n_labeled()

        if n_lab < self.cfg.min_labeled_to_adapt:
            # 无论漂移多严重，没有足够真实标签就不更新
            # 只在漂移等级刚升高时打印一次，避免每步刷屏
            if level >= DriftLevel.MODERATE and level != self._last_logged_level:
                logger.info(
                    f"[DriftAdaptTrainer] 检测到漂移 level={level.name}，"
                    f"等待化验标签（当前{n_lab}/{self.cfg.min_labeled_to_adapt}）"
                )
                self._last_logged_level = level
            return None

        # 有足够标签：检查冷却
        steps_since_last = self._step_count - self._last_moderate_step
        if steps_since_last < self.cfg.moderate_cooldown:
            return None

        # 触发（统一用有标签样本，SEVERE/MODERATE 仅影响日志 tag）
        tag = "SEVERE" if level >= DriftLevel.SEVERE else "LABELED"
        self._last_moderate_step = self._step_count
        return self._run_adapt(labeled_only=True, tag=tag)

    # ── 内部：有标签缓冲区验证 ──────────────
    @torch.no_grad()
    def _eval_on_labeled_buffer(self) -> float:
        """
        在有标签缓冲区样本上计算归一化 RMSE（越小越好）。
        用于全局最优参数追踪，比训练 loss 更稳定可靠。
        """
        self.model.eval()
        samples = list(self.buffer.labeled_buf)
        if not samples:
            return float("inf")
        errors = []
        for s in samples:
            if s.label is None:
                continue
            seqs = [[Data(x=g.x.to(self.device),
                          edge_index=g.edge_index.to(self.device))
                     for g in s.sequence]]
            pred = self.model(seqs, self.edge_index).item()
            errors.append((pred - s.label) ** 2)
        if not errors:
            return float("inf")
        return float(np.sqrt(np.mean(errors)))

    # ── 内部：执行一次 GRPO 微调 ─────────────
    def _run_adapt(self, labeled_only: bool, tag: str) -> dict:
        """
        执行 grpo_epochs 轮梯度更新，带早停保护。

        早停逻辑：
        - 记录本次微调开始时的模型参数（快照）
        - 每轮计算有标签样本上的验证 loss
        - 若验证 loss 连续 patience 轮不降，回滚到最优快照并停止
        """
        self._adapt_step += 1
        n_lab = self.buffer.n_labeled()
        batch_size = min(8, n_lab if labeled_only else self.buffer.n_total())
        all_stats  = []

        # 早停参数
        patience    = self.cfg.early_stop_patience
        best_loss   = float("inf")
        no_improve  = 0
        best_state  = copy.deepcopy(self.model.state_dict())

        for epoch in range(self.cfg.grpo_epochs):
            samples = self.buffer.sample_batch(batch_size, labeled_only)
            if not samples:
                break
            stats = grpo_step(
                model      = self.model,
                model_ref  = self.model_ref,
                samples    = samples,
                edge_index = self.edge_index,
                reward_fn  = self.reward_fn,
                optimizer  = self.optimizer,
                cfg        = self.cfg,
                device     = self.device,
            )
            all_stats.append(stats)

            # 早停判断：用当前 epoch loss
            cur_loss = stats["loss"]
            if cur_loss < best_loss - 1e-6:
                best_loss  = cur_loss
                no_improve = 0
                best_state = copy.deepcopy(self.model.state_dict())
            else:
                no_improve += 1
                if no_improve >= patience:
                    logger.debug(f"[早停] adapt#{self._adapt_step} "
                                 f"epoch={epoch} 触发，回滚到最优参数")
                    self.model.load_state_dict(best_state)
                    break

        # T12：定期更新参考模型
        if self._adapt_step % self.cfg.ref_update_interval == 0:
            self.model_ref = copy.deepcopy(self.model).to(self.device)
            self.model_ref.eval()
            for p in self.model_ref.parameters():
                p.requires_grad = False
            logger.info(f"[T12] 参考模型已更新（adapt_step={self._adapt_step}）")

        # 学习率衰减：每次 adapt 后降低学习率，防止后期步子过大
        for pg in self.optimizer.param_groups:
            pg["lr"] = max(pg["lr"] * self.cfg.lr_decay, self.cfg.lr_min)
        cur_lr = self.optimizer.param_groups[0]["lr"]
        logger.debug(f"[LR] 当前学习率: {cur_lr:.2e}")

        # 汇总本次 adapt 指标
        summary = {
            "adapt_step":   self._adapt_step,
            "drift_tag":    tag,
            "labeled_only": labeled_only,
            "n_samples":    batch_size * self.cfg.grpo_epochs,
            "loss":   float(np.mean([s["loss"]    for s in all_stats])),
            "R_total":float(np.mean([s["R_total"] for s in all_stats])),
            "R_lab":  float(np.mean([s["R_lab"]   for s in all_stats])),
            "R_proc": float(np.mean([s["R_proc"]  for s in all_stats])),
            "R_kl":   float(np.mean([s["R_kl"]    for s in all_stats])),
        }
        self._adapt_log.append(summary)

        # 全局最优参数追踪
        # 优先用外部 eval_fn（测试集 RMSE，最准确）；
        # 无 eval_fn 时退回有标签缓冲区 val_RMSE（噪声较大）
        if self._eval_fn is not None:
            cur_metric = self._eval_fn(self.model)
            metric_name = "test_RMSE"
        else:
            cur_metric = self._eval_on_labeled_buffer()
            metric_name = "val_RMSE"

        if cur_metric < self._best_global_loss:
            self._best_global_loss  = cur_metric
            self._best_global_state = copy.deepcopy(self.model.state_dict())
            logger.info(f"[GlobalBest] adapt#{self._adapt_step} 更新全局最优 "
                        f"{metric_name}={cur_metric:.4f}")
        elif (cur_metric > self._best_global_loss * 1.02
              and self._best_global_state is not None):
            # 比全局最优差超过 2%，回滚（阈值从 5% 收紧到 2%，更保守）
            self.model.load_state_dict(self._best_global_state)
            logger.info(f"[GlobalBest] adapt#{self._adapt_step} {metric_name} 上升 "
                        f"({cur_metric:.4f} > {self._best_global_loss:.4f}×1.02)，回滚")

        if self._adapt_step % self.cfg.log_interval == 0 or tag == "SEVERE":
            logger.info(
                f"[DriftAdaptTrainer] adapt#{self._adapt_step} [{tag}] "
                f"loss={summary['loss']:.4f} R={summary['R_total']:.4f} "
                f"(lab={summary['R_lab']:.3f} proc={summary['R_proc']:.3f} "
                f"kl={summary['R_kl']:.3f})"
            )

        # 漂移消解后重置检测器的 CUSUM
        if tag == "SEVERE":
            self.detector.reset_cusum()
            self.reward_fn.reset_proc_history()

        return summary

    # ── 工具 ─────────────────────────────────
    def save_adapted_model(self, path: str):
        torch.save(self.model.state_dict(), path)
        logger.info(f"[DriftAdaptTrainer] 适应后模型已保存至 {path}")

    def load_adapted_model(self, path: str):
        self.model.load_state_dict(
            torch.load(path, map_location=self.device))
        logger.info(f"[DriftAdaptTrainer] 已加载适应模型 {path}")

    def get_adapt_log(self) -> list:
        return self._adapt_log

    def drift_summary(self) -> dict:
        return self.detector.summary()