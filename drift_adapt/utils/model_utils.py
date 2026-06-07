"""
utils/model_utils.py — T9 模型参数冻结/解冻工具

冻结策略：
  - GCN 层完全冻结（保留传感器拓扑先验，漂移时拓扑关系通常不变）
  - TCN 前 N 个 stage 冻结（低层时序特征相对稳定）
  - TCN 后段 + FC 层可训练（高层语义映射需要适应新工况）
"""

import copy
import torch
import torch.nn as nn
from typing import List, Dict


def freeze_gcn(model: nn.Module) -> List[str]:
    """
    冻结 model.gcn 的所有参数。
    对应原始 GCNTCN 中的 self.gcn = GCNConv(...)。

    Returns:
        被冻结的参数名列表
    """
    frozen = []
    if not hasattr(model, "gcn"):
        return frozen
    for name, param in model.gcn.named_parameters():
        param.requires_grad = False
        frozen.append(f"gcn.{name}")
    return frozen


def freeze_tcn_stages(model: nn.Module, n_stages: int) -> List[str]:
    """
    冻结 TCN 前 n_stages 个 InceptionTCNBlock。

    对应 model.temporal_model.impl.net（InceptionTCN 内部的 Sequential）。

    Args:
        model:    GCNTCN 实例
        n_stages: 冻结前 N 个 stage，0 = 不冻结任何 stage

    Returns:
        被冻结的参数名列表
    """
    frozen = []
    if n_stages <= 0:
        return frozen
    try:
        net = model.temporal_model.impl.net   # Sequential of InceptionTCNBlock
    except AttributeError:
        return frozen

    for i, block in enumerate(net):
        if i >= n_stages:
            break
        for name, param in block.named_parameters():
            param.requires_grad = False
            frozen.append(f"temporal_model.impl.net.{i}.{name}")
    return frozen


def unfreeze_all(model: nn.Module) -> int:
    """解冻所有参数，返回解冻数量"""
    count = 0
    for param in model.parameters():
        if not param.requires_grad:
            param.requires_grad = True
            count += 1
    return count


def get_trainable_param_count(model: nn.Module) -> Dict[str, int]:
    """统计可训练与冻结参数数量"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}


def apply_freeze_strategy(
    model: nn.Module,
    freeze_gcn_flag: bool = True,
    freeze_tcn_stages: int = 1,
) -> Dict:
    """
    T9 一键应用冻结策略的入口函数。

    Args:
        model:             GCNTCN 实例
        freeze_gcn_flag:   是否冻结 GCN 层
        freeze_tcn_stages: 冻结 TCN 前 N 个 stage

    Returns:
        包含冻结信息的字典
    """
    frozen_params = []
    if freeze_gcn_flag:
        frozen_params.extend(freeze_gcn(model))
    if freeze_tcn_stages > 0:
        frozen_params.extend(
            freeze_tcn_stages_fn(model, freeze_tcn_stages)
        )
    counts = get_trainable_param_count(model)
    return {
        "frozen_param_names": frozen_params,
        "n_frozen_names": len(frozen_params),
        **counts,
    }


# 修复名称冲突
def freeze_tcn_stages_fn(model: nn.Module, n_stages: int) -> List[str]:
    return freeze_tcn_stages(model, n_stages)
