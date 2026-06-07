"""
data_processing_retrain.py
--------------------------
重训实验专用数据预处理脚本

与原始 data_processing.py 的核心区别：
  原始版：只处理旧工况数据（三氟乙醇精馏1.1-3.30.xlsx），按 7:1.5:1.5 划分
  本版本：把旧工况原始特征 + 注入漂移后的特征合并，用统一 scaler 归一化，
          再按 7:1.5:1.5 划分，确保重训模型同时见过两种工况

关键设计：
  1. 漂移注入在原始特征空间（归一化之前）进行，shift=0.15 对应原始量程的偏移
  2. 合并后统一 fit_transform，避免旧/新数据尺度不一致
  3. 标签（TFE 含量）不注入漂移——概念漂移的定义就是输入变了但标签标准不变
  4. 保存路径与原始数据隔离（retrain_processed_data/），不覆盖原始预处理结果

运行（在 RFT/data/ 目录下执行）：
    python data_processing_retrain.py
"""

import os
import re
import sys
import json
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta

from config import load_config

# ─────────────────────────────────────────────
# 全局参数（与原始 data_processing.py 保持一致）
# ─────────────────────────────────────────────
config      = load_config()
WINDOW_SIZE = config["window_size"]

TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

STEP_SIZE     = 1
TARGET_OFFSET = 1
NORMALIZE     = True

OUTPUT_DIR = './retrain_processed_data'   # 即 RFT/data/retrain_processed_data/

# 旧工况：原始静态模型的三个训练文件
OLD_FILE_PATHS = [
    '三氟乙醇精馏4.25-6.29.xlsx',
    '三氟乙醇精馏7.01-8.13.xlsx',
    '三氟乙醇精馏8.13-9.26.xlsx'
]

# 新工况：1月至3月的数据，注入漂移后模拟季节/原料变化
NEW_FILE_PATHS = ['三氟乙醇精馏1.1-3.30.xlsx']

NODE_FEATURES = [
    '时间', '蒸汽开度/%', '釜温', '中温', '顶温', '回流比',
    '精馏釜液位/cm', 'V02121A液位/cm', 'V02122A液位/cm',
    'V02123A液位/cm', 'V02123B液位/cm'
]
EDGE_LIST = [
    ("精馏釜液位/cm", "中温"), ("精馏釜液位/cm", "顶温"),
    ("釜温", "中温"), ("釜温", "顶温"),
    ("蒸汽开度/%", "中温"), ("蒸汽开度/%", "顶温"),
    ("中温", "顶温"), ("中温", "回流比"), ("顶温", "回流比"),
    ("回流比", "V02121A液位/cm"), ("回流比", "V02122A液位/cm"),
    ("回流比", "V02123A液位/cm"), ("回流比", "V02123B液位/cm"),
    ("中温", "V02121A液位/cm"), ("中温", "V02122A液位/cm"),
    ("中温", "V02123A液位/cm"), ("中温", "V02123B液位/cm"),
    ("顶温", "V02121A液位/cm"), ("顶温", "V02122A液位/cm"),
    ("顶温", "V02123A液位/cm"), ("顶温", "V02123B液位/cm"),
    ("V02122A液位/cm", "中温"), ("V02122A液位/cm", "顶温")
]
TARGET_NODE = '取样结果_TFE'
TIME_COL    = '时间'

# 漂移注入参数（与实验三保持完全一致）
DRIFT_SHIFT     = 0.15
DRIFT_NOISE_STD = 0.05
DRIFT_SEED      = 42


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────
def extract_hour_from_time_str(val):
    try:
        t = pd.to_datetime(val, format="%H:%M:%S", errors="coerce")
        if pd.isnull(t):
            return np.nan
        return t.hour
    except Exception:
        return np.nan


def _parse_time(time_str, sheet_name):
    if not time_str:
        return None
    match = re.match(r'(\d{2})(\d{3})', sheet_name[:5])
    if not match:
        return None
    year        = int(match.group(1)) + 2000
    day_of_year = int(match.group(2))
    sheet_date  = datetime(year, 1, 1) + timedelta(days=day_of_year - 1)
    try:
        t = datetime.strptime(time_str, '%H:%M:%S').time()
    except ValueError:
        t = datetime.strptime(time_str, '%H:%M').time()
    return datetime.combine(sheet_date, t)


# ─────────────────────────────────────────────
# 第一步：加载并预处理原始数据（与原始脚本完全一致）
# ─────────────────────────────────────────────
def load_raw_data(file_paths):
    all_data = []
    for file_path in file_paths:
        if not os.path.exists(file_path):
            print(f"警告：文件不存在，已跳过 -> {file_path}")
            continue
        excel_file = pd.ExcelFile(file_path)
        file_name  = os.path.basename(file_path)
        for sheet_name in excel_file.sheet_names:
            try:
                df = excel_file.parse(sheet_name)
                df.columns = [col.replace(' ', '').strip() for col in df.columns]
            except Exception as e:
                print(f"读取工作表 {sheet_name} 失败: {e}")
                continue
            if TIME_COL not in df.columns:
                continue
            try:
                df[TIME_COL] = df[TIME_COL].astype(str).apply(
                    lambda x: _parse_time(x.strip(), sheet_name))
            except Exception:
                continue

            prev_time, valid_indices = None, []
            for i, row in df.iterrows():
                ct = row[TIME_COL]
                if pd.isna(ct): continue
                if prev_time is not None and ct < prev_time:
                    ct += timedelta(days=1)
                    df.at[i, TIME_COL] = ct
                prev_time = ct
                valid_indices.append(i)
            df = df.loc[valid_indices].reset_index(drop=True)
            if len(df) < 5: continue
            all_data.append(df)

    if not all_data:
        raise ValueError("没有成功加载任何数据")
    return pd.concat(all_data, ignore_index=True)


def preprocess_df(raw_df):
    """把原始 DataFrame 处理为特征矩阵和标签序列（归一化之前）"""
    df = raw_df.copy()
    df['time_delta_hours'] = np.arange(len(df)) * 1.0
    df['time_diff_hours']  = 1.0

    if '回流比' in df.columns:
        df['回流比'] = df['回流比'].astype(str).apply(extract_hour_from_time_str)

    for col in df.columns:
        if col != TIME_COL:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df.fillna(0.0, inplace=True)

    if TARGET_NODE not in df.columns:
        raise ValueError(f"目标节点 {TARGET_NODE} 不存在")

    feature_cols = [col for col in
                    NODE_FEATURES + ['time_delta_hours', 'time_diff_hours']
                    if col in df.columns
                    and col != TARGET_NODE
                    and col != TIME_COL]    # 排除时间列，Timestamp 无法被 scaler 处理

    features = df[feature_cols].values          # (N, n_feat)，原始尺度
    targets  = df[TARGET_NODE].values           # (N,)，原始尺度
    return features, targets, feature_cols


# ─────────────────────────────────────────────
# 第二步：注入漂移（在原始特征空间操作）
# ─────────────────────────────────────────────
def inject_drift_to_features(features: np.ndarray,
                              shift: float     = DRIFT_SHIFT,
                              noise_std: float = DRIFT_NOISE_STD,
                              seed: int        = DRIFT_SEED) -> np.ndarray:
    """
    对特征矩阵注入系统性偏移 + 高斯噪声。
    标签不动——这正是概念漂移的定义：输入分布变了，但目标映射的物理标准不变。

    注意：这里在归一化之前操作，shift=0.15 对应的是归一化后空间的偏移量。
    由于原始特征已经是传感器读数（各自有不同量纲），偏移需要在归一化后加。
    因此这里只做标记，实际偏移在 scaler.transform 之后的归一化空间里叠加。
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, noise_std, features.shape).astype(np.float32)
    # 返回原始特征（不在原始空间加偏移，偏移在归一化后加，保持与实验三一致）
    return features, noise   # noise 在归一化后叠加


# ─────────────────────────────────────────────
# 第三步：构建图结构
# ─────────────────────────────────────────────
def build_edge_index(node_features):
    node_to_idx = {name: i for i, name in enumerate(node_features)
                   if name != TIME_COL}
    edges = []
    for src, dst in EDGE_LIST:
        if src in node_to_idx and dst in node_to_idx:
            edges.append([node_to_idx[src], node_to_idx[dst]])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    print(f"图结构: {len(node_to_idx)} 节点, {edge_index.size(1)} 条边")
    return edge_index


# ─────────────────────────────────────────────
# 第四步：滑窗
# ─────────────────────────────────────────────
def create_sliding_windows(X, y, window_size, step_size=1, target_offset=1):
    X_wins, y_wins = [], []
    seq_len = X.shape[0]
    for i in range(0, seq_len - window_size - target_offset + 1, step_size):
        X_wins.append(X[i:i + window_size])
        y_wins.append(y[i + window_size + target_offset - 1])
    return np.array(X_wins), np.array(y_wins)


# ─────────────────────────────────────────────
# 第五步：构建 PyG Data 列表
# ─────────────────────────────────────────────
def create_sequence_data(X_wins, y_wins, edge_index, window_size):
    data_list = []
    for i in range(len(X_wins)):
        sequence = []
        for t in range(window_size):
            x = torch.tensor(X_wins[i, t], dtype=torch.float).view(-1, 1)
            sequence.append(Data(x=x, edge_index=edge_index))
        y_tensor = torch.tensor(y_wins[i:i+1], dtype=torch.float)
        data_list.append((sequence, y_tensor))
    return data_list


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"[重训预处理] window_size={WINDOW_SIZE}")
    print(f"[重训预处理] 漂移注入: shift={DRIFT_SHIFT}, noise_std={DRIFT_NOISE_STD}")

    # ── 1. 加载旧工况数据（三个原始文件）────────
    raw_df_old = load_raw_data(OLD_FILE_PATHS)
    print(f"旧工况数据加载完成: {len(raw_df_old)} 条记录")
    features_old, targets_old_raw, feature_cols = preprocess_df(raw_df_old)
    print(f"特征列: {feature_cols}")

    # ── 2. 加载新工况数据（1.1-3.30）────────────
    raw_df_new = load_raw_data(NEW_FILE_PATHS)
    print(f"新工况数据加载完成: {len(raw_df_new)} 条记录")
    features_new_raw, targets_new_raw, _ = preprocess_df(raw_df_new)

    # ── 3. 目标值归一化（用两段数据的全局范围）──
    # 合并标签求全局 min/max，确保归一化空间一致
    all_targets = np.concatenate([targets_old_raw, targets_new_raw])
    target_min  = float(all_targets.min())
    target_max  = float(all_targets.max())
    targets_old_norm = (targets_old_raw - target_min) / (target_max - target_min)
    targets_new_norm = (targets_new_raw - target_min) / (target_max - target_min)
    print(f"目标值全局范围: [{target_min:.4f}, {target_max:.4f}]")

    # ── 4. 用旧工况数据 fit scaler ───────────────
    # 旧工况是"正常基线"，scaler 的均值/方差应该基于它，
    # 这样新工况的偏移量才有物理意义
    scaler = StandardScaler()
    features_old_norm = scaler.fit_transform(features_old).astype(np.float32)
    print(f"Scaler fit 完成（基于旧工况数据）")

    # ── 5. 新工况特征：用旧工况 scaler transform，再注入漂移 ──
    # 先用旧工况 scaler 归一化新工况特征（让两段数据在同一坐标系下），
    # 再叠加 shift+noise，模拟季节变化导致的系统性偏移
    features_new_norm = scaler.transform(features_new_raw).astype(np.float32)
    rng   = np.random.default_rng(DRIFT_SEED)
    noise = rng.normal(0, DRIFT_NOISE_STD, features_new_norm.shape).astype(np.float32)
    features_new_drifted = features_new_norm + DRIFT_SHIFT + noise
    print(f"新工况漂移注入完成: shift={DRIFT_SHIFT}, noise_std={DRIFT_NOISE_STD}")

    # ── 6. 合并两段数据 ──────────────────────────
    n_old = len(features_old_norm)
    n_new = len(features_new_drifted)
    features_combined = np.vstack([features_old_norm, features_new_drifted])
    targets_combined  = np.concatenate([targets_old_norm, targets_new_norm])
    print(f"合并完成: 旧工况 {n_old} + 新工况 {n_new} = {len(features_combined)} 条")

    # ── 6. 滑窗 ──────────────────────────────
    X_wins, y_wins = create_sliding_windows(
        features_combined, targets_combined,
        WINDOW_SIZE, STEP_SIZE, TARGET_OFFSET)
    print(f"滑窗后样本数: {len(X_wins)}")

    # ── 7. 按 7:1.5:1.5 划分 ─────────────────
    total_wins = len(X_wins)
    train_end  = int(total_wins * TRAIN_RATIO)
    val_end    = train_end + int(total_wins * VAL_RATIO)

    X_train, y_train = X_wins[:train_end],        y_wins[:train_end]
    X_val,   y_val   = X_wins[train_end:val_end], y_wins[train_end:val_end]
    X_test,  y_test  = X_wins[val_end:],          y_wins[val_end:]

    print(f"数据划分 (7:1.5:1.5):")
    print(f"  训练集: {len(X_train)} 条")
    print(f"  验证集: {len(X_val)} 条")
    print(f"  测试集: {len(X_test)} 条")

    # ── 8. 构建图结构 ─────────────────────────
    edge_index = build_edge_index(NODE_FEATURES)

    # ── 9. 构建 PyG Data 列表 ─────────────────
    train_data = create_sequence_data(X_train, y_train, edge_index, WINDOW_SIZE)
    val_data   = create_sequence_data(X_val,   y_val,   edge_index, WINDOW_SIZE)
    test_data  = create_sequence_data(X_test,  y_test,  edge_index, WINDOW_SIZE)

    # ── 10. 保存 ─────────────────────────────
    torch.save(train_data, os.path.join(OUTPUT_DIR, "train_dataset.pt"))
    torch.save(val_data,   os.path.join(OUTPUT_DIR, "val_dataset.pt"))
    torch.save(test_data,  os.path.join(OUTPUT_DIR, "test_dataset.pt"))
    torch.save(edge_index, os.path.join(OUTPUT_DIR, "edge_index.pt"))
    torch.save(scaler,     os.path.join(OUTPUT_DIR, "scaler.pkl"))
    torch.save({'min': target_min, 'max': target_max},
               os.path.join(OUTPUT_DIR, "target_range.pt"))

    # 保存配置记录，方便复现
    meta = {
        "window_size":       WINDOW_SIZE,
        "train_ratio":       TRAIN_RATIO,
        "val_ratio":         VAL_RATIO,
        "test_ratio":        TEST_RATIO,
        "drift_shift":       DRIFT_SHIFT,
        "drift_noise_std":   DRIFT_NOISE_STD,
        "drift_seed":        DRIFT_SEED,
        "n_orig_samples":    n_old,
        "n_combined_windows":total_wins,
        "train_size":        len(train_data),
        "val_size":          len(val_data),
        "test_size":         len(test_data),
        "feature_cols":      feature_cols,
        "target_range":      {"min": target_min, "max": target_max},
        "note": (
            "合并数据集：旧工况归一化特征 + 新工况（旧工况+shift+noise）归一化特征，"
            "标签不注入漂移，scaler 基于旧工况数据 fit"
        ),
    }
    with open(os.path.join(OUTPUT_DIR, "retrain_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n预处理完成，数据已保存至 {OUTPUT_DIR}/")
    print(f"  train_dataset.pt  {len(train_data)} 条")
    print(f"  val_dataset.pt    {len(val_data)} 条")
    print(f"  test_dataset.pt   {len(test_data)} 条")
    print(f"  retrain_meta.json 配置记录")


if __name__ == "__main__":
    main()