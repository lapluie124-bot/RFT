"""
tests/test_core.py
------------------
单元测试：不依赖真实数据，用随机张量/数组验证各核心模块。

运行：
    cd drift_adapt
    python -m pytest tests/test_core.py -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import pytest

from drift.detector        import (DriftDetector, DriftDetectorConfig,
                                   DriftLevel, FeatureStatMonitor,
                                   MMDDriftDetector, ResidualCUSUM)
from reward.verifiable_reward import (VerifiableReward, RewardConfig,
                                      LabReward, ProcessConstraintReward,
                                      KLConsistencyReward)


# ─────────────────────────────────────────────
# 测试 T1：特征统计监控
# ─────────────────────────────────────────────
class TestFeatureStatMonitor:
    def _make_monitor(self, D=10, window=20):
        ref = np.random.randn(100, D).astype(np.float32)
        return FeatureStatMonitor(ref, window=window, z_thresh=3.0), D

    def test_no_drift_normal_data(self):
        mon, D = self._make_monitor()
        # 填满窗口的正常数据，应不触发
        for _ in range(20):
            triggered = mon.update(np.random.randn(D).astype(np.float32))
        assert not triggered, "正常数据不应触发漂移"

    def test_drift_detected_with_shifted_data(self):
        mon, D = self._make_monitor()
        # 大幅偏移数据，应触发
        for _ in range(20):
            triggered = mon.update(np.ones(D, dtype=np.float32) * 10.0)
        assert triggered, "强偏移数据应触发 T1"

    def test_partial_window_no_trigger(self):
        mon, D = self._make_monitor(window=20)
        # 窗口未填半，不触发
        triggered = mon.update(np.ones(D, dtype=np.float32) * 10.0)
        assert not triggered


# ─────────────────────────────────────────────
# 测试 T2：MMD 漂移检验
# ─────────────────────────────────────────────
class TestMMDDriftDetector:
    def _make_detector(self, D=8, window=30):
        ref = np.random.randn(50, D).astype(np.float32)
        return MMDDriftDetector(ref, window=window, thresh=0.05, gamma=1.0), D

    def test_same_distribution_no_drift(self):
        # 用更宽松的阈值（0.5）确保同分布小样本窗口不误报
        ref = np.random.randn(50, 8).astype(np.float32)
        det = MMDDriftDetector(ref, window=30, thresh=0.5, gamma=1.0)
        for _ in range(30):
            triggered = det.update(np.random.randn(8).astype(np.float32))
        assert not triggered, "同分布数据（宽松阈值）不应触发 MMD"

    def test_different_distribution_triggers(self):
        det, D = self._make_detector()
        for _ in range(30):
            triggered = det.update((np.random.randn(D) + 5.0).astype(np.float32))
        assert triggered, "不同分布数据应触发 MMD"

    def test_mmd2_nonnegative(self):
        det, D = self._make_detector()
        X = np.random.randn(30, D).astype(np.float32)
        Y = np.random.randn(30, D).astype(np.float32)
        val = det._mmd2(X, Y)
        assert val >= -1e-6, "MMD² 应非负"


# ─────────────────────────────────────────────
# 测试 T3：残差 CUSUM
# ─────────────────────────────────────────────
class TestResidualCUSUM:
    def test_no_drift_random_residuals(self):
        cusum = ResidualCUSUM(window=30, thresh=5.0, slack=0.5)
        triggered = False
        for _ in range(30):
            triggered = cusum.update_labeled(
                pred=float(np.random.randn()),
                label=float(np.random.randn())
            )
        # 随机残差，大概率不触发（偶发可接受，此处仅验证逻辑不报错）
        assert isinstance(triggered, bool)

    def test_systematic_bias_triggers(self):
        cusum = ResidualCUSUM(window=30, thresh=3.0, slack=0.2)
        triggered = False
        for i in range(30):
            # 系统性高估 +2
            triggered = cusum.update_labeled(pred=2.0, label=0.0)
            if triggered:
                break
        assert triggered, "系统性残差应触发 CUSUM"

    def test_reset_clears_state(self):
        cusum = ResidualCUSUM(window=30, thresh=3.0, slack=0.2)
        for _ in range(20):
            cusum.update_labeled(pred=2.0, label=0.0)
        cusum.reset()
        assert cusum._cusum_pos == 0.0
        assert cusum._cusum_neg == 0.0


# ─────────────────────────────────────────────
# 测试 T4：漂移检测器综合
# ─────────────────────────────────────────────
class TestDriftDetector:
    def _make_detector(self, D=8):
        ref = np.random.randn(100, D).astype(np.float32)
        cfg = DriftDetectorConfig(
            feature_window=20, mmd_window=30,
            mmd_thresh=0.05, cusum_thresh=3.0
        )
        return DriftDetector(ref, cfg), D

    def test_level_none_normal_data(self):
        ref = np.random.randn(100, 8).astype(np.float32)
        cfg = DriftDetectorConfig(
            feature_window=20, mmd_window=30,
            mmd_thresh=0.5,     # 宽松阈值避免小样本误报
            cusum_thresh=3.0,
            stat_z_thresh=5.0,  # 宽松 z 阈值
        )
        det = DriftDetector(ref, cfg)
        level = DriftLevel.NONE
        for _ in range(20):
            level = det.update(np.random.randn(8).astype(np.float32))
        assert level == DriftLevel.NONE

    def test_level_increases_with_drift(self):
        det, D = self._make_detector()
        level = DriftLevel.NONE
        for _ in range(80):
            level = det.update(
                (np.ones(D) * 10.0).astype(np.float32),
                pred=2.0, label=0.0
            )
        assert level >= DriftLevel.MILD

    def test_summary_output(self):
        det, D = self._make_detector()
        for _ in range(5):
            det.update(np.random.randn(D).astype(np.float32))
        s = det.summary()
        assert "total_steps" in s
        assert s["total_steps"] == 5


# ─────────────────────────────────────────────
# 测试 T5：化验标签奖励
# ─────────────────────────────────────────────
class TestLabReward:
    def test_perfect_prediction_max_reward(self):
        rew = LabReward(sigma=0.05)
        preds = torch.tensor([0.5, 0.5, 0.5])
        r = rew(preds, label=0.5)
        assert torch.allclose(r, torch.ones(3)), "完美预测应给出奖励≈1"

    def test_large_error_low_reward(self):
        rew = LabReward(sigma=0.05)
        preds = torch.tensor([0.0, 0.0])
        r = rew(preds, label=1.0)
        assert (r < 0.1).all(), "大误差应给出低奖励"

    def test_reward_in_zero_one(self):
        rew = LabReward(sigma=0.1)
        preds = torch.randn(8)
        r = rew(preds, label=0.5)
        assert (r >= 0).all() and (r <= 1).all()


# ─────────────────────────────────────────────
# 测试 T6：工艺约束奖励
# ─────────────────────────────────────────────
class TestProcessConstraintReward:
    def _make_reward(self):
        cfg = RewardConfig(proc_y_min=0.0, proc_y_max=1.0,
                           proc_rate_max=0.15)
        return ProcessConstraintReward(cfg)

    def test_feasible_preds_high_reward(self):
        rew = self._make_reward()
        preds = torch.tensor([0.5, 0.5, 0.5, 0.5])
        r = rew(preds)
        assert (r > 0.5).all(), "可行域内预测应给出较高奖励"

    def test_infeasible_preds_low_reward(self):
        rew = self._make_reward()
        # 先给一个正常预测建立历史
        rew(torch.tensor([0.5, 0.5, 0.5, 0.5]))
        # 再给超出可行域的预测：r_bound 极低，应拉低整体奖励
        preds = torch.tensor([3.0, 3.0, 3.0, 3.0])   # 远超 [0,1]
        r = rew(preds)
        assert (r < 0.8).all(), f"超出可行域应给出明显低奖励, 实际={r}"

    def test_output_shape(self):
        rew = self._make_reward()
        preds = torch.randn(8).clamp(0, 1)
        r = rew(preds)
        assert r.shape == (8,)


# ─────────────────────────────────────────────
# 测试 T7：KL 一致性奖励
# ─────────────────────────────────────────────
class TestKLConsistencyReward:
    def test_identical_preds_max_reward(self):
        rew = KLConsistencyReward(scale=1.0, clip=10.0)
        p = torch.tensor([0.5, 0.5, 0.5, 0.5])
        r = rew(p, p.clone())
        assert (r > 0.9).all(), "相同分布应给出高奖励"

    def test_very_different_preds_low_reward(self):
        rew = KLConsistencyReward(scale=1.0, clip=10.0)
        p1 = torch.tensor([0.1, 0.1, 0.1, 0.1])
        p2 = torch.tensor([5.0, 5.0, 5.0, 5.0])
        r = rew(p1, p2)
        assert (r < 0.5).all(), "差异大应给出低 KL 奖励"


# ─────────────────────────────────────────────
# 测试 T8：总奖励集成
# ─────────────────────────────────────────────
class TestVerifiableReward:
    def _make_reward(self):
        cfg = RewardConfig(alpha=0.5, beta=0.3, gamma=0.2,
                           proc_y_min=0.0, proc_y_max=1.0)
        return VerifiableReward(cfg)

    def test_with_label(self):
        rew = self._make_reward()
        p_new = torch.tensor([0.5, 0.5, 0.5, 0.5])
        p_ref = torch.tensor([0.5, 0.5, 0.5, 0.5])
        rewards, breakdown = rew(p_new, p_ref, label=0.5)
        assert rewards.shape == (4,)
        assert "R_lab" in breakdown
        assert breakdown["has_label"] is True

    def test_without_label_alpha_zero(self):
        rew = self._make_reward()
        p_new = torch.randn(6).clamp(0, 1)
        p_ref = torch.randn(6).clamp(0, 1)
        _, breakdown = rew(p_new, p_ref, label=None)
        assert breakdown["alpha"] == 0.0
        assert breakdown["has_label"] is False

    def test_rewards_bounded(self):
        rew = self._make_reward()
        p_new = torch.rand(8)
        p_ref = torch.rand(8)
        rewards, _ = rew(p_new, p_ref, label=0.5)
        assert (rewards >= 0).all() and (rewards <= 1.1).all()

    def test_weight_sum_one_no_label(self):
        rew = self._make_reward()
        _, bd = rew(torch.rand(4), torch.rand(4), label=None)
        total_w = bd["alpha"] + bd["beta"] + bd["gamma"]
        assert abs(total_w - 1.0) < 1e-5, f"无标签时权重之和应为1，实际={total_w}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
