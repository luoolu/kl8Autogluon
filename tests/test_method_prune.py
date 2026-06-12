"""Tests for the method validity/reliability gate (E100)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))

import method_prune as mp  # noqa: E402


class TestMechanismDead:
    def test_broken_pool_is_dead(self):
        assert mp.is_mechanism_dead("E97_ranked_seeds")

    def test_sparse_family_is_dead(self):
        assert mp.is_mechanism_dead("Sparse_Theta_s10")
        assert mp.is_mechanism_dead("Sparse_NPTS_s40")
        assert mp.is_mechanism_dead("Sparse_ETS_s20")

    def test_deepar_bernoulli_is_dead(self):
        assert mp.is_mechanism_dead("NF_DeepAR_Bernoulli")

    def test_degenerate_density_pools_dead(self):
        assert mp.is_mechanism_dead("DensityOpt_sparse_npts_only_20")
        assert mp.is_mechanism_dead("DensityOpt_nf_deepar_only_20")
        assert mp.is_mechanism_dead("DensityOpt_recency_d080_pure_20")
        assert mp.is_mechanism_dead("DensityOpt_lstm_freq_sel25_a05")

    def test_good_methods_not_mechanism_dead(self):
        assert not mp.is_mechanism_dead("DensityOpt_lstm_h256w50_core15_cold5")
        assert not mp.is_mechanism_dead("xLSTM_cov_h96_w20cov")
        assert not mp.is_mechanism_dead("AG_Chronos2_q0.4")
        # NPTS-based NeuralForecast that is not the degenerate DeepAR variant
        assert not mp.is_mechanism_dead("NF_PatchTST_MAE")


class TestStatisticallyDead:
    def test_long_history_below_baseline_is_dead(self):
        dead, reason = mp.is_dead("AG_SeasonalNaive_q0.1", n_days=136, ci_hi=0.2158)
        assert dead
        assert "statistically-dead" in reason

    def test_short_history_below_baseline_NOT_killed(self):
        # 9 unlucky days are not evidence — must survive on statistics alone
        dead, _ = mp.is_dead("xLSTM_h256_w7", n_days=9, ci_hi=0.245)
        assert not dead

    def test_long_history_ci_touching_baseline_survives(self):
        # CI_hi >= baseline → not statistically dead
        dead, _ = mp.is_dead("AG_Chronos2_q0.4", n_days=136, ci_hi=0.279)
        assert not dead

    def test_mechanism_overrides_short_history(self):
        # degenerate mechanism kills even with tiny history and no CI
        dead, reason = mp.is_dead("Sparse_Theta_s10", n_days=9, ci_hi=None)
        assert dead
        assert reason == "mechanism-degenerate"

    def test_reliable_positive_survives(self):
        dead, _ = mp.is_dead(
            "DensityOpt_lstm_h256w50_core15_cold5", n_days=9, ci_hi=0.361
        )
        assert not dead

    def test_no_ci_no_long_history_survives(self):
        dead, _ = mp.is_dead("Some_New_Method", n_days=3, ci_hi=None)
        assert not dead


class TestRetired:
    """Staleness gate: methods no longer produced are removed from tracking."""

    def test_seen_today_not_retired(self):
        # appeared in the most recent production day → live, never retired
        assert not mp.is_retired(0)

    def test_within_grace_not_retired(self):
        # a transient outage of a few production days must not retire a method
        assert not mp.is_retired(mp.STALE_AFTER_DAYS - 1)

    def test_long_absence_is_retired(self):
        # the real KL8 case: old LSTM grid last produced 23 production days ago
        assert mp.is_retired(23)

    def test_boundary_is_retired(self):
        assert mp.is_retired(mp.STALE_AFTER_DAYS)

    def test_custom_threshold_honored(self):
        assert mp.is_retired(10, stale_after=10)
        assert not mp.is_retired(9, stale_after=10)
