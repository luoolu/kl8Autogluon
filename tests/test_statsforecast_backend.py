"""E152: statsforecast 后端静默失效的回归测试。

背景 (2026-11-06 审计): AutoGluon 的 AutoETS / DynamicOptimizedTheta / Theta / ETS
都在内部 ``import statsforecast``, 而 statsforecast 依赖 numba。numba 0.63.1 拒绝
NumPy 2.4 (``ImportError: Numba needs NumPy 2.3 or less``), 于是:

* 主管线 (high_quality 预设) 里的 AutoETS / DynamicOptimizedTheta 每天对 20 条序列
  100% 失败, AutoGluon 只打一条 warning 就换成 SeasonalNaive —— 日报里的
  ``AG_AutoETS_*`` / ``AG_DynamicOptimizedTheta_*`` 实际是 SeasonalNaive 的副本;
* E90 稀疏预测器用 ``verbosity=0`` 训练 Theta / ETS, 回退连 warning 都看不到,
  ``ETS_s20`` 与 ``Theta_s20`` 输出逐号相同。

流水线健康检查按条目数比较, 名字还在、条目数不变, 所以从未告警。这里钉死三件事:
后端能用; 后端不能用时主管线大声排除这些模型 (让健康检查看到它们消失);
稀疏预测器禁止回退 (失败即跳过, 条目数下降触发告警)。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
KL8_PATH = REPO_ROOT / "kl8Forecasting" / "kl8_forecasting.py"
SPARSE_PATH = REPO_ROOT / "Tools" / "sparse_stat_predictor.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def kl8_module():
    return _load(KL8_PATH, "kl8_forecasting_sf_shim")


@pytest.fixture(scope="module")
def sparse_module():
    return _load(SPARSE_PATH, "sparse_stat_predictor_sf_shim")


def test_statsforecast_backend_imports():
    """numba 必须接受当前 NumPy, 否则所有 statsforecast 模型都是假的。"""
    import statsforecast.models  # noqa: F401


def test_autoets_fits_without_fallback():
    """禁用回退后 AutoETS 能真正拟合 (不是 SeasonalNaive)。"""
    from autogluon.timeseries import TimeSeriesDataFrame
    from autogluon.timeseries.models import AutoETSModel

    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "item_id": "a",
            "timestamp": pd.to_datetime(np.arange(120), unit="ns"),
            "target": rng.normal(40.0, 5.0, 120),
        }
    )
    ts = TimeSeriesDataFrame.from_data_frame(df)
    model = AutoETSModel(
        prediction_length=1,
        freq="ns",
        quantile_levels=[0.5],
        hyperparameters={"n_jobs": 1, "use_fallback_model": False},
    )
    model.fit(train_data=ts)
    pred = model.predict(ts)
    assert np.isfinite(pred["mean"].to_numpy()).all()


def test_preflight_returns_nothing_when_backend_ok(kl8_module):
    assert kl8_module.statsforecast_excluded_models(import_fn=lambda: None) == []


def test_preflight_excludes_statsforecast_models_when_import_fails(kl8_module, capsys):
    def broken():
        raise ImportError("Numba needs NumPy 2.3 or less. Got NumPy 2.4.")

    excluded = kl8_module.statsforecast_excluded_models(import_fn=broken)
    assert "AutoETS" in excluded
    assert "DynamicOptimizedTheta" in excluded
    out = capsys.readouterr().out
    assert "[ERROR]" in out
    assert "Numba needs NumPy" in out


def test_preflight_covers_every_statsforecast_model_in_the_preset(kl8_module):
    """预设里任何依赖 statsforecast 的模型都必须在排除名单里。"""
    from autogluon.timeseries.configs.hyperparameter_presets import (
        get_hyperparameter_presets,
    )
    from autogluon.timeseries.models.local import statsforecast as sf_models

    sf_names = {
        name[: -len("Model")]
        for name, obj in vars(sf_models).items()
        if isinstance(obj, type)
        and name.endswith("Model")
        and issubclass(obj, sf_models.AbstractStatsForecastModel)
    }
    preset_models = set(get_hyperparameter_presets()["default"])
    needed = preset_models & sf_names
    assert needed, "预设里应至少有 AutoETS / DynamicOptimizedTheta"
    assert needed <= set(kl8_module.STATSFORECAST_PRESET_MODELS)


def test_sparse_models_disable_fallback(sparse_module):
    """稀疏预测器的所有本地模型都必须禁用 SeasonalNaive 回退。"""
    for label, _key, hp in sparse_module.SPARSE_MODELS:
        assert hp.get("use_fallback_model") is False, label
