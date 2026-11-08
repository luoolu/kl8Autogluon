#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AutoGluon 升级后的依赖冒烟测试 (1.5.0 -> 1.6.1 -> 1.6.3).

E154 (2026-11-08): 1.6.3 只以 `--no-deps` 升级 7 个 autogluon.* 包 (其依赖上限与 1.6.1
完全相同, 照常装会把 torch 2.14 降回 <2.14 并破坏 torchvision 配对)。

这次升级连带换掉了 torch (2.9.1+cu128 -> 2.13+cu130)、transformers、gluonts,
而 LSTM/xLSTM/NeuralForecast 整条日报管线都吃 torch。跑这个脚本确认它们没被搞坏,
再去跑全量测试和日报。
"""

from __future__ import annotations

import sys
import traceback

MIN_AUTOGLUON = (1, 6, 3)
TORCHVISION_FOR_TORCH = {"2.14": "0.29", "2.13": "0.28"}

CHECKS: list[tuple[str, str]] = [
    ("autogluon.timeseries", "AutoGluon TimeSeries"),
    ("torch", "PyTorch"),
    ("neuralforecast", "NeuralForecast (E91)"),
    ("xlstm", "xLSTM (E55)"),
    ("mlforecast", "MLForecast"),
    # E152: 不是"休眠"依赖 —— AG 的 AutoETS/DynamicOptimizedTheta 与 E90 的 Theta/ETS
    # 都靠它; 导入失败时 AG 会静默回退 SeasonalNaive。
    ("statsforecast", "StatsForecast (AG AutoETS/Theta + E90 稀疏)"),
    ("lightning", "Lightning"),
    ("gluonts", "GluonTS"),
    ("transformers", "Transformers"),
    ("numpy", "NumPy"),
    ("pandas", "Pandas"),
]


def main() -> int:
    failed: list[str] = []
    print("=== 导入与版本 ===")
    for mod_name, label in CHECKS:
        try:
            # importlib 才能拿到子模块本身 (__import__("a.b") 返回的是 a)
            import importlib

            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "?")
            print(f"  OK   {label:28s} {mod_name}=={ver}")
        except Exception as exc:  # noqa: BLE001
            failed.append(mod_name)
            print(f"  FAIL {label:28s} {mod_name}: {type(exc).__name__}: {exc}")

    try:
        import autogluon.timeseries as agts
        import torch
        import torchvision

        ag = tuple(int(x) for x in agts.__version__.split(".")[:3])
        if ag < MIN_AUTOGLUON:
            failed.append("autogluon-version")
            print(f"  FAIL AutoGluon {agts.__version__} < 要求 {MIN_AUTOGLUON}")
        tv_need = TORCHVISION_FOR_TORCH.get(".".join(torch.__version__.split(".")[:2]))
        if tv_need and not torchvision.__version__.startswith(tv_need):
            failed.append("torchvision-pair")
            print(
                f"  FAIL torch {torch.__version__} 需要 torchvision {tv_need}.x, "
                f"实际 {torchvision.__version__} (见 2026-09-18 静默回归)"
            )
        else:
            print(
                f"  OK   torch {torch.__version__} / torchvision {torchvision.__version__}"
            )
    except Exception as exc:  # noqa: BLE001
        failed.append("version-pins")
        print(f"  FAIL 版本检查: {type(exc).__name__}: {exc}")

    print("\n=== CUDA ===")
    try:
        import torch

        print(
            f"  torch {torch.__version__} | cuda={torch.version.cuda} | available={torch.cuda.is_available()}"
        )
        if torch.cuda.is_available():
            print(
                f"  设备数 {torch.cuda.device_count()}: {torch.cuda.get_device_name(0)}"
            )
            x = torch.randn(512, 512, device="cuda")
            print(f"  GPU matmul: {(x @ x).sum().item():.2f}  -> OK")
    except Exception:  # noqa: BLE001
        failed.append("torch-cuda")
        traceback.print_exc()

    print("\n=== AutoGluon 指标 ===")
    try:
        from autogluon.timeseries.metrics import AVAILABLE_METRICS

        avail = sorted(AVAILABLE_METRICS)
        print(f"  可用: {avail}")
        need = ["SQL", "MQL", "MAEB", "WAPEB", "BIAS"]
        miss = [m for m in need if m not in avail]
        if miss:
            failed.append(f"metrics{miss}")
            print(f"  FAIL 缺少 {miss}")
        else:
            print(f"  OK   1.6 新指标齐备: {need}")
    except Exception:  # noqa: BLE001
        failed.append("ag-metrics")
        traceback.print_exc()

    print("\n=== xLSTM 前向 (生产用法) ===")
    try:
        import torch
        from xlstm import (
            xLSTMBlockStack,
            xLSTMBlockStackConfig,
            mLSTMBlockConfig,
            mLSTMLayerConfig,
        )

        cfg = xLSTMBlockStackConfig(
            mlstm_block=mLSTMBlockConfig(mlstm=mLSTMLayerConfig(num_heads=4)),
            context_length=16,
            num_blocks=2,
            embedding_dim=64,
        )
        stack = xLSTMBlockStack(cfg)
        out = stack(torch.randn(2, 16, 64))
        print(f"  OK   xLSTMBlockStack 前向输出 {tuple(out.shape)}")
    except Exception as exc:  # noqa: BLE001
        failed.append("xlstm-forward")
        print(f"  FAIL xLSTM 前向: {type(exc).__name__}: {exc}")

    print("\n=== NeuralForecast 端到端 (fit+predict) ===")
    try:
        import numpy as np
        import pandas as pd
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS

        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "unique_id": ["a"] * 200,
                "ds": np.arange(200),
                "y": rng.normal(size=200).cumsum(),
            }
        )
        nf = NeuralForecast(
            # devices=1: NF 默认用全部 GPU, 双卡时是 2 进程 DDP, 会把本脚本整个重跑一遍 (生产同理, 见 E152)
            models=[
                NHITS(
                    h=1,
                    input_size=16,
                    max_steps=2,
                    enable_progress_bar=False,
                    devices=1,
                )
            ],
            freq=1,
        )
        nf.fit(df, verbose=False)
        pred = nf.predict()
        print(f"  OK   NHITS fit+predict -> {pred.shape}")
    except Exception as exc:  # noqa: BLE001
        failed.append("neuralforecast-e2e")
        print(f"  FAIL NeuralForecast: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 56)
    if failed:
        print(f"存在问题: {failed}")
        return 1
    import autogluon.timeseries as agts

    print(
        f"全部通过 — LSTM/xLSTM/NeuralForecast 栈在 AutoGluon {agts.__version__} 下完好"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
