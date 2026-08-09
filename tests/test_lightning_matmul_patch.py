"""E140: Lightning matmul 精度检查的兼容补丁回归测试。

背景: AutoGluon 1.6 的 high_quality 预设里有 Chronos2SmallFineTuned, 它微调时
把 torch 的新旧两套 matmul 精度 API 混用了; torch>=2.13 之后任何
``torch.get_float32_matmul_precision()`` 调用都会抛 RuntimeError。
gluonts 建 Lightning Trainer 时必调 ``_check_cuda_matmul_precision()``,
于是排在它后面训练的 TFT 和 DeepAR 会**静默地**训练失败被跳过。

实测对照 (2026-08-09):
    TFT 单独训练            -> 存活
    Chronos2SmallFineTuned 在前 -> TFT 崩溃, DeepAR 崩溃
    打上补丁后              -> 两者都存活

按 E96, TFT 历史上曾占 WeightedEnsemble 的 100%, 静默丢掉它是重大损失,
所以这里把行为钉死。
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
KL8_PATH = REPO_ROOT / "kl8Forecasting" / "kl8_forecasting.py"


def _load_kl8_module():
    spec = importlib.util.spec_from_file_location("kl8_forecasting_shim", KL8_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_lightning(monkeypatch):
    """装一个假的 lightning.fabric.accelerators.cuda, 其检查函数必定抛 RuntimeError。"""
    calls = {"raised": 0}

    def exploding_check(device):
        calls["raised"] += 1
        raise RuntimeError(
            "PyTorch is checking the matmul precision without a specific backend name,"
            "Current status indicate that you have used mix of the legacy and new APIs"
        )

    pkg_lightning = types.ModuleType("lightning")
    pkg_fabric = types.ModuleType("lightning.fabric")
    pkg_accel = types.ModuleType("lightning.fabric.accelerators")
    mod_cuda = types.ModuleType("lightning.fabric.accelerators.cuda")
    mod_cuda._check_cuda_matmul_precision = exploding_check

    for name, mod in [
        ("lightning", pkg_lightning),
        ("lightning.fabric", pkg_fabric),
        ("lightning.fabric.accelerators", pkg_accel),
        ("lightning.fabric.accelerators.cuda", mod_cuda),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    return mod_cuda, calls


def test_patch_makes_matmul_check_exception_safe(fake_lightning):
    mod_cuda, calls = fake_lightning
    kl8 = _load_kl8_module()

    # 打补丁前: 必抛
    with pytest.raises(RuntimeError):
        mod_cuda._check_cuda_matmul_precision("cuda:0")

    patched = kl8.patch_lightning_matmul_check()
    assert "lightning.fabric.accelerators.cuda" in patched

    # 打补丁后: 吞掉异常, 返回 None (该函数本来就只打印提示日志, 无返回值)
    assert mod_cuda._check_cuda_matmul_precision("cuda:0") is None
    # 原函数确实被调用过 (补丁是包装不是替换掉逻辑)
    assert calls["raised"] >= 2


def test_patch_is_idempotent(fake_lightning):
    mod_cuda, _ = fake_lightning
    kl8 = _load_kl8_module()

    first = kl8.patch_lightning_matmul_check()
    assert first, "首次调用应当至少修补一个模块"
    after_first = mod_cuda._check_cuda_matmul_precision

    second = kl8.patch_lightning_matmul_check()
    assert second == [], "已修补过的模块不应被重复包装"
    assert mod_cuda._check_cuda_matmul_precision is after_first


def test_patch_preserves_non_runtime_errors(fake_lightning, monkeypatch):
    """只吞 RuntimeError —— 别的异常必须照常冒出来, 免得掩盖真问题。"""
    mod_cuda, _ = fake_lightning

    def value_error_check(device):
        raise ValueError("完全无关的错误")

    monkeypatch.setattr(mod_cuda, "_check_cuda_matmul_precision", value_error_check)
    kl8 = _load_kl8_module()
    kl8.patch_lightning_matmul_check()

    with pytest.raises(ValueError):
        mod_cuda._check_cuda_matmul_precision("cuda:0")


def test_patch_survives_missing_lightning(monkeypatch):
    """环境里没有 lightning 时不应炸, 只是没得可修。"""
    for name in list(sys.modules):
        if name.startswith(("lightning", "pytorch_lightning")):
            monkeypatch.delitem(sys.modules, name, raising=False)

    real_import = importlib.import_module

    def blocked(name, *args, **kwargs):
        if name.startswith(("lightning", "pytorch_lightning")):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    kl8 = _load_kl8_module()
    monkeypatch.setattr(kl8.importlib, "import_module", blocked)
    assert kl8.patch_lightning_matmul_check() == []
