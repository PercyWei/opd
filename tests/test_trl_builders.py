import sys
from types import SimpleNamespace

import pytest

from opd_math.config import load_config
from opd_math.trainers.grpo import build_grpo_config, train_grpo
from opd_math.trainers.sft import _with_assistant_generation_mask, build_sft_config
from opd_math.utils import trl_compat
from opd_math.utils.logging import StageLogger
from opd_math.utils.peft_utils import merge_lora


class _CaptureConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_filter_supported_kwargs():
    def factory(positional, /, keyword=0, *, named=None):
        pass

    values = {"positional": 1, "keyword": 2, "named": 3, "unknown": 4}
    assert trl_compat.filter_supported_kwargs(factory, values) == {"keyword": 2, "named": 3}
    assert trl_compat.filter_supported_kwargs(_CaptureConfig, values) == values


def test_sft_config_and_generation_mask(tmp_path):
    path = tmp_path / "sft.yaml"
    path.write_text("stage: sft\nmodel:\n  enable_thinking: false\n", encoding="utf-8")
    config = load_config(path)
    args = build_sft_config(config, _CaptureConfig).kwargs
    assert args["assistant_only_loss"] is True
    assert args["max_length"] == config.training.max_length
    assert args["chat_template_kwargs"] == {"enable_thinking": False}
    assert args["model_init_kwargs"]["dtype"] == "bfloat16"

    def old_config(assistant_only_loss, max_length):
        return assistant_only_loss, max_length

    assert build_sft_config(config, old_config) == (True, config.training.max_length)

    template = (
        '{%- if message.role == "user" %}{{- content }}'
        '{%- elif message.role == "assistant" %}'
        "{{- '<|im_start|>' + message.role + '\\n' + content }}{{- '<|im_end|>\\n' }}"
        '{%- elif message.role == "tool" %}{{- content }}{%- endif %}'
    )
    masked = _with_assistant_generation_mask(template)
    assert "{%- generation %}{{- content }}{{- '<|im_end|>\\n' }}{%- endgeneration %}" in masked
    assert _with_assistant_generation_mask(masked) == masked


def test_grpo_vllm_and_unmerged_adapter(tmp_path, monkeypatch, capsys):
    path = tmp_path / "grpo.yaml"
    path.write_text("stage: grpo\nvllm:\n  vllm_mode: server\n", encoding="utf-8")
    config = load_config(path, model_name_or_path=str(tmp_path))
    args = build_grpo_config(config, _CaptureConfig).kwargs
    assert args["use_vllm"] is True
    assert args["vllm_mode"] == "server"
    assert args["chat_template_kwargs"] == {"enable_thinking": True}
    assert args["reward_weights"] == [1.0, 0.1]
    assert args["loss_type"] == "grpo"

    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setitem(
        sys.modules, "trl", SimpleNamespace(GRPOConfig=_CaptureConfig, GRPOTrainer=None)
    )
    with pytest.raises(ValueError, match="opd-math merge-lora"):
        train_grpo(config, [None], StageLogger())
    assert "unmerged LoRA checkpoint" in capsys.readouterr().out
    with pytest.raises(FileExistsError, match="Merge destination already exists"):
        merge_lora(tmp_path, tmp_path)


def test_distillation_resolution_prefers_native_and_falls_back_to_gold(monkeypatch):
    native = SimpleNamespace(DistillationTrainer=object(), DistillationConfig=object())
    gold = SimpleNamespace(GOLDTrainer=object(), GOLDConfig=object())
    modules = {"trl": native, "trl.experimental.gold": gold}
    monkeypatch.setattr(trl_compat, "import_module", modules.__getitem__)
    assert trl_compat.resolve_trl_distillation_backend() == (
        native.DistillationTrainer,
        native.DistillationConfig,
        "trl_distillation",
    )
    modules["trl"] = SimpleNamespace()
    assert trl_compat.resolve_trl_distillation_backend() == (
        gold.GOLDTrainer,
        gold.GOLDConfig,
        "gold",
    )


def test_opd_config_keeps_objectives_pure(tmp_path):
    from opd_math.trainers.opd import build_opd_config

    path = tmp_path / "opd.yaml"
    path.write_text("stage: opd\n", encoding="utf-8")
    config = load_config(path)
    for backend in ("trl_distillation", "gold"):
        args = build_opd_config(config, _CaptureConfig, backend).kwargs
        assert args["beta"] == 1.0
        assert args["lmbda"] == 1.0
        assert args["use_vllm"] is True
    args = build_opd_config(config, _CaptureConfig, "policy_gradient_rkl").kwargs
    assert args["beta"] == 0.0
    assert args["num_iterations"] == 1
    assert "reward_weights" not in args
