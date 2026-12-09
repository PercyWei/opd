import json
import sys
from types import SimpleNamespace

import pytest

from opd_math.config import EVAL_DATASET, load_config
from opd_math.eval import compare, math500_eval
from opd_math.eval.compare import run_compare
from opd_math.utils.logging import StageLogger


@pytest.fixture
def fake_eval(monkeypatch, tmp_path):
    rows = [
        {"unique_id": "a", "problem": "2+2", "answer": "4", "subject": "Algebra", "level": 1},
        {"unique_id": "b", "problem": "2+3", "answer": "5", "subject": "Algebra", "level": 1},
    ]
    config = tmp_path / "eval.yaml"
    config.write_text("stage: eval\nevaluation:\n  num_samples: 2\n", encoding="utf-8")
    monkeypatch.setattr(math500_eval, "load_math500", lambda: rows)
    monkeypatch.setattr(math500_eval, "is_adapter_checkpoint", lambda name: False)
    monkeypatch.setattr(compare, "EVAL_SIZE", len(rows))

    class FakeLLM:
        def __init__(self, model, **kwargs):
            self.model = model

        def chat(self, messages, sampling_params, chat_template_kwargs, use_tqdm):
            assert sampling_params["n"] == 2
            assert chat_template_kwargs == {"enable_thinking": True}
            assert use_tqdm is False
            assert all(message[0]["role"] == "user" for message in messages)
            answers = [["4", "9"], ["5", "5"]] if self.model == "left" else [["4", "4"], ["0", "0"]]
            return [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            index=index, text=rf"\boxed{{{answer}}}", finish_reason="stop"
                        )
                        for index, answer in reversed(list(enumerate(group)))
                    ]
                )
                for group in answers
            ]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=dict))

    def evaluate(model, output):
        return math500_eval.run_eval(
            load_config(config, model_name_or_path=model, output_dir=str(output)), StageLogger()
        )

    return evaluate


def test_evaluation_artifacts_and_paired_comparison(fake_eval, tmp_path):
    left, right, compared = (tmp_path / name for name in ("left", "right", "comparison"))
    left.mkdir()
    left_summary = fake_eval("left", left)
    right_summary = fake_eval("right", right)

    assert left_summary["protocol"]["dataset"] == EVAL_DATASET
    assert left_summary["protocol"]["split"] == "test"
    assert left_summary["accuracy"] == 0.75
    assert left_summary["pass_at_n"] == 1.0
    assert right_summary["accuracy"] == right_summary["pass_at_n"] == 0.5
    left_rows = [json.loads(line) for line in (left / "predictions.jsonl").read_text().splitlines()]
    assert [sample["prediction"] for sample in left_rows[0]["samples"]] == ["4", "9"]

    result = run_compare(left, right, compared, StageLogger())
    assert result["accuracy_delta_right_minus_left"] == -0.25
    assert result["left_wins"] == result["right_wins"] == 1
    assert result["ties"] == 0
    assert json.loads((compared / "comparison.json").read_text()) == result
    with pytest.raises(FileExistsError):
        fake_eval("new", left)


def test_compare_rejects_sampling_mismatch(fake_eval, tmp_path):
    left, right, compared = (tmp_path / name for name in ("left", "right", "comparison"))
    fake_eval("left", left)
    right_summary = fake_eval("right", right)
    right_summary["protocol"]["sampling"]["temperature"] = 0.9
    (right / "summary.json").write_text(json.dumps(right_summary), encoding="utf-8")
    with pytest.raises(ValueError, match="protocols differ"):
        run_compare(left, right, compared, StageLogger())
    assert not compared.exists()
