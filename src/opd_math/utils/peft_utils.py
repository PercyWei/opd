"""Create, detect and export LoRA models without importing ML stacks at startup."""

from pathlib import Path
from tempfile import TemporaryDirectory


def make_peft_config(config):
    if not config.enabled:
        return None
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
    )


def is_adapter_checkpoint(model_name_or_path):
    path = Path(model_name_or_path).expanduser()
    if path.is_dir():
        return (path / "adapter_config.json").is_file()
    from transformers.utils.peft_utils import find_adapter_config_file

    return find_adapter_config_file(str(model_name_or_path)) is not None


def merge_lora(adapter_path, output_dir):
    output_dir = Path(output_dir).expanduser()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Merge destination already exists: {output_dir}")

    from peft import AutoPeftModelForCausalLM, PeftConfig, PeftType
    from transformers import AutoTokenizer
    from transformers.utils.hub import cached_file

    adapter_path = str(Path(adapter_path).expanduser())
    adapter_config = PeftConfig.from_pretrained(adapter_path)
    if adapter_config.peft_type != PeftType.LORA:
        raise ValueError(f"Expected a LoRA checkpoint at {adapter_path}")

    model = AutoPeftModelForCausalLM.from_pretrained(adapter_path, dtype="auto")
    merged = model.merge_and_unload(safe_merge=True)
    tokenizer_config = cached_file(
        adapter_path, "tokenizer_config.json", _raise_exceptions_for_missing_entries=False
    )
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path if tokenizer_config is not None else adapter_config.base_model_name_or_path
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
        merged.save_pretrained(temporary)
        tokenizer.save_pretrained(temporary)
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"Merge destination already exists: {output_dir}")
        Path(temporary).rename(output_dir)
    return str(output_dir)


def finish_training(trainer, config, logger):
    from transformers.trainer_callback import PrinterCallback, TrainerCallback

    metric_names = {"loss", "train_loss", "learning_rate", "epoch"}
    metric_prefix = "opd/"
    if config.stage == "grpo":
        metric_names.add("reward")
        metric_prefix = "rewards/"

    class StageProgress(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            fields = {
                name: f"{value:.6g}"
                for name, value in (logs or {}).items()
                if isinstance(value, (int, float))
                and (name in metric_names or name.startswith(metric_prefix))
            }
            if fields:
                logger.info("Training metrics", step=state.global_step, **fields)

    output_dir = Path(config.training.output_dir)
    merged_dir = output_dir / "merged"
    merge = config.peft.merge_lora_after_train
    if merge and (merged_dir.exists() or merged_dir.is_symlink()):
        raise FileExistsError(f"Merge destination already exists: {merged_dir}")

    trainer.remove_callback(PrinterCallback)
    trainer.add_callback(StageProgress())
    with logger.stage("Training", output=output_dir):
        trainer.train()
    with logger.stage("Saving model", output=output_dir):
        trainer.save_model(str(output_dir))

    if merge:
        trainer.accelerator.wait_for_everyone()
        if trainer.accelerator.is_main_process:
            with logger.stage("Merging LoRA", input=output_dir, output=merged_dir):
                if trainer.is_deepspeed_enabled:
                    from transformers.integrations.deepspeed import unset_hf_deepspeed_config

                    # The rank-zero CPU export must not enter ZeRO-3 loading collectives.
                    unset_hf_deepspeed_config()
                merge_lora(output_dir, merged_dir)
        return str(merged_dir)
    return str(output_dir)
