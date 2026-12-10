# 20261207_opd-math

创建时间：20261207 15:17:44 Asia/Shanghai  
最后修订时间：20261210 10:20:58 Asia/Shanghai

框架以 `Qwen/Qwen3-4B` 为 student，通过 TRL 和 vLLM 运行两条独立的后训练流水线，并在相同的 MATH-500 评估设置下做逐题比较。

| 流水线 | 训练目标 | 初始权重 |
| --- | --- | --- |
| SFT → GRPO | 对解答做 assistant-only SFT，再用答案正确性（权重 1.0）和格式（权重 0.1）奖励做 GRPO | SFT 从 Qwen3-4B 开始，GRPO 从 SFT 导出的模型开始 |
| OPD | 用 student 自采样续写和 frozen teacher 的分布做 Reverse KL 蒸馏 | 直接从 Qwen3-4B 开始，默认用 Qwen3-8B（LoRA）或 Qwen3-14B（全参数）作为 teacher |

## 安装与 CPU 检查

Python 3.11（见 `.python-version`），主环境由 `uv` 锁死为 `verl==0.8.0` + `torch==2.8.0`（Linux x86_64 额外安装 `vllm==0.11.0` 与本地 `.wheels/` 中的 `flash-attn==2.8.3`；macOS 仅安装 CPU 与开发依赖）。PyPI 与 Python 镜像配置在 `~/.config/uv/uv.toml`。

```bash
bash prepare_cuda_wheels.sh
uv sync
uv run pytest
uv run ruff check src tests
uv run opd-math --help
uv run opd-math opd --config configs/opd_qwen3_4b_lora.yaml --dry-run
uv run python -m exploration.effort_pi_diagnostic run --config src/exploration/effort_pi_diagnostic/config.example.yaml --dry-run
```

Linux CUDA 服务器同步锁定环境可执行 `bash prepare_cuda_wheels.sh && uv sync --frozen && uv pip check`。如需遗留的 TRL/DeepSpeed 流水线，可在独立环境按需安装 `trl>=0.29.1` 与 `deepspeed>=0.17`（勿与 `verl` 混装）。运行前根据 GPU 数量和显存设置 batch size、上下文长度与 vLLM 显存比例。各 `--dry-run` 命令只读取配置并输出执行参数。

用 `bash src/exploration/effort_pi_diagnostic/scripts/dashboard.sh` 启动 Effort/PI 诊断看板。 [看板使用说明](src/exploration/effort_pi_diagnostic/README.md#看板)

## 数据与配置

训练源由 `data.train_source` 指定。默认加载 `DigitalLearningGmbH/MATH-lighteval` 的 `train`。也支持 `EleutherAI/hendrycks_math` 的七个科目 `train` 合并，以及本地 JSON、JSONL 或 Parquet。请为本地 SFT 数据提供 `problem` 和 `solution`，GRPO 使用明确的 `answer` 或 `solution` 中的最终答案，OPD 使用题目本身。

训练准备阶段固定加载 `HuggingFaceH4/MATH-500` 的 `test`，对题目文本做 Unicode NFKC 规范化、大小写折叠与空白合并，先排除重合题，再去除训练内部重复。训练日志记录原始、排除、内部重复和最终样本数。独立评估使用同一固定测试分割。 [MATH-lighteval](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval)、[Hendrycks MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math)、[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)

各阶段配置位于 `configs/`。通过 `model.enable_thinking` 控制 Qwen3 chat template。默认采样为 thinking 的 `temperature=0.6, top_p=0.95, top_k=20` 或 non-thinking 的 `0.7, 0.8, 20`。LoRA 用 `peft.enabled: true`，全参数用 `false`。BF16 与梯度检查点由 `training.bf16` 和 `training.gradient_checkpointing` 设置。 [Qwen3 采样建议](https://huggingface.co/Qwen/Qwen3-4B#switching-between-thinking-and-non-thinking-mode)

## 训练与比较

```bash
CUDA_VISIBLE_DEVICES=0 scripts/run_sft_grpo_pipeline.sh lora
CUDA_VISIBLE_DEVICES=0 scripts/run_opd_pipeline.sh lora
scripts/run_compare.sh
```

两个训练脚本分别评估各自的最终模型。两边都可选择 `full`，OPD 也可选择 `pg-rkl-lora`。通过 `OPD_RUN_DIR` 设置本次运行的输出目录。多卡训练可设置 `OPD_ACCELERATE_CONFIG=configs/accelerate/deepspeed_zero2.yaml`、`deepspeed_zero3.yaml` 或 `fsdp_bf16.yaml` 的完整路径，并配合 `CUDA_VISIBLE_DEVICES` 和配置里的进程数。也可单独启动各阶段。

```bash
accelerate launch --config_file configs/accelerate/deepspeed_zero2.yaml \
  --module opd_math.cli sft --config configs/sft_qwen3_4b_lora.yaml
opd-math eval --config configs/eval_math500.yaml --model outputs/opd_lora/train/merged \
  --output-dir outputs/opd_lora/eval
scripts/run_compare.sh outputs/sft_grpo_lora/eval outputs/opd_lora/eval outputs/compare
```

LoRA 示例在训练输出目录保存 adapter，并在 `merged/` 导出给 GRPO 或 vLLM 评估使用的完整模型。已有 adapter 可用以下命令单独导出。

```bash
opd-math merge-lora --adapter outputs/sft_grpo_lora/sft --output-dir outputs/sft_merged
```

评估写入 `predictions.jsonl` 和 `summary.json`，使用新建或空的输出目录。汇总提供准确率，多次采样时也记录至少一次答对的题目比例。比较要求相同的评估数据、prompt 和采样设置，按问题 ID 配对后写入 `comparison.json`。同一对比应使用相同的 `eval_math500.yaml`，仅为各模型覆盖 `--model` 与 `--output-dir`。

## OPD 后端与 vLLM

- `auto` 优先使用 TRL `DistillationTrainer`，支持的旧版本可使用实验性 GOLD 接口。原生 Distillation 仅用 student 生成的轨迹，GOLD 设为 `lmbda=1.0`。两者使用 `beta=1.0` 取 Reverse KL。没有可用的 TRL 蒸馏接口或设置了远程 teacher 时，`auto` 使用 `policy_gradient_rkl`。TRL 0.29.x 的 GOLD 在 vLLM rollout 时会丢弃 Qwen3 的角色分隔符，`auto` 此时使用 policy-gradient 后端。 [TRL Distillation](https://huggingface.co/docs/trl/en/distillation_trainer)
- `policy_gradient_rkl` 使用逐 token 的 `log p_teacher − log p_student` 作为分离梯度的 advantage。Teacher 可以逐块在本地打分，或接收相同 token ID 后通过 vLLM `/v1/completions` 返回 prompt logprobs。Student 与 teacher 须使用同一 token ID 语义。 [Thinking Machines Lab OPD](https://thinkingmachines.ai/blog/on-policy-distillation/)
- GRPO 和 OPD 默认使用 colocate rollout。使用独立 rollout server 时，在训练 YAML 设置 `vllm.vllm_mode: server` 和 `vllm.vllm_server_base_url`。在独立设备运行 `CUDA_VISIBLE_DEVICES=1 scripts/run_vllm_server.sh rollout Qwen/Qwen3-4B`。GRPO 的 server 模型应为对应的 SFT 导出路径。TRL 1.19 搭配 vLLM 0.28 及以上时，可向 rollout 脚本传入 `--return-sampling-mask`，在 top-k/top-p 下使用服务器实际的采样候选集。 [TRL vLLM](https://huggingface.co/docs/trl/en/vllm_integration)
- 远程 teacher 使用另一套服务。运行 `CUDA_VISIBLE_DEVICES=2 scripts/run_vllm_server.sh teacher Qwen/Qwen3-8B`，在 OPD YAML 设置 `opd.teacher_vllm_base_url: http://127.0.0.1:8001` 及对应的 teacher 模型名。
