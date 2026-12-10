# 20261209_Effort 与 Privilege-Induced Style Drift 离线诊断

创建时间 20261209 17:29:49 +0800

最后修订时间 20261210 10:20:58 +0800

同一批学生 completion token 在不同教师提示下逐 token 打分，用于检验 PI（privileged information，即随题提供的参考解）引起的 Style logprob 变化与 effort 提示变化的关系。默认学生和教师均为 Qwen3-4B。采样和 `verl_ref` 打分使用 verl，统计阶段可以在 macOS CPU 环境独立运行。

## 运行

在项目根目录使用示例配置。配置中的相对路径以执行目录为准。干跑只输出配置参数的路径和阶段顺序。设置 `PYTHONDONTWRITEBYTECODE=1` 可同时禁用 Python 的导入缓存写入。

```sh
PYTHONDONTWRITEBYTECODE=1 uv run python \
  -m exploration.effort_pi_diagnostic run \
  --config src/exploration/effort_pi_diagnostic/config.example.yaml --dry-run
uv run pytest src/exploration/effort_pi_diagnostic/tests
```

原生运行使用 Linux CUDA 主环境（已在根目录 `pyproject.toml` 与 `uv.lock` 统一锁定 `verl==0.8.0`、`torch==2.8.0`、`vllm==0.11.0` 与 `flash-attn==2.8.3`）：在项目根目录执行 `bash prepare_cuda_wheels.sh && uv sync --frozen` 准备环境。驱动程序需可见 `n_gpus_per_node` 指定的 GPU。多节点运行在同一个 Ray 集群下设置 `RAY_ADDRESS` 和 `nnodes`。

```sh
CUDA_VISIBLE_DEVICES=0 uv run python -m exploration.effort_pi_diagnostic run \
  --config src/exploration/effort_pi_diagnostic/config.example.yaml
```

`run` 顺序执行 `sample`、`score`、`analyze`。将子命令替换为对应阶段即可单独运行。将采样与打分产物复制到 CPU 环境中配置的 `output_dir` 后，可用 `.venv/bin/python` 单独执行 `analyze`，其中分析模块的第三方依赖仅为 NumPy。

`sample.train_source` 指定采样训练集，`sample.eval_source` 指定用于去重的 MATH-500。两者可使用受支持的 Hugging Face 仓库 ID、本地 JSON、JSONL 或 Parquet 文件，或本地目录，例如 `data/raw/DigitalLearningGmbH-MATH-lighteval` 和 `data/benchmarks/math-500`。

- `worker_impl: auto` 自动解析已安装的 worker。v0.10.0 走 engine reference worker 与 verl 原生异步 vLLM replica。同步 rollout 的旧版 verl 可用 `worker_impl: fsdp`。BF16/FSDP2、`param_offload` 和固定或动态 microbatch 按 `verl` 配置。旧版动态打分的预算 `log_prob_max_token_len_per_gpu` 应覆盖 `max_model_len + sample.max_new_tokens` 的物理填充宽度。
- `colocate_rollout_and_ref: true` 在 `run` 中将 rollout 和 reference worker 放入同一 GPU 资源池。启用时为两个模型和 vLLM cache 预留显存。默认分阶段释放 GPU。
- `scoring_backend: vllm_echo` 使用项目既有的 OpenAI-compatible `/v1/completions` echo provider。服务器须返回 `prompt_token_ids` 和逐 token logprob，并接受 `max_tokens: 0`、`echo: true`、`add_special_tokens: false`。配置 `score.vllm_base_url`，并确保部署的模型名与 `teacher_name_or_path` 一致。学生与教师共享 token-to-ID 词表，所有条件使用学生的 chat template。固定 checkpoint 路径或对应部署可保证续跑期间权重身份稳定。

## 实验条件和产物

Stage 1 先剔除 MATH-500 重题及训练集内部重复题，再按 `(subject, level)` 在各非空层轮转抽取 160 题，每题采样两条。`sample_manifest.json` 记录输入、分层计数与 SHA-256。`rollouts.jsonl` 保存精确 prompt、assistant 后缀及 completion token ID、解码片段、文本、答案和状态。`think_span` 与 `answer_span` 是基于 completion 的零起点半开 token 区间。跨 UTF-8 字节的字符归入完成该字符的 token，前续片段可为空。与标签重叠的 token 标为控制标记，有效 EOS 独立记录。采样准入按完整 prompt 与请求的最大生成预算计算，超限轨迹保留供计数。

| 条件 | 提示 |
| --- | --- |
| `base` | 使用项目的基础数学提示，采样也用此条件 |
| `base+PI` | 使用 RLCSD 包装提供数据集参考解和答案 |
| `LT`、`HT` | 分别要求常规检查和比较替代方法并深入检查 |
| `LT+PI`、`HT+PI` | 与上述 effort 提示配对，使用同一参考解 |
| `wrong_PI` | 使用同题其他已验证错误轨迹的参考解，回答段的 boxed 答案须与正解不等价。最多取 `wrong_pi_k` 个，将各上下文的概率取均值后求对数 |
| `len_matched_irrelevant_PI` | 使用答案与目标题正解不等价的其他题参考解，将完整提示 token 数匹配到该轨迹的 `base+PI` |
| `alt_template`、`answer_only`、`MT` | 可选变体，分别更换 RLCSD 包装、只提供答案或使用中等 effort 提示 |

`score.wrapper` 支持 RLCSD `neutral`、`verbose`、`terse`。`neutral` 对应原生产提示。PI 条件使用统一包装，`base` 使用项目原基础提示，因此 `P_B` 包含加入参考解及其包装的变化。长度匹配的无关参考解用于检查同一包装、总 token 数下的变化。适配包含 MIT 版权声明，词表来自论文 v2 附录 C。 [RLCSD MIT 源码](https://github.com/THU-BPM/RLCSD/tree/a6f8afa7aa7fad82eca12984a3071840a6af4d50/src) · [RLCSD v2 附录 C](https://arxiv.org/html/2606.11709v2#A3)

Stage 2 仅裁剪 PI 解答正文，保留题目、答案、包装和 assistant 后缀。同一轨迹的可用正确 PI 条件共享同一段裁剪后的正文。逐条件验证后缀 token ID 及实际的 `prompt + completion` 长度。超限记作 `context_overflow`，缺少非自身负例或精确长度匹配记作 `missing_hint`。每个教师与条件独立缓存到 `scores/`。`score_manifest.json` 保存指纹、文件校验值、覆盖计数和复打分噪声地板。打分使用温度 1.0 的全词表 logprob。`score.noise_repeats` 设为正数可启用重复打分，`score.noise_atol` 控制逐 token 最大绝对误差阈值。

Stage 3 采用六核心条件均可用的配对轨迹，按 `<think>` 和回答分段并分层统计正确与错误轨迹。`P_B/P_L/P_H` 为加入正确 PI 的 logprob 变化，`E_0/E_1` 为无 PI 和有 PI 时的 `LT−HT`，`I=P_H−P_L`。通过按题分组的五折 OOF（out-of-fold，留出折预测）、轨迹内连续块留出和成对按题 bootstrap 检验残差化效果，95% 区间在每次重抽中重新拟合 OOF 斜率。可将盲审标注写为 JSONL 并配置 `analysis.task_anchors_path`，每行包含 `rollout_id` 和零起点 `token_index`。

预注册判定要求至少 5 道题、100 次重抽且每项至少 80% 重抽值有效。Go 要求 95% 区间分别支持 Style 的 `|r|` 高于 Task（原始及轨迹内中心化）、Style 幅度保留率低于 0.80、Style/Task 幅度比下降、Task 幅度保留率高于 0.80，以及 `wrong_PI` 的 Style 方向一致率高于 0.50。明确反向的任一门槛触发 No-Go，其余为 Partial。G-OPD 的低方差 Neutral 放大检测独立报告，分别统计有效 EOS、词元及两者合并的口径。

- `summary.json` 保存汇总、覆盖率、区间、判定和 G-OPD 敏感度。
- `report.md` 记录结果、门槛和缺失条件计数。
- `stratified_metrics.tsv` 保存分层效应。`top_tokens.tsv` 保存原始信号和 OOF 残差的 Top-20 采样位置、token 类别及符号翻转。

## 看板

在项目根目录启动 Streamlit，在浏览器打开 `http://127.0.0.1:8501`。省略 `--input-root` 时扫描 `outputs`，也可指定多个运行的父目录、单个运行目录或 `summary.json`。

```sh
bash src/exploration/effort_pi_diagnostic/scripts/dashboard.sh --input-root outputs/effort_pi_qwen3_4b
```

若在远程服务器启动，从本机执行 `ssh -L 8501:127.0.0.1:8501 <host>`，再打开同一浏览器地址。也可将 `summary.json`、`stratified_metrics.tsv`、`top_tokens.tsv`、`sample_manifest.json` 和 `score_manifest.json` 复制到本机的同一运行目录，使用该目录启动。需要查看单条轨迹时，再复制 `rollouts.jsonl`。复制新产物后可点击侧栏的「刷新最新磁盘数据」。
