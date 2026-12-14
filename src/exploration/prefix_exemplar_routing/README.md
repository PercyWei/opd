# 20261214_前缀条件下的跨题例题动态路由

创建时间 20261214 10:57:43 +0800

最后修订时间 20261214 17:03:57 +0800

[Exp03 实验设计](../../../docs/exp03_prefix_exemplar_routing.md)用同题两条学生前缀检验近邻例题的局部效应是否翻转。每个条件只接管一小段，随后撤掉例题，按固定预算内的最终数学答案判分。实验不更新模型，也不调用 LLM Judge。

## 运行

在仓库根目录使用 Python 3.11。相对路径从当前工作目录解析。路由输入为 Exp01 或 `screen-hard` 生成的 `sample_manifest.json` 和 `rollouts.jsonl`，每题恰有两条轨迹。加载时核验 SHA-256、条数和轨迹 ID。模型和 tokenizer 应与采样一致。

```sh
cfg=src/exploration/prefix_exemplar_routing/config.example.yaml
.venv/bin/python -m exploration.prefix_exemplar_routing run --config "$cfg" --dry-run
.venv/bin/python -m exploration.prefix_exemplar_routing run --config "$cfg"
```

`run` 按下表顺序执行。替换子命令即可单独运行任一阶段，每个子命令均接受 `--dry-run`。预检只读取配置和样本，统计通过前缀与 B 预算检查的题数，不下载模型、不写实验产物。样本缺失时仅列出计划。检索阈值和教师上下文长度还会影响实际题数。

| 子命令 | 运行环境 | `paths.output_dir` 下的主要产物 |
| --- | --- | --- |
| `retrieve` | 默认 CPU，`hf_embed` 使用 CUDA | `exemplars.jsonl`、`retrieval_manifest.json` |
| `score` | Transformers 与 CUDA | `routing_scores.jsonl`、`score_manifest.json` |
| `intervene` | vLLM 或 Transformers 与 CUDA | `interventions.jsonl`、`intervene_manifest.json` |
| `analyze` | CPU，统计仅用 NumPy 与标准库 | `analysis/metrics.json`、`analysis/problem_table.tsv`、`analysis/report.md` |

`intervene` 按批次原子提交至 `.interventions/`，中断后用相同配置重跑该子命令即可跳过已提交的键。键由题目、轨迹、位置、种子和条件组成。完成后合并并清理分批文件。输入摘要或实验设置变化时使用新的输出目录，单独调整 `analyze` 参数可以复用续写。分析会校验样本和各阶段产物，需保留完整目录。

## 高难度竞赛题

### 下载与准备

`scripts/prepare_datasets.sh` 默认从 ModelScope 下载全部六个数据集。用 `--source hf` 切换到 Hugging Face，用位置参数指定子集。脚本优先调用 PATH 中的 `modelscope` 或 `hf`，缺失时分别使用 `uvx --from modelscope modelscope` 或 `uv run hf`。原始文件齐全时跳过下载，`--force` 可强制刷新。每次运行都会为所选的 math-500、omni-math、aime-2024 和 aime-2025 重建从 `data/benchmarks/` 指向 `data/raw/` 的相对软链。math-lighteval 和 deepscaler-preview 仅保留原始文件。

```sh
scripts/prepare_datasets.sh --list
scripts/prepare_datasets.sh --source ms math-500 omni-math aime-2024 aime-2025 deepscaler-preview
.venv/bin/python -m exploration.prefix_exemplar_routing prepare-hard \
  --raw-dir data/raw --output-dir data/processed/exp03_hard --seed 42 \
  --math500-path data/benchmarks/math-500/test.jsonl
```

`prepare-hard` 在 CPU 上生成三个文件。

- `candidates.jsonl` 包含 AIME 2024、2025 全部题目和 Omni-MATH 的分层样本。Omni-MATH 在难度区间 [5, 6)、[6, 7)、[7, 8) 分别最多抽 120、60、60 题。答案须为 1 至 30 个字符，排除证明、布尔等文本后通过数学验证器自检。
- `exemplar_pool.jsonl` 合并难度 ≥ 4 的 Omni-MATH 和 DeepScaleR-Preview 中题干、解答、答案齐全的记录。按规范化题干排除全部候选题、固定例题、可用的 MATH-500 和池内重复题。未指定 `--math500-path` 时检查 `<raw-dir>/math-500/test.jsonl`。
- `preparation.json` 保存抽样参数、分层题数、例题来源计数和两个 JSONL 的 SHA-256。若 `math500_path` 为 null，表示准备时缺少该文件，未执行这项排除。

### 基线筛选与路由

下面的命令使用 [竞赛配置](config.hard.example.yaml)。运行前检查嵌入模型路径。如使用本地学生权重，令 `--model` 和 YAML 中的 `model.model_name_or_path` 指向同一目录。`prepare-hard` 和 `screen-hard` 的 `--dry-run` 只列出路径和参数。

```sh
cfg=src/exploration/prefix_exemplar_routing/config.hard.example.yaml
.venv/bin/python -m exploration.prefix_exemplar_routing screen-hard \
  --candidates data/processed/exp03_hard/candidates.jsonl --output-dir outputs/exp03_hard_screen \
  --model Qwen/Qwen3-4B --backend vllm --max-new-tokens 8192 \
  --batch-size 256 --target-problems 150 --seed 42
.venv/bin/python -m exploration.prefix_exemplar_routing retrieve --config "$cfg"
.venv/bin/python -m exploration.prefix_exemplar_routing ceiling --config "$cfg"
.venv/bin/python -m exploration.prefix_exemplar_routing score --config "$cfg"
.venv/bin/python -m exploration.prefix_exemplar_routing intervene --config "$cfg"
.venv/bin/python -m exploration.prefix_exemplar_routing analyze --config "$cfg"
```

`screen-hard` 用 Qwen3-4B Thinking 对每题独立生成两条 B 轨迹，默认使用 vLLM，也可指定 `--backend hf`。全部结果保存在 `all_rollouts.jsonl`。两条思考段都能到达偏移 64、前缀已不同且预算足够的题目构成各层的合格样本。

筛选枚举整层及其组合，在合格样本上计算 All B 准确率和失败中截断所占比例。优先选准确率非 0、非 1 的组合，再要求截断占比 ≤ 75%，之后按准确率到 [35%, 60%] 的距离、可覆盖的目标题数、距区间中点的距离和截断占比排序。超过上限时只按种子和题目 ID 的散列顺序保留前 150 题，不按单题答对次数取舍。`screening_summary.json` 记录各层统计、入选层、回退原因和截取前后指标。`rollouts.jsonl` 与 `sample_manifest.json` 供后续各阶段使用。

竞赛配置采用 `e2opsd_native` 包装，在思考段偏移 64 处按最近 64 个 token 的 `logprob_gain_mean` 排序，接管最多 256 个 token。要比较反思时机，复制 YAML，将 `scoring.position_coord` 设为 `first_reflection`，保留 `intervention_positions: [64]` 并使用独立的 `paths.output_dir`，再执行 `run`。筛选结果可共用。

### 全程提示探测

`ceiling` 在 `retrieve` 之后独立运行，不依赖评分，也不包含在 `run` 中。预检用 `ceiling --config "$cfg" --dry-run`。在 t = 0、L = full 下，对每个检索成功的题目和每个种子，从空前缀分别运行 B、F、N、R。四个条件共享随机种子，直接生成至 EOS 或 `intervene.total_budget`，中途不交还。若任一提示加完整预算超出模型上下文，整题排除。

结果位于 `paths.output_dir/ceiling/`。各批原子写入 `.parts/`，中断后用同一命令续跑。完成时合并为 `results.jsonl`，摘要记入 `ceiling_manifest.json`。`metrics.json` 和 `report.md` 给出四种策略准确率、六组按题配对的差值、95% bootstrap 区间、符号翻转检验、相对 B 的状态转移、长度和复制诊断。先按题平均各个种子，再对题等权统计。完成时准确率以完成数为分母，完成且错误占比和截断率以全部生成为分母。

## 例题与提示词

- **B** 使用采样时的学生提示。**F** 为 [OP²SD 固定代数例题和简洁解答](https://arxiv.org/pdf/2608.09228)，答案为 79。**N** 和 **R** 分别为近邻和非近邻。每题只检索一次，所有轨迹、位置和种子共享同一组例题。
- `wrapper.style: neutral` 对 F、N、R 使用相同的例题标签和指令。另两种包装分别按 [OP²SD 图 2](https://arxiv.org/pdf/2608.09228#page=3) 和 [E²-OPSD 的 EGT 教师提示](https://arxiv.org/pdf/2610.05048#page=18) 改写。`op2sd_native` 强调独立求解，`e2opsd_native` 提示迁移策略。例题保留原解，清除聊天控制符和思考标签。B 必须复现原采样提示的完整 token ID，所有教师共享 B 的 assistant 后缀。默认额外核对采样记录中的后缀。
- `retrieval.train_dataset` 和 `eval_dataset` 接受项目支持的 MATH 数据源或本地 JSON、JSONL、Parquet 文件及目录。默认排除 MATH-500 和训练集内部重复题，再按清洗后的题干检索，排除自身、精确匹配和相似度 ≥ 0.95 的候选。缺失答案时从解答中提取 boxed 答案，无法提取则排除。竞赛配置用 `eval_dataset: null` 跳过加载 MATH-500，用 `match_level: false` 允许跨难度检索及空难度标签。
- 默认 `tfidf` 仅用训练题干拟合平滑 IDF，按余弦相似度选同级第一名。`hf_embed` 用指定嵌入模型最后一个非填充 token 的归一化向量。`seeded_topk` 按检索种子和题目 ID 在合格的前 k 名中均匀抽取。若要采用设计文档的 15 个候选，设 `neighbor_selection: seeded_topk`、`neighbor_topk: 15`。可用 `paths.pool_cache_dir` 缓存相似度矩阵。
- 默认要求 N 的相似度 ≥ 0.35，R 的相似度 < 0.20。按解答字符数计算相对差 `abs(len(R) - len(N)) / len(N)`，从 25% 容差开始，每次增加 25 个百分点，在首个有候选的范围内均匀抽取。记录实际偏差和放宽情况。无法配对的题及原因写入检索清单。

## 评分和接管

`completion_idx` 从生成序列的第 0 个 token 计数，`think_offset` 从思考段起点计数。换算后的绝对位置为 `t_idx`。两条前缀必须已经不同，整个半开窗口 `[t_idx - w, t_idx)` 必须落在思考段且不越过 EOS。所有条件都须容纳接管，B 还须容纳完整预算。原轨迹终局对错不参与分组。

`first_reflection` 将 t 作为最小思考偏移。逐条轨迹从 `think_start + t` 开始检查已生成前缀，首次完整读到 wait、alternatively、hold on、hmm、let me reconsider、let me check 或 actually 时触发，忽略大小写并要求单词边界。检测只使用 `token_pieces[:t_idx]`，允许短语跨 token，阈值之前已读完的提示词不触发。两条轨迹各有自己的 `t_idx`。任一轨迹缺少触发点或预算不足时跳过该题在此 t 的配对。

每个条件分块重放一次，复用 KV 缓存。在 `len(prompt) - 1 + j` 读取预测已生成 token `y[j]` 的 logits，以 FP32 计算全词表统计。窗口默认长 64。对每一条件 c 取窗口均值，N、R 分别减 F 得到 `s_nf`、`s_rf`。两种分数独立排序，平分时按轨迹 ID 升序取第一条为高分组。

| `scoring.score_metric` | 每个位置的条件统计量 |
| --- | --- |
| `forward_kl_mean`（默认） | 教师到学生的前向 KL 散度 `KL(P_c ‖ P_B)`。高分表示相对 F 的分布偏移更大 |
| `logprob_gain_mean` | `log P_c(y[j]) - log P_B(y[j])`。减 F 后得到文档 §3.3 的对数似然差 |

`rel_pos` 为 `(t_idx - think_start) / (total_budget - think_start)`，仅依赖已知位置和预算。评分同时保存两种统计量、学生窗口平均熵和末位熵、各教师平均熵及其差值。

接管阶段使用条件提示加原始前缀，最多生成 `intervene.takeover_tokens` 个 token，默认 64，竞赛配置为 256。遇到 EOS 立即结束。否则，若预算仍有剩余，用 B 提示、原前缀和接管 token 继续生成。总预算 8192 包含原前缀。四个条件共享同一前缀和种子对应的随机流，两阶段分别派生种子。vLLM 批量生成，HF 为保持逐请求随机流独立，按请求依次采样。

整条 completion 用项目数学验证器判分，格式单独统计。耗尽预算仍无 EOS 一律计错。仅对新增文本检查 N、R 中题干未出现的数字、例题答案复用和最长连续词法单元重合，作为表面复制线索。

## 统计和决策

每个位置分别在同一批完整配对上统计。先按前缀和条件对种子平均，再按题等权重组十种策略。`Random` 精确平均两种分配。逐题核验 §3.5 恒等式，最大绝对残差不得超过 `1e-12`。95% 区间来自按题配对 bootstrap，双侧 p 值按题翻转差值符号。

- **G1** 记录静态 N 相对 F 和 R 的差值，不作否决。
- **G2** 要求高低分组的 N−F 效应异号，且各独立种子或各可用位置的方向一致。贪心和 `top_k: 1` 不能凭重复种子通过。出现反向翻转时仍按预设方向检验 G3。
- **G3** 要求 N/F 动态相对随机的准确率增量至少 2 个百分点，区间下界大于零，且动态准确率同时高于静态 F、N、R。
- **G4** 以逐题增量差 `G_N/F - G_R/F` 为响应，分别按两套排序取学生平均熵、末位熵、相对位置、前向 KL 差、教师熵差的题内高低差作为控制变量。回归截距为控制后的增量差。在零截距模型下按题翻转残差。这里将稳健性具体化为原始差和调整后差均为正且双侧 p ≤ 0.05。截距不可识别或缺少残差自由度时不通过。默认 KL 排序下 KL 差也决定分组，零协变量差处的截距可能涉及外推。

§4.3 的定性分支采用以下判定。通过 G2–G4 为 Branch 2。仅在另有阶段 2 在线实测结果时，可向 Python 函数 `analyze(..., online_gain=...)` 传入准确率增量，离线通过且在线增量非正为 Branch 5。G3 通过、G4 未通过、R 路由有正收益且两种增量相差不超过 2 个百分点时为 Branch 3。这里用 G3 的门槛量化“几乎同等”。静态 N 同时胜过 F、R，在超过半数前缀上同时获胜且高低组均无负效应为 Branch 1。静态 F 胜过 B、N、R 且两组 N−F 均非正为 Branch 4。其他情况报告 `Inconclusive`。

## CPU 验证

```sh
.venv/bin/ruff check src/exploration/prefix_exemplar_routing
.venv/bin/pytest src/exploration/prefix_exemplar_routing/tests -v
```

测试使用临时数据目录和小型 CPU 因果模型，无需下载权重。可向 `run_retrieve` 传入 `pool` 和 `held_out`，向 `run_score` 传入 `scorer` 和 `tokenizer`。评分器按有序目标下标返回各项逐 token 统计。`screen_hard_rollouts`、`run_ceiling` 和 `run_intervene` 均可注入 `generator` 和 `tokenizer`。生成器接收一批 `GenerationRequest`，按顺序返回新增 token ID 列表，提前结束时保留末尾 EOS。
