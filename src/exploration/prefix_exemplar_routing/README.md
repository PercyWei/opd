# 20261214_前缀条件下的跨题例题动态路由

创建时间 20261214 10:57:43 +0800

最后修订时间 20261214 10:57:43 +0800

[Exp03 实验设计](../../../docs/exp03_prefix_exemplar_routing.md)用同题两条学生前缀检验近邻例题的局部效应是否翻转。每个条件只接管一小段，随后撤掉例题，按固定预算内的最终数学答案判分。实验不更新模型，也不调用 LLM Judge。

## 运行

在仓库根目录使用 Python 3.11。相对路径从当前工作目录解析。输入为 Exp01 的 `sample_manifest.json` 和 `rollouts.jsonl`，每题恰有两条轨迹。加载时核验 SHA-256、条数和轨迹 ID。模型和 tokenizer 应与采样一致。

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

## 例题与提示词

- **B** 使用 Exp01 的学生提示。**F** 为 [OP²SD 固定代数例题和简洁解答](https://arxiv.org/pdf/2608.09228)，答案为 79。**N** 和 **R** 分别为同难度的近邻和非近邻。每题只检索一次，所有轨迹、位置和种子共享同一组例题。
- `wrapper.style: neutral` 对 F、N、R 使用相同的例题标签和指令。另两种包装分别按 [OP²SD 图 2](https://arxiv.org/pdf/2608.09228#page=3) 和 [E²-OPSD 的 EGT 教师提示](https://arxiv.org/pdf/2610.05048#page=18) 改写。`op2sd_native` 强调独立求解，`e2opsd_native` 提示迁移策略。例题保留原解，清除聊天控制符和思考标签。B 必须复现原采样提示的完整 token ID，所有教师共享 B 的 assistant 后缀。默认额外核对采样记录中的后缀。
- `retrieval.train_dataset` 和 `eval_dataset` 接受项目支持的 MATH 数据源或本地 JSON、JSONL、Parquet 文件及目录。先排除 MATH-500 和训练集内部重复题，再按清洗后的题干检索，排除自身、精确匹配和相似度 ≥ 0.95 的候选。缺失答案时从解答中提取 boxed 答案，无法提取则排除。
- 默认 `tfidf` 仅用训练题干拟合平滑 IDF，按余弦相似度选同级第一名。`hf_embed` 用指定嵌入模型最后一个非填充 token 的归一化向量。`seeded_topk` 按检索种子和题目 ID 在合格的前 k 名中均匀抽取。若要采用设计文档的 15 个候选，设 `neighbor_selection: seeded_topk`、`neighbor_topk: 15`。可用 `paths.pool_cache_dir` 缓存相似度矩阵。
- 默认要求 N 的相似度 ≥ 0.35，R 的相似度 < 0.20。按解答字符数计算相对差 `abs(len(R) - len(N)) / len(N)`，从 25% 容差开始，每次增加 25 个百分点，在首个有候选的范围内均匀抽取。记录实际偏差和放宽情况。难度和相似度约束始终保留，无法配对的题及原因写入检索清单。

## 评分和接管

`completion_idx` 从生成序列的第 0 个 token 计数，`think_offset` 从思考段起点计数。换算后的绝对位置为 `t_idx`。两条前缀必须已经不同，整个半开窗口 `[t_idx - w, t_idx)` 必须落在思考段且不越过 EOS。所有条件都须容纳接管，B 还须容纳完整预算。原轨迹终局对错不参与分组。

每个条件分块重放一次，复用 KV 缓存。在 `len(prompt) - 1 + j` 读取预测已生成 token `y[j]` 的 logits，以 FP32 计算全词表统计。窗口默认长 64。对每一条件 c 取窗口均值，N、R 分别减 F 得到 `s_nf`、`s_rf`。两种分数独立排序，平分时按轨迹 ID 升序取第一条为高分组。

| `scoring.score_metric` | 每个位置的条件统计量 |
| --- | --- |
| `forward_kl_mean`（默认） | 教师到学生的前向 KL 散度 `KL(P_c ‖ P_B)`。高分表示相对 F 的分布偏移更大 |
| `logprob_gain_mean` | `log P_c(y[j]) - log P_B(y[j])`。减 F 后得到文档 §3.3 的对数似然差 |

`rel_pos` 为 `(t_idx - think_start) / (total_budget - think_start)`，仅依赖已知位置和预算。评分同时保存两种统计量、学生窗口平均熵和末位熵、各教师平均熵及其差值。

接管阶段使用条件提示加原始前缀，最多生成 64 个 token。遇到 EOS 立即结束。否则，若预算仍有剩余，用 B 提示、原前缀和接管 token 继续生成。总预算 8192 包含原前缀。四个条件共享同一前缀和种子对应的随机流，两阶段分别派生种子。vLLM 批量生成，HF 为保持逐请求随机流独立，按请求依次采样。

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

测试使用临时数据目录和小型 CPU 因果模型，无需下载权重。离线注入入口为 `run_retrieve(..., pool=..., held_out=...)`、`run_score(..., scorer=..., tokenizer=...)` 和 `run_intervene(..., generator=..., tokenizer=...)`。评分器按有序目标下标返回各项逐 token 统计。生成器接收一批 `GenerationRequest`，按顺序返回新增 token ID 列表，提前结束时保留末尾 EOS。
