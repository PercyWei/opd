# 20261211_特权信息熵流机制抽检

创建时间 20261211 20:37:12 Asia/Shanghai  
最后修订时间 20261211 21:03:36 Asia/Shanghai

本实验检查局部条件熵收缩是否集中在多条有效推理路径的分叉处，以及衰减原更新会误伤多少有效修正。抽样单位是 `think_span` 内的 token。终局状态不参与分层，所有分支只依据题目、分叉前的推理和局部续写接受盲审。

## 运行

在仓库根目录执行以下命令。配置路径与数据路径都相对于工作目录。示例使用 Qwen3-4B 和 CUDA，`model_name_or_path` 也可指向采样时使用的本地 HF checkpoint。上游只需 `sample_manifest.json` 与 `rollouts.jsonl`。打分会校验 SHA-256，并核对采样时保存的 base prompt 和 assistant 起始 token。

```bash
cfg=src/exploration/entropy_flow_spotcheck/config.example.yaml
py=.venv/bin/python
mod=exploration.entropy_flow_spotcheck

PYTHONDONTWRITEBYTECODE=1 "$py" -m "$mod" run --config "$cfg" --dry-run

# OPENAI_API_KEY 由当前 shell 或密钥管理器提供。
export OPENAI_BASE_URL=https://api.openai.com/v1
"$py" -m "$mod" run --config "$cfg"
```

也可分阶段运行。GPU 用于打分和续写，选点和解盲可在 CPU 上完成，盲审只需 API。

```bash
"$py" -m "$mod" score   --config "$cfg"
"$py" -m "$mod" select  --config "$cfg"
"$py" -m "$mod" expand  --config "$cfg"
"$py" -m "$mod" judge   --config "$cfg" --swap-order
"$py" -m "$mod" analyze --config "$cfg"
# 将人工模板复制到独立路径并填写后，重新分析
"$py" -m "$mod" analyze --config "$cfg" --human-csv /path/to/annotated.csv
```

六个命令均支持 `--dry-run`，读取并校验 YAML，打印参数、阶段和输入输出路径。严格配置会拒绝重复键、未知字段和类型错误。示例的 `swap_order_fraction: 0.25` 确定性选择四分之一的任务反序复评。配置为零时，显式传入 `--swap-order` 会复评全部任务。可在 YAML 中更换模型、环境变量名、并发数及每分钟请求上限。

## 阶段产物

路径相对于本次实验的 `output_dir`，示例为 `outputs/entropy_flow_qwen3_4b/`。

| 阶段 | 产物 | 内容 |
|---|---|---|
| score | `scores/base_vs_pi.jsonl`、`scores/summary.json` | 每个思考 token 一行，附各条件 prompt 裁剪记录、跳过计数与指纹 |
| select | `selected/distribution_stats.json`、`selected/points.jsonl` | 全量分布、主点、唯一配对、抽样权重及首 token 候选 |
| expand | `expanded/branches.jsonl`、`expanded/private_manifest.jsonl` | 学生续写的完整 token ID，以及含分支来源、参考解和权重的私有映射 |
| expand | `blind/tasks.jsonl`、`blind/human_spotcheck_30.csv` | 匿名任务与确定性人工子集 |
| judge | `judged/judgments.jsonl`、`judged/raw_responses.jsonl` | 经校验的 JSON 与已接受的 API 回复原文，按匿名 ID 和评审顺序区分 |
| analyze | `analysis/report.md`、`analysis/metrics.json`、`analysis/merged_records.jsonl` | 分组指标、主对照比较、自动判读与逐点解盲记录 |

**打分。** 两种条件复用上游的 prompt 预算与参考解二分裁剪。采样位置 `t` 使用 `len(prompt_ids) + t - 1` 的 logits。每次前向最多处理 `chunk_size` 个输入 token，复用 KV cache，计算 `log_softmax` 前显式转 FP32。熵及优势使用自然对数。排名以 1 为起点，等概率 token 共享采样排名，首选与 greedy 的 argmax 一致。`d_y` 是沿固定方向 `e_y − p_base` 的熵导数。`verify_d_y_numerics` 返回 FP32、FP64、中心差分及三者最大绝对误差。开启 `include_irrelevant_pi` 后，每个点还记录等长无关参考解的熵差。缺少精确长度匹配时，该值为 JSON null，原因在打分摘要中。

**全量分桶与主样本。** 在半开思考区间中排除 EOS、padding 和早于 `min_prefix_tokens` 的位置，以有符号熵差的线性 80% 分位数为界，等于阈值的点进入上桶。相对位置以思考段首末位置归一化，早段小于 0.25，晚段从 0.75 开始。两桶分别报告词类、位置、top-1 翻转率和熵导数乘积的绝对值。选点额外要求文本非空白、非控制 token，并为续写保留完整上下文空间。主点满足 `delta_h_pi >= p80`、`delta_h_pi > 0`、`a_t * d_y < 0`。正优势提升与负优势压制各抽 75 点。题目上限与同轨迹间距跨两层生效，轨迹点数上限按符号层计算。

**抽样权重。** 按 `(problem_id, rollout_id, token_index)` 排序后，用固定种子分配独立均匀优先数，从小到大依次接受仍满足配额和去聚类约束的点。对每个入选点，固定其他优先数，移除此点重放抽样，首次使该点无法入选的优先数就是条件入选概率 `q`。始终可入选时 `q=1`。记录 `inclusion_probability=q` 和 `sampling_weight=1/q`。这一条件反概率加权使入选指示除以 `q` 的条件期望为 1。

**近零对照。** 在同题中寻找 `|delta_h_pi| <= 0.05` 且 `a_t * d_y < 0` 的其他点，不重复使用位置。若同题的对照不足，先均匀抽取该题可配对的主点，再按符号尽量各取 25 个锚点。匹配依次优先同轨迹同号、同题同号、同轨迹异号、同题异号。同一优先级内按标准化欧氏距离选择，平局按位置键排序。特征为 `H_base`、`log(|A_t| + 1e-6)` 与相对位置，尺度取近零候选池的总体标准差。对照权重是主点权重除以两步锚点抽取概率的乘积，估计对象是可匹配主点的近零对应分支。配额无法满足时，阶段保留全量分布并报告缺口。

**局部续写与盲审。** 候选依次取采样 token、两侧首选及首个概率至少 0.05 的不同 base 备选。按 ID 或去前导空白、折叠 ASCII 英文字母大小写后的解码结果去重，保留所有合并的角色。每路以 base prompt 和原始前缀为条件，固定候选后逐步取 argmax，共计 48 个 token。窗口中出现 EOS 时继续取 argmax 至窗口结束。末尾 1–4 gram 连续出现至少三次标为复读。`enable_pi_control_expand` 额外写入私有的 `expanded/pi_control_branches.jsonl`。公开前缀与各路续写联合解码，以保留跨 token 的 Unicode 数学符号。分支使用私有点位键独立洗牌，公开任务按匿名 ID 排序。Judge 校验公开字段白名单并解析完整 Markdown 代码围栏。网络瞬态错误与无效 JSON 会触发退避重试，每次重试都计入限速。同一实验重跑 judge 时按任务内容、评审顺序、提示词、端点和模型复用有效回复。

**人工复核。** 模板默认按实际符号层各抽 15 点，并在各层保留主点与对照的大致比例。`human_path_label` 填写五个路径标签之一，`human_branch_verdicts` 填写以公开分支 ID 为键的 JSON 对象，例如 `{"branch_1":"valid","branch_2":"invalid"}`。空白评分不计入相应 κ。只有一种一致标签或样本为空时，κ 未定义，指标保存为 null。

**动作终点。** 正优势提升无效分支时衰减合理，负优势压制无效分支时衰减有害。采样分支有效时，唯一观测有效路径在两个符号层都记为有害，多路径或风格等价均记为合理。采样分支、关键 top-1 对照无法定性，或标签为 `D_UNCLEAR` 时记为未定。在唯一有效路径判定中，尚未定性的额外备选也属于关键对照。原始率和归一化 IPW 率均以组内全部点为分母。报告同时给出原始 Wilson 95% 区间、按 Kish 有效样本量近似的加权 Wilson 区间，以及将未定点分别计为无害和有害的敏感性上下界。全主集与对照使用双侧双比例近似检验，配对锚点另给出精确 McNemar 检验。自动判据使用原始率，优先检查唯一有效率超过 60% 或有害率超过 35% 的停止条件，再检查分符号高风险与局部门控条件。

## CPU 验证

```bash
.venv/bin/ruff check src/exploration/entropy_flow_spotcheck
.venv/bin/pytest src/exploration/entropy_flow_spotcheck/tests
```
