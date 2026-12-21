> 历史记录，保留早期训练方案和当时进度。最终三组实验请看 [项目首页](../README.md)。

# Qwen3 证据挑选器实验记录

2026-12-20 · 基于 sag-mem-reproduction 的 f6403c5468db27b7bcbb4dee6beb9af5b9c5812e。当前为试跑，正式模型尚未完成验收。未调用付费 API。

## 已复核的测试基线

按题宏平均，表内为 AE / Recall（%）。末列为 RRF 独赢 / JEV 独赢及双侧精确 McNemar p 值。LoCoMo 只计 test 的 533 题。候选覆盖是整池命中，未施加 K 限制。

|数据|K|RRF|JEV|候选覆盖|RRF 对 JEV|
|---|---:|---:|---:|---:|---:|
|LoCoMo|10|54.60 / 69.26|75.98 / 87.69|rrf100 92.31 / 96.80|4 / 118，3.42e-30|
|LoCoMo|20|64.92 / 79.55|78.42 / 89.41|rrf100 92.31 / 96.80|15 / 87，1.65e-13|
|MuSiQue|10|28.50 / 63.79|69.50 / 86.62|85.10 / 94.08|10 / 420，3.96e-110|
|MuSiQue|20|40.10 / 71.27|仅存 top 10|85.10 / 94.08|26 / 320，1.49e-65¹|
|2Wiki|10|46.10 / 74.18|93.10 / 97.43|93.00 / 97.60|0 / 470，6.56e-142|
|2Wiki|20|51.00 / 77.08|仅存 top 10|93.00 / 97.60|3 / 424，7.49e-122¹|

¹ 维基 K=20 只能对比已有的 JEV top 10，无法推算同 K 的结果。LoCoMo K=10 对 JEV 保存列表截前十。原脚本的 JEV 列表在修改 K 后长度不变，新增脚本在有足够数据时统一 K。LoCoMo sag 池覆盖为 82.74 / 92.10。2Wiki 的真实 JEV 使用不同候选，AE 比固定池上限高 0.1 个百分点。

LoCoMo 的 79.2% 来自全 601 题。保留严格目标，在 test 至少命中 423/533 才超过 79.2%，JEV 实际为 418/533。MuSiQue 至少命中 696/1000。达线和显著性分别判断。

## 数据构建和隔离

- 完整读取公开镜像的官方 train。MuSiQue 19,938 题，2Wiki 167,454 题，HotpotQA 90,447 题。NFKC、casefold、保留字母和数字后，先排除三套评测集所有问题（含 dev），再跨源去重。命中评测题 0，训练重复 65，保留 278,774。未筛查语义改写。训练加载再查一次来源、题面和保留字段。
- 仅小规模建索引。MuSiQue 与 2Wiki 各取前 100 题，HotpotQA 两个分片各取前 100 题。合并去重得到 4,401 段。SQLite FTS5 BM25 和 all-MiniLM-L6-v2 归一化向量精确内积分别取 300，RRF 常数 60，保留至 300 以支持课程。随机抽 320 题，其中 MuSiQue 79、2Wiki 76、HotpotQA 165。前 100 齐全 275 题，其中前 10 漏证据 79 题。小语料的覆盖率不能外推到全量。
- MuSiQue 按 decomposition 顺序取证据，其他维基源按支持事实首次出现顺序。小样本中 MuSiQue 全是二跳，正式实验需要完整语料。LongMemEval S 按规范化题面 SHA-256 模 5 留出第 0 桶，其他桶按两轮消息成块，带日期和角色，按 has_answer 作标注。合成覆盖桥接、汇总、时间及同名干扰。合成候选随机排列，仅用来补足题型。试跑池含 LongMemEval 12 题、去重后合成对话 62 题。
- 首次两源试跑（4,361 段，128 题）前百齐全 89，难题 40。该次输出未混入三源试跑。完整语料建库和检索还未执行。

## 训练配置与对照

Qwen3-1.7B，关闭 thinking。生产配置对所有层 q_proj 和 v_proj 做 LoRA，r=8，alpha=16，无 dropout，AdamW，单样本，梯度裁剪 1，seed 42。每次独立重排候选与短编号，原文直接输入。SFT 仅对金标编号和终止符计算交叉熵。缺证据时只列池内金标，允许空列表。

GRPO 每组 8 次采样，温度 1，KL 0，clip 0.2，每组一次更新。用相同的合法 token 集采样和重算概率，强制标签格式、不重复和长度上限。AE 与 Recall 在池内按 RRF 补齐后算，nDCG 只对主动选择的列表算，三项相加，不计精确率。零方差组跳过。记录条件熵、奖励标准差、梯度和跳过原因。混合数据额外给对话 25% 的采样机会，其余 RL 抽样有 80% 优先选整池有证据但前 K 遗漏的题。

课程从最多两条证据、50–55 块开始，过渡至 50–150，再到 100–300。训练超长时缩短融合列表，50 块仍超限则记录并跳过。推理超长时保留已选块，每轮加入最多 28 个新块。预测文件 ranked 已补齐，selected 为模型原选。计时包括构造输入、解码和多窗处理，排除加载模型，不含答题模型。

正式配置计划同预算比较 wiki、mixed 两组独立 SFT（各 2,000 步，1e-4），mixed 后续 GRPO（200 步，5e-6）。先用 dev 选配置，再冻结并执行 test。报告逐题配对检验、加入对话前后变化、延迟、吞吐和 GPU。当前这些模型指标均待测。

## 本地验证

由于 Git 客户端证书链报错，使用 GitHub codeload 的仓库快照并校验评测文件。未推送远端。CPU 初次完整 FP32 加载和动态 INT8 转换均被系统终止，改用逐层加载、冻结层以 BF16 存储和 FP32 运算，最后一层 q_proj、v_proj 训练 LoRA。该路径只用于验证。

在微型随机 Qwen3 上验证了 SFT、GRPO、窗口推理和保存恢复。相同数据与随机种子下，从第 1 步恢复到第 2 步的 adapter 与连续训练逐字节一致。LoCoMo dev 单题只用于检查预测文件与窗口路径，没有据此调参。

真实 Qwen3-1.7B 仅训练最后一层两组 LoRA，共 57,344 个可训练参数。CPU 测试使用 39 条去重合成样本作为抽样源，固定 seed 42，每阶段各更新 1 次。--smoke 将池缩为 6 块、K=2，优先保留已召回的金标。该选项改变了补齐顺序，奖励仅作梯度验证，Kaggle 不启用。

|CPU 验证项|输入 token|步耗时|梯度范数|记录|
|---|---:|---:|---:|---|
|合成 SFT|226|3.23 s|0.4762|loss 1.3819|
|合成 GRPO|223|74.77 s|0.0462|8 个 rollout，奖励均值 1.1510，标准差 0.6989，平均熵 0.1265|
|HotpotQA 独立 SFT|6,238|71.46 s|0.1862|50 块原始融合候选，K=10，loss 1.3339|

日志见 train/validation/。CPU 步耗时包括前向、反向与优化，不能用作 GPU 推理延迟。没有将试跑权重作为可部署模型交付。

## Kaggle 与复现

导入 notebooks/Selector-Kaggle.ipynb，启用 GPU 与网络。默认 pilot 跑两路各 12 步 SFT、2 步 GRPO 和 2 道 dev 冒烟验证。默认自动下载并构造数据，也可挂载预构建的两个 gzip 文件并设置 INPUT。不要把试跑池用于正式报告。输出保留在 runs 下，跨会话需保存私有版本，重新挂载并设置 RESTORE。单卡运行，未验证 Kaggle 显存上限。出现 OOM 时先降低 CTX，监控 context 跳过率。

完整建库建议在有足够磁盘和内存的机器独立执行。全量训练文件会重复保存候选文本，训练加载还需临时 SQLite 空间。默认精确向量检索对全部问题开销高。下列命令在仓库根目录运行，需已安装匹配设备的 PyTorch，建库使用新的空数据库路径。

```bash
python -m pip install -r train/requirements.txt
mkdir -p runs/raw runs/pools
python train/fetch.py --train runs/raw
python train/test_selector.py
python train/audit.py runs/raw/musique*jsonl runs/raw/train.json runs/raw/train-*.parquet
python train/build.py runs/raw/musique*jsonl runs/raw/train.json runs/raw/train-*.parquet --db runs/corpus.sqlite --out runs/pools/wiki.jsonl.gz
python train/dialog.py --lme runs/raw/longmemeval_s_cleaned.json --synthetic 1000 --out runs/pools/dialog.jsonl.gz
python train/evaluate.py --baselines
```

挂载全量 pools 后将 PROFILE 改为 full，先保持 FINAL=False。冻结配置后切换 FINAL=True。脚本按实验目录保存 adapter、优化器、随机状态和每题结果。完整评测会将统计表追加至本文件。更换权重、训练数据或评测配置时使用新输出目录。未上传模型、凭据或原始评测题至公共仓库。
