# 复现与来源

## 目录与来源

|路径|用途|
|---|---|
|train、scripts、notebooks/Selector-Kaggle.ipynb|早期选择器代码、基线和试跑。train/validation/cpu_* 仅是冒烟测试。|
|results/replay|汇总全部回放设置。selected.csv 保存四种方法的 2,404 行记录，work/per_question.csv 可重建全部设置。free 允许池外证据，clip 先截断再剔除池外项，new 优先增补第 21 至 100 位的 JEV 条目。|
|results/mixed|[Mixed Kaggle](https://www.kaggle.com/code/jianminya/sag-mixed-dev-k20-from-v2-checkpoint/log?scriptVersionId=385293533) 的两个候选池、配置、预测、逐题审计和重建的候选顺序。detail 表省去问题原文。|
|results/window|[ABCDE 运行日志](https://www.kaggle.com/code/jianminya/sag-mixed-window-audit-abcde-dev-k20/log) 中的最终统计。ae 和 recall 是计数与逐题召回之和，百分比看末两列。|
|results/three_arm|[三组 Kaggle 输出 V1](https://www.kaggle.com/code/jianminya/locomo-qwen3-1-7b-base-jev-gold/output) 的汇总值与日志摘录，另附从上游重建的训练对。日志第一列为耗时，第二列为原行号。并行进程存在重复和交错打印，不能按行数推算步数。|
|tools|历史回放、混合模型审计、训练 worker 和复算脚本。|

## 取回实际权重和完整预测

Kaggle 权限沿用原项目。以下命令需要本机已配置有权读取该 Notebook 的 Kaggle CLI。不要把凭据写入仓库。

```bash
kaggle kernels output jianminya/locomo-qwen3-1-7b-base-jev-gold -p work/arms
python tools/verify.py work/arms/three-arm
kaggle kernels output jianminya/sag-mixed-window-audit-abcde-dev-k20 -p work/windows
```

three-arm 中有两套目录 jev-adapter、gold-adapter，分别包含 adapter_config.json 与 adapter_model.safetensors，需配合 Qwen/Qwen3-1.7B 使用。base0 和 base1 是两个分片，jev 和 gold 各有 533 条。训练逐步记录为 jev-train.jsonl 与 gold-train.jsonl。下载后先比对 summary.json，若 Kaggle 后续版本改变，应取 V1。仓库内的 summary.json 由页面数值还原，格式可能与原文件不同。

将窗口实验的 summary.json、两份 trace 和两份 pred JSONL 单独压缩后，用 tools/analyze_windows.py 加压缩包路径分析。切勿混用 Mixed 的 results.zip。窗口实验依赖旧 Mixed 适配器和训练代码。仓库只收录实际运行日志中的汇总，未采用模拟输出。

## 重新训练三组模型

从 [固定上游](https://github.com/xjmyang/sag-mem-reproduction/tree/f6403c5468db27b7bcbb4dee6beb9af5b9c5812e/results/selector_data/locomo) 获取 questions.jsonl.gz 与 chunks.jsonl.gz，校验值见 train/fetch.py。解压到 selector_data/locomo，作为 Kaggle 输入挂载，确保只有一个匹配目录。导入 notebooks/Qwen3-LoCoMo-Three-Arms.ipynb，开启网络及双 GPU。Notebook 内含 worker 与汇总代码，tools/judge.py 是对应的独立 worker。训练会生成新权重和预测，数值可能存在浮点差异。

复算无须 GPU。tools/rebuild.py 只访问固定的公开数据文件，临时数据位于 work。tools/verify.py 无参数只核查已归档数字、历史预测及其一致性。提供 three-arm 路径时会按证据编号重算三组逐题指标及配对胜负。
