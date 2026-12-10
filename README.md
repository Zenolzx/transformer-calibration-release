# 自建 Transformer 的下一词元概率校准

本仓库是概率统计课程作业的实验附件，包含实验流程代码、配置、抽样清单、
逐条预测、统计表和图。研究对象是用 TinyStories V2 GPT-4 英文儿童故事
训练的自建 Transformer。

## 论文结果入口

- 实验 A：[原正式样本分组统计](results/analysis-a/group-statistics.csv)、
  [追加样本分组统计](results/supplement/confirmation-groups.csv)、
  [50,000 篇同来源复核](results/group5-replication/prediction-summary.json)、
  [第 5 组对照图](figures/06-group5-replication.png)。
- 实验 B：[样本量与区间宽度](results/analysis-b/sample-size-summary.csv)、
  [覆盖率模拟](results/supplement/known-truth-coverage.csv)。
- 实验 C：[三个种子的训练结果](results/supplement/multiple-seeds.csv)、
  [配对变化](results/supplement/seed-paired-changes.csv)、
  [ECE 配对区间](results/supplement/seed-paired-ece.csv)。
- 补充材料：[上下文长度对照](results/supplement/paired-contexts.csv)、
  [分箱检查](results/supplement/bins.csv)、
  [隔离 AI 盲评](results/supplement/annotation/ai-results/per-standard-agreement.csv)。

## 代码与复算

`scripts/` 收录原实验流程，脚本编号对应实施顺序。

从仓库根目录执行以下命令，可以用随附的正式预测重跑实验 B，
并根据统计表绘制第 5 组复核图。建议在单独的仓库副本中执行，
因为实验 B 会重新写入它的输出文件。

    python -m pip install numpy matplotlib
    python scripts/11_sample_size_effect.py
    python scripts/21_plot_group5_replication.py --output-dir regenerated-figures

绘图脚本支持 `--font-file` 指定中文字体。其余原始脚本中有些绑定实验时的
WSL 环境路径。完整重跑需要按原目录结构准备 CS336 模型实现、分词器、
权重和语料。原始 AI 盲评材料含故事前文，这里随附的是汇总统计。

## 数据来源

[TinyStories 官方数据仓库](https://huggingface.co/datasets/roneneldan/TinyStories)
提供主实验语料。外部语料来源和筛查口径见
[语料对照摘要](results/supplement/corpus-summary.json)。
