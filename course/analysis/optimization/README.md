# P1–P5 优化实验记录

| 模块 | 可核验的交付与记录 |
|---|---|
| P1 全量入口 | [四方案、批次恢复和对照结果](../../report/chapters/06_full_eval.md) |
| P2 数据工程 | [数据卡](../../data_card.md)、[数据泄漏审计](../leakage_report.json)、[148→3,251 篇扩容对照](../scale_comparison.md)。当前工作区重新生成的统计与泄漏审计逐字段匹配 |
| P3 检索消融 | [消融与留出验证](../../report/chapters/05_ablation.md)、[50 题上下文阈值标定](context-calibration.json) |
| P4 微调对照 | [10 步训练曲线](p4-trial/training_loss.png)、[10 题配对结果](p4-trial/paired-summary.json)、[训练与评测说明](../../report/chapters/07_finetune.md) |
| P5 评分与可靠性 | [固定 Top1](../../p5/results/summary.json)、[直接精选](p5-selected/summary.json)、[拒答后补检](p5-retry/summary.json)，以及 [逐题结果](p5-retry/predictions.jsonl) 与 [错误分析](../../report/chapters/08_analysis.md) |

P5 逐题题目、参考答案和证据摘录衍生自 Cui 等发布的 [CMRC2018](https://github.com/ymcui/cmrc2018)，依 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 分发。
