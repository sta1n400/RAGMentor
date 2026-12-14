# 7 LoRA 微调对照

用固定版本的 Qwen2.5-3B-Instruct 做 QLoRA。试跑从冻结训练划分取 128 条样本，从独立验证划分取 32 条，采用 4 位 NF4 底座、LoRA rank 8、BF16、512 token 截断、学习率 1e−4 做 10 次优化器更新。LoRA 可训练参数为 14,966,784，占模型参数的 0.483%。[试跑配置](../../analysis/optimization/p4-trial/train_config.json)

在 RTX 4060 Laptop 上完成了 10 步并导出适配器。训练器记录的平均训练损失为 1.0676，32 条验证样本的损失为 1.5894。训练损失随小批次波动，单个验证点只能用于确认试跑流程。全量配置已生成，包含独立的 9,086 条训练样本和 1,023 条验证样本，全量训练尚未执行。[训练曲线](../../analysis/optimization/p4-trial/training_loss.png) · [训练日志](../../analysis/optimization/p4-trial/trainer_log.jsonl)

复跑中修复了 CUDA 下载中断、PyArrow 与 NumPy 的版本冲突及 Windows 中文路径的 JSON 编码问题。配对评测为每题只构造一次提示词，底座和适配器均用同一片段、提示词与解码设置，输出同题分数差值。[微调与复跑说明](../../OPTIMIZATION.md#p4-qlora)

## 同题配对试跑

从 50 道公开 dev 冒烟题按冻结顺序取前 10 道。底座与适配器均用同一个固定 Top1 片段以及温度 0 的生成设置。

| 模型 | 题数 | EM | 字符 F1 |
|---|---:|---:|---:|
| 原始底座（4 位） | 10 | 50.00% | 78.70% |
| 底座与试跑 LoRA 适配器 | 10 | 60.00% | 89.10% |
| 微调后减微调前 | 10 | +10.00 个百分点 | +10.41 个百分点 |

该结果只反映 10 题的流程验证和样本内差异。完整微调效果仍需独立留出集和全量训练结果支持。[逐题答案及提示词哈希](../../analysis/optimization/p4-trial/paired.jsonl) · [配对评分汇总](../../analysis/optimization/p4-trial/paired-summary.json)
