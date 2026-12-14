# 7 LoRA 微调对照

**负责人：P4　页数预算：1 页　状态：待写**

必须包含：

1. 训练数据：`eval/train_sft.jsonl` 9086 条 Alpaca 格式样本，验证集 1023 条。
2. 方案：LLaMA-Factory QLoRA 微调 Qwen2.5-3B，超参数与显存占用。
3. 微调前后对照表：同一测试集、同一评测口径下的 EM / 字符 F1。
4. 与 RAG 的关系：微调解决的是「抽取格式与领域适应」，RAG 解决的是「知识覆盖」，
   两者是否互补需用实验回答。
5. 若训练受阻：提交试跑记录、报错原文、根因分析与替代方案，按失败分析计分。

数据侧支撑（已完成）：训练集与测试集在来源 ID、标题、正文、文档组、问题五个层面
零重叠，详见第 3.6 节与 `course/analysis/leakage_report.json`。

已生成试跑和全量两套配置。底座为固定提交的 Qwen2.5-3B-Instruct，采用 NF4 量化配置、LoRA rank 8、学习率 1e−4，试跑限定 10 步。试跑数据和全量数据都从训练与验证划分生成，配对评测从公开 dev 中排除 50 道标定题。评测每题只构造一次提示词，两个模型复用该提示词，并记录提示词哈希和检索片段 ID。

本机首次 CUDA PyTorch 轮子下载返回 `ReadTimeoutError`，断点下载遇到 TLS 连接提前关闭，训练入口的实际试跑返回 `ModuleNotFoundError: No module named 'llamafactory'`。两份配置与数据生成均已验证。训练曲线和微调前后分数以产生适配器并完成配对评测为准。[复跑与故障处置](../../OPTIMIZATION.md#p4-qlora)
