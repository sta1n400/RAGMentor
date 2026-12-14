# RAGMentor P1–P5 安装和复跑

已归档的实测结果和交付状态见[优化实验记录](analysis/optimization/README.md)。

## 安装并问答

在 Windows PowerShell 中安装 Git、Node.js、Python 3.12，并准备可运行 Vulkan 的 GPU 驱动。课程命令行问答无需安装网页服务的 Node 依赖。

```powershell
git clone --branch p1-p5-optimization https://github.com/sta1n400/RAGMentor.git
cd RAGMentor
python -m venv v-env
$py = (Resolve-Path v-env/Scripts/python.exe).Path
& $py -m pip install "numpy==1.26.4" "onnxruntime==1.19.2" "transformers==4.48.3" "jieba==0.42.1" "nltk==3.7"
& $py -m nltk.downloader punkt
git clone https://github.com/ymcui/cmrc2018.git ../RAGAssets/sources/cmrc2018
git -C ../RAGAssets/sources/cmrc2018 checkout --detach c0eb1b6ba219847457e6af3180da722bbeb656af
& $py course/prepare_cmrc.py --raw-dir ../RAGAssets/sources/cmrc2018 --output-dir ../RAGAssets/data/cmrc2018 --source-commit c0eb1b6ba219847457e6af3180da722bbeb656af
node course/download_models.mjs
```

从 [llama.cpp b11425](https://github.com/ggml-org/llama.cpp/releases/tag/b11425) 下载 Windows x64 Vulkan 发行包，将 `llama-server.exe` 和同包 DLL 解压到 `../RAGAssets/runtime/llama-server`。在一个单独的 PowerShell 窗口内，从仓库根目录启动模型。

```powershell
& ../RAGAssets/runtime/llama-server/llama-server.exe --model ../RAGAssets/models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf --alias qwen2.5-3b --host 127.0.0.1 --port 8080 --ctx-size 4096 --n-gpu-layers 99
```

看到服务开始监听后，在原来的窗口提问。每条输出含答案、来源标题与片段 ID，片段 ID 的 `#` 前部分对应知识库文件名。

```powershell
& $py -X utf8 course/ask.py "罗店镇在什么地方？"
& $py -X utf8 course/ask.py --knowledge full
```

第二行进入交互模式，首次等待全量库建索引。留空退出。问答默认先用 Top1，首次拒答且能补入新片段时重试一次。设置 `--retry-context-ratio 0` 可复现固定 Top1。若使用其他本地端口，问答和评测命令都追加 `--port <端口>`。需要浏览器界面时，跟随[根 README 的网页安装步骤](../README.md#快速开始windows--powershell)安装并启动 AnythingLLM。网页端使用自身检索和导入流程，本文 P1–P5 结果均来自课程 Python 管线。

## P1–P3 批量评测

```powershell
# P1 全量四组，每次每组最多新增 200 条，重复同一命令继续
& $py course/run_full_driver.py --max-new 200
# P2 统计、泄漏审计与知识库扩容
& $py -X utf8 course/data_stats.py --output-dir ../RAGAssets/experiments/p2-audit
& $py -X utf8 course/leakage_check.py --output-dir ../RAGAssets/experiments/p2-audit
& $py -X utf8 course/run_experiments.py --knowledge smoke --run-name p2-small --configs bm25_top4 hybrid_top1 hybrid_top4 vector_top4
& $py -X utf8 course/run_experiments.py --knowledge full --run-name p2-large --configs bm25_top4 hybrid_top1 hybrid_top4 vector_top4
& $py -X utf8 course/scale_compare.py --baseline-run p2-small --scaled-run p2-large --output-dir ../RAGAssets/experiments/p2-audit
# P3 十一组消融、50 题标定、100 道留出样本验证
& $py -X utf8 course/download_reranker.py
& $py -X utf8 course/run_experiments.py --run-name smoke50-ablation-v2
& $py -X utf8 course/calibrate_context.py --assets-dir ../RAGAssets --out ../RAGAssets/experiments/context-calibration.json
& $py -X utf8 course/run_experiments.py --knowledge full --test-set holdout --limit 100 --context-ratio 0.94 --run-name holdout100-v2
```

P1 的 `summary.json` 记录覆盖量、EM、字符 F1、来源命中、平均延迟和平均上下文块数，每个配置另有 `predictions.jsonl` 与 `config.json`。`complete` 为 `false` 时该行分数包含未作答项，只用于进度核对，`summary.md` 会留空该行分数。完整执行可省略 `--max-new`。同一输出目录只运行一个实例，变更库、题集或配置时更换 `--run-name`。旧版输出可继续用于查阅，新的运行签名需要新的目录。首轮全库索引完成后，后续运行可复用外置目录中的 E5 向量缓存。

P3 的 `holdout` 从完整公开 dev 中排除 50 道标定题。精选策略最多保留四块，筛除低于第一名 RRF 分数 94% 的块。如需额外消融，可以在新运行目录对 `hybrid_top4` 单独修改 `--rrf-k`、`--candidates` 或 `--rewrite` 中的一项。P2 数据许可随上游 CMRC2018 的 CC BY-SA 4.0。

## P4 QLoRA

有 CUDA 的独立 Python 环境中安装 PyTorch 2.6 和 [LLaMA-Factory v0.9.3](https://github.com/hiyouga/LLaMA-Factory/tree/v0.9.3)，并安装 bitsandbytes 0.46.1。训练时关闭本机推理服务给 GPU 留足显存。训练 Python 与评测虚拟环境可以分开。

```powershell
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'llamafactory==0.9.3' 'bitsandbytes==0.46.1' 'transformers==4.51.3' 'numpy==1.26.4' 'pyarrow==19.0.1'
python -X utf8 course/p4_lora.py prepare --assets-dir ../RAGAssets --profile trial --train
python -X utf8 course/p4_lora.py prepare --assets-dir ../RAGAssets --profile full --train
```

先确认 10 步试跑的 `training.log`、验证损失和适配器都已生成，再启动全量训练。显存不足时先缩减配置的 `cutoff_len`，记录修改和有效序列长度。输出目录是 `../RAGAssets/p4/<profile>`。可先省略 `--train` 只生成配置和数据。

训练成功后，在两个窗口分别用相同的 4 位推理设置加载底座与适配器。使用全量产物时，把下面路径里的 `trial` 替换为 `full`。

```powershell
$env:API_HOST='127.0.0.1'; $env:API_MODEL_NAME='qwen2.5-3b'
$env:API_PORT='8001'; llamafactory-cli api ../RAGAssets/p4/trial/serve_base.json
# 第二个窗口
$env:API_HOST='127.0.0.1'; $env:API_MODEL_NAME='qwen2.5-3b'
$env:API_PORT='8002'; llamafactory-cli api ../RAGAssets/p4/trial/serve_lora.json
# 评测窗口用安装了 E5 依赖的 $py
& $py -X utf8 course/p4_lora.py compare --assets-dir ../RAGAssets --base-port 8001 --adapter-port 8002 --limit 50 --out ../RAGAssets/experiments/p4-paired
```

对照使用相同的题目、检索片段、提示词和解码参数。结果中有提示词 SHA256、两份逐题回答及评分差值。仅验证服务与对照脚本时，可以用 `--test-set smoke --limit 10` 缩短首轮建索引和推理时间。

## P5 双口径评分与拒答

```powershell
& $py -X utf8 course/p5/run.py --assets ../RAGAssets --out ../RAGAssets/experiments/p5-top1
& $py -X utf8 course/p5/run.py --assets ../RAGAssets --context-ratio 0.94 --out ../RAGAssets/experiments/p5-selected
& $py -X utf8 course/p5/run.py --assets ../RAGAssets --retry-context-ratio 0.94 --out ../RAGAssets/experiments/p5-retry
& $py -m unittest discover -s course/tests
```

以 30 道库外合成题、30 道库内对照及全部 50 道库内题为分母分别报告。精选版与补检版复用相同题集和拒答判定。命令行问答可用 `--top-k 1 --retry-context-ratio 0.94` 开启拒答后补检。P5 的正式报告见[第 8 节](report/chapters/08_analysis.md)。资产、模型、日志和运行目录都保存在仓库外。
