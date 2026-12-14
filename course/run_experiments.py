"""Frozen-set ablation runner: one variable per config, resumable per question.

Outputs per config: config.json, predictions.jsonl, metrics.json under
RAGAssets/experiments/<run-name>/. Re-running skips recorded question_ids.
"""

import argparse
from dataclasses import replace
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import evaluate, load_records
import rag.pipeline as pipeline_module
from rag.pipeline import PipelineConfig, RagPipeline

CONFIGS = {
    "no_rag": None,
    "vector_top4": PipelineConfig(retrieval="vector", top_k=4),
    "bm25_top4": PipelineConfig(retrieval="bm25", top_k=4),
    "hybrid_top4": PipelineConfig(retrieval="hybrid", top_k=4),
    "hybrid_diversify": PipelineConfig(retrieval="hybrid", top_k=4, rewrite_modes=["diversify"]),
    "hybrid_rerank": PipelineConfig(retrieval="hybrid", top_k=4, rerank=True),
    "full_pipeline": PipelineConfig(retrieval="hybrid", top_k=4, rerank=True, rewrite_modes=["diversify"]),
    "hybrid_top1": PipelineConfig(retrieval="hybrid", top_k=1),
    "hybrid_top8": PipelineConfig(retrieval="hybrid", top_k=8, candidates=16),
    "hybrid_chunk200": PipelineConfig(retrieval="hybrid", top_k=4, chunk_size=200, overlap=40),
    "hybrid_chunk800": PipelineConfig(retrieval="hybrid", top_k=4, chunk_size=800, overlap=160),
    "hybrid_selected": PipelineConfig(retrieval="hybrid", top_k=4, context_ratio=0.94),
}
ABLATION_CONFIGS = tuple(name for name in CONFIGS if name != "hybrid_selected")
FULL_CONFIGS = ("no_rag", "hybrid_top1", "hybrid_top4", "hybrid_selected")


def write_summary(path, summary):
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "| Configuration | Coverage | EM (%) | F1 (%) | Hit@4 (%) | Seconds/question | Chunks/question |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary.items():
        coverage = "{}/{}".format(row["prediction_records"], row["total_questions"])
        keys = ("exact_match_percent", "character_f1_percent", "retrieval_hit_at_k_percent",
                "mean_latency_seconds", "mean_context_chunks")
        cells = [f"{row[key]:.2f}" if row["complete"] and row.get(key) is not None else "—"
                 for key in keys]
        lines.append("| " + " | ".join([name, coverage, *cells]) + " |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_config(name, config, pipeline_factory, questions, out_dir,
               max_new=None, run_identity=None):
    directory = out_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    signature = config.signature() if config else "no-rag-fixed-prompt"
    config_path = directory / "config.json"
    record = {"name": name, "signature": signature,
              "config": config.snapshot() if config else None, "run": run_identity}
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != record:
            raise RuntimeError("Config changed for existing run: " + name)
    else:
        config_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    predictions_path = directory / "predictions.jsonl"
    done = set()
    if predictions_path.exists():
        done = set(load_records(predictions_path))
        if done - {row["question_id"] for row in questions}:
            raise ValueError("Existing predictions contain questions outside this run")
    pipeline = None
    written = 0
    with predictions_path.open("a", encoding="utf-8") as out:
        for index, question in enumerate(questions, 1):
            if question["question_id"] in done:
                continue
            if max_new is not None and written >= max_new:
                break
            if name == "no_rag":
                if pipeline is None:
                    pipeline = RagPipeline.__new__(RagPipeline)
                    pipeline.config = PipelineConfig()
                result = pipeline.answer_without_rag(question["question"])
            else:
                if pipeline is None:
                    pipeline = pipeline_factory(config)
                result = pipeline.answer(question["question"])
            entry = {"question_id": question["question_id"], **result}
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out.flush()
            written += 1
            print("[{}] {}/{} {}".format(name, index, len(questions), question["question_id"]), flush=True)
    gold = {row["question_id"]: row for row in questions}
    predictions = load_records(predictions_path)
    metrics = evaluate(gold, predictions, top_k=4)
    metrics["complete"] = len(predictions) == len(gold)
    metrics["mean_latency_seconds"] = (
        sum(row["latency_seconds"] for row in predictions.values()) / len(predictions)
        if predictions else None
    )
    context_sizes = [len(row["retrieved_chunk_ids"]) for row in predictions.values()
                     if "retrieved_chunk_ids" in row]
    metrics["mean_context_chunks"] = sum(context_sizes) / len(context_sizes) if context_sizes else None
    (directory / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[{}] EM {:.1f} F1 {:.1f} Hit@4 {}".format(
        name, metrics["exact_match_percent"], metrics["character_f1_percent"],
        metrics["retrieval_hit_at_k_percent"]), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--run-name", default="smoke50-ablation-v1")
    parser.add_argument("--knowledge", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--test-set", choices=("smoke", "holdout", "full"), default="smoke")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS))
    parser.add_argument("--max-new", type=int, help="Maximum new answers per configuration")
    parser.add_argument("--limit", type=int, help="Evaluate a deterministic prefix for a trial")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context-ratio", type=float, default=0.94)
    parser.add_argument("--rrf-k", type=int, help="Override the RRF constant for a controlled run")
    parser.add_argument("--candidates", type=int, help="Override the candidate count for a controlled run")
    parser.add_argument("--rewrite", nargs="+", choices=("decompose", "enrich", "diversify", "step_back"))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 0 < args.context_ratio <= 1:
        parser.error("Expected a valid local port and context ratio in (0, 1]")
    if any(value is not None and value < 1
           for value in (args.max_new, args.limit, args.rrf_k, args.candidates)):
        parser.error("--max-new, --limit, --rrf-k and --candidates must be positive")
    if Path(args.run_name).name != args.run_name or args.run_name in ("", ".", ".."):
        parser.error("--run-name must be a single directory name")
    pipeline_module.LLM_URL = "http://127.0.0.1:{}/v1/chat/completions".format(args.port)
    assets = (args.assets_dir or Path(__file__).resolve().parents[2] / "RAGAssets").resolve()
    data = assets / "data" / "cmrc2018"
    gold_path = data / "eval" / ("smoke_test.jsonl" if args.test_set == "smoke" else "test.jsonl")
    questions = list(load_records(gold_path).values())
    if args.test_set == "holdout":
        smoke_ids = load_records(data / "eval" / "smoke_test.jsonl")
        questions = [row for row in questions if row["question_id"] not in smoke_ids]
    questions = questions[:args.limit]
    if not questions:
        parser.error("Selected dataset is empty")
    out_dir = assets / "experiments" / args.run_name
    knowledge = data / "knowledge" / args.knowledge
    embedder = assets / "runtime" / "storage" / "models" / "MintplexLabs" / "multilingual-e5-small"
    reranker = assets / "models" / "reranker" / "bge-reranker-base"
    configs = args.configs or (ABLATION_CONFIGS if args.test_set == "smoke" else FULL_CONFIGS)
    if any(CONFIGS[name] and CONFIGS[name].rerank for name in configs) and not reranker.is_dir():
        parser.error("Run course/download_reranker.py before reranking")
    manifest = data / "manifest.json"
    identity = {
        "dataset": args.test_set,
        "knowledge": args.knowledge,
        "data_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "question_ids_sha256": hashlib.sha256(
            "\n".join(row["question_id"] for row in questions).encode("utf-8")
        ).hexdigest(),
    }

    pipeline_cache = {}

    def factory(config):
        key = (config.chunk_size, config.overlap)
        if key not in pipeline_cache:
            pipeline_cache[key] = RagPipeline(
                knowledge, embedder, config=config, cache_dir=assets / "runtime/e5-cache"
            )
        pipeline = pipeline_cache[key]
        if config.rerank and pipeline.reranker is None:
            pipeline.reranker = pipeline_module.Reranker(reranker)
        pipeline.config = config
        return pipeline

    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    started = time.time()
    for name in configs:
        config = CONFIGS[name]
        if name == "hybrid_selected":
            config = replace(config, context_ratio=args.context_ratio)
        if config:
            overrides = {key: value for key, value in (
                ("rrf_k", args.rrf_k), ("candidates", args.candidates),
                ("rewrite_modes", args.rewrite),
            ) if value is not None}
            config = replace(config, **overrides)
            if config.candidates < config.top_k:
                parser.error("--candidates cannot be below the configured TopK")
        summary[name] = run_config(
            name, config, factory, questions, out_dir, args.max_new, identity
        )
        write_summary(summary_path, summary)
    print("Total minutes:", round((time.time() - started) / 60, 1))


if __name__ == "__main__":
    main()
