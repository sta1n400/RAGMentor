"""Prepare QLoRA training and run paired, same-context model comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evaluate import evaluate, load_records
from rag.chunking import parse_knowledge_document

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BASE_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
INSTRUCTION = "请根据提供的原文回答问题，仅输出原文支持的答案。"


def save(path, value, *, ascii_only=False):
    path.write_text(json.dumps(value, ensure_ascii=ascii_only, indent=2) + "\n", encoding="utf-8")


def prepare(args):
    data = args.assets_dir / "data/cmrc2018"
    destination = args.assets_dir / "p4"
    destination.mkdir(parents=True, exist_ok=True)
    train = load_records(data / "eval/train_sft.jsonl").values()
    validation = load_records(data / "eval/validation.jsonl").values()
    knowledge = data / "knowledge/full"
    trial = args.profile == "trial"
    train_rows = [{key: row[key] for key in ("instruction", "input", "output")} for row in train]
    validation_rows = []
    for row in list(validation)[:32] if trial else validation:
        doc = parse_knowledge_document(
            (knowledge / (row["source_ids"][0] + ".txt")).read_text(encoding="utf-8")
        )
        validation_rows.append({
            "instruction": INSTRUCTION,
            "input": "原文：\n{}\n\n问题：\n{}".format(doc["body"], row["question"]),
            "output": row["answers"][0],
        })
    profile_dir = destination / args.profile
    profile_dir.mkdir(exist_ok=True)
    save(profile_dir / "train.json", train_rows[:128] if trial else train_rows)
    save(profile_dir / "validation.json", validation_rows)
    save(profile_dir / "dataset_info.json", {
        "cmrc_train": {"file_name": "train.json"},
        "cmrc_validation": {"file_name": "validation.json"},
    })
    args_config = {
        "model_name_or_path": args.model.resolve(strict=True).as_posix() if args.model else BASE_MODEL,
        "model_revision": BASE_REVISION,
        "stage": "sft", "do_train": True, "finetuning_type": "lora",
        "quantization_bit": 4, "quantization_method": "bnb",
        "lora_rank": 8, "lora_alpha": 16, "lora_target": "all",
        "template": "qwen", "dataset_dir": profile_dir.as_posix(),
        "dataset": "cmrc_train", "eval_dataset": "cmrc_validation",
        "cutoff_len": 512 if trial else 768, "preprocessing_num_workers": 1,
        "output_dir": (profile_dir / "adapter").as_posix(),
        "logging_steps": 1 if trial else 20, "save_strategy": "epoch",
        "plot_loss": True, "report_to": "none", "seed": 505,
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4 if trial else 8, "learning_rate": 0.0001,
        "lr_scheduler_type": "cosine", "warmup_ratio": 0.05, "bf16": True,
        "num_train_epochs": 1, "eval_strategy": "epoch",
    }
    if trial:
        args_config["max_steps"] = 10
    # JSON is accepted as a config by LLaMA-Factory and avoids an extra YAML dependency.
    config_path = profile_dir / "train_config.json"
    save(config_path, args_config, ascii_only=True)
    inference = {
        "model_name_or_path": args_config["model_name_or_path"],
        "model_revision": BASE_REVISION,
        "template": "qwen",
        "infer_backend": "huggingface",
        "quantization_bit": 4,
        "quantization_method": "bnb",
        "finetuning_type": "lora",
    }
    save(profile_dir / "serve_base.json", inference, ascii_only=True)
    save(profile_dir / "serve_lora.json", {
        **inference, "adapter_name_or_path": (profile_dir / "adapter").as_posix()
    }, ascii_only=True)
    print(config_path, flush=True)
    if args.train:
        command = [sys.executable, "-X", "utf8", "-c", "from llamafactory.cli import main; main()",
                   "train", str(config_path)]
        with (profile_dir / "training.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding="utf-8", errors="replace") as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    print(line, end="", file=log, flush=True)
                raise SystemExit(process.wait())


def compare(args):
    from rag.pipeline import PipelineConfig, RagPipeline, _generate

    data = args.assets_dir / "data/cmrc2018"
    smoke = load_records(data / "eval/smoke_test.jsonl")
    if args.test_set == "smoke":
        questions, knowledge = smoke, "smoke"
    else:
        questions = {key: row for key, row in load_records(data / "eval/test.jsonl").items()
                     if key not in smoke}
        knowledge = "full"
    gold = dict(list(questions.items())[:args.limit])
    pipe = RagPipeline(data / "knowledge" / knowledge,
                       args.assets_dir / "runtime/storage/models/MintplexLabs/multilingual-e5-small",
                       config=PipelineConfig(top_k=1, temperature=0.0),
                       cache_dir=args.assets_dir / "runtime/e5-cache")
    args.out.mkdir(parents=True, exist_ok=True)
    predictions = {"base": {}, "lora": {}}
    with (args.out / "paired.jsonl").open("w", encoding="utf-8") as output:
        for key, row in gold.items():
            context = pipe.prepare_answer(row["question"])
            prompt = context.pop("prompt")
            record = {"question_id": key, **context,
                      "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()}
            for label, port in (("base", args.base_port), ("lora", args.adapter_port)):
                answer = _generate(prompt, 64, 0.0, model=args.model_name,
                                   url="http://127.0.0.1:{}/v1/chat/completions".format(port))
                record[label] = answer
                predictions[label][key] = {**context, "answer": answer}
            print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
    summary = {label: evaluate(gold, rows, top_k=1) for label, rows in predictions.items()}
    summary["test_set"] = args.test_set
    summary["knowledge"] = knowledge
    summary["lora_minus_base_pp"] = {
        name: summary["lora"][name] - summary["base"][name]
        for name in ("exact_match_percent", "character_f1_percent")
    }
    save(args.out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("prepare")
    train.add_argument("--assets-dir", type=lambda p: Path(p).resolve(), required=True)
    train.add_argument("--profile", choices=("trial", "full"), default="trial")
    train.add_argument("--model", type=Path, help="Optional path to a snapshot at the pinned model revision")
    train.add_argument("--train", action="store_true")
    paired = commands.add_parser("compare")
    paired.add_argument("--assets-dir", type=Path, required=True)
    paired.add_argument("--out", type=Path, required=True)
    paired.add_argument("--base-port", type=int, required=True)
    paired.add_argument("--adapter-port", type=int, required=True)
    paired.add_argument("--limit", type=int, default=50)
    paired.add_argument("--test-set", choices=("holdout", "smoke"), default="holdout")
    paired.add_argument("--model-name", default="qwen2.5-3b")
    args = parser.parse_args()
    if args.command == "compare":
        if (not 1 <= args.base_port <= 65535 or not 1 <= args.adapter_port <= 65535
                or args.base_port == args.adapter_port or args.limit < 1):
            parser.error("Use two distinct local ports and a positive question limit")
        compare(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
