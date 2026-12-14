"""Choose an RRF cutoff on the frozen 50 questions using evidence coverage."""

import argparse
import json
from pathlib import Path

from evaluate import load_records, normalize
from rag.fusion import select_rrf_context
from rag.pipeline import PipelineConfig, RagPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assets = args.assets_dir
    data = assets / "data/cmrc2018"
    questions = load_records(data / "eval/smoke_test.jsonl").values()
    config = PipelineConfig(top_k=4)
    pipe = RagPipeline(data / "knowledge/smoke",
                       assets / "runtime/storage/models/MintplexLabs/multilingual-e5-small",
                       config=config, cache_dir=assets / "runtime/e5-cache")
    ranked = [(row, pipe.retrieve(row["question"])["selected"]) for row in questions]
    results = []
    for cutoff in (0.0, 0.85, 0.90, 0.94, 0.97, 1.0):
        hits = blocks = 0
        for row, candidates in ranked:
            selected = [item["chunk"] for item in select_rrf_context(candidates, 4, cutoff)]
            blocks += len(selected)
            hits += any(
                chunk["source_id"] in row["source_ids"]
                and any(normalize(answer) in normalize(chunk["text"]) for answer in row["answers"])
                for chunk in selected
            )
        results.append({"ratio": cutoff, "evidence_hits": hits, "mean_chunks": blocks / len(ranked)})
    # Pick the shortest context among cutoffs within one evidence hit of unfiltered Top4.
    eligible = [row for row in results if row["evidence_hits"] >= results[0]["evidence_hits"] - 1]
    winner = min(eligible, key=lambda row: (row["mean_chunks"], -row["evidence_hits"], row["ratio"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "questions": len(ranked), "selected_ratio": winner["ratio"], "grid": results,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
