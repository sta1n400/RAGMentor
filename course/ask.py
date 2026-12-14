"""Ask a question against the local course knowledge base and print sources."""

import argparse
import json
from pathlib import Path

import rag.pipeline as pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Omit for interactive mode")
    parser.add_argument("--assets-dir", type=Path, default=Path(__file__).resolve().parents[2] / "RAGAssets")
    parser.add_argument("--knowledge", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--top-k", type=int, choices=(1, 4), default=1)
    parser.add_argument("--context-ratio", type=float, default=0.0, help="0 means fixed TopK")
    parser.add_argument("--retry-context-ratio", type=float, default=0.94, help="0 disables refusal retry")
    args = parser.parse_args()
    if (not 1 <= args.port <= 65535 or not 0 <= args.context_ratio <= 1
            or not 0 <= args.retry_context_ratio <= 1):
        parser.error("Expected a valid local port and context ratio in [0, 1]")
    pipeline.LLM_URL = "http://127.0.0.1:{}/v1/chat/completions".format(args.port)
    knowledge = args.assets_dir / "data/cmrc2018/knowledge" / args.knowledge
    if not any(knowledge.glob("*.txt")):
        parser.error("Prepare the CMRC2018 knowledge directory first")
    embedder = args.assets_dir / "runtime/storage/models/MintplexLabs/multilingual-e5-small"
    config = pipeline.PipelineConfig(top_k=args.top_k, context_ratio=args.context_ratio,
                                     retry_context_ratio=args.retry_context_ratio, temperature=0)
    rag = pipeline.RagPipeline(
        knowledge, embedder, config=config, cache_dir=args.assets_dir / "runtime/e5-cache"
    )
    titles = {chunk["chunk_id"]: chunk["title"] for chunk in rag.chunks}
    while True:
        try:
            question = (args.question if args.question is not None else input("问题（留空退出）> ")).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        answer = rag.answer(question)
        answer["sources"] = [
            {"title": titles[key], "chunk_id": key} for key in answer["retrieved_chunk_ids"]
        ]
        print(json.dumps(answer, ensure_ascii=False, indent=2))
        if args.question is not None:
            break


if __name__ == "__main__":
    main()
