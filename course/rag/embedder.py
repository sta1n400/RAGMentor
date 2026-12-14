"""Local ONNX embedder using the already-verified multilingual-e5-small files.

Mean pooling over the attention mask then L2 normalization, matching the
AnythingLLM native embedder; prefixes 'query: ' / 'passage: ' per model card.
"""

from pathlib import Path
import hashlib
import os
import tempfile

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class E5Embedder:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def embed(self, texts, prefix=PASSAGE_PREFIX, batch_size=8, max_length=512):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = [prefix + text for text in texts[start:start + batch_size]]
            encoded = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=max_length, return_tensors="np",
            )
            if "token_type_ids" in self.input_names and "token_type_ids" not in encoded:
                encoded["token_type_ids"] = np.zeros_like(encoded["input_ids"])
            feed = {
                name: encoded[name].astype(np.int64)
                for name in ("input_ids", "attention_mask", "token_type_ids")
                if name in self.input_names and name in encoded
            }
            output = self.session.run(None, feed)[0]
            mask = encoded["attention_mask"][..., None].astype(np.float32)
            pooled = (output * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors.append(pooled / norms)
        if not vectors:
            return np.zeros((0, 384), dtype=np.float32)
        return np.concatenate(vectors, axis=0).astype(np.float32)

    def embed_query(self, text):
        return self.embed([text], prefix=QUERY_PREFIX)[0]

    def embed_corpus(self, texts, cache_dir=None):
        if cache_dir is None:
            return self.embed(texts)
        fingerprint = hashlib.sha256(b"multilingual-e5-mean-pool-v1")
        for relative in ("onnx/model_quantized.onnx", "tokenizer.json", "tokenizer_config.json"):
            model_file = self.model_dir / relative
            stat = model_file.stat()
            fingerprint.update(f"{model_file.resolve()}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        for text in texts:
            content = text.encode("utf-8")
            fingerprint.update(len(content).to_bytes(8, "little"))
            fingerprint.update(content)
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / (fingerprint.hexdigest() + ".npy")
        if target.is_file():
            matrix = np.load(target, allow_pickle=False)
            if matrix.shape == (len(texts), 384) and matrix.dtype == np.float32:
                return matrix
        matrix = self.embed(texts)
        with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".npy", delete=False) as output:
            temporary = Path(output.name)
            try:
                np.save(output, matrix, allow_pickle=False)
                output.close()
                os.replace(temporary, target)
            finally:
                output.close()
                temporary.unlink(missing_ok=True)
        return matrix
