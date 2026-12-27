"""Tokenize FineWeb-Edu into the token files read by train.py and eval_ptq.py.

    python prepare_data.py --out-dir data/finewebedu_qwen3

Documents of the ``sample-100BT`` subset are read in file order, encoded with
the Qwen3 tokenizer without special tokens, and each followed by ``<|im_end|>``.
The first 100M tokens form the validation file; the following tokens form
training files of 100M tokens each.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from tokenizers import Tokenizer

from quantret.data import write_shard

DATASET = "HuggingFaceFW/fineweb-edu"
DATASET_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SUBSET_PREFIX = "sample/100BT/"
TOKENIZER = "Qwen/Qwen3-0.6B"
TOKENIZER_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
END_OF_DOCUMENT = "<|im_end|>"


class TokenFileWriter:
    """Split one token stream into a validation file and numbered training files."""

    def __init__(self, out_dir: Path, val_tokens: int, file_tokens: int, total_tokens: int) -> None:
        self.out_dir = out_dir
        self.file_tokens = file_tokens
        self.remaining = total_tokens
        self.split = "val"
        self.index = 0
        self.buffer = np.empty(val_tokens, dtype=np.uint32)
        self.fill = 0
        out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, tokens: np.ndarray) -> None:
        tokens = tokens[: self.remaining]
        self.remaining -= len(tokens)
        while len(tokens):
            take = min(len(tokens), len(self.buffer) - self.fill)
            self.buffer[self.fill : self.fill + take] = tokens[:take]
            self.fill += take
            tokens = tokens[take:]
            if self.fill == len(self.buffer):
                self.flush()

    def flush(self) -> None:
        if self.fill == 0:
            return
        path = self.out_dir / f"{self.split}_{self.index:06d}.bin"
        write_shard(path, self.buffer[: self.fill])
        print(f"wrote {path} ({self.fill} tokens)", flush=True)
        if self.split == "val":
            self.split, self.index = "train", 0
            self.buffer = np.empty(self.file_tokens, dtype=np.uint32)
        else:
            self.index += 1
        self.fill = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("data/finewebedu_qwen3"))
    parser.add_argument("--total-tokens", type=int, default=20_000_000_000)
    parser.add_argument("--val-tokens", type=int, default=100_000_000)
    parser.add_argument("--file-tokens", type=int, default=100_000_000, help="tokens per training file")
    parser.add_argument("--batch-size", type=int, default=256, help="documents per tokenizer call")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    end_of_document = tokenizer.token_to_id(END_OF_DOCUMENT)
    sources = sorted(
        name
        for name in list_repo_files(DATASET, repo_type="dataset", revision=DATASET_REVISION)
        if name.startswith(SUBSET_PREFIX) and name.endswith(".parquet")
    )
    writer = TokenFileWriter(args.out_dir, args.val_tokens, args.file_tokens, args.total_tokens)
    for source in sources:
        if writer.remaining == 0:
            break
        path = hf_hub_download(DATASET, source, repo_type="dataset", revision=DATASET_REVISION)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=args.batch_size, columns=["text"]):
            texts = [text for text in batch.column(0).to_pylist() if isinstance(text, str) and text]
            if not texts:
                continue
            documents = [
                np.asarray(encoding.ids + [end_of_document], dtype=np.uint32)
                for encoding in tokenizer.encode_batch(texts, add_special_tokens=False)
            ]
            writer.add(np.concatenate(documents))
            if writer.remaining == 0:
                break
    writer.flush()
    if writer.remaining:
        raise RuntimeError(f"the dataset ended {writer.remaining} tokens short of --total-tokens")


if __name__ == "__main__":
    main()
