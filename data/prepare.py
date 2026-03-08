#!/usr/bin/env python3
"""
Data preprocessing pipeline.

Memory-safe behavior:
- Stream text in chunks (does not load full corpus in RAM)
- Tokenize chunks incrementally
- Build sliding-window examples incrementally
- Write outputs directly to .npy memmaps
"""

import argparse
import sys
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np
from tokenizers import Tokenizer


class DataPreprocessor:
    """Streaming data preprocessing pipeline for LLM training."""

    def __init__(self, tokenizer_path: str, max_length: int = 512, stride: int = 256):
        self.tokenizer = self._load_tokenizer(tokenizer_path)
        self.max_length = max_length
        self.stride = stride
        self.vocab_size = self.tokenizer.get_vocab_size()
        self.storage_dtype = self._choose_storage_dtype(self.vocab_size)

    def _choose_storage_dtype(self, vocab_size: int):
        """Choose the lightest safe integer dtype for token IDs."""
        if vocab_size <= (np.iinfo(np.uint16).max + 1):
            return np.uint16
        return np.int32

    def _load_tokenizer(self, path: str) -> Tokenizer:
        """Load trained tokenizer."""
        tokenizer_path = Path(path)
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Tokenizer not found: {path}\n"
                "Train a tokenizer first: python tokenizer/train.py --data data/raw/"
            )
        return Tokenizer.from_file(str(tokenizer_path))

    def _collect_text_files(self, data_path: str) -> List[Path]:
        """Return sorted list of .txt files from file/dir input."""
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Data path not found: {data_path}")
        if path.is_file():
            return [path]

        files = sorted(path.glob("**/*.txt"))
        if not files:
            raise ValueError(f"No .txt files found in {data_path}")
        return files

    def estimate_input_size_chars(self, data_path: str) -> int:
        """
        Approximate character count via file size.
        This avoids loading full files into memory.
        """
        files = self._collect_text_files(data_path)
        return int(sum(f.stat().st_size for f in files))

    def iter_text_chunks(self, data_path: str, chunk_chars: int) -> Iterator[str]:
        """Yield text chunks from input files."""
        files = self._collect_text_files(data_path)
        for file_path in files:
            with file_path.open("r", encoding="utf-8", errors="ignore") as f:
                while True:
                    chunk = f.read(chunk_chars)
                    if not chunk:
                        break
                    yield chunk
            # Keep a separator between files.
            yield "\n"

    def iter_examples(self, data_path: str, chunk_chars: int) -> Iterator[np.ndarray]:
        """
        Stream sliding-window examples from input text.
        Keeps only a bounded token buffer in memory.
        """
        buffer: List[int] = []
        buffer_global_start = 0
        next_start = 0
        total_tokens = 0
        last_emitted_start = -self.stride

        for chunk in self.iter_text_chunks(data_path, chunk_chars=chunk_chars):
            if not chunk:
                continue

            ids = self.tokenizer.encode(chunk).ids
            if not ids:
                continue

            buffer.extend(ids)
            total_tokens += len(ids)

            while next_start + self.max_length <= total_tokens:
                local_start = next_start - buffer_global_start
                local_end = local_start + self.max_length
                if local_start < 0 or local_end > len(buffer):
                    break

                yield np.asarray(
                    buffer[local_start:local_end], dtype=self.storage_dtype
                )
                last_emitted_start = next_start
                next_start += self.stride

            # Drop tokens that can no longer be used, while keeping tail for final sample.
            min_keep_global = max(0, total_tokens - self.max_length)
            drop_until = min(next_start, min_keep_global)
            if drop_until > buffer_global_start:
                drop_count = drop_until - buffer_global_start
                del buffer[:drop_count]
                buffer_global_start = drop_until

        # Add final tail example when stride does not land exactly on end.
        if total_tokens >= self.max_length:
            final_start = total_tokens - self.max_length
            if final_start > last_emitted_start:
                local_start = final_start - buffer_global_start
                local_end = local_start + self.max_length
                if local_start >= 0 and local_end <= len(buffer):
                    yield np.asarray(
                        buffer[local_start:local_end], dtype=self.storage_dtype
                    )

    def count_examples(self, data_path: str, chunk_chars: int) -> int:
        """Pass 1: count total examples without storing them in memory."""
        count = 0
        for _ in self.iter_examples(data_path=data_path, chunk_chars=chunk_chars):
            count += 1
            if count % 50000 == 0:
                print(f"  counted {count:,} examples...")
        return count

    def write_examples(
        self,
        data_path: str,
        output_dir: str,
        total_examples: int,
        val_split: float,
        chunk_chars: int,
    ) -> Tuple[Path, Path | None, int, int]:
        """Pass 2: write train/val .npy memmaps directly."""
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)

        n_val = int(total_examples * val_split) if val_split > 0 else 0
        n_train = total_examples - n_val

        train_path = output_root / "train.npy"
        val_path = output_root / "val.npy"

        train_mm = np.lib.format.open_memmap(
            train_path,
            mode="w+",
            dtype=self.storage_dtype,
            shape=(n_train, self.max_length),
        )
        val_mm = None
        if n_val > 0:
            val_mm = np.lib.format.open_memmap(
                val_path,
                mode="w+",
                dtype=self.storage_dtype,
                shape=(n_val, self.max_length),
            )

        idx = 0
        for example in self.iter_examples(data_path=data_path, chunk_chars=chunk_chars):
            if idx < n_train:
                train_mm[idx] = example
            else:
                if val_mm is not None:
                    val_mm[idx - n_train] = example
            idx += 1
            if idx % 50000 == 0:
                print(f"  wrote {idx:,}/{total_examples:,} examples...")

        train_mm.flush()
        del train_mm
        if val_mm is not None:
            val_mm.flush()
            del val_mm
            return train_path, val_path, n_train, n_val
        return train_path, None, n_train, n_val

    def display_statistics(self, n_train: int, n_val: int):
        """Display dataset statistics."""
        print(f"\n{'=' * 60}")
        print("Dataset Statistics")
        print(f"{'=' * 60}")
        print(f"Vocabulary size: {self.vocab_size:,}")
        print(f"Storage dtype: {self.storage_dtype.__name__}")
        print(f"Max sequence length: {self.max_length}")
        print(f"Stride: {self.stride}")
        print(f"\nTraining examples: {n_train:,}")
        print(f"Validation examples: {n_val:,}")
        print(f"Total examples: {n_train + n_val:,}")

        total_train_tokens = n_train * self.max_length
        total_val_tokens = n_val * self.max_length
        print(f"\nTraining tokens: {total_train_tokens:,}")
        print(f"Validation tokens: {total_val_tokens:,}")
        print(f"Total tokens: {total_train_tokens + total_val_tokens:,}")
        print(f"{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare training data for LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Prepare data with default settings
  python data/prepare.py --input data/raw/ --tokenizer tokenizer/tokenizer.json

  # Prepare with custom max length and stride
  python data/prepare.py --input data/raw/train.txt --max-length 1024 --stride 512

  # Prepare without validation split
  python data/prepare.py --input data/raw/ --val-split 0
        """,
    )

    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/",
        help="Input data path (file or directory)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="tokenizer/tokenizer.json",
        help="Path to trained tokenizer",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/",
        help="Output directory for processed data",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length (default: 512)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=256,
        help="Sliding window stride (default: 256)",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Validation split ratio (default: 0.1)",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=250000,
        help="Chunk size in characters for streaming tokenization (default: 250000)",
    )

    args = parser.parse_args()

    try:
        print("Loading tokenizer...")
        preprocessor = DataPreprocessor(
            args.tokenizer,
            max_length=args.max_length,
            stride=args.stride,
        )

        approx_chars = preprocessor.estimate_input_size_chars(args.input)
        print(f"Input path: {args.input}")
        print(f"Approx input size: {approx_chars:,} chars")
        print(f"Storage dtype: {preprocessor.storage_dtype.__name__}")
        print(
            f"Creating examples (max_length={args.max_length}, stride={args.stride}, "
            f"chunk_chars={args.chunk_chars})..."
        )

        print("\nPass 1/2: Counting examples...")
        total_examples = preprocessor.count_examples(
            data_path=args.input, chunk_chars=args.chunk_chars
        )
        print(f"Total examples: {total_examples:,}")
        if total_examples == 0:
            raise ValueError(
                "No examples were produced. Try smaller max_length or verify input content."
            )

        print("\nPass 2/2: Writing output arrays...")
        train_path, val_path, n_train, n_val = preprocessor.write_examples(
            data_path=args.input,
            output_dir=args.output_dir,
            total_examples=total_examples,
            val_split=args.val_split,
            chunk_chars=args.chunk_chars,
        )

        preprocessor.display_statistics(n_train=n_train, n_val=n_val)

        train_mb = train_path.stat().st_size / (1024 * 1024)
        print(f"Saved train: {train_path} ({train_mb:.2f} MB)")
        if val_path is not None:
            val_mb = val_path.stat().st_size / (1024 * 1024)
            print(f"Saved val: {val_path} ({val_mb:.2f} MB)")
        else:
            print("Validation split disabled; no val file created.")

        print("\nData preparation complete!")
        print("Next steps:")
        print("  1. Start training: python training/train.py")

    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
