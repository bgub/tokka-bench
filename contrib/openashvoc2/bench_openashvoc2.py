#!/usr/bin/env python
"""Benchmark OpenASHVoc2 tokenizers with tokka-bench's own pipeline.

OpenASHVoc2 (https://github.com/dfytensor/OpenAshAnyWhere/pull/1) is not a HuggingFace tokenizer, so this
script swaps tokka-bench's ``FastTokenizer`` for a thin adapter and then calls the *unmodified*
``run_benchmark()``: the same text loading, the same 300-byte snippets, the same per-language and
global metrics, the same JSON output shape as every other file in ``data/results/``.

The adapter implements exactly the protocol the benchmark uses:
  encode(text, add_special_tokens=True) -> List[int]      (OpenASHVoc2 has no BOS/EOS, like GPT-2 / o200k)
  decode([id], skip_special_tokens=True) -> str          (specials -> "", head ids -> piece, positional ids -> "ts12" / "re3")
  .tokenizer                                            (len() == vocab_size, .decode([id], skip_special_tokens=True))
  .vocab_size

Usage (from the tokka-bench repository root, after ``uv sync``)::

    uv run --with rjieba,numpy python contrib/openashvoc2/bench_openashvoc2.py \\
        --openashvoc2 /path/to/OpenAshAnyWhere/openashvoc2 \\
        --profiles u16_ml,v131072_ml,v131072_xl,v262144_xl \\
        --sample-size-mb 2 --max-workers 8 --natural-n 99 --code-n 0

Results are written to ``data/results/OpenASHVoc2 <profile>.json`` (``"tokenizer": "OpenASHVoc2 <profile>"``).

Options:
  --openashvoc2 DIR   checkout of OpenAshAnyWhere/openashvoc2 (needs ``artifacts/<profile>/`` from the
                      OpenASHVoc2 release: https://github.com/dfytensor/OpenAshAnyWhere/releases)
  --profiles NAMES    comma-separated artifact names
  --text-dir DIR      (optional) read sample files ``<iso>-<script>.txt`` instead of streaming from the
                      HuggingFace Hub. Each file must be exactly what ``load_real_sample_text`` returns for the
                      same language (documents accumulated in dataset order until the sample size is reached,
                      joined with "\\n"); it is truncated to ``--sample-size-mb`` the same way. Use this only
                      when the Hub is unreachable or rate-limited; the benchmark otherwise uses its own loader.
  --sample-size-mb, --max-workers, --natural-n, --code-n   passed straight to run_benchmark()
                      (--code-n 0: bigcode/starcoderdata is gated, so no code languages)

Note: load_real_sample_text silently falls back to placeholder text ("Sample text for ...") when a
dataset cannot be loaded. This script turns that into a hard error for that language, and exits with an
error after the run if any language is missing from the results (run_benchmark() itself only prints a
"❌" line and still writes the file).
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import tokka_bench.fast_benchmark as fb  # noqa: E402
from tokka_bench.data_utils import MB_TO_BYTES_FACTOR  # noqa: E402

ARTIFACTS_DIR = ""
PREFIX = "OpenASHVoc2 "


class _InnerVocab:
    """Stand-in for the HuggingFace tokenizer object: len() and single-id decode."""

    def __init__(self, outer: "OpenASHVoc2Tokenizer") -> None:
        self._outer = outer

    def __len__(self) -> int:
        return self._outer.vocab_size

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        return self._outer.decode(token_ids, skip_special_tokens=skip_special_tokens)


class OpenASHVoc2Tokenizer(fb.FastTokenizer):
    """FastTokenizer protocol backed by OpenASHVoc2.

    ``name`` is ``"OpenASHVoc2 <profile>"`` — what ``run_benchmark`` puts into the ``"tokenizer"`` field of the
    result file — and ``<profile>`` (the artifact directory name) is what locates the files.
    """

    def __post_init__(self) -> None:
        from openashvoc2.tokenizer import OpenASHVoc2

        profile = self.name[len(PREFIX):] if self.name.startswith(PREFIX) else self.name
        path = os.path.join(ARTIFACTS_DIR, profile)
        if not os.path.exists(os.path.join(path, "tail.bin")):
            raise FileNotFoundError(f"OpenASHVoc2 artifact not found: {path}")
        self._voc = OpenASHVoc2(path)
        self.vocab_size: int = self._voc.vocab_size
        self._n_special = self._voc.S
        self._pieces = self._voc._pieces                  # id -> piece for the 1-code region (specials + head)
        self._digit_names = {}                            # id -> "ts12" / "re3" ... (positional ids)
        for nm, idx in self._voc.token_to_id.items():
            if idx >= self._voc.ts_b:
                self._digit_names[idx] = nm
        self._tok = _InnerVocab(self)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return self._voc.encode(text)                     # no special tokens are ever added

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        if len(token_ids) == 1:
            i = int(token_ids[0])
            if 0 <= i < self._n_special:
                return "" if skip_special_tokens else self._pieces[i]
            if i < len(self._pieces):
                return self._pieces[i]
            return self._digit_names.get(i, "")
        return self._voc.decode([int(t) for t in token_ids])

    @property
    def tokenizer(self) -> _InnerVocab:
        return self._tok


def _guard_fallback(loader):
    """Raise instead of silently benchmarking the placeholder text."""
    def wrapped(language_info, sample_size_mb: float = 2.0, verbose: bool = False) -> str:
        text = loader(language_info, sample_size_mb, verbose)
        if text.startswith("Sample text for "):
            raise RuntimeError(
                f"could not load real data for {language_info.get('name')} "
                f"({language_info.get('iso_code')}_{language_info.get('script')}); refusing to benchmark placeholder text"
            )
        return text
    return wrapped


def _local_text_loader(text_dir: str):
    def loader(language_info, sample_size_mb: float = 2.0, verbose: bool = False) -> str:
        key = f"{language_info['iso_code']}-{language_info['script']}"
        path = os.path.join(text_dir, key + ".txt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"no sample file for {key}: {path}")
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        target = int(sample_size_mb * MB_TO_BYTES_FACTOR)  # same truncation as load_real_sample_text
        data = text.encode("utf-8")
        return data[:target].decode("utf-8", errors="ignore") if len(data) > target else text
    return loader


def main() -> None:
    global ARTIFACTS_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--openashvoc2", required=True, help="path to the openashvoc2 directory (contains artifacts/)")
    ap.add_argument("--profiles", default="u16_ml,v131072_ml,v131072_xl,v262144_xl")
    ap.add_argument("--text-dir", default="", help="read <iso>-<script>.txt sample files instead of streaming from the Hub")
    ap.add_argument("--sample-size-mb", type=float, default=2.0)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--natural-n", type=int, default=99)
    ap.add_argument("--code-n", type=int, default=0, help="0: bigcode/starcoderdata is gated")
    a = ap.parse_args()

    ARTIFACTS_DIR = os.path.join(a.openashvoc2, "artifacts")
    sys.path.insert(0, a.openashvoc2)

    fb.FastTokenizer = OpenASHVoc2Tokenizer               # the two hooks the benchmark exposes; nothing else is touched
    fb.load_real_sample_text = _guard_fallback(
        _local_text_loader(a.text_dir) if a.text_dir else fb.load_real_sample_text
    )

    profiles = [p for p in a.profiles.split(",") if p]
    names = [PREFIX + p for p in profiles]                 # -> "tokenizer" field and file name: "OpenASHVoc2 <profile>"
    results = fb.run_benchmark(
        tokenizer_names=names,
        output_names=names,
        sample_size_mb=a.sample_size_mb,
        max_workers=a.max_workers,
        natural_n=a.natural_n,
        natural_lang_list=[],
        code_n=a.code_n,
    )
    # run_benchmark() only reports a failed language as a "❌" line and still writes the file, leaving that language out.
    expected = 1 + a.natural_n + a.code_n
    missing = {n: len(r.get("languages", {})) for n, r in results.items() if len(r.get("languages", {})) != expected}
    if missing:
        raise SystemExit(
            "ERROR: real data could not be loaded for some languages; the files just written to data/results/ are INCOMPLETE "
            "(languages present, expected %d): %r. Fix the data connection or pass --text-dir, then run again; "
            "do not publish these files." % (expected, missing)
        )


if __name__ == "__main__":
    main()
