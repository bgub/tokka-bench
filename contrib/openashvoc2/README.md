# OpenASHVoc2 results

`bench_openashvoc2.py` benchmarks [OpenASHVoc2](https://github.com/dfytensor/OpenAshAnyWhere/pull/1) tokenizers with
tokka-bench's own pipeline and writes one JSON per profile to `data/results/`, in the same format as the existing files
(`"tokenizer": "OpenASHVoc2 <profile>"`).

## Run it

```bash
uv sync
# download the artifacts from https://github.com/dfytensor/OpenAshAnyWhere/releases/tag/openashvoc2-v2.0.0
# and unpack them into <openashvoc2>/artifacts/<profile>/
uv run --with rjieba,numpy python contrib/openashvoc2/bench_openashvoc2.py \
    --openashvoc2 /path/to/OpenAshAnyWhere/openashvoc2 \
    --profiles u16_ml,v131072_ml,v131072_xl,v262144_xl \
    --sample-size-mb 2 --max-workers 8 --natural-n 99 --code-n 0
```

The script replaces `FastTokenizer` with an adapter that exposes the same protocol (`encode`, single-id `decode`,
`.tokenizer`, `.vocab_size`) and then calls the unmodified `run_benchmark()`. `--code-n 0` because `bigcode/starcoderdata`
is gated; if you have access, drop the flag to add the code languages.

The results in this PR were produced with `--text-dir` pointing at copies of the 2 MB samples (the Hub mirror was
rate-limiting). Those files were checked against `load_real_sample_text` language by language: for 99 of the 100
languages the native loader returns the identical string (details in the PR).

## What the profiles are

OpenASHVoc2 keeps the OpenASH "agent vocabulary" mapping: a small set of positional ids (`ts/te` for 2-code,
`rs/rc/re` for 3-code) addresses a multi-million-entry dictionary, so `vocab_size` counts ids, not dictionary entries.

| profile | ids | statistics corpus | notes |
|---|---|---|---|
| `u16_ml` | 65,536 | Chinese / English / code + a little German, Spanish, French, Italian, Portuguese, Russian | zh/en/code-first |
| `v131072_ml` | 131,072 | same weights as `u16_ml` | zh/en/code-first |
| `v131072_xl` | 131,072 | adds 97 FineWeb-2 languages (4–11 MB each) + per-script subword tables | multilingual |
| `v262144_xl` | 262,144 | same as `v131072_xl` | multilingual, larger head |

## Results

Mean bytes/token over the natural languages (English included, code languages excluded for every tokenizer):

| tokenizer | vocab | 100 languages (as the dashboard averages them) | 99 languages (see Angika note) |
|---|---|---|---|
| OpenASHVoc2 v262144_xl | 262,144 | 5.081 | 5.034 |
| OpenASHVoc2 v131072_xl | 131,072 | 4.801 | 4.759 |
| Gemma 3 | 262,145 | 4.298 | 4.288 |
| gpt-oss | 200,019 | 4.246 | 4.236 |
| Kimi K2 | 163,842 | 3.194 | 3.173 |
| Llama 3.1 | 128,256 | 3.069 | 3.047 |
| Qwen3 | 151,669 | 2.984 | 2.961 |
| GPT-4 | 100,263 | 2.604 | 2.577 |
| OpenASHVoc2 v131072_ml | 131,072 | 2.563 | 2.562 |
| OpenASHVoc2 u16_ml | 65,536 | 2.457 | 2.458 |
| GPT-2 | 50,257 | 2.006 | 1.979 |

Per language, against the seven published tokenizers (99 comparable languages):

| profile | best of the 11 | beats gpt-oss | geomean vs gpt-oss | geomean vs best per language | English | Chinese |
|---|---|---|---|---|---|---|
| v262144_xl | 76 | 85 | +18.4% | +10.3% | 5.495 | 4.831 |
| v131072_xl | 53 | 62 | +12.0% | +4.3% | 4.953 | 4.357 |
| v131072_ml | 2 | 4 | −39.0% | −43.1% | 5.306 | 4.520 |
| u16_ml | 1 | 3 | −41.5% | −45.5% | 4.829 | 4.111 |

## Reading the numbers

- `bytes_per_token` is computed exactly as for every other tokenizer.
- The `_xl` profiles were fitted on FineWeb-2 web text for these languages (rows disjoint from the benchmark samples),
  i.e. in-domain for this benchmark; the `_ml` profiles were not. The published tokenizers are general-purpose
  vocabularies fitted on their own data, so this is not a data-matched comparison.
- `subword_fertility` / `word_split_pct` / `continuation_token_pct` encode a word in isolation; for a tokenizer that
  merges phrases (" of the", "\n    ") an isolated unit may cost more ids than it does in running text.
- `decode([id])` returns `""` for special ids and the positional name (`ts12`, `re3`, …) for positional ids, so those
  show up as short non-space "tokens" in `vocab_metrics` / `sample.tokens`.
- **Angika (`anp-Deva`)**: `load_real_sample_text` currently falls back to its placeholder text for this language
  (`data/anp_Deva/train/000_00000.parquet` carries an extra `wordlist_ratio` column, so `datasets` raises `CastError`,
  which the loader catches). The published rows for Angika are that placeholder (5.25 bytes/token for every tokenizer but
  GPT-2, which gets 4.67); ours is real text, so the two are not comparable and the "99 languages" columns exclude it.
