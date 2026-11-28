# Reproduce the original twelve CJK experiments

These entry points preserve the conversion, preparation and training commands
from the twelve `cjk_ipa_charbpe` runs completed on August 20, 2026:

| Route | Download source | Subsequent steps |
| --- | --- | --- |
| Pre-tokenized | Original `data/cjk_ipa_charbpe/` files from `xinyixuu/ted-2020-info` | Train |
| From raw text | `ja.txt`, `ko.txt`, `zh_cn.txt` from `xinyixuu/ted-2020` | Split, convert IPA, tokenize, train |

Both routes invoke the same preserved [original launcher](../../demos/cjk_original_20260820.sh).
They do not use the configurable launcher that was later extended for 12-layer
experiments. The historical commands retain their original arguments; the wrapper
only supplies a portable Python executable, input/output paths and run selection.

## Setup and inspect without running the experiment

Run from the repository root on this branch. Python 3.10 and Bash/coreutils are
required. Install a compatible PyTorch build and the repository dependencies in
an isolated environment. The source machine uses PyTorch `2.7.1+cu118`:

```bash
python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python3 -m pip install -r requirements_cpu.txt
```

For raw preparation, the original converter dependencies in `requirements_cpu.txt`
are needed, plus `espeak-ng` on PATH. eSpeak NG 1.51 is the version currently
observed on the source machine; its binary/dictionary version was not separately
recorded in the August training log. Pre-tokenized training does not call any
converter or `prepare.py`.

Inspect both complete plans before executing them:

```bash
python3 demos/cjk_reproduce.py pretokenized --dry-run
python3 demos/cjk_reproduce.py from-raw --dry-run
```

Dry-run prints the pinned download URLs, environment and expanded `train.py`
commands, and checks the locked source files. It does not download files, create
output directories, run conversion/tokenization, or train a model.

## Route 1: download pre-tokenized data and train

```bash
bash demos/cjk_reproduce_pretokenized.sh
```

This downloads and verifies all twelve matching `train.bin`, `val.bin`, and
`meta.pkl` sets. It also preserves the six BPE vocabulary/count JSON pairs, then
starts the original training commands sequentially. It uses the original files
in **ted-2020-info**, including the Korean IPA artifacts saved with the submitted
runs, rather than substituting the separately prepared datasets in ted-2020.

Stages can be run separately:

```bash
python3 demos/cjk_reproduce.py pretokenized --stage download
python3 demos/cjk_reproduce.py pretokenized --stage train
```

## Route 2: download raw text and prepare from the beginning

```bash
bash demos/cjk_reproduce_from_raw.sh
```

The preparation stage executes the archived pipeline:

1. Remove empty/whitespace-only lines with `awk 'NF { print }'`.
2. Split by line: first `floor(0.9 * N)` lines for training and the remainder for
   validation, preserving input order.
3. Convert train/validation separately: Japanese `ja2ipa.py` with
   `--text_output --text_no_sentence --text_field unspaced_ipa`; Korean
   `espeak2ipa.py --lang ko --mode text --no-wrapper --multithread --workers 32`;
   Chinese `zh_to_ipa.py --input_type text --no-wrapper`.
4. Run the original `prepare.py` commands with `--track_token_counts`. BPE uses
   `--vocab_size 8192 --no-char_bpe_incomplete_coverage_uses_bpe` and the existing
   legacy Python BPE implementation. It is not replaced with another tokenizer.
5. Execute the same original training arguments as Route 1.

To separate downloading, preparation and training:

```bash
python3 demos/cjk_reproduce.py from-raw --stage download
python3 demos/cjk_reproduce.py from-raw --stage prepare
python3 demos/cjk_reproduce.py from-raw --stage train
```

The raw Chinese input is the local experimental copy of OPUS TED2020 v1 `zh_cn`,
available as `zh_cn.txt` at the pinned revision. Download this exact file; do not
substitute the separate OPUS `zh` subset or a new upstream export.

The original legacy BPE preparation can take many hours on these corpora. A run
selection filters tokenization and training; the original preparation script
still converts all three languages' splits, as in the original pipeline.

## Paths, selection and logs

Default directories are isolated by route:

```text
data/cjk_reproduction_20260820/raw_inputs/      # shared raw download cache
data/cjk_reproduction_20260820/<route>/<run>/  # paired data and metadata
out/cjk_reproduction_20260820/<route>/<run>/   # checkpoints/reports
logs/cjk_reproduction_20260820/<route>/        # stage logs, CSV, TensorBoard
```

For one run, a different physical GPU, or custom locations:

```bash
CUDA_VISIBLE_DEVICES=1 python3 demos/cjk_reproduce.py pretokenized \
  --runs ja_original_char \
  --data-root /absolute/path/to/data \
  --out-root /absolute/path/to/new_outputs \
  --log-root /absolute/path/to/new_logs
```

The original logical device remains `cuda:0`. `--python /absolute/path/to/python`
selects an interpreter; the Bash wrappers also accept `PYTHON_BIN`. Paths with
spaces are supported. The wrapper fixes original hyperparameter environment
variables even if a caller previously exported different values.

Stage console output goes to `prepare.log` / `train.log`. Each invocation saves a
`pipeline_plan_<stages>.json`; the original trainer also writes CSV/TensorBoard
logs. Run stages in sequence and inspect these logs. Existing data are reused
only after hash checks on download; mismatched files are not overwritten.
Nonempty training output directories are refused. Use fresh `--out-root` and
`--log-root` for a new attempt. Different routes share neither model outputs nor
the prepared-data directory by default.

## Original commands, settings and version contract

- [Conversion command records](original_commands/01_conversion_commands.txt):
  six commands and the original temporary-file renames.
- [Preparation command records](original_commands/02_prepare_commands.txt):
  all twelve commands and their working directories.
- [Training command records](original_commands/03_train_commands.txt):
  all twelve full commands with historical paths.
- [Verbatim logged CLI excerpts](original_commands/train_cli_log_excerpts.txt).
- [Original saved configurations](original_configs/) and
  [version/provenance notes](original_commands/04_commit_provenance.txt).

The fixed training settings are 6 layers, 6 heads, width 384, block size 256,
batch size 64, accumulation 1, 3500 updates, learning rate 0.001, seed 1337,
BF16, no compile, and evaluation every 500 updates over 50 batches per split.
Optional embedding and LM-head normalization were disabled, with tied embeddings.
Tests compare the current parser's model/training defaults, including optimizer
settings, against every original saved configuration. Original CLI flags are
used directly, since the saved JSONs have null values for some logging fields.

`sources.json` fixes the HF revisions and size/SHA-256 of all inputs, and hashes
the training/preparation source files. Changes to those source files make the
pipeline stop rather than silently use changed defaults or algorithms. Restore
the locked versions from this branch instead of regenerating the lock merely
to bypass that check.

Git reflog identifies `cf4472bae1c4de5dfc79b439f2033e80abe7434a` as the original
checkout base. The full August working tree was not preserved; local experiment
changes existed. The implementation locked here is based on
`8c02d808abca7c9485d0a213ef7f99a6d02959ad`, with the archived August launcher
added unchanged. Command/configuration equivalence is checked; an exact historical
code snapshot or bit-for-bit training-result equivalence is not claimed.

As requested, this change does not run actual conversion, tokenization or training.
Its checks use source inspection, argument parsing and a stand-in interpreter
that captures shell argv without running model code:

```bash
python3 -m unittest discover -s tests -p test_cjk_reproduction.py -v
```

The tests cover both routes' twelve training commands, saved model/optimizer
defaults, immutable sources, source-code drift, download integrity, staged
execution, and dry-run side effects. Numerical reproduction has not been tested.
