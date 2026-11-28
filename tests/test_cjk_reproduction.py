"""Check the reproduction command contract without conversion or model training."""

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "reproducibility/cjk_20260820"
SPEC = importlib.util.spec_from_file_location("cjk_reproduction", ROOT / "demos/cjk_reproduce.py")
PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)
MANIFEST = json.loads((ASSETS / "sources.json").read_text())
ORIGINAL_ARGV = json.loads((ASSETS / "original_training_argv.json").read_text())


def arguments(root, mode, stage="all", runs=None):
    return argparse.Namespace(mode=mode, stage=stage, runs=runs, python=sys.executable,
                              data_root=root / mode / "data", out_root=root / mode / "out",
                              log_root=root / mode / "logs", download_root=root / "raw")


def normalized_training_argv(argv):
    """Only interpreter and relocatable paths may differ from the recorded argv."""
    result = list(argv[1:])
    for option in ["--dataset", "--out_dir", "--tensorboard_log_dir", "--csv_dir", "--per_token_metrics_dir"]:
        result[result.index(option) + 1] = "<relocated>"
    return result


class CjkReproductionTests(unittest.TestCase):
    def test_both_routes_preserve_every_recorded_training_argument(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ["pretokenized", "from-raw"]:
                plan = PIPELINE.build_plan(arguments(root, mode), MANIFEST)
                self.assertEqual(len(plan["training_commands"]), 12)
                for item in plan["training_commands"]:
                    self.assertEqual(normalized_training_argv(item["argv"]),
                                     normalized_training_argv(ORIGINAL_ARGV[item["run"]]))
                # Caller environment cannot silently replace original hyperparameters.
                self.assertEqual(plan["environment"]["BLOCK_SIZE"], "256")
                self.assertEqual(plan["environment"]["SEED"], "1337")
                self.assertEqual(plan["environment"]["KOREAN_WORKERS"], "32")

    def test_downloads_select_original_info_artifacts_and_pinned_revisions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = PIPELINE.build_plan(arguments(root, "pretokenized"), MANIFEST)
            self.assertEqual(len(prepared["downloads"]), 48)
            self.assertEqual(prepared["repository"]["repo_id"], "xinyixuu/ted-2020-info")
            for item in prepared["downloads"]:
                self.assertIn("/resolve/" + prepared["repository"]["revision"] + "/", item["url"])
                self.assertNotIn("/resolve/main/", item["url"])
            metas = {item["artifact"]["destination"]: item["artifact"]["sha256"]
                     for item in prepared["downloads"] if item["artifact"]["path"].endswith("meta.pkl")}
            self.assertEqual(metas["ko_ipa_char/meta.pkl"], "c12b16e4105d464fea0780715725c6bac958ad4b22f0a1164dcbeec71dce5267")
            raw = PIPELINE.build_plan(arguments(root, "from-raw"), MANIFEST)
            self.assertEqual([item["artifact"]["destination"] for item in raw["downloads"]],
                             ["ja.txt", "ko.txt", "zh_cn.txt"])
            self.assertEqual(raw["stages"], ["download", "prepare", "train"])
            self.assertEqual(prepared["stages"], ["download", "train"])

    def test_run_selection_and_invalid_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = arguments(root, "pretokenized", runs=["ja_original_char"])
            plan = PIPELINE.build_plan(args, MANIFEST)
            self.assertEqual(len(plan["downloads"]), 3)
            self.assertEqual(len(plan["training_commands"]), 1)
            self.assertEqual(plan["environment"]["RUN_FILTER"], "^(ja_original_char)$")
            args.runs *= 2
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                PIPELINE.build_plan(args, MANIFEST)
            args.runs = None
            args.out_root = args.data_root
            with self.assertRaisesRegex(ValueError, "separate"):
                PIPELINE.build_plan(args, MANIFEST)
            with self.assertRaisesRegex(ValueError, "only for from-raw"):
                PIPELINE.build_plan(arguments(root, "pretokenized", stage="prepare"), MANIFEST)

    def test_dry_run_has_no_download_write_or_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode in ["pretokenized", "from-raw"]:
                with mock.patch.object(PIPELINE, "download_file", side_effect=AssertionError("download")), \
                        mock.patch.object(PIPELINE.subprocess, "run", side_effect=AssertionError("execution")), \
                        contextlib.redirect_stdout(io.StringIO()):
                    PIPELINE.main([mode, "--dry-run", "--data-root", directory + "/data",
                                   "--out-root", directory + "/out", "--log-root", directory + "/logs"])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_source_lock_detects_changed_defaults(self):
        PIPELINE.check_sources(MANIFEST)
        altered = copy.deepcopy(MANIFEST)
        altered["source_sha256"]["train_args.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "train_args.py"):
            PIPELINE.check_sources(altered)

    def test_downloader_hash_failure_never_installs_or_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "train.bin"
            artifact = {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
            with mock.patch.object(PIPELINE.urllib.request, "urlopen", return_value=io.BytesIO(b"bad")):
                with self.assertRaisesRegex(ValueError, "verification"):
                    PIPELINE.download_file("https://example.invalid/data", destination, artifact)
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])
            destination.write_bytes(b"old")
            with mock.patch.object(PIPELINE.urllib.request, "urlopen", side_effect=AssertionError("network")):
                with self.assertRaisesRegex(ValueError, "Existing file differs"):
                    PIPELINE.download_file("https://example.invalid/data", destination, artifact)
            self.assertEqual(destination.read_bytes(), b"old")

    def test_downloader_verified_cache_and_new_file(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "meta.pkl"
            artifact = {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
            with mock.patch.object(PIPELINE.urllib.request, "urlopen", return_value=io.BytesIO(b"abc")):
                PIPELINE.download_file("https://example.invalid/data", destination, artifact)
            with mock.patch.object(PIPELINE.urllib.request, "urlopen", side_effect=AssertionError("network")):
                PIPELINE.download_file("https://example.invalid/data", destination, artifact)
            self.assertEqual(destination.read_bytes(), b"abc")

    def test_separate_prepare_and_train_stages_can_share_log_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare = PIPELINE.build_plan(arguments(root, "from-raw", stage="prepare"), MANIFEST)
            train = PIPELINE.build_plan(arguments(root, "from-raw", stage="train"), MANIFEST)
            with mock.patch.object(PIPELINE, "matches", return_value=True), \
                    mock.patch.object(PIPELINE.subprocess, "run") as execute:
                PIPELINE.execute_plan(prepare, MANIFEST)
                PIPELINE.execute_plan(train, MANIFEST)
            self.assertEqual(execute.call_count, 2)
            self.assertTrue((root / "from-raw/logs/pipeline_plan_prepare.json").is_file())
            self.assertTrue((root / "from-raw/logs/pipeline_plan_train.json").is_file())

    def test_actual_archived_shell_emits_recorded_argv_using_stub_only(self):
        # This executable records argv and creates placeholder report files.
        # No actual model code, conversion, or training is executed.
        with tempfile.TemporaryDirectory(prefix="cjk argv contract ") as directory:
            root = Path(directory)
            stub = root / "capture_python"
            stub.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys
if sys.argv[1] == '-c':
    if 'print(pickle.load' in sys.argv[2]:
        print(8192)
    raise SystemExit(0)
assert sys.argv[1] == 'train.py'
with open(os.environ['CAPTURE_ARGV'], 'a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
args = sys.argv[2:]
out = pathlib.Path(args[args.index('--out_dir') + 1])
metrics = out / 'per_token_metrics'
metrics.mkdir(parents=True)
(out / 'best_val_loss_and_iter.txt').write_text('1,1,3500,57344000\\n')
for name in ['per_token_metrics.csv', 'per_token_summary.csv', 'per_token_metrics.html']:
    (metrics / name).write_text('placeholder\\n')
''')
            stub.chmod(0o755)
            for mode in ["pretokenized", "from-raw"]:
                args = arguments(root, mode, stage="train")
                args.python = str(stub)
                plan = PIPELINE.build_plan(args, MANIFEST)
                for run in MANIFEST["runs"]:
                    dataset = args.data_root / run
                    dataset.mkdir(parents=True)
                    for name in ["train.bin", "val.bin", "meta.pkl"]:
                        (dataset / name).write_bytes(b"placeholder")
                capture = root / (mode + ".jsonl")
                env = dict(os.environ, **plan["environment"], CAPTURE_ARGV=str(capture))
                result = subprocess.run(["bash", str(PIPELINE.LAUNCHER), "train"], cwd=ROOT,
                                        env=env, text=True, capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                captured = [json.loads(line) for line in capture.read_text().splitlines()]
                self.assertEqual(captured, [record["argv"][1:] for record in plan["training_commands"]])

    def test_original_model_and_optimizer_defaults_still_match_saved_configs(self):
        # Argument parsing imports definitions only; never instantiate a Trainer/model.
        from train_args import parse_args
        for run in MANIFEST["runs"]:
            with self.subTest(run=run), mock.patch.object(sys, "argv", ORIGINAL_ARGV[run][1:]), \
                    contextlib.redirect_stdout(io.StringIO()):
                args, model_group, training_group, _ = parse_args()
            original = json.loads((ASSETS / "original_configs" / (run + ".json")).read_text())
            for group in [model_group, training_group]:
                for action in group._group_actions:
                    if action.dest in original:
                        self.assertEqual(getattr(args, action.dest), original[action.dest],
                                         (run, action.dest))


if __name__ == "__main__":
    unittest.main()
