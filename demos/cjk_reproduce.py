#!/usr/bin/env python3
"""Download pinned original CJK inputs and invoke the archived experiment commands."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "reproducibility/cjk_20260820"
MANIFEST = ASSETS / "sources.json"
LAUNCHER = ROOT / "demos/cjk_original_20260820.sh"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_sources(manifest, root=ROOT):
    changed = [name for name, expected in manifest["source_sha256"].items()
               if not (root / name).is_file() or sha256_file(root / name) != expected]
    if changed:
        raise ValueError("Locked source files differ; restore this branch's versions: "
                         + ", ".join(changed))


def artifact_url(repository, artifact):
    revision = repository["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Downloads require an immutable 40-character HF revision")
    path = urllib.parse.quote(artifact["path"], safe="/")
    return (f"https://huggingface.co/datasets/{repository['repo_id']}"
            f"/resolve/{revision}/{path}")


def matches(path, artifact):
    return (path.is_file() and path.stat().st_size == artifact["bytes"]
            and sha256_file(path) == artifact["sha256"])


def download_file(url, destination, artifact):
    if destination.exists():
        if matches(destination, artifact):
            print("Verified cached file: " + str(destination), flush=True)
            return
        raise ValueError("Existing file differs from the original: " + str(destination)
                         + "; use a fresh data/download directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".download-{os.getpid()}")
    created = False
    try:
        with temporary.open("xb") as output:
            created = True
            request = urllib.request.Request(url, headers={"User-Agent": "cjk-reproduction/1"})
            with urllib.request.urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, output, length=1024 * 1024)
        if not matches(temporary, artifact):
            raise ValueError("Downloaded file failed size/SHA-256 verification: " + url)
        # Avoid replacing an independently created file in another process.
        os.link(temporary, destination)
        print("Downloaded and verified: " + str(destination), flush=True)
    finally:
        if created:
            temporary.unlink(missing_ok=True)


def build_plan(args, manifest):
    stages = ["download", "train"] if args.mode == "pretokenized" else ["download", "prepare", "train"]
    if args.stage != "all":
        if args.stage not in stages:
            raise ValueError("pretokenized has download/train stages; prepare is only for from-raw")
        stages = [args.stage]
    selected = args.runs or manifest["runs"]
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate run names are not allowed")
    data_root = args.data_root.expanduser().resolve()
    out_root = args.out_root.expanduser().resolve()
    log_root = args.log_root.expanduser().resolve()
    raw_root = args.download_root.expanduser().resolve()
    for label, path in [("output", out_root), ("log", log_root)]:
        if path == data_root or path in data_root.parents or data_root in path.parents:
            raise ValueError(f"The {label} directory must be separate from the data directory")
    if out_root == log_root or out_root in log_root.parents or log_root in out_root.parents:
        raise ValueError("Output and log directories must be separate")
    interpreter = shutil.which(args.python) or str(Path(args.python).expanduser().resolve())
    environment = dict(manifest["fixed_environment"],
                       PYTHON_BIN=interpreter,
                       CJK_DATA_ROOT=str(data_root), CJK_OUT_ROOT=str(out_root),
                       CJK_LOG_ROOT=str(log_root),
                       RUN_FILTER="^(" + "|".join(re.escape(run) for run in selected) + ")$")
    for language, variable in [("ja", "JA_TEXT"), ("ko", "KO_TEXT"), ("zh_cn", "ZH_CN_TEXT")]:
        environment[variable] = str(raw_root / (language + ".txt"))
    kind = "prepared" if args.mode == "pretokenized" else "raw"
    repository = manifest["repositories"][kind]
    artifacts = manifest["prepared_files"] if kind == "prepared" else manifest["raw_files"]
    base = data_root if kind == "prepared" else raw_root
    downloads = [{"url": artifact_url(repository, item),
                  "destination": str(base / item["destination"]), "artifact": item}
                 for item in artifacts
                 if kind == "raw" or item["destination"].split("/")[0] in selected]
    records = json.loads((ASSETS / "original_training_argv.json").read_text())
    training_commands = []
    for run in manifest["runs"]:
        if run not in selected:
            continue
        argv = list(records[run])
        argv[0] = environment["PYTHON_BIN"]
        dataset = data_root / run
        try:
            dataset_argument = str(dataset.relative_to(ROOT / "data"))
        except ValueError:
            dataset_argument = str(dataset)
        for option, value in {
            "--dataset": dataset_argument, "--out_dir": str(out_root / run),
            "--tensorboard_log_dir": str(log_root / "tensorboard"),
            "--csv_dir": str(log_root / "csv"),
            "--per_token_metrics_dir": str(out_root / run / "per_token_metrics"),
        }.items():
            argv[argv.index(option) + 1] = value
        training_commands.append({"run": run, "argv": argv})
    return {"mode": args.mode, "stages": stages, "runs": selected,
            "repository": repository, "environment": environment,
            "downloads": downloads, "training_commands": training_commands}


def print_plan(plan):
    print("Route: " + plan["mode"])
    print("Stages: " + ", ".join(plan["stages"]))
    print("Pinned HF source: " + plan["repository"]["repo_id"] + "@" + plan["repository"]["revision"])
    if "download" in plan["stages"]:
        for item in plan["downloads"]:
            print("Download: " + item["url"] + " -> " + item["destination"])
    env_display = " ".join(key + "=" + shlex.quote(value)
                           for key, value in sorted(plan["environment"].items()))
    for stage in ["prepare", "train"]:
        if stage in plan["stages"]:
            print("Archived launcher: " + env_display + " " + shlex.join(["bash", str(LAUNCHER), stage]))
    if "train" in plan["stages"]:
        for record in plan["training_commands"]:
            print("Training argv: " + shlex.join(record["argv"]))


def execute_plan(plan, manifest):
    if "prepare" in plan["stages"] or "train" in plan["stages"]:
        check_sources(manifest)
        if not Path(plan["environment"]["PYTHON_BIN"]).is_file():
            raise ValueError("Python executable does not exist")
    if "train" in plan["stages"]:
        # Never pass an old experiment directory to a scratch-training command.
        for record in plan["training_commands"]:
            directory = Path(record["argv"][record["argv"].index("--out_dir") + 1])
            if directory.exists() and any(directory.iterdir()):
                raise ValueError("Run output is nonempty; choose a fresh --out-root: " + str(directory))
    if "download" in plan["stages"]:
        for item in plan["downloads"]:
            download_file(item["url"], Path(item["destination"]), item["artifact"])
    if plan["mode"] == "from-raw" and "prepare" in plan["stages"]:
        for item in plan["downloads"]:
            if not matches(Path(item["destination"]), item["artifact"]):
                raise ValueError("Original raw input is missing/different: " + item["destination"])
    if plan["mode"] == "pretokenized" and "train" in plan["stages"]:
        for item in plan["downloads"]:
            if not matches(Path(item["destination"]), item["artifact"]):
                raise ValueError("Original prepared file is missing/different: " + item["destination"])
    if "prepare" not in plan["stages"] and "train" not in plan["stages"]:
        return
    log_root = Path(plan["environment"]["CJK_LOG_ROOT"])
    log_root.mkdir(parents=True, exist_ok=True)
    plan_name = "pipeline_plan_" + "_".join(plan["stages"]) + ".json"
    with (log_root / plan_name).open("x") as stream:
        json.dump(plan, stream, indent=2)
    environment = dict(os.environ, **plan["environment"])
    for stage in ["prepare", "train"]:
        if stage not in plan["stages"]:
            continue
        log_file = log_root / (stage + ".log")
        print("Stage log: " + str(log_file), flush=True)
        with log_file.open("x") as stream:
            subprocess.run(["bash", str(LAUNCHER), stage], cwd=ROOT, env=environment,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)


def main(argv=None):
    manifest = json.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pretokenized", "from-raw"])
    parser.add_argument("--stage", choices=["all", "download", "prepare", "train"], default="all")
    parser.add_argument("--runs", nargs="+", choices=manifest["runs"])
    parser.add_argument("--python", default=sys.executable, help="Python interpreter used by the original launcher")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--log-root", type=Path)
    parser.add_argument("--download-root", type=Path, default=ROOT / "data/cjk_reproduction_20260820/raw_inputs")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan; no downloads, file writes, conversion, or training")
    args = parser.parse_args(argv)
    args.data_root = args.data_root or ROOT / "data/cjk_reproduction_20260820" / args.mode
    args.out_root = args.out_root or ROOT / "out/cjk_reproduction_20260820" / args.mode
    args.log_root = args.log_root or ROOT / "logs/cjk_reproduction_20260820" / args.mode
    try:
        plan = build_plan(args, manifest)
        print_plan(plan)
        if args.dry_run:
            check_sources(manifest)
            print("Static source check passed; no pipeline steps executed.")
        else:
            execute_plan(plan, manifest)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
