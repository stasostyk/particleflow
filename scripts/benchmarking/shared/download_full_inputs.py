#!/usr/bin/env python3
"""Download the ColliderML benchmark models and the first few thousand test events of their datasets.

    scripts/benchmarking/shared/download_full_inputs.py DEST [--num-events 8192]

DEST is required and differs per cluster (project or scratch storage). About 10 GB in total (8192 events):

    DEST/colliderml/<run>/                 best.pth, model_kwargs.pkl and configs of each model
    DEST/colliderml_ttbar_full/1/1.0.0/    test events of track_cluster and track_calohit
                                           (each event stores tracks, clusters and hits)
    DEST/colliderml_ttbar_nopu_pf/1/1.5.0/ test events of pf_cluster, with valid truth phi

The TFDS metadata still describes the complete datasets, so read only the downloaded
events: --data-dir DEST --dataset colliderml_ttbar_full/1:1.0.0 --split "test[:8192]".

Standard library only (Python >= 3.8), except that pf_cluster needs PyYAML: run it with any python3 on a node with internet access.
Files are verified by size and, for large files, SHA-256. Repeating the command resumes it,
and a larger --num-events only adds the missing shards.
"""
import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HUB = "https://huggingface.co"
REPO = "jpata/particleflow"
# Pinned revisions, the same as tuning/cineca/download_full_inputs.sh.
MODEL_REVISION = "5a5fb48e334ca9878d49a3c59356cedc4f5b5efd"
DATA_REVISION = "2990c37a645f0f8442eafeb4470eac12940861bb"
DATA_SOURCE = "tensorflow_datasets/colliderml"
FULL_FILES = {name: name for name in
              ("checkpoints/best.pth", "model_kwargs.pkl", "hyperparameters.json", "train-config.yaml")}
FULL, CLUSTERS = ("colliderml_ttbar_full", "1.0.0"), ("colliderml_ttbar_nopu_pf", "1.5.0")
# name: (folder on the hub, model run, {local file: file on the hub}, (dataset, version))
MODELS = {
    "track_cluster": ("colliderml/full/tfds-1.0.0",
                      "colliderml_track_cluster_attention_seed12345_20261202_080056_478292", FULL_FILES, FULL),
    "track_calohit": ("colliderml/full/tfds-1.0.0",
                      "colliderml_track_calohit_attention_seed12345_20261206_110139_717711", FULL_FILES, FULL),
    # Release v3.3.0. Its dataset has valid truth phi, so it can be compared with the generator jets.
    # The release has only the last checkpoint; model_kwargs.pkl is made from its inference-config.yaml.
    "pf_cluster": ("colliderml/clusters/v3.3.0", "colliderml_pf_attention_seed12345_20261121_212711_115931",
                   {"checkpoints/best.pth": "checkpoints/checkpoint-100000.pth",
                    "inference-config.yaml": "inference-config.yaml"}, CLUSTERS),
}
METADATA_FILES = ("dataset_info.json", "features.json", "metadata.json")
CHUNK = 4 * 1024 * 1024
ATTEMPTS = 5


def list_files(kind, revision, folder):
    """{path: (size, sha256 or None)} of every file below folder at a pinned revision."""
    url = f"{HUB}/api/{kind}/{REPO}/tree/{revision}/{urllib.parse.quote(folder)}?recursive=true"
    files = {}
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            entries = json.load(response)
            link = response.headers.get("Link", "")
        for entry in entries:
            if entry["type"] == "file":
                files[entry["path"]] = (entry["size"], entry.get("lfs", {}).get("oid"))
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return files


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, target, size, checksum):
    """Download to <target>.part (resuming), verify, then rename: target is always complete."""
    if target.is_file() and target.stat().st_size == size:
        print(f"  present     {target.name}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(1, ATTEMPTS + 1):
        try:
            done = part.stat().st_size if part.exists() else 0
            if done > size:
                part.unlink()
                done = 0
            if done < size:
                request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
                with urllib.request.urlopen(request, timeout=60) as response:
                    resumed = response.status == 206
                    with open(part, "ab" if resumed else "wb") as stream:
                        for block in iter(lambda: response.read(CHUNK), b""):
                            stream.write(block)
            if part.stat().st_size != size:
                raise OSError(f"got {part.stat().st_size} of {size} bytes")
            if checksum and sha256(part) != checksum:
                part.unlink()
                raise OSError("SHA-256 mismatch")
            os.replace(part, target)
            print(f"  downloaded  {target.name} ({size / 1e6:.1f} MB)", flush=True)
            return
        except (OSError, urllib.error.URLError) as error:
            if attempt == ATTEMPTS:
                raise SystemExit(f"ERROR: {url}: {error}")
            print(f"  retry {attempt}: {target.name}: {error}", flush=True)
            time.sleep(5 * attempt)


def shards_for(dataset, info, num_events):
    """Names of the first test shards that contain num_events events."""
    split = next(s for s in info["splits"] if s["name"] == "test")
    lengths = [int(n) for n in split["shardLengths"]]
    if num_events > sum(lengths):
        raise SystemExit(f"ERROR: the test split has only {sum(lengths)} events")
    count = total = 0
    while total < num_events:
        total += lengths[count]
        count += 1
    names = [f"{dataset}-test.array_record-{i:05d}-of-{len(lengths):05d}" for i in range(count)]
    return names, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dest", type=Path, metavar="DEST", help="Download directory (required, no default)")
    parser.add_argument("--num-events", type=int, default=8192,
                        help="Test events to download, rounded up to whole shards (default: %(default)s)")
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=tuple(MODELS))
    args = parser.parse_args()
    if args.num_events < 1:
        parser.error("--num-events must be positive")
    dest = args.dest.expanduser().resolve()

    datasets = {}
    for model in args.models:
        source, run, wanted, dataset = MODELS[model]
        folder = dest / "colliderml" / run
        print(f"{model}: {folder}", flush=True)
        files = list_files("models", MODEL_REVISION, f"{source}/{run}")
        for name, remote in wanted.items():
            path = f"{source}/{run}/{remote}"
            fetch(f"{HUB}/{REPO}/resolve/{MODEL_REVISION}/{path}", folder / name, *files[path])
        if "model_kwargs.pkl" not in wanted:
            import yaml  # PyYAML; only this model needs it
            config = yaml.safe_load((folder / "inference-config.yaml").read_text())
            (folder / "model_kwargs.pkl").write_bytes(pickle.dumps(config))
        datasets[dataset] = None

    for name, version in datasets:
        folder = dest / name / "1" / version
        source = f"{DATA_SOURCE}/{name}/1/{version}"
        print(f"dataset: {folder}", flush=True)
        files = list_files("datasets", DATA_REVISION, source)

        def fetch_data(file):
            path = f"{source}/{file}"
            fetch(f"{HUB}/datasets/{REPO}/resolve/{DATA_REVISION}/{path}", folder / file, *files[path])
        for file in METADATA_FILES:
            fetch_data(file)
        shards, total = shards_for(name, json.loads((folder / "dataset_info.json").read_text()), args.num_events)
        for file in shards:
            fetch_data(file)
        print(f'Done: {len(shards)} shards, {total} events. Read them with --data-dir {dest} '
              f'--dataset {name}/1:{version} --split "test[:{args.num_events}]"')


if __name__ == "__main__":
    sys.exit(main())
