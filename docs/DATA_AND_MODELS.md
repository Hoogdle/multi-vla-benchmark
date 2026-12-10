# Data, checkpoints and transport

`artifact_catalog.json` identifies paper selections, newer continuation checkpoints, valid repairs and shared foundation models. Failed pilots and superseded experimental outputs are excluded.

| Task | Data | Model groups |
| --- | --- | --- |
| FlipBoxes | Relative-EE motor data; VLM training/source images | GR00T 26480; pi0.5 26472; final VLM adapter |
| CoverObjects | Raw/converted train-validation; VLM data | Paper GR00T 73725; south-right recovery 4915; pi0.5 29489; VLM adapter |
| EasyDesk | READY/DONE motor data; spatial VLM data | Recorded and newer complete GR00T; latest per-agent pi0.5; VLM adapter |
| ChairAssembly | READY/DONE data, dense observations; VLM data | GR00T 20060; pi0.5 20050 with north-left repair; VLM adapter |
| TakingBalls | Clean final and retained source data | Paper GR00T/pi0.5 41830; newer GR00T 46013 |

Qwen2.5-VL 3B/7B foundation weights needed by retained VLMs are in `checkpoints/_shared/`. Training from scratch may additionally need official pretrained assets/tokenizers specified by the upstream model package, under their own licenses.

## Resume limitations

- CoverObjects paper GR00T files lack optimizer/scheduler state: inference or warm start only. The later recovery checkpoint is separately listed.
- Chair pi0.5 north-left's non-finite original is excluded. The valid v2 repair has no `train_state`: inference or warm start only.
- Other full-state entries retain the available trainer/optimizer/scheduler/RNG or Orbax training state. This is stored-file completeness, not a newly executed resume test.
- EasyDesk source records disclose its training/evaluation button-geometry difference.

## Download from Hugging Face

Large datasets and checkpoints are hosted on Hugging Face Hub instead of GitHub:

- **Datasets (`datasets/`)**: [Hoogdle/multi-vla-benchmark-datasets](https://huggingface.co/datasets/Hoogdle/multi-vla-benchmark-datasets)
- **Checkpoints (`checkpoints/`)**: [Hoogdle/multi-vla-benchmark-checkpoints](https://huggingface.co/Hoogdle/multi-vla-benchmark-checkpoints)
- **Shared VLM weights (`checkpoints/_shared/`)**: [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) and [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)

Use the helper script to download all artifacts (or filter by task / inference-only checkpoints) and verify them against `artifact_manifest.json`:

```bash
python -m pip install -U huggingface_hub
python tools/download_artifacts.py --verify
# Optional: download a single task or skip optimizer states for inference-only use
python tools/download_artifacts.py --task EasyDesk --skip-optimizer
```

## Integrity and exact transport

The approximately 392 GiB artifact set was independently read and checked against the original source stream at collection. Every file's SHA-256 is in `artifact_manifest.json`:

```bash
python tools/manage_artifacts.py verify --hash
```

Without `--hash`, only regular-file existence and size are checked. Large originals retain their exact bytes locally. Optional offline Git LFS chunking/restoration utilities (`large_file_parts.json`, `tools/manage_artifacts.py`) remain available if mirroring to a Git LFS remote:

```bash
git lfs pull
python tools/manage_artifacts.py restore
python tools/manage_artifacts.py verify --hash
```

Restoration refuses differing existing files, verifies every part and the concatenated original, and then renames it into place. It does not quantize tensors, change model formats, or remove optimizer state. Generated transport parts are immutable and may share storage with their local LFS objects.

The local server bundle also shares byte-identical immutable payloads between checkpoints, datasets, caches and historical archives using read-only hardlinks. Large zero-filled extents may be sparse; they still read as the original zero bytes. The artifact hashes, tensor precision and optimizer contents remain unchanged. Write new training results to a fresh output directory instead of overwriting retained inputs.

## Generate publication copies only when needed

The compact local bundle retains complete originals and `large_file_parts.json`, while removing reproducible transport chunks and their indexed LFS cache objects. Local inference and training use the originals. Before staging or pushing the full data/model release, regenerate the transport representation:

```bash
bash scripts/prepare_github_artifacts.sh
python tools/manage_artifacts.py check-transport
```

After uploading, or while keeping a local working bundle, reclaim that transport space:

```bash
python tools/manage_artifacts.py compact-lfs          # inspect the plan
python tools/manage_artifacts.py compact-lfs --apply  # verify originals, then remove copies
```

Compaction preserves all original datasets/checkpoints and unindexed LFS objects. It aborts before deleting transport files if a required original is missing or has a different SHA-256. The same originals regenerate the exact indexed chunks when needed. `restore` accepts intact originals even while transport is compacted.

Upload parts require additional disk space. GitHub account storage/bandwidth and file limits still apply: [LFS documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage), [billing](https://docs.github.com/en/billing/concepts/product-billing/git-lfs). The preparation tools never publish or initiate paid remote uploads.
