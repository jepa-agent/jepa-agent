"""Build frame caches and feature caches beside a dataset's splits.

``frames``: decode each split's video once into ``<split>/.frames/``
(:mod:`jepa_agent.data.frame_cache`); train with ``+dataset.frame_cache=true``. It runs on
CPU, so build it where you train rather than download it::

    python scripts/build_cache.py frames $DATASET_DIR/point_maze/train $DATASET_DIR/point_maze/val

``features``: encode every frame of the dataset's splits once with the frozen backbone of
``model.encoder`` into ``<split>/.frozen_features/<name>/`` (:mod:`jepa_agent.data.feature_cache`),
under the run's mixed precision; train with ``+dataset.frozen_features=<name>``. The overrides
compose the training config as a run would, so the cache matches the run's backbone and
frame transform. One cache serves every encoder on the same backbone (``dino`` and
``dino_channel`` share DINOv2 patch tokens)::

    python scripts/build_cache.py features --name dinov2_vits14_patch \\
        dataset=point_maze model/encoder=dino dataset.data_path=$DATASET_DIR/point_maze

``--skip-existing`` leaves alone caches that still pass the checks a run makes (episodes,
video, backbone, transform) and hold every data file whole, and rebuilds the others, so a
preempted job can rerun the same command; a cache is built in a private temporary directory
and renamed into place only when complete, and a build killed while swapping caches is put
right by the next one.
"""

import argparse
import logging
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import hydra
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from jepa_agent.data.feature_cache import (
    FeatureCache,
    cache_identity,
    check_feature_meta,
    feature_cache_dir,
    write_feature_cache,
)
from jepa_agent.data.frame_cache import FrameCache, frame_cache_dir, write_frame_cache
from jepa_agent.data.lerobot import LeRobotV3Reader

log = logging.getLogger("build_cache")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _size_gb(root: Path) -> float:
    return sum(f.stat().st_size for f in root.iterdir()) / 1e9


def _still_valid(where: Path, check: Callable[[], object]) -> bool:
    """Whether the cache at ``where`` passes ``check`` (the checks a run makes when it opens
    it); a cache that exists but fails them is logged, to be rebuilt."""
    try:
        check()
    except FileNotFoundError:
        return False
    except ValueError as err:
        log.info("%s fails its checks, rebuilding: %s", where, err)
        return False
    return True


def build_frames(args: argparse.Namespace) -> None:
    for split in args.splits:
        reader = LeRobotV3Reader(split)
        root = frame_cache_dir(split)
        fingerprint = reader.episode_fingerprint()

        def check(split=split, reader=reader, fingerprint=fingerprint) -> None:
            FrameCache.open(split, reader.episode_lengths, fingerprint).verify()

        if args.skip_existing and _still_valid(root, check):
            log.info("%s: cached already, skipped", split)
            continue
        start = time.time()
        overwrite = args.overwrite or args.skip_existing  # a stale cache is rebuilt
        root = write_frame_cache(reader, overwrite=overwrite)
        log.info(
            "%s: %d episodes, %d frames, %.1f GB in %.0f s",
            split,
            reader.num_episodes,
            sum(reader.episode_lengths),
            _size_gb(root),
            time.time() - start,
        )


def build_features(args: argparse.Namespace) -> None:
    with initialize_config_module("jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="base/train", overrides=args.overrides)
    precision = cfg.training.get("mixed_precision", "no") or "no"
    autocast = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = hydra.utils.instantiate(cfg.model.encoder).requires_grad_(False)
    identity = cache_identity(encoder)
    transform = cfg.dataset.get("transform")
    meta = {
        "transform": None if transform is None else OmegaConf.to_container(transform, resolve=True),
        # the overrides that name the configuration, not where the data sits on this machine
        "overrides": [o for o in args.overrides if "/" not in o.partition("=")[2]],
        "git_commit": _git_commit(),
    }
    # the dataset as a run builds it, with every episode of each split (frames from a frame
    # cache when dataset.frame_cache is set): the cache holds the frames it serves. Caches
    # attach to the chosen splits only, so one split builds before the other has caches.
    _slices, trajs = hydra.utils.call(
        cfg.dataset,
        num_hist=0,
        num_pred=1,
        frameskip=1,
        n_rollout=None,
        frame_cache=False,
        frozen_features=None,
    )
    for split, dset in trajs.items():
        if args.splits and split not in args.splits:
            continue
        if cfg.dataset.get("frame_cache", False):
            dset.attach_caches(frame_cache=True, frozen_features=None)
        for reader in dset.readers:
            out = feature_cache_dir(reader.root, args.name)
            fingerprint = reader.episode_fingerprint()

            def check(reader=reader, fingerprint=fingerprint) -> None:
                cache = FeatureCache.open(reader.root, args.name, reader.valid_counts, fingerprint)
                check_feature_meta(cache.meta, identity=identity, transform=meta["transform"])
                cache.verify()  # every data file there and whole

            if args.skip_existing and _still_valid(out, check):
                log.info("%s: %s exists, skipped", reader.root, args.name)
                continue
            start = time.time()
            log.info("%s: %d frames -> %s", reader.root, sum(reader.valid_counts), out)
            write_feature_cache(
                dset,
                reader,
                encoder,
                out,
                meta=meta,
                device=device,
                autocast_dtype=autocast,
                batch_frames=args.batch_frames,
                num_workers=args.num_workers,
                shard_bytes=args.shard_gb * 1e9,
                overwrite=args.overwrite or args.skip_existing,  # a stale cache is rebuilt
                progress=log.info,
            )
            log.info("%s: %.1f GB in %.0f s", out, _size_gb(out), time.time() - start)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="kind", required=True)
    frames = sub.add_parser("frames", help="decode split videos into frame caches")
    frames.add_argument("splits", nargs="+", type=Path, help="split directories to cache")
    features = sub.add_parser("features", help="encode a dataset's frames into feature caches")
    features.add_argument(
        "--name", required=True, help="the cache's name, +dataset.frozen_features=<name>"
    )
    features.add_argument(
        "--split",
        dest="splits",
        action="append",
        choices=["train", "valid"],
        help="build only this split; repeatable (default: both)",
    )
    features.add_argument("--batch-frames", type=int, default=256)
    features.add_argument("--num-workers", type=int, default=8, help="video-decoding workers")
    features.add_argument("--shard-gb", type=float, default=4.0, help="size of one tokens file")
    features.add_argument("overrides", nargs="*", help="Hydra overrides, as for training")
    for p in (frames, features):
        p.add_argument("--skip-existing", action="store_true", help="leave finished caches")
        p.add_argument("--overwrite", action="store_true", help="rebuild existing caches")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    {"frames": build_frames, "features": build_features}[args.kind](args)


if __name__ == "__main__":
    main()
