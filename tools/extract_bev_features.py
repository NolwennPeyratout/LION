"""Export LION BEV features (nuScenes train/val) in the format expected by DrivePI.

The script runs the LION detector in evaluation mode up to (and including) the
2D BEV backbone and stops before the detection head. For every nuScenes sample
it writes ``<sample_token>.npz`` holding a single ``data`` array of shape
``(1, C, H, W)`` (read by DrivePI as ``np.load(path)['data'][0]``), plus a
``manifest.jsonl`` index with per-sample metadata.

Exported tensor (``batch_dict['spatial_features_2d']``) for
``lion_mamba_nusc_8x_1f_1x_one_stride_128dim.yaml``:

    voxel grid       [360, 360]  (108 m / 0.3 m)
    BaseBEVResBackbone (strides 1/2/4 + upsampling to stride 2)
    -> [B, 384, 180, 180]       (3 x 128 channels, 0.6 m per cell)

which matches the (384, 180, 180) layout hard-coded in DrivePI
(``emova/model/occ_head.py``). Axis order is [C, H=y, W=x], i.e. the tensor
fed to TransFusionHead *before* its [y, x] -> [x, y] permutation.

Usage (from the LION ``tools`` folder or the repo root):

    python tools/extract_bev_features.py \
        --cfg_file tools/cfgs/lion_models/lion_mamba_nusc_8x_1f_1x_one_stride_128dim.yaml \
        --ckpt ckpts/checkpoint_epoch_36_nus_mamba.pth \
        --data_path /home/renault/repo/dataset/nuscenes \
        --train_output_dir /home/renault/repo/dataset/nuscenes/lion_bev_feats_train \
        --val_output_dir /home/renault/repo/dataset/nuscenes/lion_bev_feats_val
"""
import _init_path  # noqa: F401  (adds the LION root to sys.path)
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

SCHEMA = "lion_bev_feature_npz_v1"
# Modules of the detector whose weights must be present in the checkpoint.
REQUIRED_WEIGHT_PREFIXES = ("vfe.", "backbone_3d.", "backbone_2d.")
# Fixed seed: test-time shuffling of points and the random choice of sweeps
# depend on numpy's RNG, so it is seeded for reproducible features.
SEED = 1024


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export LION BEV features for nuScenes train/val (DrivePI format)."
    )
    parser.add_argument("--cfg_file", type=str, required=True, help="LION model config (.yaml)")
    parser.add_argument("--ckpt", type=str, required=True, help="Trained LION checkpoint (.pth)")
    parser.add_argument("--data_path", type=str, default=None,
                        help="nuScenes root; overrides DATA_CONFIG.DATA_PATH")
    parser.add_argument("--train_output_dir", type=str, default=None,
                        help="Output folder for train features (skipped if omitted)")
    parser.add_argument("--val_output_dir", type=str, default=None,
                        help="Output folder for val features (skipped if omitted)")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16",
                        help="Saved feature dtype; float16 halves the disk usage")
    parser.add_argument("--no_compress", action="store_true",
                        help="Use np.savez instead of np.savez_compressed (faster, larger files)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing features and manifests")
    parser.add_argument("--expected_shape", type=int, nargs=3, default=(384, 180, 180),
                        metavar=("C", "H", "W"),
                        help="Expected per-sample feature shape; DrivePI hard-codes 384x180x180")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Only export the first N samples of each split (smoke test)")
    parser.add_argument("--set", dest="set_cfgs", default=None, nargs=argparse.REMAINDER,
                        help="Extra config keys, same syntax as tools/test.py")
    args = parser.parse_args()

    if args.train_output_dir is None and args.val_output_dir is None:
        parser.error("Provide at least one of --train_output_dir / --val_output_dir.")
    if args.batch_size < 1:
        parser.error("--batch_size must be >= 1.")
    if args.workers < 0:
        parser.error("--workers must be >= 0.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max_samples must be >= 1.")
    return args


def load_config(args):
    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)
    if args.data_path is not None:
        cfg.DATA_CONFIG.DATA_PATH = args.data_path

    data_path = Path(cfg.DATA_CONFIG.DATA_PATH)
    if not data_path.is_dir():
        raise FileNotFoundError(
            f"nuScenes root {data_path} does not exist; pass --data_path."
        )
    if cfg.DATA_CONFIG.DATASET != "NuScenesDataset":
        raise ValueError(f"Expected NuScenesDataset, got {cfg.DATA_CONFIG.DATASET}.")
    if cfg.MODEL.get("BACKBONE_2D", None) is None:
        raise ValueError("The config has no BACKBONE_2D; there is no BEV map to export.")
    return cfg


def make_split_loader(split, args, logger):
    """Build an ordered, non-augmented loader for ``split`` ('train' or 'val').

    The dataset is always built with training=False (no augmentation, no GT
    sampling, sequential order); the split is selected by pointing the 'test'
    info files at the requested split.
    """
    dataset_cfg = copy.deepcopy(cfg.DATA_CONFIG)
    info_key = "train" if split == "train" else "test"
    dataset_cfg.INFO_PATH["test"] = list(cfg.DATA_CONFIG.INFO_PATH[info_key])
    dataset_cfg.DATA_SPLIT["test"] = split

    root = Path(dataset_cfg.DATA_PATH)
    missing = [p for p in dataset_cfg.INFO_PATH["test"] if not (root / p).exists()]
    if missing:
        raise FileNotFoundError(f"Missing nuScenes info file(s) in {root}: {missing}")

    dataset, loader, _ = build_dataloader(
        dataset_cfg=dataset_cfg,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=False,
        workers=args.workers,
        seed=SEED,
        logger=logger,
        training=False,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"Empty dataset for split '{split}'.")
    return dataset, loader


def load_checkpoint_checked(model, ckpt_path, logger):
    """Load weights and fail if any encoder weight was not restored.

    ``load_params_from_file`` uses a non-strict load that silently skips keys
    with a wrong name/shape, which would export features from a randomly
    initialised encoder. The detection head is not needed, so it is not checked.
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model.load_params_from_file(filename=ckpt_path, logger=logger, to_cpu=False)

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    disk_state = checkpoint["model_state"]
    problems = []
    for name, tensor in model.state_dict().items():
        if not name.startswith(REQUIRED_WEIGHT_PREFIXES):
            continue
        if name not in disk_state:
            problems.append(f"missing in checkpoint: {name}")
        # Same-shape check is not enough for spconv kernels that are transposed
        # on load, so compare element counts instead.
        elif disk_state[name].numel() != tensor.numel():
            problems.append(
                f"size mismatch: {name} ckpt={tuple(disk_state[name].shape)} "
                f"model={tuple(tensor.shape)}"
            )
    if problems:
        raise RuntimeError(
            "Checkpoint does not match the encoder defined by the config "
            f"({len(problems)} problems), e.g.:\n  " + "\n  ".join(problems[:10])
        )
    logger.info("Checkpoint check passed for prefixes %s", REQUIRED_WEIGHT_PREFIXES)


@torch.no_grad()
def extract_bev_features(model, batch_dict):
    """Run the detector up to the 2D BEV backbone and return [B, C, H, W]."""
    for module in model.module_list:
        batch_dict = module(batch_dict)
        if module is model.backbone_2d:
            break
    else:
        raise RuntimeError("backbone_2d was not found in model.module_list.")
    features = batch_dict.get("spatial_features_2d")
    if not isinstance(features, torch.Tensor) or features.ndim != 4:
        raise RuntimeError(
            "Expected spatial_features_2d with shape (B, C, H, W), got "
            f"{type(features).__name__} {getattr(features, 'shape', None)}."
        )
    return features


def save_npz(path, feature, compress):
    """Save as DrivePI expects: np.load(path)['data'] has shape (1, C, H, W)."""
    tmp_path = path.with_name(path.name + ".tmp")
    save = np.savez if not compress else np.savez_compressed
    # Write through a file object so numpy does not append '.npz' to the
    # temporary name, then rename so an interrupted run never leaves a
    # truncated .npz behind.
    with tmp_path.open("wb") as file:
        save(file, data=feature[None])
    os.replace(tmp_path, path)


def prepare_output_dir(output_dir, overwrite):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    existing = next(output_dir.glob("*.npz"), None)
    if not overwrite and (manifest_path.exists() or existing is not None):
        raise FileExistsError(
            f"{output_dir} already contains features/manifest; pass --overwrite to replace them."
        )
    return output_dir, manifest_path


def export_split(model, split, dataset, loader, output_dir, args, logger):
    output_dir, manifest_path = prepare_output_dir(output_dir, args.overwrite)
    save_dtype = np.float16 if args.dtype == "float16" else np.float32
    expected_shape = tuple(args.expected_shape)

    x_min, y_min, _, x_max, y_max, _ = [float(v) for v in cfg.DATA_CONFIG.POINT_CLOUD_RANGE]
    total = len(dataset) if args.max_samples is None else min(args.max_samples, len(dataset))
    seen_tokens = set()
    num_saved = 0

    logger.info("Exporting split '%s': %d samples -> %s", split, total, output_dir)
    progress = tqdm(total=total, desc=f"extract[{split}]", dynamic_ncols=True)
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for batch_dict in loader:
            if num_saved >= total:
                break
            # Tokens must be read before the batch dict is moved to the GPU.
            tokens = [meta["token"] for meta in batch_dict["metadata"]]
            frame_ids = [str(frame_id) for frame_id in batch_dict["frame_id"]]

            load_data_to_gpu(batch_dict)
            features = extract_bev_features(model, batch_dict)

            if features.shape[0] != len(tokens):
                raise RuntimeError(
                    f"Batch mismatch: {features.shape[0]} feature maps for {len(tokens)} samples."
                )
            if tuple(features.shape[1:]) != expected_shape:
                raise RuntimeError(
                    f"Unexpected feature shape {tuple(features.shape[1:])}, expected "
                    f"{expected_shape}. Use --expected_shape if this is intended, but "
                    "DrivePI hard-codes (384, 180, 180)."
                )
            features = features.detach().float().cpu().numpy()
            if not np.isfinite(features).all():
                raise RuntimeError(f"Non-finite BEV features in batch with tokens {tokens}.")

            for index, token in enumerate(tokens):
                if num_saved >= total:
                    break
                if token in seen_tokens:
                    raise RuntimeError(f"Duplicate sample token {token} in split '{split}'.")
                seen_tokens.add(token)

                feature = features[index].astype(save_dtype)
                # float16 overflow turns large activations into inf.
                if not np.isfinite(feature).all():
                    raise RuntimeError(
                        f"Feature of {token} overflows {args.dtype}; use --dtype float32."
                    )
                file_name = f"{token}.npz"
                save_npz(output_dir / file_name, np.ascontiguousarray(feature), not args.no_compress)

                height, width = feature.shape[-2:]
                manifest.write(json.dumps({
                    "schema": SCHEMA,
                    "split": split,
                    "sample_token": token,
                    "frame_id": frame_ids[index],
                    "file": file_name,
                    "npz_key": "data",
                    "layout": "1,C,H,W",
                    "shape": [1, *feature.shape],
                    "dtype": args.dtype,
                    # Sweeps are aggregated into the key-frame LiDAR frame.
                    "coordinate_frame": "current_lidar",
                    "axes": "H=y, W=x",
                    "bev_xy_bounds_m": [[x_min, x_max], [y_min, y_max]],
                    "meters_per_cell_xy": [(x_max - x_min) / width, (y_max - y_min) / height],
                }) + "\n")
                num_saved += 1
                progress.update(1)
            manifest.flush()
    progress.close()

    if num_saved != total:
        raise RuntimeError(f"Exported {num_saved} samples, expected {total}.")
    saved_files = sum(1 for _ in output_dir.glob("*.npz"))
    if saved_files != num_saved:
        raise RuntimeError(
            f"{output_dir} holds {saved_files} .npz files but {num_saved} were exported; "
            "stale files from a previous run may remain."
        )
    logger.info("Split '%s' done: %d features in %s", split, num_saved, output_dir)


def verify_reload(output_dir, expected_shape, dtype, logger):
    """Reload one exported file the way DrivePI does to catch format errors."""
    sample = next(Path(output_dir).glob("*.npz"), None)
    if sample is None:
        raise RuntimeError(f"No .npz file found in {output_dir}.")
    with np.load(sample) as archive:
        data = archive["data"]
    if data.shape != (1, *expected_shape) or str(data.dtype) != dtype:
        raise RuntimeError(f"Reload check failed for {sample}: {data.shape} {data.dtype}")
    logger.info("Reload check OK: %s -> %s %s", sample.name, data.shape, data.dtype)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("LION feature extraction requires a CUDA GPU.")
    if args.gpu_id >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {args.gpu_id} is not available.")
    torch.cuda.set_device(args.gpu_id)

    logger = common_utils.create_logger()
    common_utils.set_random_seed(SEED)
    load_config(args)
    cfg.LOCAL_RANK = 0

    splits = []
    if args.train_output_dir is not None:
        splits.append(("train", args.train_output_dir))
    if args.val_output_dir is not None:
        splits.append(("val", args.val_output_dir))
    # Fail fast on output folders before spending time on model/data loading.
    for _, output_dir in splits:
        prepare_output_dir(output_dir, args.overwrite)

    loaders = {split: make_split_loader(split, args, logger) for split, _ in splits}
    first_dataset = next(iter(loaders.values()))[0]
    model = build_network(
        model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=first_dataset
    )
    if getattr(model, "backbone_2d", None) is None:
        raise RuntimeError("The model has no backbone_2d module.")
    load_checkpoint_checked(model, args.ckpt, logger)
    model.cuda()
    model.eval()

    for split, output_dir in splits:
        dataset, loader = loaders[split]
        export_split(model, split, dataset, loader, output_dir, args, logger)
        verify_reload(output_dir, tuple(args.expected_shape), args.dtype, logger)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
