"""Evaluate a LION detector checkpoint using precomputed BEV features.

The detector is built and its full checkpoint loaded as in ``test.py``. During
inference, the exported ``spatial_features_2d`` is loaded by nuScenes sample
token and all modules after ``backbone_2d`` (including the detection head) run
normally.

Example:
    python tools/test_precomputed_bev.py \
        --cfg_file tools/cfgs/lion_models/lion_mamba_nusc_8x_1f_1x_one_stride_128dim.yaml \
        --ckpt ckpts/checkpoint_epoch_36_nus_mamba.pth \
        --bev_feature_dir /home/renault/repo/dataset/nuscenes/lion_bev_feats_val \
        --data_path /home/renault/repo/dataset/nuscenes
"""
import _init_path  # noqa: F401
import argparse
import datetime
import re
from pathlib import Path

import numpy as np
import torch

from eval_utils import eval_utils
from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network
from pcdet.utils import common_utils


def parse_config():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cfg_file', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--bev_feature_dir', type=str, required=True,
                        help='Directory containing <sample_token>.npz files from extract_bev_features.py')
    parser.add_argument('--data_path', type=str, default=None, help='Override DATA_CONFIG.DATA_PATH')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--extra_tag', type=str, default='precomputed_bev')
    parser.add_argument('--eval_tag', type=str, default='default')
    parser.add_argument('--pretrained_model', type=str, default=None)
    parser.add_argument('--save_to_file', action='store_true')
    parser.add_argument('--expected_shape', type=int, nargs=3, default=(384, 180, 180),
                        metavar=('C', 'H', 'W'))
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='Additional config overrides; place this option last.')
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])
    np.random.seed(1024)
    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)
    if args.data_path is not None:
        cfg.DATA_CONFIG.DATA_PATH = args.data_path
    cfg.LOCAL_RANK = 0
    return args


class PrecomputedBEVDetector(torch.nn.Module):
    def __init__(self, detector, feature_dir, expected_shape):
        super().__init__()
        self.detector = detector
        self.feature_dir = Path(feature_dir)
        self.expected_shape = tuple(expected_shape)

    def _load_features(self, tokens, device):
        features = []
        for token in tokens:
            path = self.feature_dir / f'{token}.npz'
            if not path.is_file():
                raise FileNotFoundError(f'Missing precomputed BEV feature for token {token}: {path}')
            with np.load(path) as archive:
                if 'data' not in archive:
                    raise KeyError(f"Feature file {path} has no 'data' array.")
                data = archive['data']
            if data.shape != (1, *self.expected_shape):
                raise ValueError(
                    f'Unexpected feature shape in {path}: {data.shape}; '
                    f'expected {(1, *self.expected_shape)}.'
                )
            if not np.isfinite(data).all():
                raise ValueError(f'Non-finite BEV values in {path}.')
            features.append(data[0])

        return torch.from_numpy(np.stack(features)).to(
            device=device, dtype=torch.float32, non_blocking=True
        )

    def forward(self, batch_dict):
        tokens = [metadata['token'] for metadata in batch_dict['metadata']]
        device = next(self.detector.parameters()).device
        batch_dict['spatial_features_2d'] = self._load_features(tokens, device)
        batch_dict['batch_size'] = len(tokens)

        found_backbone_2d = False
        for module in self.detector.module_list:
            if module is self.detector.backbone_2d:
                found_backbone_2d = True
                continue
            if found_backbone_2d:
                batch_dict = module(batch_dict)

        if not found_backbone_2d:
            raise RuntimeError('The detector module list does not contain backbone_2d.')
        return self.detector.post_processing(batch_dict)


def main():
    args = parse_config()
    feature_dir = Path(args.bev_feature_dir)
    if not feature_dir.is_dir():
        raise FileNotFoundError(f'BEV feature directory not found: {feature_dir}')
    if not Path(args.ckpt).is_file():
        raise FileNotFoundError(f'Checkpoint not found: {args.ckpt}')

    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    eval_output_dir = output_dir / 'eval'
    epoch_matches = re.findall(r'\d+', args.ckpt)
    epoch_id = epoch_matches[-1] if epoch_matches else 'no_number'
    eval_output_dir = eval_output_dir / f'epoch_{epoch_id}' / cfg.DATA_CONFIG.DATA_SPLIT['test']
    if args.eval_tag is not None:
        eval_output_dir = eval_output_dir / args.eval_tag
    eval_output_dir.mkdir(parents=True, exist_ok=True)
    log_file = eval_output_dir / f"log_eval_{datetime.datetime.now():%Y%m%d-%H%M%S}.txt"
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    logger.info('**********************Start precomputed-BEV evaluation**********************')
    logger.info('BEV feature directory: %s', feature_dir)
    log_config_to_file(cfg, logger=logger)

    batch_size = args.batch_size or cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    test_set, test_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=batch_size,
        dist=False,
        workers=args.workers,
        logger=logger,
        training=False,
    )
    if not hasattr(test_set, 'infos'):
        raise TypeError('Expected a nuScenes dataset exposing its sample infos.')
    missing = [
        info['token'] for info in test_set.infos
        if not (feature_dir / f"{info['token']}.npz").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} of {len(test_set)} nuScenes samples have no BEV feature; '
            f'first missing tokens: {missing[:5]}'
        )
    logger.info('Feature coverage: %d / %d nuScenes samples.', len(test_set), len(test_set))

    detector = build_network(
        model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set
    )
    detector.load_params_from_file(
        filename=args.ckpt, logger=logger, to_cpu=False,
        pre_trained_path=args.pretrained_model
    )
    detector.cuda()
    model = PrecomputedBEVDetector(detector, feature_dir, args.expected_shape).cuda()
    model.eval()

    eval_utils.eval_one_epoch(
        cfg, args, model, test_loader, epoch_id, logger,
        dist_test=False, result_dir=eval_output_dir
    )


if __name__ == '__main__':
    main()
