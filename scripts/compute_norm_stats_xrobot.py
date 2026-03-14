"""Compute normalization statistics for a config and write them to the configured assets directory.

This is a variant of `compute_norm_stats.py` that keeps the data loading and stats computation logic
the same, but changes the output path so local absolute dataset paths do not override the intended
norm-stats asset directory.
"""

import logging
import pathlib
import time
import datetime

import numpy as np
import tqdm
import tyro
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

import openpi.models.model as _model
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms


def _setup_logger() -> logging.Logger:
    log_dir = pathlib.Path("./logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("compute_norm_stats_xrobot")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    handler = logging.FileHandler(log_dir / f"compute_norm_stats_xrobot_{timestamp}.log", mode="a")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def _disable_video_loading(dataset) -> None:
    """Disable video decoding on a wrapped LeRobot dataset in-place."""
    current = dataset
    while hasattr(current, "_dataset"):
        current = current._dataset
    if isinstance(current, lerobot_dataset.LeRobotDataset):
        current.meta.info["features"] = {
            key: value for key, value in current.meta.info["features"].items() if value["dtype"] != "video"
        }


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    _disable_video_loading(dataset)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            transforms.RepackTransform(
                {
                    "state": "observation.state",
                    "actions": "action",
                }
            ),
            transforms.DeltaActions(transforms.make_bool_mask(6, -1, 6, -1)),
            RemoveStrings(),
        ],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // batch_size
        shuffle = False
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
        is_batched=True,
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def _resolve_output_path(config: _config.TrainConfig, data_config: _config.DataConfig) -> pathlib.Path:
    asset_id = data_config.asset_id or data_config.repo_id
    if asset_id is None:
        raise ValueError("Need asset_id or repo_id to determine norm-stats output path.")

    assets_dir = config.data.assets.assets_dir
    if assets_dir is not None:
        return (pathlib.Path(assets_dir) / asset_id).resolve()
    return (config.assets_dirs / asset_id).resolve()


def main(config_name: str, max_frames: int | None = None):
    logger = _setup_logger()
    total_start = time.monotonic()
    logger.info("Starting compute_norm_stats_xrobot")
    logger.info("config_name=%s max_frames=%s", config_name, max_frames)

    config_start = time.monotonic()
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    logger.info(
        "Loaded config in %.2fs repo_id=%s asset_id=%s batch_size=%s num_workers=%s action_horizon=%s",
        time.monotonic() - config_start,
        data_config.repo_id,
        data_config.asset_id,
        config.batch_size,
        config.num_workers,
        config.model.action_horizon,
    )

    dataloader_start = time.monotonic()
    if data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, max_frames
        )
    else:
        data_loader, num_batches = create_torch_dataloader(
            data_config, config.model.action_horizon, config.batch_size, config.model, config.num_workers, max_frames
        )
    logger.info("Created dataloader in %.2fs num_batches=%s", time.monotonic() - dataloader_start, num_batches)

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}

    logger.info("Fetching first batch...")
    iter_start = time.monotonic()
    data_iter = iter(data_loader)
    first_batch = next(data_iter)
    logger.info(
        "Fetched first batch in %.2fs state_shape=%s actions_shape=%s",
        time.monotonic() - iter_start,
        np.asarray(first_batch["state"]).shape,
        np.asarray(first_batch["actions"]).shape,
    )

    for key in keys:
        stats[key].update(np.asarray(first_batch[key]))
    logger.info("Processed batch 1/%s", num_batches)

    for batch_idx, batch in enumerate(tqdm.tqdm(data_iter, total=num_batches - 1, desc="Computing stats"), start=2):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))
        if batch_idx % 200 == 0:
            logger.info("Processed batch %s/%s", batch_idx, num_batches)

    norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}

    output_path = _resolve_output_path(config, data_config)
    logger.info("Writing stats to %s", output_path)
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)
    logger.info("Finished in %.2fs", time.monotonic() - total_start)


if __name__ == "__main__":
    tyro.cli(main)
