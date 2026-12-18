#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified training entrypoint for BridgeFlow-Pep (CondIterAutoEncoder, Stage 1 pretraining,
and Stage 2 Size-Aware Anisotropic Interface Physics fine-tuning).
"""
import argparse
import os

import torch
import yaml

from data import create_dataloader, create_dataset
import models  # noqa: F401
from trainer import create_trainer
from utils import register as R
from utils.checkpoint_utils import _safe_torch_load
from utils.config_utils import overwrite_values
from utils.logger import print_log
from utils.nn_utils import count_parameters
from utils.random_seed import SEED, setup_seed


def parse():
    parser = argparse.ArgumentParser(description="BridgeFlow-Pep training")
    parser.add_argument("--gpus", type=int, nargs="+", required=True, help="GPU IDs to use (-1 for CPU)")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for distributed training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML training configuration")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")
    return parser.parse_known_args()


def main(args, opt_args):
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    config = overwrite_values(config, opt_args)

    model = R.construct(config["model"])
    load_ckpt = config.get("load_ckpt", "")
    if load_ckpt:
        payload = _safe_torch_load(load_ckpt, map_location="cpu")
        state_dict = payload["state_dict"] if (isinstance(payload, dict) and "state_dict" in payload) else payload.state_dict()
        model.load_state_dict(state_dict, strict=True)
        print_log(f"Loaded weights from {load_ckpt}")

    train_set, valid_set, _ = create_dataset(config["dataset"])

    if len(args.gpus) > 1:
        args.local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", world_size=int(os.environ["WORLD_SIZE"]))
    else:
        args.local_rank = -1

    if args.local_rank <= 0:
        print_log(f"Number of parameters: {count_parameters(model) / 1e6:.2f} M")

    train_loader = create_dataloader(train_set, config["dataloader"].get("train", config["dataloader"]), len(args.gpus))
    valid_loader = create_dataloader(valid_set, config["dataloader"].get("valid", config["dataloader"]))

    trainer = create_trainer(config, model, train_loader, valid_loader)
    trainer.train(args.gpus, args.local_rank)


if __name__ == "__main__":
    args, opt_args = parse()
    print_log(f"Overwriting args: {opt_args}")
    setup_seed(args.seed)
    main(args, opt_args)
