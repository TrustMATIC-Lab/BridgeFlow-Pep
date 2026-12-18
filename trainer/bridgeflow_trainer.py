#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BridgeFlowTrainer:
  - Optimizes strictly trainable parameters (excluding the frozen CondIterAutoEncoder).
  - Maintains Exponential Moving Average (EMA) over trainable weights for ODE trajectory stability.
  - Saves clean, pickle-free state_dict + model_config checkpoints (.pt) + milestones + atomic resume state.
"""
from copy import deepcopy
import json
import os
import shutil
import time

import numpy as np
import torch
from tqdm import tqdm

from utils import register as R
from utils.checkpoint_utils import save_clean_bridgeflow_checkpoint
from utils.logger import print_log
from .abs_trainer import Trainer


@R.register("BridgeFlowTrainer")
class BridgeFlowTrainer(Trainer):
    def __init__(self, model, train_loader, valid_loader, criterion: str, config: dict, save_config: dict):
        self.criterion = criterion
        self.ema_decay = float(config.get("ema_decay", 0.999))
        self.ema_warmup = bool(config.get("ema_warmup", True))
        self.warmup_steps = int(config.get("warmup_steps", 1500))
        self.milestone_interval = int(config.get("milestone_interval", 25))
        self.resume_state_path = config.get("resume_state_path", "")
        super().__init__(model, train_loader, valid_loader, config, save_config)
        self.base_lr = float(self.optimizer.param_groups[0]["lr"])

        self.trainable_names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        self.ema_shadow = {
            n: p.detach().clone()
            for n, p in self.model.named_parameters()
            if p.requires_grad
        }

    def get_optimizer(self):
        opt_cfg = deepcopy(self.config.optimizer)
        cls = getattr(torch.optim, opt_cfg.pop("class"))
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        print_log(f"[BridgeFlowTrainer] Optimizing {sum(p.numel() for p in trainable_params):,} trainable parameters.")
        return cls(trainable_params, **opt_cfg)

    def _move_ema_to_device(self, device):
        for k in self.ema_shadow:
            self.ema_shadow[k] = self.ema_shadow[k].to(device)

    @torch.no_grad()
    def _update_ema(self):
        if self.ema_decay <= 0.0:
            return
        decay = (
            min(self.ema_decay, (1.0 + self.global_step) / (10.0 + self.global_step))
            if self.ema_warmup
            else self.ema_decay
        )
        named_params = dict(self.model.named_parameters())
        for name, shadow in self.ema_shadow.items():
            param = named_params[name].detach()
            shadow.mul_(decay).add_(param, alpha=1.0 - decay)

    @torch.no_grad()
    def _swap_to_ema(self):
        if self.ema_decay <= 0.0:
            return None
        backup = {}
        named_params = dict(self.model.named_parameters())
        for name, shadow in self.ema_shadow.items():
            backup[name] = named_params[name].detach().clone()
            named_params[name].data.copy_(shadow)
        return backup

    @torch.no_grad()
    def _restore_from_backup(self, backup):
        if backup is None:
            return
        named_params = dict(self.model.named_parameters())
        for name, orig in backup.items():
            named_params[name].data.copy_(orig)

    def _apply_warmup_lr(self):
        if self.warmup_steps > 0 and self.global_step < self.warmup_steps:
            scale = float(self.global_step + 1) / float(self.warmup_steps)
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.base_lr * scale
        elif self.warmup_steps > 0 and self.global_step == self.warmup_steps:
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.base_lr

    def share_step(self, batch, batch_idx, val=False):
        loss_dict = self.model(**batch)
        if self.is_oom_return(loss_dict):
            return loss_dict
        loss = loss_dict[self.criterion] if (val and self.criterion in loss_dict) else loss_dict["total"]
        log_type = "Validation" if val else "Train"
        for key, val_item in loss_dict.items():
            scalar = val_item.item() if torch.is_tensor(val_item) else float(val_item)
            self.log(f"{key}/{log_type}", scalar, batch_idx, val)
        if not val:
            lr = self.optimizer.param_groups[0]["lr"]
            self.log("lr", lr, batch_idx, val)
        return loss

    def train_step(self, batch, batch_idx):
        return self.share_step(batch, batch_idx, val=False)

    def valid_step(self, batch, batch_idx):
        return self.share_step(batch, batch_idx, val=True)

    def _train_epoch_end(self, device):
        dataset = self.train_loader.dataset
        if hasattr(dataset, "update_epoch"):
            dataset.update_epoch()

    def _save_resume_state(self):
        state_path = os.path.join(self.config.save_dir, "training_state_last.pt")
        tmp_path = state_path + ".tmp"
        trainable_live = {
            n: p.detach().cpu()
            for n, p in self.model.named_parameters()
            if p.requires_grad
        }
        ema_cpu = {n: s.detach().cpu() for n, s in self.ema_shadow.items()}
        payload = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "valid_global_step": self.valid_global_step,
            "last_valid_metric": self.last_valid_metric,
            "topk_ckpt_map": self.topk_ckpt_map,
            "patience": self.patience,
            "base_lr": self.base_lr,
            "trainable_state": trainable_live,
            "ema_shadow": ema_cpu,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
        }
        torch.save(payload, tmp_path)
        os.replace(tmp_path, state_path)

    def _maybe_restore_resume_state(self, device):
        if not self.resume_state_path or not os.path.exists(self.resume_state_path):
            return
        print_log(f"[BridgeFlowTrainer] Resuming from {self.resume_state_path}...")
        payload = torch.load(self.resume_state_path, map_location="cpu")
        named_params = dict(self.model.named_parameters())
        for n, tensor in payload["trainable_state"].items():
            named_params[n].data.copy_(tensor.to(device))
        for n, tensor in payload["ema_shadow"].items():
            self.ema_shadow[n] = tensor.to(device)
        self.optimizer.load_state_dict(payload["optimizer"])
        if self.scheduler is not None and payload["scheduler"] is not None:
            self.scheduler.load_state_dict(payload["scheduler"])
        self.epoch = int(payload["epoch"]) + 1
        self.global_step = int(payload["global_step"])
        self.valid_global_step = int(payload["valid_global_step"])
        self.last_valid_metric = payload["last_valid_metric"]
        self.topk_ckpt_map = [
            item for item in payload["topk_ckpt_map"]
            if os.path.dirname(item[1]) == self.model_dir and os.path.exists(item[1])
        ]
        self.patience = int(payload["patience"])
        self.base_lr = float(payload.get("base_lr", self.base_lr))
        print_log(f"[BridgeFlowTrainer] Resumed at epoch {self.epoch}, step {self.global_step}")

    def train(self, device_ids, local_rank):
        self.local_rank = local_rank
        if self._is_main_proc():
            os.makedirs(self.model_dir, exist_ok=True)
            os.makedirs(os.path.join(self.config.save_dir, "milestones"), exist_ok=True)
            from torch.utils.tensorboard import SummaryWriter
            import yaml
            self.writer = SummaryWriter(self.config.save_dir)
            with open(os.path.join(self.config.save_dir, "train_config.yaml"), "w") as fout:
                yaml.safe_dump(self.save_config, fout)

        main_device_id = local_rank if local_rank != -1 else device_ids[0]
        device = torch.device("cpu" if main_device_id == -1 else f"cuda:{main_device_id}")
        self.model.to(device)
        self._move_ema_to_device(device)
        self._maybe_restore_resume_state(device)

        history_path = os.path.join(self.config.save_dir, "epoch_history.jsonl")
        print_log(f"[BridgeFlowTrainer] Starting training on {device} from epoch {self.epoch} to {self.config.max_epoch}")

        while self.epoch < self.config.max_epoch:
            ep_t0 = time.time()
            self.model.train()
            t_iter = tqdm(self.train_loader, ascii=True, mininterval=5.0, desc=f"Epoch {self.epoch}")
            train_losses = []
            for batch in t_iter:
                self._apply_warmup_lr()
                batch = self.to_device(batch, device)
                loss = self.train_step(batch, self.global_step)
                if self.is_oom_return(loss) or not torch.isfinite(loss):
                    print_log(f"[WARN] Skipping non-finite/OOM step at {self.global_step}", level="WARN")
                    self.optimizer.zero_grad(set_to_none=True)
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.config.grad_clip is not None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.config.grad_clip,
                    )
                else:
                    grad_norm = torch.tensor(0.0)
                self.optimizer.step()
                self._update_ema()
                train_losses.append(float(loss.item()))
                self.log("Grad Norm", float(grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm), self.global_step)
                t_iter.set_postfix(loss=f"{loss.item():.3f}", lr=f"{self.optimizer.param_groups[0]['lr']:.2e}")
                self.global_step += 1
                if self.sched_freq == "batch" and self.global_step >= self.warmup_steps and self.scheduler is not None:
                    self.scheduler.step()

            if self.sched_freq == "epoch" and self.global_step >= self.warmup_steps and self.scheduler is not None:
                self.scheduler.step()
            self._train_epoch_end(device)
            train_sec = time.time() - ep_t0

            if (self.epoch + 1) % self.config.val_freq == 0:
                val_t0 = time.time()
                self.model.eval()
                rng_backup = torch.random.get_rng_state()
                cuda_rng_backup = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                torch.manual_seed(12)
                ema_backup = self._swap_to_ema()
                try:
                    metric_arr = []
                    with torch.no_grad():
                        for batch in self.valid_loader:
                            batch = self.to_device(batch, device)
                            metric = self.valid_step(batch, self.valid_global_step)
                            metric_arr.append(float(metric.cpu().item()))
                            self.valid_global_step += 1
                    valid_metric = float(np.mean(metric_arr))
                    save_path = os.path.join(self.model_dir, f"epoch{self.epoch}_step{self.global_step}.pt")
                    save_clean_bridgeflow_checkpoint(
                        self.model,
                        save_path,
                        extra_meta={"epoch": self.epoch, "global_step": self.global_step, "valid_criterion": valid_metric},
                    )
                    self._maintain_topk_checkpoint(valid_metric, save_path)
                    if self.topk_ckpt_map and self.topk_ckpt_map[0][1] == save_path:
                        shutil.copy2(save_path, os.path.join(self.model_dir, "best.pt"))
                    if (self.epoch + 1) % self.milestone_interval == 0 or (self.epoch + 1) == self.config.max_epoch:
                        ms_path = os.path.join(self.config.save_dir, "milestones", f"epoch{self.epoch + 1:03d}.pt")
                        save_clean_bridgeflow_checkpoint(
                            self.model,
                            ms_path,
                            extra_meta={"epoch": self.epoch, "global_step": self.global_step, "valid_criterion": valid_metric},
                        )
                finally:
                    self._restore_from_backup(ema_backup)
                    torch.random.set_rng_state(rng_backup)
                    if cuda_rng_backup is not None:
                        torch.cuda.set_rng_state_all(cuda_rng_backup)

                val_summary = {k: float(np.mean(v)) for k, v in self.writer_buffer.items()}
                for name, value in val_summary.items():
                    print_log(f"{name}: {value:.6f}")
                    self.log(name, value, self.epoch)
                self.writer_buffer = {}

                if self._metric_better(valid_metric):
                    self.patience = self.config.patience
                else:
                    self.patience -= 1
                self.last_valid_metric = valid_metric

                if self.sched_freq == "val_epoch" and self.global_step >= self.warmup_steps and self.scheduler is not None:
                    self.scheduler.step(valid_metric)

                rec = {
                    "epoch": self.epoch,
                    "completed_epochs": self.epoch + 1,
                    "global_step": self.global_step,
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "train_loss_mean": float(np.mean(train_losses)) if train_losses else None,
                    "valid_criterion": valid_metric,
                    "val_metrics": val_summary,
                    "train_seconds": round(train_sec, 2),
                    "val_seconds": round(time.time() - val_t0, 2),
                    "timestamp": time.time(),
                }
                with open(history_path, "a") as hf:
                    hf.write(json.dumps(rec) + "\n")
                print_log(
                    f"[Epoch {self.epoch}] train_sec={train_sec:.1f}s | valid={valid_metric:.5f} | "
                    f"X+H={val_summary.get('X_plus_H/Validation', -1):.4f} | "
                    f"S={val_summary.get('S/Validation', -1):.4f} | "
                    f"AIP={val_summary.get('AIP/Validation', -1):.4f} | "
                    f"lr={self.optimizer.param_groups[0]['lr']:.2e}"
                )

            self._save_resume_state()
            self.epoch += 1
            if self.patience <= 0:
                print_log("[BridgeFlowTrainer] Early stopping patience exhausted.")
                break
