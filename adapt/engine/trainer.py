
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from adapt.config import save_config
from adapt.data.loaders import ResumableSampler, build_dataset, eval_loader
from adapt.data.manifest import load_manifest, manifest_info, validate_splits
from adapt.engine.checkpoint import load_checkpoint, save_checkpoint
from adapt.engine.evaluator import autocast, predict, to_device
from adapt.engine.optim import build_optimizer, build_scheduler
from adapt.evaluation.metrics import classification_metrics
from adapt.losses.intent_loss import CompositeIntentLoss, inverse_frequency_weights
from adapt.models import build_model
from adapt.utils.distributed import Runtime
from adapt.utils.environment import environment_info
from adapt.utils.logging import MetricWriter, get_logger, write_json
from adapt.utils.seed import restore_rng, rng_state, seed_everything


class Trainer:
    def __init__(self, cfg: dict[str, Any], runtime: Runtime, resume: bool = False) -> None:
        self.cfg, self.rt, t = cfg, runtime, cfg["train"]
        self.run_dir = Path(cfg["output_root"]) / cfg["experiment_name"]
        self.last_path, self.best_path = self.run_dir / "last.pt", self.run_dir / "best.pt"
        if self.last_path.exists() and not resume:
            raise FileExistsError(
                f"{self.last_path} exists. Use --resume to continue or choose another experiment_name."
            )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = get_logger(self.run_dir, runtime.is_main)

        seed_everything(cfg["seed"] + runtime.rank, t["deterministic"])
        self._check_data()
        self.train_set = build_dataset(cfg, "train", train=True)
        self.val_loader = eval_loader(cfg, build_dataset(cfg, "val"))
        class_weights = inverse_frequency_weights(self.train_set.labels)
        self.sampler = ResumableSampler(
            len(self.train_set),
            cfg["seed"],
            runtime.rank,
            runtime.world_size,
            weights=[class_weights[y] for y in self.train_set.labels] if cfg["data"]["weighted_sampler"] else None,
        )

        per_step = t["micro_batch_size"] * runtime.world_size
        if t["batch_size"] % per_step:
            raise ValueError(
                f"train.batch_size {t['batch_size']} is not a multiple of micro_batch_size x GPUs = {per_step}"
            )
        self.accumulation = t["batch_size"] // per_step
        self.micro_per_epoch = math.ceil(self.sampler.per_rank / t["micro_batch_size"])
        self.steps_per_epoch = math.ceil(self.micro_per_epoch / self.accumulation)

        model = build_model(cfg, load_pretrained=not (resume and self.last_path.exists()))
        if runtime.distributed and t["sync_batchnorm"] and runtime.device.type == "cuda":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        self.model = model.to(runtime.device)
        self.net: torch.nn.Module = self.model
        self.criterion = CompositeIntentLoss(class_weights, t["mu"]).to(runtime.device)
        self.optimizer = build_optimizer(self.model, cfg)
        self.scheduler = build_scheduler(self.optimizer, self.steps_per_epoch * t["epochs"], t["warmup_fraction"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and runtime.device.type == "cuda")

        self.epoch, self.micro_step = 1, 0  # position of the next batch
        self.best_auc, self.bad_epochs, self.loss_sum = float("-inf"), 0, 0.0
        self.history: list[dict[str, Any]] = []
        self.stage = 0
        if resume and self.last_path.exists():
            self._restore()
        if runtime.is_main:
            self._write_metadata(class_weights)

    # --- setup ---

    def _check_data(self) -> None:

        data = self.cfg["data"]
        splits = {s: load_manifest(data[f"{s}_manifest"]) for s in ("train", "val", "test") if data[f"{s}_manifest"]}
        problems = validate_splits(splits, data["observation_len"])["problems"]
        if problems:
            raise ValueError(f"Data validation failed ({len(problems)} problems): {problems[:3]}")
        found = {s["dataset"] for samples in splits.values() for s in samples}
        if found != {data["dataset"]}:
            raise ValueError(f"Manifests contain {sorted(found)}, but the config is for '{data['dataset']}'")

    def _write_metadata(self, class_weights: tuple[float, float]) -> None:
        save_config(self.cfg, self.run_dir / "config.yaml")
        data = self.cfg["data"]
        write_json(
            {
                "experiment": self.cfg["experiment_name"],
                "run_kind": self.cfg["run_kind"],
                "seed": self.cfg["seed"],
                "class_weights": {"not_crossing": class_weights[0], "crossing": class_weights[1]},
                "effective_batch": self.cfg["train"]["batch_size"],
                "gradient_accumulation": self.accumulation,
                "world_size": self.rt.world_size,
                "optimizer_steps_per_epoch": self.steps_per_epoch,
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "manifests": {s: manifest_info(data[f"{s}_manifest"]) for s in ("train", "val")},
                "environment": environment_info(),
            },
            self.run_dir / "metadata.json",
        )

    def _enter_stage(self, stage: int) -> None:
        self.stage = stage
        self.model.set_stage(stage)
        if self.rt.distributed:
            # DDP registers the parameters that need gradients when it is built, so it is rebuilt for each stage.
            ids = [self.rt.device.index] if self.rt.device.type == "cuda" else None
            self.net = DistributedDataParallel(self.model, device_ids=ids)
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.log.info("Fine-tuning stage %d: %s trainable parameters", stage, f"{trainable:,}")

    def _lr(self, group: str) -> float:
        return next(g["lr"] for g in self.optimizer.param_groups if g["name"] == group)

    # --- checkpoints ---

    def _state(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng": rng_state(),
            "epoch": self.epoch,
            "micro_step": self.micro_step,
            "loss_sum": self.loss_sum,
            "best_auc": self.best_auc,
            "bad_epochs": self.bad_epochs,
            "history": self.history,
            "config": self.cfg,
            "run_kind": self.cfg["run_kind"],
            "world_size": self.rt.world_size,
            "train_sha256": manifest_info(self.cfg["data"]["train_manifest"])["sha256"],
        }

    def _save_last(self) -> None:
        if self.rt.is_main:
            save_checkpoint(self._state(), self.last_path)

    def _restore(self) -> None:
        state = load_checkpoint(self.last_path)
        old = state["config"]
        changed = [k for k in ("seed", "run_kind") if old[k] != self.cfg[k]]
        changed += [
            f"model.{part}.{k}"
            for part, values in self.cfg["model"].items()
            for k, v in values.items()
            if old["model"][part].get(k) != v and k not in ("checkpoint_path", "pretrained", "grad_checkpointing")
        ]
        free = ("micro_batch_size", "checkpoint_every_steps")  # may differ between Kaggle sessions
        changed += [f"train.{k}" for k, v in self.cfg["train"].items() if old["train"].get(k) != v and k not in free]
        if state["train_sha256"] != manifest_info(self.cfg["data"]["train_manifest"])["sha256"]:
            changed.append("training manifest")
        if changed:
            raise ValueError(f"Cannot resume: {changed} differ from the checkpoint")
        mid_epoch = state["micro_step"] > 0
        same_layout = (state["world_size"], old["train"]["micro_batch_size"]) == (
            self.rt.world_size,
            self.cfg["train"]["micro_batch_size"],
        )
        if mid_epoch and not same_layout:
            raise ValueError("A mid-epoch checkpoint needs the same number of GPUs and micro_batch_size as before")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        for key in ("epoch", "micro_step", "loss_sum", "best_auc", "bad_epochs", "history"):
            setattr(self, key, state[key])
        if not self.rt.distributed:  # with DDP the file holds only rank 0's generators
            restore_rng(state["rng"])
        self.log.info("Resumed at epoch %d, batch %d (best AUC %.4f)", self.epoch, self.micro_step, self.best_auc)

    # --- training ---

    def _train_epoch(self, deadline: float | None) -> bool:
        """Returns False if time ran out before the epoch was complete."""
        t = self.cfg["train"]
        self.train_set.set_epoch(self.epoch)
        self.sampler.set_position(self.epoch, self.micro_step * t["micro_batch_size"])
        loader = DataLoader(
            self.train_set,
            batch_size=t["micro_batch_size"],
            sampler=self.sampler,
            num_workers=self.cfg["data"]["num_workers"],
            pin_memory=self.rt.device.type == "cuda",
            # A loader without its own generator draws from the global one, which would shift dropout after a resume.
            generator=torch.Generator().manual_seed(self.epoch),
        )
        self.net.train()
        for batch in loader:
            batch = to_device(batch, self.rt.device)
            group_start = self.micro_step - self.micro_step % self.accumulation
            group_size = min(self.accumulation, self.micro_per_epoch - group_start)  # the last group may be smaller
            closes_group = (self.micro_step + 1 - group_start) == group_size
            if self.rt.distributed:
                self.net.require_backward_grad_sync = closes_group
            with autocast(self.rt.device, t["amp"]):
                out = self.net(batch)
            loss = self.criterion(out["logit"], batch["label"], self.model.tff.head_weights())["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss is {loss.item()} at epoch {self.epoch}, batch {self.micro_step}")
            self.scaler.scale(loss / group_size).backward()
            self.loss_sum += loss.item()
            self.micro_step += 1
            if not closes_group:
                continue
            self.scaler.unscale_(self.optimizer)
            clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], t["grad_clip"])
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()
            step = self.micro_step // self.accumulation
            if self.micro_step < self.micro_per_epoch:
                out_of_time = self.rt.any(deadline is not None and time.time() > deadline)
                if out_of_time or (t["checkpoint_every_steps"] and step % t["checkpoint_every_steps"] == 0):
                    self._save_last()
                if out_of_time:
                    return False
        return True

    def fit(self, max_hours: float | None = None) -> dict[str, Any]:
        """Train until done, stopped early, or out of time. In the last case `last.pt` allows an exact continuation."""
        t = self.cfg["train"]
        deadline = time.time() + 3600 * max_hours if max_hours else None
        writer = MetricWriter(self.run_dir) if self.rt.is_main else None
        status = "completed"
        self.optimizer.zero_grad(set_to_none=True)
        while self.epoch <= t["epochs"]:
            if self.bad_epochs >= t["early_stopping_patience"]:
                status = "early_stopped"
                break
            stage = 1 if self.epoch <= t["stage1_epochs"] else 2
            if stage != self.stage:
                self._enter_stage(stage)
            started = time.time()
            if self.rt.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if not self._train_epoch(deadline):
                status = "out_of_time"
                break
            train_loss = self.rt.mean(self.loss_sum / self.micro_per_epoch)
            train_seconds = time.time() - started
            improved = False
            if self.rt.is_main:
                val = predict(self.model, self.val_loader, self.rt.device, t["amp"], self.criterion)
                scores = classification_metrics(val["prob"], val["label"], self.cfg["eval"]["threshold"])
                improved = scores["auc"] > self.best_auc
                self.history.append(
                    {
                        "epoch": self.epoch,
                        "stage": stage,
                        "train_loss": train_loss,
                        "val_loss": val["loss"],
                        **{f"val_{k}": v for k, v in scores.items()},
                        "lr_new_modules": self._lr("new_modules"),
                        "lr_backbone_top": self._lr("backbone/depth0"),
                        # Falls when gradients overflow in fp16, because such updates are skipped.
                        "loss_scale": self.scaler.get_scale() if self.scaler.is_enabled() else None,
                        "train_seconds": round(train_seconds, 1),
                        "epoch_seconds": round(time.time() - started, 1),
                        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)
                        if self.rt.device.type == "cuda"
                        else None,
                    }
                )
                self.best_auc = max(self.best_auc, scores["auc"])
                writer.write(self.history)
                self.log.info(
                    "epoch %d/%d stage %d | loss %.4f | val loss %.4f auc %.4f acc %.4f f1 %.4f | %.0fs%s",
                    self.epoch,
                    t["epochs"],
                    stage,
                    train_loss,
                    val["loss"],
                    scores["auc"],
                    scores["accuracy"],
                    scores["f1"],
                    time.time() - started,
                    " | new best" if improved else "",
                )
            improved = self.rt.any(improved)
            self.bad_epochs = 0 if improved else self.bad_epochs + 1
            finished = self.epoch
            self.epoch, self.micro_step, self.loss_sum = self.epoch + 1, 0, 0.0
            if self.rt.is_main and improved:
                save_checkpoint(
                    {
                        "model": self.model.state_dict(),
                        "config": self.cfg,
                        "epoch": finished,
                        "val": scores,
                        "run_kind": self.cfg["run_kind"],
                    },
                    self.best_path,
                )
            self._save_last()
            self.rt.barrier()
            if deadline is not None and self.rt.any(time.time() > deadline) and self.epoch <= t["epochs"]:
                status = "out_of_time"
                break
        summary = {
            "status": status,
            "run_kind": self.cfg["run_kind"],
            "epochs_finished": self.epoch - 1,
            "best_val_auc": self.best_auc,
            "best_epoch": max(self.history, key=lambda r: r["val_auc"])["epoch"] if self.history else None,
        }
        if writer:
            writer.close()
            write_json(summary, self.run_dir / "summary.json")
        self.log.info("Training %s after %d epochs; best validation AUC %.4f", status, self.epoch - 1, self.best_auc)
        return summary
