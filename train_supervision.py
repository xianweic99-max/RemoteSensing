import argparse
import atexit
import datetime
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from torch import nn

from tools.cfg import py2cfg
from tools.metric import Evaluator


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, help="Path to the config.")
    return parser.parse_args()


def _safe_nanmean(arr):
    arr = np.asarray(arr, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    return float(valid.mean()) if valid.size > 0 else 0.0


def _is_primary_process():
    return (
        int(os.environ.get("LOCAL_RANK", "0")) == 0
        and int(os.environ.get("NODE_RANK", "0")) == 0
        and int(os.environ.get("RANK", "0")) == 0
    )


class _TeeStream:
    """Mirror stdout/stderr to a log file while skipping in-place carriage-return redraws."""

    def __init__(self, orig_stream, log_file, owner_pid):
        self._stream = orig_stream
        self._log = log_file
        self._owner_pid = owner_pid

    def write(self, data):
        written = self._stream.write(data)
        if os.getpid() == self._owner_pid and data and not self._log.closed:
            if "\r" not in data or "\n" in data:
                self._log.write(data.replace("\r", ""))
                if "\n" in data:
                    self._log.flush()
        return written

    def flush(self):
        self._stream.flush()
        if os.getpid() == self._owner_pid and not self._log.closed:
            self._log.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def setup_file_logging(log_path, header=None):
    """Attach stdout/stderr mirroring to log_path on rank 0 only."""
    if not log_path or not _is_primary_process():
        return None
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "a", encoding="utf-8", buffering=1)
    owner_pid = os.getpid()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    banner = f"\n==================== [{timestamp}] {header or log_path.name} ====================\n"
    log_file.write(banner)
    log_file.flush()

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(orig_stdout, log_file, owner_pid)
    sys.stderr = _TeeStream(orig_stderr, log_file, owner_pid)

    def _cleanup():
        if os.getpid() != owner_pid:
            return
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        if not log_file.closed:
            log_file.close()

    atexit.register(_cleanup)
    return log_path


def apply_exp_config(config, config_path):
    """Unify checkpoint, log, TensorBoard, and test output paths from config.exp_name."""
    if getattr(config, "_exp_config_applied", False):
        return config
    cfg_path = Path(config_path)
    dataset_name = getattr(config, "dataset_name", None) or cfg_path.parent.name
    explicit_exp = getattr(config, "exp_name", None)
    exp_name = explicit_exp or cfg_path.stem

    config.dataset_name = dataset_name
    config.exp_name = exp_name

    if explicit_exp and getattr(config, "auto_exp_paths", True):
        config.weights_name = exp_name
        config.test_weights_name = exp_name
        config.weights_path = f"model_weights/{dataset_name}/{exp_name}"
        config.log_name = f"{dataset_name}/{exp_name}"
    elif explicit_exp:
        if not getattr(config, "weights_name", None):
            config.weights_name = exp_name
        if not getattr(config, "test_weights_name", None):
            config.test_weights_name = config.weights_name
        if not getattr(config, "weights_path", None):
            config.weights_path = f"model_weights/{dataset_name}/{exp_name}"
        if not getattr(config, "log_name", None):
            config.log_name = f"{dataset_name}/{exp_name}"

    if not getattr(config, "tb_log_dir", None):
        config.tb_log_dir = "tb_logs"
    if not getattr(config, "csv_log_dir", None):
        config.csv_log_dir = "lightning_logs"
    if not getattr(config, "train_log_path", None):
        config.train_log_path = f"logs/{dataset_name}/{exp_name}_train.log"
    if not getattr(config, "test_log_dir", None):
        config.test_log_dir = f"logs/{dataset_name}"
    if not getattr(config, "test_output_dir", None):
        config.test_output_dir = f"fig_results/{dataset_name}/{exp_name}"
    config._exp_config_applied = True
    return config


def warn_versioned_checkpoints(weights_path, weights_name, is_train=False, resume_ckpt_path=None):
    """Warn if PL 1.9.x ModelCheckpoint would create or has created -v*.ckpt files."""
    wdir = Path(weights_path)
    primary = wdir / f"{weights_name}.ckpt"
    versioned = sorted(wdir.glob(f"{weights_name}-v*.ckpt")) if wdir.exists() else []
    if is_train:
        if (not resume_ckpt_path) and (primary.exists() or versioned):
            print(
                f"[WARNING] Existing checkpoint found in {wdir} "
                f"(primary={primary.exists()}, versioned={[p.name for p in versioned]}). "
                f"PyTorch Lightning 1.9 will save new best checkpoints as '{weights_name}-v*.ckpt' "
                f"while test scripts load '{primary.name}'. "
                f"Use a new exp_name/date or clean '{wdir}' before starting a fresh run."
            )
    elif versioned:
        print(
            f"[WARNING] Found versioned checkpoints in {wdir}: {[p.name for p in versioned]}. "
            f"Currently loading '{primary.name}' — verify it is the intended best checkpoint."
        )


def resolve_test_output_path(config, config_path, tta_tag, cli_output_path=None):
    apply_exp_config(config, config_path)
    if cli_output_path is not None:
        return Path(cli_output_path)
    return Path(f"{config.test_output_dir}_{tta_tag}")


def resolve_test_log_path(config, config_path, tta_tag):
    apply_exp_config(config, config_path)
    explicit_path = getattr(config, "test_log_path", None)
    if explicit_path:
        return Path(explicit_path)
    return Path(config.test_log_dir) / f"{config.exp_name}_test_{tta_tag}.log"


class Supervision_Train(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.net = config.net
        self.automatic_optimization = False

        self.loss = config.loss

        self.metrics_train = Evaluator(num_class=config.num_classes)
        self.metrics_val = Evaluator(num_class=config.num_classes)

    def forward(self, x, ir, dsm):
        # only net is used in the prediction/inference
        seg_pre = self.net(x, ir, dsm)
        return seg_pre

    def training_step(self, batch, batch_idx):
        img, ir, dsm, mask = batch['img'], batch['ir'], batch['dsm'], batch['gt_semantic_seg']
        prediction = self.net(img, ir, dsm)
        loss = self.loss(prediction, mask, dsm)
        if self.config.use_aux_loss:
            pre_mask = nn.Softmax(dim=1)(prediction[0])
        else:
            pre_mask = nn.Softmax(dim=1)(prediction)

        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_train.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        # supervision stage
        opt = self.optimizers(use_pl_optimizer=False)
        self.manual_backward(loss)
        sch = self.lr_schedulers()
        step_scheduler = getattr(self.config, "lr_scheduler_interval", "epoch") == "step"
        if (batch_idx + 1) % self.config.accumulate_n == 0:
            opt.step()
            opt.zero_grad()
            if step_scheduler and sch is not None:
                sch.step()

        if (not step_scheduler) and sch is not None and self.trainer.is_last_batch and (self.trainer.current_epoch + 1) % 1 == 0:
            sch.step()

        return {"loss": loss.detach()}

    def _sync_evaluator(self, evaluator):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            cm = torch.as_tensor(evaluator.confusion_matrix, dtype=torch.float64, device=self.device)
            torch.distributed.all_reduce(cm, op=torch.distributed.ReduceOp.SUM)
            evaluator.confusion_matrix = cm.cpu().numpy()

    def _compute_metrics(self, evaluator):
        exclude_last = any(
            k in self.config.log_name
            for k in ('vaihingen', 'potsdam', 'whubuilding', 'massbuilding', 'inriabuilding')
        )
        iou_per_class = evaluator.Intersection_over_Union()
        f1_per_class = evaluator.F1()
        p_per_class = evaluator.Precision()
        r_per_class = evaluator.Recall()
        sl = slice(None, -1) if exclude_last else slice(None)
        mIoU = _safe_nanmean(iou_per_class[sl])
        F1 = _safe_nanmean(f1_per_class[sl])
        P = _safe_nanmean(p_per_class[sl])
        R = _safe_nanmean(r_per_class[sl])
        OA = _safe_nanmean(evaluator.OA())
        return mIoU, F1, OA, P, R, iou_per_class

    def training_epoch_end(self, outputs):
        self._sync_evaluator(self.metrics_train)
        mIoU, F1, OA, P, R, iou_per_class = self._compute_metrics(self.metrics_train)
        eval_value = {'mIoU': mIoU, 'F1': F1, 'OA': OA, 'P': P, 'R': R}
        iou_value = {
            class_name: iou
            for class_name, iou in zip(self.config.classes, iou_per_class)
        }
        if self.trainer.is_global_zero:
            print('\ntrain:', eval_value)
            print(iou_value)
        self.metrics_train.reset()
        loss = torch.stack([x["loss"] for x in outputs]).mean()
        opt = self.optimizers(use_pl_optimizer=False)
        cur_lr = max(pg["lr"] for pg in opt.param_groups)
        self.log_dict(
            {"train_loss": loss, 'train_mIoU': mIoU, 'train_F1': F1, 'train_OA': OA},
            prog_bar=True,
            sync_dist=True,
        )
        self.log_dict(
            {'train_P': P, 'train_R': R, 'lr': cur_lr},
            prog_bar=False,
            sync_dist=True,
        )

    def validation_step(self, batch, batch_idx):
        img, ir, dsm, mask = batch['img'], batch['ir'], batch['dsm'], batch['gt_semantic_seg']

        prediction = self.forward(img, ir, dsm)
        pre_mask = nn.Softmax(dim=1)(prediction)
        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_val.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        loss_val = self.loss(prediction, mask, dsm)
        return {"loss_val": loss_val.detach()}

    def validation_epoch_end(self, outputs):
        self._sync_evaluator(self.metrics_val)
        mIoU, F1, OA, P, R, IoU_per_class = self._compute_metrics(self.metrics_val)
        eval_value = {'mIoU': mIoU, 'F1': F1, 'OA': OA, 'P': P, 'R': R}
        iou_value = {
            class_name: iou
            for class_name, iou in zip(self.config.classes, IoU_per_class)
        }
        if self.trainer.is_global_zero:
            print('\nval:', eval_value)
            print(iou_value)

        self.metrics_val.reset()
        loss = torch.stack([x["loss_val"] for x in outputs]).mean()
        self.log_dict(
            {"val_loss": loss, 'val_mIoU': mIoU, 'val_F1': F1, 'val_OA': OA},
            prog_bar=True,
            sync_dist=True,
        )
        self.log_dict(
            {'val_P': P, 'val_R': R},
            prog_bar=False,
            sync_dist=True,
        )

    def configure_optimizers(self):
        optimizer = self.config.optimizer
        lr_scheduler = self.config.lr_scheduler

        return [optimizer], [lr_scheduler]

    def train_dataloader(self):
        return self.config.train_loader

    def val_dataloader(self):
        return self.config.val_loader


# training
def main():
    args = get_args()
    # Importing the config constructs and initializes the network.
    seed_everything(42)
    config = apply_exp_config(py2cfg(args.config_path), args.config_path)
    setup_file_logging(config.train_log_path, header=f"TRAIN {config.dataset_name}/{config.exp_name}")
    if _is_primary_process():
        print(
            f"[Experiment] config={args.config_path} | exp={config.exp_name} | "
            f"ckpt={config.weights_path}/{config.weights_name}.ckpt | "
            f"tb={config.tb_log_dir}/{config.log_name} | "
            f"log={config.train_log_path}"
        )
        if getattr(config.net, "aux_stem_norm", False) and hasattr(config.loss, "aux_seg_scales"):
            print(
                f"[EFRAFormer] aux_stem_norm={config.net.aux_stem_norm} | "
                f"aux_refine_init_scale={config.net.aux_refine_init_scale} | "
                f"edl_weight={config.loss.edl_weight} | aux_seg_weight={config.loss.aux_seg_weight} | "
                f"aux_seg_full_res={config.loss.aux_seg_full_res} | aux_seg_scales={config.loss.aux_seg_scales}"
            )
        warn_versioned_checkpoints(
            config.weights_path,
            config.weights_name,
            is_train=True,
            resume_ckpt_path=config.resume_ckpt_path,
        )
    # Reset the training RNG stream after config construction.
    seed_everything(42)

    checkpoint_callback = ModelCheckpoint(
        save_top_k=config.save_top_k,
        monitor=config.monitor,
        save_last=config.save_last,
        mode=config.monitor_mode,
        dirpath=config.weights_path,
        filename=config.weights_name,
    )
    csv_logger = CSVLogger(config.csv_log_dir, name=config.log_name)
    tb_logger = TensorBoardLogger(config.tb_log_dir, name=config.log_name, default_hp_metric=False)

    model = Supervision_Train(config)
    if config.pretrained_ckpt_path:
        model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config)

    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('high')
    strategy = getattr(config, 'strategy', None)
    multi_gpu = isinstance(config.gpus, (list, tuple)) and len(config.gpus) > 1
    if strategy == 'ddp' or (strategy is None and multi_gpu):
        strategy = DDPStrategy(find_unused_parameters=False)
    sync_bn = bool(getattr(config, 'sync_batchnorm', False)) and multi_gpu
    trainer = pl.Trainer(
        devices=config.gpus,
        max_epochs=config.max_epoch,
        accelerator='gpu',
        benchmark=False,
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        callbacks=[checkpoint_callback],
        strategy=strategy,
        sync_batchnorm=sync_bn,
        logger=[csv_logger, tb_logger],
    )
    trainer.fit(model=model, ckpt_path=config.resume_ckpt_path)


if __name__ == "__main__":
    main()
