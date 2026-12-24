import math
from pathlib import Path

import torch
from catalyst import utils
from catalyst.contrib.nn import Lookahead
from torch.utils.data import DataLoader

from model.datasets.potsdam_dataset import CLASSES, PotsdamDataset, train_aug, val_aug
from model.losses.EFRAFormerLoss import EFRAFormerLoss
from model.models.EFRAFormer import AuxiliaryBandTransform, EFRAFormer


# Derive all experiment paths from the config filename.
dataset_name = "potsdam"
exp_name = Path(__file__).stem
auto_exp_paths = True

weights_name = exp_name
weights_path = f"model_weights/{dataset_name}/{exp_name}"
test_weights_name = exp_name
log_name = f"{dataset_name}/{exp_name}"
tb_log_dir = "tb_logs"
csv_log_dir = "lightning_logs"
train_log_path = f"logs/{dataset_name}/{exp_name}_train.log"
test_log_dir = f"logs/{dataset_name}"
test_output_dir = f"fig_results/{dataset_name}/{exp_name}"

# Two DDP ranks with four samples each.
max_epoch = 70
train_batch_size = 4
val_batch_size = 4
accumulate_n = 1
lr = 8e-4
weight_decay = 0.02
backbone_lr = 8e-5
dsmbackbone_lr = 8e-5
backbone_weight_decay = 0.01
Dual_Branch = True

classes = CLASSES
num_classes = len(CLASSES)
ignore_index = len(CLASSES)
vis_channels = 3
ir_channels = 1
dsm_channels = 1

test_time_aug = "d4"
output_mask_dir, output_mask_rgb_dir = None, None

monitor = "val_F1"
monitor_mode = "max"
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
gpus = [0, 1]
strategy = "ddp"
sync_batchnorm = False
pretrained_ckpt_path = None
resume_ckpt_path = None

net = EFRAFormer(num_classes=num_classes, aux_stem_norm=True, aux_refine_init_scale=0.1)
loss = EFRAFormerLoss(
    ignore_index=ignore_index, edl_weight=0.25, aux_seg_weight=0.0,
    aux_seg_full_res=True, aux_seg_scales=(0, 1),
)
use_aux_loss = True

train_transform = AuxiliaryBandTransform(train_aug)
eval_transform = AuxiliaryBandTransform(val_aug)
train_dataset = PotsdamDataset(
    data_root="MMRSSeg/data/potsdam/train", mode="train", mosaic_ratio=0.25,
    transform=train_transform,
)
val_dataset = PotsdamDataset(data_root="MMRSSeg/data/potsdam/test", transform=eval_transform)
test_dataset = PotsdamDataset(data_root="MMRSSeg/data/potsdam/test", transform=eval_transform)

train_loader = DataLoader(
    train_dataset, batch_size=train_batch_size, num_workers=4, pin_memory=True,
    persistent_workers=True, shuffle=True, drop_last=True,
)
val_loader = DataLoader(
    val_dataset, batch_size=val_batch_size, num_workers=4, pin_memory=True,
    persistent_workers=True, shuffle=False, drop_last=False,
)

layerwise_params = {
    "backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay),
}
if Dual_Branch:
    layerwise_params["dsmbackbone.*"] = dict(
        lr=dsmbackbone_lr, weight_decay=backbone_weight_decay
    )
net_params = utils.process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)

world_size = len(gpus) if isinstance(gpus, (list, tuple)) else 1
steps_per_epoch = max(1, (math.ceil(len(train_dataset) / world_size) // train_batch_size) // accumulate_n)
total_steps = max(1, steps_per_epoch * max_epoch)
warmup_steps = max(1, int(0.05 * total_steps))
min_lr_ratio = 0.0125  # 8e-4 -> 1e-5


def _warmup_cosine(step):
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


lr_scheduler_interval = "step"
lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_warmup_cosine)
