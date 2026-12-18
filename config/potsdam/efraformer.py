import torch
from catalyst import utils
from catalyst.contrib.nn import Lookahead
from torch.utils.data import DataLoader

from model.datasets.potsdam_dataset import CLASSES, PotsdamDataset, train_aug, val_aug
from model.losses.EFRAFormerLoss import EFRAFormerLoss
from model.models.EFRAFormer import AuxiliaryBandTransform, EFRAFormer


max_epoch = 105
train_batch_size = 4
val_batch_size = 4
accumulate_n = 1
lr = 6e-4
weight_decay = 0.01
backbone_lr = 6e-5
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

weights_name = "EFRAFormer"
weights_path = "model_weights/potsdam/{}".format(weights_name)
test_weights_name = "EFRAFormer"
log_name = "potsdam/{}".format(weights_name)
monitor = "val_F1"
monitor_mode = "max"
save_top_k = 2
save_last = True
check_val_every_n_epoch = 1
gpus = [0]
strategy = None
pretrained_ckpt_path = None
resume_ckpt_path = None

net = EFRAFormer(num_classes=num_classes)
loss = EFRAFormerLoss(ignore_index=ignore_index)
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
    shuffle=True, drop_last=True,
)
val_loader = DataLoader(
    val_dataset, batch_size=val_batch_size, num_workers=4, pin_memory=True,
    shuffle=False, drop_last=False,
)

layerwise_params = {
    "backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay),
}
if Dual_Branch:
    layerwise_params["dsmbackbone.*"] = dict(lr=backbone_lr, weight_decay=backbone_weight_decay)
net_params = utils.process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
