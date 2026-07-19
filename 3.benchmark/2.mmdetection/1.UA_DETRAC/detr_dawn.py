import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__name__)))

_base_ = [
    'mmdet::deformable_detr/deformable-detr_r50_16xb2-50e_coco.py',
]

from _base_.dawn_data import *

load_from = './work_dirs/detr_ua/best.pth'

model = dict(
    bbox_head=dict(num_classes=4)
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.000025, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2)
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=50, val_interval=5)

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=50,
        by_epoch=True,
        milestones=[40],
        gamma=0.1)
]

# resume = True