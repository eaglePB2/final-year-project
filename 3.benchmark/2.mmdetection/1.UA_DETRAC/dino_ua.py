import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__name__)))

_base_ = [
    'mmdet::dino/dino-4scale_r50_8xb2-12e_coco.py',
]

from _base_.ua_detrac_data import *

load_from = 'https://download.openmmlab.com/mmdetection/v3.0/dino/dino-4scale_r50_8xb2-12e_coco/dino-4scale_r50_8xb2-12e_coco_20221202_182705-55b2bba2.pth'

model = dict(
    bbox_head=dict(num_classes=4)
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0000125, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)})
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