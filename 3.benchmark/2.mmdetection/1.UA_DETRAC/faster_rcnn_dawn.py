import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__name__)))

_base_ = [
    'mmdet::_base_/models/faster-rcnn_r50_fpn.py',
]

from _base_.dawn_data import *

load_from = './work_dirs/faster_rcnn_ua/best.pth'

model = dict(
    roi_head=dict(
        bbox_head=dict(
            num_classes=4
        )
    )
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001)
)