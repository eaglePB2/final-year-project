import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__name__)))

_base_ = [
    'mmdet::fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py'
]

from _base_.ua_detrac_data import *

load_from = 'https://download.openmmlab.com/mmdetection/v2.0/fcos/fcos_r50_caffe_fpn_gn-head_1x_coco/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth'

model = dict(
    bbox_head=dict(
        num_classes=4  # 只有一层 head，直接覆盖即可
    )
)

optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001))

