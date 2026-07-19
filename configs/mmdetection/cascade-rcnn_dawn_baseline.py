import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__name__)))

_base_ = [
    './_base_/custom_model/cascade-rcnn.py',
    './_base_/datasets/dawn_data.py'
]

load_from = './work_dirs/cascade_rcnn_ua/best.pth'

optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001))