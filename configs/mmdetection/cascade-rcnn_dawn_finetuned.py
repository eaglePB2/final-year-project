import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__name__)))

_base_ = [
    './_base_/custom_model/cascade-rcnn.py',
    './_base_/datasets/dawn_data.py'
]

load_from = 'best_model/cascade_rcnn_best.pth'

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=10, val_interval=1)

# 优化器设置（根据基准 review 修改）
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0001)
)