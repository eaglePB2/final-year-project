_base_ = [
    './_base_/custom_model/faster-rcnn.py',
    './_base_/datasets_config/dawn_data.py'
]

load_from = './work_dirs/faster_rcnn_ua_baseline/best_coco_bbox_mAP_epoch_1.pth'

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001)
)