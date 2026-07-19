_base_ = [
    './_base_/custom_model/fcos.py',
    './_base_/datasets_config/dawn_data.py'
]

load_from = './work_dirs/fcos_ua/best_coco_bbox_mAP_epoch_1.pth'

optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001))

