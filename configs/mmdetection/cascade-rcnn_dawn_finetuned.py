_base_ = [
    './_base_/custom_model/cascade-rcnn.py',
    './_base_/datasets_config/dawn_data.py'
]

load_from = '/workspace/outputs/mmdetection/cascade-rcnn_ua_baseline/best_coco_bbox_mAP_epoch_1.pth'

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=10, val_interval=1)

optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0001)
)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook', 
        interval=1,            
        save_best='auto',      
        max_keep_ckpts=3       
    )
)