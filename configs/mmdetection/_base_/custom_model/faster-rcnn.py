_base_ = [
    'mmdet::_base_/models/faster-rcnn_r50_fpn.py',
    # 'mmdet::_base_/datasets/coco_detection.py', # - model (overridden by our custom dataset)
    'mmdet::_base_/schedules/schedule_1x.py', # - schedule
    'mmdet::_base_/default_runtime.py' # - runtime
]

num_classes = 4

model = dict(
    roi_head=dict(
        bbox_head=dict(
            num_classes=num_classes
        )
    )
)