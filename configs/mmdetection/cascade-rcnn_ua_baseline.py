_base_ = [
    './_base_/custom_model/cascade-rcnn.py',
    './_base_/datasets_config/ua_detrac_data.py'
]

load_from = 'https://download.openmmlab.com/mmdetection/v2.0/cascade_rcnn/cascade_mask_rcnn_r50_fpn_1x_coco/cascade_mask_rcnn_r50_fpn_1x_coco_20200203-9d4dcb24.pth'

optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001))

# 覆盖默认的运行钩子
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook', 
        interval=1,            # 依然每个 Epoch 评估并保存一次
        save_best='auto',      # 【灵魂所在】引擎会自动寻找 mAP 最高的 Epoch 并独立打上 best_xxx.pth 的标签
        max_keep_ckpts=3       # 【防爆护身符】最多只保留最近的 3 个 Epoch 权重。超出的会被自动物理删除！
    )
)