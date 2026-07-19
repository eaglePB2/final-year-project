# 继承基准配置 (这里使用的是经典的 R-50 FPN)
_base_ = [
    'mmdet::deformable_detr/deformable-detr_r50_16xb2-50e_coco.py'
]

# load_from = 'https://download.openmmlab.com/mmdetection/v3.0/deformable_detr/deformable-detr_r50_16xb2-50e_coco/deformable-detr_r50_16xb2-50e_coco_20221029_210934-6bc7d21b.pth'

model = dict(
    bbox_head=dict(num_classes=4)
)

# 覆盖必要的参数以适应你的硬件
DATA_ROOT = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\UA-DETRAC" # 【重要】改为你的绝对路径

dataset_type = 'CocoDataset' # 明确指定使用 COCO 格式
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    # 强制将所有图片 Resize 到统一大小，例如 640x640 或 800x800
    dict(type='Resize', scale=(640, 640), keep_ratio=True), 
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='PackDetInputs')
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    # 验证集也必须统一尺寸，否则会报错
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=True), # 必须与训练时的尺度一致
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True), # 测试集一般需要标注来计算 mAP
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]




train_dataloader = dict(
    batch_size=2,        # 【保命设置】不要开 8，Cascade R-CNN 甚至可能要降到 2
    num_workers=0,       # 【绝对限制】Windows下设为 0，防止内存复制死机
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo,
        ann_file='coco_annotations/instances_train.json',
        data_prefix=dict(img='images/train/'),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=2,        # 验证集 batch 更小，保显存
    num_workers=0,
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo,
        ann_file='coco_annotations/instances_val.json',
        data_prefix=dict(img='images/val/'),
        pipeline=val_pipeline))

test_dataloader = dict(
    batch_size=2,        # 验证集 batch 更小，保显存
    num_workers=0,
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo,
        ann_file='coco_annotations/instances_test.json',
        data_prefix=dict(img='images/test/'),
        pipeline=test_pipeline))

# 优化器设置（根据基准 review 修改）
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001))

val_evaluator = dict(type='CocoMetric', ann_file=DATA_ROOT + '/coco_annotations/instances_val.json', metric='bbox')
test_evaluator = val_evaluator

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=75, val_interval=5) # 缩减到30轮，每5轮验证一次，加快测试进度


param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=75,             # 匹配总轮数
        by_epoch=True,
        milestones=[60],    # 在第 60 轮的时候将学习率降低 10 倍 (原来可能是 40 轮)
        gamma=0.1)
]


load_from = None 
resume = True