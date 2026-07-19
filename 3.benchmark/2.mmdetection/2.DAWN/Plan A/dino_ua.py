_base_ = [
    'mmdet::dino/dino-4scale_r50_8xb2-12e_coco.py'
]

# 官方预训练权重
load_from = 'best_model/dino_best.pth'

model = dict(
    bbox_head=dict(num_classes=4)
)

# 覆盖必要的参数以适应你的硬件
DATA_ROOT = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\dawn" # 【重要】改为你的绝对路径

dataset_type = 'CocoDataset' # 明确指定使用 COCO 格式
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=True), # 必须与训练时的尺度一致
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True), # 测试集一般需要标注来计算 mAP
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]

test_dataloader = dict(
    batch_size=2,        # 验证集 batch 更小，保显存
    num_workers=1,
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo,
        ann_file='coco_annotations/dawn_test_coco.json',
        data_prefix=dict(img='images/'),
        pipeline=test_pipeline))

test_evaluator = dict(type='CocoMetric', ann_file=DATA_ROOT + '/coco_annotations/dawn_test_coco.json', metric='bbox')

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=75,             # 匹配总轮数
        by_epoch=True,
        milestones=[60],    # 在第 60 轮的时候将学习率降低 10 倍 (原来可能是 40 轮)
        gamma=0.1)
]