# 继承基准配置 (这里使用的是经典的 R-50 FPN)
_base_ = [
    'mmdet::sparse_rcnn/sparse-rcnn_r50_fpn_1x_coco.py',
]

# 覆盖必要的参数以适应你的硬件
DATA_ROOT = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\UA-DETRAC" # 【重要】改为你的绝对路径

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
        ann_file='coco_annotations/instances_test.json',
        data_prefix=dict(img='images/test/'),
        pipeline=test_pipeline))


test_evaluator = dict(type='CocoMetric', ann_file=DATA_ROOT + '/coco_annotations/instances_val.json', metric='bbox')

test_cfg = dict(type='TestLoop')

num_classes = 4
model = dict(
    roi_head=dict(
        num_stages=6,
        bbox_head=[dict(type='DIIHead', num_classes=num_classes) for _ in range(6)]
    )
)