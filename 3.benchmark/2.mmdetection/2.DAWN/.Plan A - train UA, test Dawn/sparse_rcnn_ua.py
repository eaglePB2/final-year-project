# 1. 继承纯正的 Sparse R-CNN 基准配置
_base_ = [
    'mmdet::sparse_rcnn/sparse-rcnn_r50_fpn_1x_coco.py'
]

# 2. 覆盖你的 DAWN 数据集绝对路径 (请确保这里是你真实的 DAWN 路径)
DATA_ROOT = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\dawn"

dataset_type = 'CocoDataset'
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))

# 3. 优雅地覆盖 6 级 DIIHead 的类别数 (少写废话)
num_classes = 4
model = dict(
    roi_head=dict(
        num_stages=6,
        bbox_head=[dict(type='DIIHead', num_classes=num_classes) for _ in range(6)]
    )
)

# 4. 纯粹的测试数据流水线
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(640, 640), keep_ratio=True), 
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]

# 5. 测试数据加载器
test_dataloader = dict(
    batch_size=2,        # Sparse R-CNN 比较吃显存，保持 2
    num_workers=0,       # Windows 防卡死
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo, 
        ann_file='coco_annotations/dawn_test_coco.json', # 指向你之前转换好的 DAWN 测试集 JSON
        data_prefix=dict(img='images/'),            # 指向 DAWN 测试集图片目录
        test_mode=True,
        pipeline=test_pipeline
    )
)

# 6. 测试评测器 (必须明确指向测试集的 JSON，不要再和 Val 搞混了)
test_evaluator = dict(
    type='CocoMetric',
    ann_file=DATA_ROOT + '/coco_annotations/dawn_test_coco.json', 
    metric='bbox',
    format_only=False
)

# 7. 激活测试循环
test_cfg = dict(type='TestLoop')

