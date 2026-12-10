"""Strip R-CNN (strip_s) 在 all_building_obb_detector 上的单卡 36 epoch 配置。

数据：/data1/wzh26/data/all_building_obb_detector/splits/{train,val,test}.rbox.json
      —— 224,307 图 / 3,357,169 旋转框，单类 building，含无建筑背景图（filter_empty_gt=False）
"""
_base_ = '../strip_rcnn/strip_rcnn_s_fpn_1x_dota_le90.py'
custom_imports = dict(imports=['configs.allobb.allobb_dataset'], allow_failed_imports=False)

root = '/data1/wzh26/data/all_building_obb_detector/splits/'
angle_version = 'le90'
img_scale = (1024, 1024)      # 想快就把这里和 pipeline 一起改成 (512, 512)
total_epochs = 36

model = dict(
    backbone=dict(
        init_cfg=dict(type='Pretrained',
                      checkpoint='/data1/wzh26/model_zoo/stripnet_s_pretrain.pth.tar'),
        norm_cfg=dict(type='BN', requires_grad=True)),      # 单卡用 BN，不用 SyncBN
    roi_head=dict(bbox_head=dict(num_classes=1)),
    train_cfg=dict(rpn=dict(allowed_border=-1)),            # 允许无目标图的负样本
    test_cfg=dict(rcnn=dict(score_thr=0.05, nms=dict(iou_thr=0.3), max_per_img=2000)))

img_norm_cfg = dict(mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RResize', img_scale=img_scale),
    dict(type='RRandomFlip', flip_ratio=[0.25, 0.25, 0.25],
         direction=['horizontal', 'vertical', 'diagonal'], version=angle_version),
    dict(type='PolyRandomRotate', rotate_ratio=0.5, angles_range=180, auto_bound=False,
         allow_negative=True, version=angle_version),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=img_scale, flip=False, transforms=[
        dict(type='RResize'),
        dict(type='Normalize', **img_norm_cfg),
        dict(type='Pad', size_divisor=32),
        dict(type='DefaultFormatBundle'),
        dict(type='Collect', keys=['img']),
    ]),
]

data = dict(
    samples_per_gpu=2, workers_per_gpu=4,
    train=dict(type='AllObbRBoxDataset', ann_file=root + 'train.rbox.json',
               img_prefix='', filter_empty_gt=False, pipeline=train_pipeline,
               version=angle_version),
    val=dict(type='AllObbRBoxDataset', ann_file=root + 'val.rbox.json',
             img_prefix='', filter_empty_gt=False, pipeline=test_pipeline,
             version=angle_version),
    test=dict(type='AllObbRBoxDataset', ann_file=root + 'test.rbox.json',
              img_prefix='', filter_empty_gt=False, pipeline=test_pipeline,
              version=angle_version),
)

# 单卡：base 的 AdamW lr=1e-4 对应 8 卡 × bs1，这里 bs2 × 1 卡 -> 1e-4 * 2/8
optimizer = dict(_delete_=True, type='AdamW', lr=0.000025,
                 betas=(0.9, 0.999), weight_decay=0.05)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(policy='step', warmup='linear', warmup_iters=500,
                 warmup_ratio=1.0 / 3,
                 step=[int(total_epochs * 2 / 3), int(total_epochs * 11 / 12)])
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)

checkpoint_config = dict(interval=1, max_keep_ckpts=6)
# val 有 2.4 万张，每轮都评太贵：每 3 个 epoch 评一次 + 最后再评
evaluation = dict(interval=3, metric='mAP', save_best='mAP', rule='greater', nproc=8)
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
work_dir = '/data1/wzh26/code/Strip-R-CNN/work_dirs/allobb_strip_s_36e'
