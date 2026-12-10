"""全量 176k @512，36 epoch，**检测照常训 + 场景分类头冻结**。

策略（按你的要求）：子集上把场景分支训到够用后，全量这一步直接冻结它——
  * `freeze_scene=True`：场景头参数 requires_grad=False、loss 权重 0 -> 完全不参与优化，
    也不往共享 backbone 回传梯度，检测训练和纯检测配置等价
  * 但 forward 里仍然出 scene_prob，所以**验证时照常打印场景分类指标**（免费监控）
  * `load_from` 指向子集训练的最佳 ckpt（场景头带权重热启动），跑前先填上

注意：全量训练时 backbone 会继续变，冻结的场景头可能缓慢失配；跑完用
`_refit_scene_head.py`（backbone 冻结、只重训场景头 1~2 epoch，约 30 分钟）重校准即可。
"""
_base_ = './strip_s_allobb_36e_512_sub30k_scene.py'

root = '/data1/wzh26/data/all_building_obb_detector/splits/'
FREEZE_SCENE = True
_norm = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=(512, 512), flip=False, transforms=[
        dict(type='RResize'),
        dict(type='Normalize', **_norm),
        dict(type='Pad', size_divisor=32),
        dict(type='DefaultFormatBundle'),
        dict(type='Collect', keys=['img']),
    ]),
]
SUBSET_CKPT = '/data1/wzh26/code/Strip-R-CNN/work_dirs/allobb_strip_s_36e_512_sub30k_scene/best_mAP_epoch_16.pth'

# 全量数据：train 176k；训练内用 val_sub4k（4002 张）评，每 4 epoch 一次
data = dict(
    train=dict(ann_file=root + 'train.rbox.json'),
    val=dict(ann_file=root + 'val_sub4k.rbox.json'),
    test=dict(ann_file=root + 'test.rbox.json'),
)

model = dict(freeze_scene=FREEZE_SCENE)

load_from = SUBSET_CKPT if FREEZE_SCENE else None
total_epochs = 36
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
lr_config = dict(policy='step', warmup='linear', warmup_iters=500,
                 warmup_ratio=1.0 / 3, step=[24, 33])

checkpoint_config = dict(interval=2, max_keep_ckpts=3)
custom_hooks = [
    dict(type='SceneEvalHook',
         val_cfg=dict(type='AllObbRBoxDatasetRetry',
                      ann_file=root + 'val_sub4k.rbox.json', img_prefix='',
                      filter_empty_gt=False, version='le90',
                      pipeline=test_pipeline),          # noqa: F821 由 base 注入
         samples_per_gpu=2, workers_per_gpu=8,
         interval=4, nproc=8, min_pos_instances=3, threshold=0.5),
]
work_dir = '/data1/wzh26/code/Strip-R-CNN/work_dirs/allobb_strip_s_36e_512_full_scene'
