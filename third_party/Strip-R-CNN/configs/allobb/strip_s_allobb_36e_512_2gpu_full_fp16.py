"""域内全量 run 第三次启动：fp16 动态 loss scale 防 NaN。

时间线：
  v1 (bs8×2, lr 2e-4)      -> epoch 7 NaN（单 batch 出 inf，grad_clip 把 inf 裁成 nan 污染全部权重）
  v2 (从 ep4 权重, lr 1e-4) -> epoch 12 iter1000 NaN，同样一步崩（iter950 正常，iter1000 全 nan）
                              此后空转 11 小时没被发现（进程还活着，只是 loss 全是 nan）

结论：降 lr 并不能避免，根因是**个别样本经旋转增强后框退化，回归编码器除零产生 inf**。
用 fp16 动态 loss scale：检测到 inf/nan 梯度的 step 会被自动跳过（loss scale 自动回退），
不会污染权重，是这类"单 batch 爆掉"的标准兜底。

⚠️ 不能复用旧 work_dir + --auto-resume：那里 latest.pth 已是 NaN 权重。
"""
_base_ = './strip_s_allobb_36e_512_full_scene_2gpu.py'

CKPT = ('/data1/wzh26/code/Strip-R-CNN/work_dirs/'
        'allobb_strip_s_36e_512_2gpu_full_resume/best_mAP_epoch_4.pth')  # mAP 0.7506（干净）
load_from = CKPT

fp16 = dict(loss_scale='dynamic')          # inf/nan 的 batch 自动跳过
optimizer = dict(lr=0.0001)
# 2026-11-18 调整：机器被其他用户占满（GPU0 上有别人 10GB 作业，节点上 42 个训练进程），
# 实测掉到 1.2~2.9 s/iter（原 0.39）。而且 ckpt interval=2 导致每次崩溃丢失 1~2 轮。
# 改动：总轮数 32 -> 12（30k 子集实验显示 24 轮后收益 <1 个点），每轮存 ckpt，每 2 轮验证。
total_epochs = 12
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
lr_config = dict(policy='step', warmup='linear', warmup_iters=200,
                 warmup_ratio=1.0 / 3, step=[8, 11])
checkpoint_config = dict(interval=1, max_keep_ckpts=4)
work_dir = '/data1/wzh26/code/Strip-R-CNN/work_dirs/allobb_strip_s_36e_512_2gpu_full_fp16'

_root = '/data1/wzh26/data/all_building_obb_detector/splits/'
_norm = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
_tp = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=(512, 512), flip=False, transforms=[
        dict(type='RResize'), dict(type='Normalize', **_norm),
        dict(type='Pad', size_divisor=32), dict(type='DefaultFormatBundle'),
        dict(type='Collect', keys=['img'])]),
]
custom_hooks = [
    dict(type='SceneEvalHook',
         val_cfg=dict(type='AllObbRBoxDatasetRetry', ann_file=_root + 'val_sub1k.rbox.json',
                      img_prefix='', filter_empty_gt=False, version='le90', pipeline=_tp),
         samples_per_gpu=2, workers_per_gpu=8, interval=2, nproc=8,
         min_pos_instances=3, threshold=0.5),
]
