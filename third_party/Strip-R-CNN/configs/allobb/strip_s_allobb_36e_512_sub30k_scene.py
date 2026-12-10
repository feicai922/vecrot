"""30k 子集 + 512 输入 + 36 epoch，**检测 + 场景分类联合训练**。

与 `strip_s_allobb_36e_512_sub30k_w16.py` 的区别：
  * 模型换成 `StripRCNNScene`（Strip R-CNN + 共用 FPN 特征的瓦片级二分类头）
  * 训练日志多一条 `loss_scene_cls`（权重 0.2）
  * 默认 EvalHook 关掉，改用 `SceneEvalHook`：**每 2 个 epoch 同时输出
    mAP + scene accuracy/precision/recall/F1 + sparse_recall**（写 scene_metrics.jsonl）
    训练内快评用 val_sub1k（1000 张，约 4 分钟一轮）；完整 val/test 用 run_test_scene.sh 评

分类标签口径（与 gzda 一致，在几何增强后按框数生成）：
  0 个框 -> 无建筑；>=3 个框 -> 有建筑；1~2 个框 -> 忽略（旋转裁剪后标签不可靠）
本数据集 1~2 框瓦片约占 14%，另用 sparse_recall 单独统计其召回。
"""
_base_ = './strip_s_allobb_36e_512_sub30k_w16.py'
custom_imports = dict(
    imports=['configs.allobb.allobb_dataset', 'configs.allobb.robust_io',
             'configs.allobb.scene_branch', 'configs.allobb.scene_eval_hook'],
    allow_failed_imports=False)

root = '/data1/wzh26/data/all_building_obb_detector/splits/'
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375], to_rgb=True)
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=(512, 512), flip=False, transforms=[
        dict(type='RResize'),
        dict(type='Normalize', **img_norm_cfg),
        dict(type='Pad', size_divisor=32),
        dict(type='DefaultFormatBundle'),
        dict(type='Collect', keys=['img']),
    ]),
]

model = dict(
    type='StripRCNNScene',
    scene_head=dict(in_channels=256, num_levels=5, hidden_channels=512,
                    dropout=0.1, loss_weight=0.2, min_pos_instances=3))

# 单张坏图/ NFS 抖动不再让训练崩掉：换 index 重试
data = dict(train=dict(type='AllObbRBoxDatasetRetry'),
            val=dict(type='AllObbRBoxDatasetRetry', pipeline=test_pipeline),
            test=dict(type='AllObbRBoxDatasetRetry', pipeline=test_pipeline))

# mmrotate 的 train.py 不支持 evaluation=None（会对 None 取下标），这里用一个永不触发的
# interval 关掉默认 EvalHook；真正的「mAP + 场景指标」由下面的 SceneEvalHook 输出。
evaluation = dict(interval=1000000, metric='mAP', save_best=None)
custom_hooks = [
    dict(type='SceneEvalHook',
         val_cfg=dict(type='AllObbRBoxDatasetRetry',
                      ann_file=root + 'val_sub1k.rbox.json', img_prefix='',
                      filter_empty_gt=False, version='le90', pipeline=test_pipeline),
         samples_per_gpu=2, workers_per_gpu=8,
         interval=2, nproc=8, min_pos_instances=3, threshold=0.5),
]
work_dir = '/data1/wzh26/code/Strip-R-CNN/work_dirs/allobb_strip_s_36e_512_sub30k_scene'
