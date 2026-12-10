"""30k 分层子集 + 512 输入的 36 epoch 单卡方案（先用它验证链路与 mAP 曲线）。

train: splits/train_sub30k.rbox.json（30,000 图 / 462,526 旋转框，按 源×有/无建筑 分层）
val  : splits/val_sub4k.rbox.json（4,000 图，训练中每 2 epoch 快评；最终用完整 test 集评）
"""
_base_ = './strip_s_allobb_36e_512.py'

root = '/data1/wzh26/data/all_building_obb_detector/splits/'
data = dict(
    train=dict(ann_file=root + 'train_sub30k.rbox.json'),
    val=dict(ann_file=root + 'val_sub4k.rbox.json'),
    test=dict(ann_file=root + 'test.rbox.json'),
)
# 15,000 iters/epoch @bs2；每 2 epoch 在 4k val 上快评并保存最优
evaluation = dict(interval=2, metric='mAP', save_best='mAP', rule='greater', nproc=8)
checkpoint_config = dict(interval=2, max_keep_ckpts=3)
work_dir = '/data1/wzh26/code/Strip-R-CNN/work_dirs/allobb_strip_s_36e_512_sub30k'
