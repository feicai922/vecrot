"""两张 4090 并行（DDP），显存/算力吃满。

* 每卡 bs=8 -> 全局 bs=16，lr 线性缩放 2.5e-5 × 8 = 2e-4
  （实测 bs8 单卡 0.311 s/iter = 25.7 img/s；bs16 单卡 0.59 s/iter = 27 img/s
   几乎不涨吞吐只吃显存，所以「每卡 bs8 + 双卡」才是吞吐最优解）
* iters/epoch = 176214 / 16 = 11,013；每卡显存约 11.7GB / 24GB
* dataloader 每卡 16 worker（共 32），避免 NFS 读成为瓶颈
* 场景头仍冻结（loss_scene_cls 恒 0，验证照常出分类指标）
"""
_base_ = './strip_s_allobb_36e_512_full_scene.py'

data = dict(samples_per_gpu=8, workers_per_gpu=16)
optimizer = dict(lr=0.0002)
lr_config = dict(policy='step', warmup='linear', warmup_iters=500,
                 warmup_ratio=1.0 / 3, step=[24, 33])
work_dir = '/data1/wzh26/code/Strip-R-CNN/work_dirs/allobb_strip_s_36e_512_full_scene_2gpu'
