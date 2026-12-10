"""域内全量 run 第四次启动：挪到 gpu5（gpu7 的 GPU0 被别人 10GB 作业占满、ssh 也不可达）。

从 fp16 run 的 epoch_4 权重（val mAP 0.7503）续训，总共 12 epoch（step=[8,11]）。
其余与 fp16 版一致：AdamW lr 1e-4、bs8、512 输入、场景头冻结、fp16 动态 loss scale。
"""
_base_ = './strip_s_allobb_36e_512_2gpu_full_fp16.py'

load_from = ('/data1/wzh26/code/Strip-R-CNN/work_dirs/'
             'allobb_strip_s_36e_512_2gpu_full_fp16/epoch_4.pth')
work_dir = '/data1/wzh26/code/Strip-R-CNN/work_dirs/allobb_strip_s_12e_2gpu_gpu5'
checkpoint_config = dict(interval=1, max_keep_ckpts=4)
