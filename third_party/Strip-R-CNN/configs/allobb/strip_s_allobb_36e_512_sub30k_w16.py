"""同 sub30k 方案，影像仍走 NFS，但把 dataloader 并发拉高（用延迟隐藏吃掉 NFS 慢）。"""
_base_ = './strip_s_allobb_36e_512_sub30k.py'
data = dict(workers_per_gpu=16, persistent_workers=True)
