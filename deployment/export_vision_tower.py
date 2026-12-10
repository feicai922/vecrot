"""Export the RADIO vision tower alone, for the distilled student backend.

The student never touches the language model or the projector, so shipping the
full 918M-parameter checkpoint to run it is wasteful:

    language_model        596,039,680 params   (310 tensors)  <- not needed
    vision_model          319,881,225 params   (294 tensors)  <- needed
    projector               2,099,200 params   (  4 tensors)  <- not needed
    visual_pos_embeddings      65,536 params   (  1 tensor )  <- not needed
    TOTAL                918,085,641 params

This writes a directory containing only ``vision_model.*`` (bf16), plus the
config bits the loader needs, so the student backend can start from a ~640MB
directory instead of a 1.8GB one.

Usage:
    python deployment/export_vision_tower.py \
        --src /data1/wzh26/vectorllm_v1 \
        --out vecrot/models/student/radio

The output directory is self-contained: ``vision_tower.safetensors`` +
``vision_config.json``. Load it with ``load_vision_tower``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil


def export(src: str, out: str) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    import torch

    os.makedirs(out, exist_ok=True)
    src_st = os.path.join(src, "model.safetensors")
    if not os.path.isfile(src_st):
        raise SystemExit(f"源目录缺 model.safetensors：{src_st}")

    tensors, n_params, n_skip = {}, 0, 0
    with safe_open(src_st, framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.startswith("vision_model."):
                n_skip += 1
                continue
            t = f.get_tensor(k)
            # bf16 keeps the file small; the tower is inference-only here.
            tensors[k] = t.to(torch.bfloat16) if t.is_floating_point() else t
            n_params += t.numel()

    dst_st = os.path.join(out, "vision_tower.safetensors")
    save_file(tensors, dst_st, metadata={"format": "pt"})

    # Carry over the vision config so the loader can rebuild the architecture
    # without the full checkpoint.
    cfg_src = os.path.join(src, "config.json")
    vision_cfg = None
    if os.path.isfile(cfg_src):
        with open(cfg_src, encoding="utf-8") as f:
            full = json.load(f)
        vision_cfg = full.get("vision_config")
        with open(os.path.join(out, "vision_config.json"), "w", encoding="utf-8") as f:
            json.dump(vision_cfg, f, indent=1, ensure_ascii=False)

    # Custom modelling code the tower needs (RADIO ships its own arch files).
    for name in os.listdir(src):
        if name.endswith(".py") or name in ("configuration_vectorllm.py",):
            shutil.copy2(os.path.join(src, name), os.path.join(out, name))

    size = os.path.getsize(dst_st)
    return {"tensors": len(tensors), "params": n_params, "skipped": n_skip,
            "bytes": size, "vision_config": bool(vision_cfg)}


def load_vision_tower(directory: str, device: str = "cuda:0"):
    """Rebuild the RADIO vision tower from an exported directory."""
    import torch

    from vectorllm.modeling import HFRADIOModel, HFRADIOConfig

    with open(os.path.join(directory, "vision_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tower = HFRADIOModel(HFRADIOConfig(**cfg))
    from safetensors.torch import load_file
    sd = load_file(os.path.join(directory, "vision_tower.safetensors"))
    missing, unexpected = tower.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"视觉塔权重不匹配：missing={len(missing)} unexpected={len(unexpected)}")
    return tower.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    info = export(a.src, a.out)
    print("导出完成：%s" % a.out)
    print("  张量 %d  参数 %.1fM  跳过 %d" % (info["tensors"], info["params"] / 1e6,
                                             info["skipped"]))
    print("  vision_tower.safetensors %.0f MB" % (info["bytes"] / 1e6))
    print("  vision_config.json %s" % ("已写出" if info["vision_config"] else "缺失"))


if __name__ == "__main__":
    main()
