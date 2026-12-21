#!/usr/bin/env python
"""生成「网盘模型包」目录骨架（仅 Strip-R-CNN + LeJEPA J15）。

    python deployment/build_models_package.py --out "D:/上传/vecrot-models" --zip

产出 ``<out>/models/``：解压后放到 ``vecrot/models/`` 即可使用。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from backend.contracts import model_registry as mr      # noqa: E402
from deployment.migrate_model_folders import LEGACY     # noqa: E402

#: 模型资产目录（本分支仅保留 Strip-R-CNN + LeJEPA J15）
ASSET_DIRS = {
    "strip-r-cnn": (
        "多域 Strip-R-CNN-S 检测权重（allobb 12 epoch）",
        ["best_mAP_epoch_12.pth（约 175 MB）"],
    ),
    "lejepa_j15": (
        "LeJEPA J15 轮廓权重（work_dirs/lejepa_mix_28ep/j_best）",
        ["trainable.pt（约 123 MB）", "arch.json", "meta.json",
         "tokenizer.json", "tokenizer_config.json", "added_tokens.json",
         "special_tokens_map.json", "chat_template.jinja"],
    ),
    "lejepa_vits16_pretrain": (
        "LeJEPA ViT-S/16 预训练视觉塔（model_zoo/lejepa-vits16-pretrain-in1k）",
        ["model.safetensors（约 102 MB）", "config.json", "preprocessor_config.json"],
    ),
}


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def build_full(out_root: str) -> str:
    """模型包骨架：目录结构 + model.json + 说明；权重留空待拷。"""
    full = os.path.join(out_root, "models")
    if os.path.isdir(full):
        shutil.rmtree(full)

    for name, (desc, files) in ASSET_DIRS.items():
        write_text(os.path.join(full, name, "放权重.txt"),
                   f"{desc}\n\n本目录应包含：\n"
                   + "".join(f"  - {f}\n" for f in files))

    for folder, spec in LEGACY.items():
        write_json(os.path.join(full, folder, mr.SPEC_FILENAME), spec)

    readme = """# vecrot 模型包（Strip-R-CNN + LeJEPA J15）

解压后放到 `vecrot/models/`（或 `VECROT_MODELS_ROOT` / manifest `models_root` 指向的位置）：

```text
models/
├─ strip_s_multidomain/     # model.json（默认组合）
├─ strip-r-cnn/             # best_mAP_epoch_12.pth（约 175 MB）
├─ lejepa_j15/              # trainable.pt + arch.json + tokenizer（约 123 MB）
└─ lejepa_vits16_pretrain/  # model.safetensors + config.json（约 102 MB）
```

合计约 400 MB。拷完后运行：

```powershell
python -X utf8 deployment\\verify_models.py
python -X utf8 install.py
```
"""
    write_text(os.path.join(full, "README-模型包.md"), readme)
    return full


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成网盘模型包目录（models/）")
    ap.add_argument("--out", required=True, help="输出根目录；脚本在其中建 models/")
    ap.add_argument("--zip", action="store_true", help="顺手压成 models.zip")
    args = ap.parse_args(argv)

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    models_dir = build_full(out)
    count = sum(len(files) for _r, _d, files in os.walk(models_dir))
    print(f"已生成 {models_dir}（{count} 个文件）")
    if args.zip:
        archive = shutil.make_archive(os.path.join(out, "models"), "zip",
                                      root_dir=out, base_dir="models")
        print(f"已压缩 {archive}（{os.path.getsize(archive) / 1024:.0f} KB，"
              "解压后得到 models/）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
