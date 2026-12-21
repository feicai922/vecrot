# Vecrot — QGIS 建筑提取插件（Strip-R-CNN + LeJEPA J15）

在 QGIS 中框选影像区域，通过常驻推理服务完成 **多域 Strip-R-CNN 旋转框检测** 与 **LeJEPA J15 轮廓生成**，检测一块即送一块出轮廓并实时写回 QGIS 预览，最终输出 `boxes.gpkg`（检测框）与 `buildings.gpkg`（建筑轮廓）。

支持 Windows 本地部署。检测与轮廓模型各自在独立 conda 环境中常驻运行，不向 QGIS Python 安装任何推理依赖。

## 安装

### 1. 克隆仓库并放好模型

```powershell
git clone https://github.com/feicai922/vecrot.git
Set-Location .\vecrot
```

从 [百度网盘下载 models-1221](https://pan.baidu.com/s/1T5EE3r2j96Jaz_fT9XjC6A?pwd=m8vp)（提取码 `m8vp`，仅保留 Strip-R-CNN + LeJEPA J15，共约 **400 MB**）。**下载后请将文件夹 `models-1221` 重命名为 `models`**，再放到仓库的 `vecrot/models/`：

```text
vecrot/                        # 仓库根目录（git clone 得到）
├─ install.py   uninstall.py
├─ backend/     vecrot_qgis/  vecrot/lib/vectorllm_v2/
├─ third_party/Strip-R-CNN/    # 检测源码（随 GitHub）
└─ vecrot/
   └─ models/                  # ← models-1221 重命名为 models 后放这里
      ├─ strip_s_multidomain/     # model.json（默认组合）
      ├─ strip-r-cnn/             # best_mAP_epoch_12.pth（约 175 MB）
      ├─ lejepa_j15/              # trainable.pt + arch.json + tokenizer（约 123 MB）
      └─ lejepa_vits16_pretrain/  # model.safetensors + config.json（约 102 MB）
```

不要放成 `vecrot/models/models-1221/` 或 `vecrot/models/models/`。如需把模型放在仓库外，可设置 `VECROT_MODELS_ROOT` 或修改 `deployment/manifest.json` 的 `models_root`。

### 2. 建立运行环境

需要 QGIS 3.x、NVIDIA 显卡及三个独立 conda 环境：

| 环境 | Python | 用途 |
|---|---|---|
| `vecrot-geo` | 3.11 | 协调器、影像读取、坐标转换、矢量导出 |
| `vecrot-det` | 3.9 | 多域 Strip-R-CNN 旋转框检测 |
| `vecrot-vllm` | 3.11 | LeJEPA J15 轮廓生成 |

按 [环境安装教程](docs/安装教程-自建环境.md) 建好环境；安装脚本不负责下载模型或创建环境。

### 3. 安装插件

关闭 QGIS，在仓库根目录使用外部 Python 执行：

```powershell
python -X utf8 install.py
```

脚本会检查三个环境与模型文件、生成 `deployment/manifest.json`、安装薄插件到 QGIS profile 并同步注册表路径。更新代码后重新运行同一命令即可。

## 使用（预加载 + 实时流水线）

1. 在 QGIS 中加载带地理参考的本地影像，打开 Vecrot 面板。
2. 先点击 **「加载环境/模型」**：后台启动常驻 `backend.cli serve` 服务，把 Strip-R-CNN 与 LeJEPA J15 各自在独立环境中加载常驻（首次加载几十秒，只需加载一次）。
3. 框选 AOI 后点击 **「开始提取」**：立即复用已加载模型开始检测，检测完一个窗口立即送入轮廓队列并实时把中间成果写入 QGIS 图层（`Vecrot 实时 <job_id>`）。
4. 作业完成后自动移除实时预览图层，加载最终 `boxes.gpkg` 与 `buildings.gpkg`，并在日志输出轮廓质检汇总（覆盖率/凹陷/超框）。
5. 切换模型搭配后需要重新点击「加载环境/模型」；关闭 QGIS 或卸载插件会自动回收常驻子进程。

## 卸载

关闭 QGIS，在仓库根目录执行：

```powershell
python -X utf8 uninstall.py
```

只卸载 QGIS 插件文件（备份保留），不删除 conda 环境、模型、源码或已有成果。

## 详细说明

- [模型包结构与校验](docs/模型下载.md)
- [环境安装与排错](docs/安装教程-自建环境.md)
- [自检、开发调试及指定 QGIS profile](docs/插件安装卸载与本机调试.md)
- [技术状态与实测记录](docs/STATUS.md)

## 许可与致谢

项目代码许可见 [LICENSE](LICENSE)，第三方源码遵循 [Strip-R-CNN LICENSE](third_party/Strip-R-CNN/LICENSE)。
