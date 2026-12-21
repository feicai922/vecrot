"""模型文件夹注册表的测试（不需要 GPU / torch / QGIS）。

守的是「一个文件夹 = 一个模型」这套新约定的每一环：

* ``model.json`` 的字段校验（非法内容要报出来，而不是猜）
* 路径写法（相对文件夹 / ``repo:`` / ``models:`` / 绝对）
* 扫描与排序、跳过与原因
* 迁移脚本能把老目录补成新约定
* ``to_job_fields()`` 会把 repo / options 带进 job.json
* 两份镜像逐字节一致
* 后端工厂与环境角色能被 rio_detr 正确路由
"""
from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import make_model_folder, plugin_parent   # noqa: E402

sys.path.insert(0, plugin_parent())

from backend.contracts import model_registry as mr   # noqa: E402


# ------------------------------------------------------------------ 构造


def _strip_spec(**over):
    spec = {
        "spec_version": 1,
        "key": "strip_s_fusion",
        "label": "融合数据集 · Strip-R-CNN-S",
        "backend": "strip_s_gzda",
        "num_classes": 1,
        "repo": "repo:third_party/Strip-R-CNN",
        "weights": "best.pth",
        "config": "src:configs/gzda/strip_s_gzda.py",
        "detector_options": {"score_thr": 0.05, "nms_iou": 0.3},
    }
    spec.update(over)
    return spec


def _rio_spec(**over):
    spec = {
        "spec_version": 1,
        "key": "rio_gzda",
        "label": "RiO-DETRv2-X（gzda 融合数据）",
        "backend": "rio_detr",
        "num_classes": 1,
        "repo": "repo:third_party/RiO-DETRv2",
        "weights": "last.pth",
        "config": "riov2_hgnetv2_x_gzda.yml",
        "detector_options": {"score_thr": 0.4},
    }
    spec.update(over)
    return spec


# ------------------------------------------------------------------ 字段校验


def test_minimal_spec_parses(tmp_path):
    folder = make_model_folder(str(tmp_path), "strip_s_fusion", _strip_spec(),
                               {"best.pth": 16})
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    assert preset.key == "strip_s_fusion"
    assert preset.backend == "strip_s_gzda"
    assert preset.num_classes == 1
    assert preset.detector_options["score_thr"] == 0.05
    assert preset.spec_error == ""


def test_key_defaults_to_folder_name(tmp_path):
    spec = _strip_spec()
    spec.pop("key")
    folder = make_model_folder(str(tmp_path), "my_strip", spec, {"best.pth": 16})
    assert mr.load_spec(folder, REPO, str(tmp_path)).key == "my_strip"


@pytest.mark.parametrize("bad,needle", [
    ({"backend": "not_a_backend"}, "未知 backend"),
    ({"backend": ""}, "缺少 backend"),
    ({"num_classes": 0}, "num_classes"),
    ({"num_classes": "1"}, "num_classes"),
    ({"spec_version": 99}, "spec_version"),
    ({"detector_options": {"score_thr": {"nested": 1}}}, "detector_options"),
    ({"label": 42}, "label"),
    ({"weights": 123}, "路径必须是字符串"),
    ({"order": "first"}, "order"),
    ({"enabled": "yes"}, "enabled"),
])
def test_bad_spec_is_rejected(tmp_path, bad, needle):
    spec = _strip_spec(**bad)
    folder = make_model_folder(str(tmp_path), "bad", spec, {"best.pth": 16})
    with pytest.raises(mr.ModelSpecError) as exc:
        mr.load_spec(folder, REPO, str(tmp_path))
    assert needle in str(exc.value)


def test_missing_required_role_reported_not_crashed(tmp_path):
    spec = _strip_spec()
    spec.pop("weights")
    folder = make_model_folder(str(tmp_path), "no_weights", spec)
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    assert not preset.is_available()
    assert any("权重" in m for m in preset.missing())


def test_missing_file_on_disk_is_reported(tmp_path):
    folder = make_model_folder(str(tmp_path), "no_pth", _strip_spec())
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    assert not preset.is_available()
    assert any("权重" in m for m in preset.missing())


# ------------------------------------------------------------------ 路径解析


def test_path_forms(tmp_path):
    folder = os.path.join(str(tmp_path), "f")
    os.makedirs(folder)
    assert mr.resolve_path("best.pth", folder, REPO, str(tmp_path)) == \
        os.path.normpath(os.path.join(folder, "best.pth"))
    assert mr.resolve_path(".", folder, REPO, str(tmp_path)) == os.path.normpath(folder)
    assert mr.resolve_path("repo:configs/gzda/x.py", folder, REPO, str(tmp_path)) == \
        os.path.normpath(os.path.join(REPO, "configs/gzda/x.py"))
    assert mr.resolve_path("models:other/best.pth", folder, REPO, str(tmp_path)) == \
        os.path.normpath(os.path.join(str(tmp_path), "other/best.pth"))
    # 必须是各平台真的绝对路径：`os.path.join(os.sep, "tmp")` 在 Windows 上得到
    # `\tmp`，没有盘符，os.path.isabs 判 False，会走到「相对文件夹」分支。
    abs_path = os.path.abspath(os.path.join(folder, "..", "abs.pth"))
    assert os.path.isabs(abs_path)
    assert mr.resolve_path(abs_path, folder, REPO, str(tmp_path)) == \
        os.path.normpath(abs_path)


def test_src_prefix_resolves_against_declared_repo(tmp_path):
    """``src:`` 相对模型声明的源码树，而不是仓库根或文件夹。"""
    repo_dir = os.path.join(str(tmp_path), "src_tree")
    os.makedirs(repo_dir)
    folder = os.path.join(str(tmp_path), "f")
    os.makedirs(folder)
    got = mr.resolve_path("src:configs/gzda/x.py", folder, REPO, str(tmp_path),
                          src_root=repo_dir)
    assert got == os.path.normpath(os.path.join(repo_dir, "configs/gzda/x.py"))
    # 没声明 repo 却用 src: → 明确报错
    with pytest.raises(mr.ModelSpecError):
        mr.resolve_path("src:x.py", folder, REPO, str(tmp_path))


def test_empty_path_is_none(tmp_path):
    assert mr.resolve_path("", str(tmp_path), REPO, str(tmp_path)) is None
    assert mr.resolve_path(None, str(tmp_path), REPO, str(tmp_path)) is None


def test_all_resolved_paths_are_absolute(tmp_path):
    folder = make_model_folder(str(tmp_path), "abs_check", _strip_spec(),
                               {"best.pth": 16},
                               spec_name="model.json")
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    for role, path in preset.files.items():
        assert os.path.isabs(path), f"{role} 不是绝对路径：{path}"


# ------------------------------------------------------------------ 扫描


def test_scan_sorts_and_reports(tmp_path):
    root = str(tmp_path)
    make_model_folder(root, "b_second", _strip_spec(key="second", order=20),
                      {"best.pth": 16})
    make_model_folder(root, "a_first", _strip_spec(key="first", order=10),
                      {"best.pth": 16})
    make_model_folder(root, "c_default", _strip_spec(key="third"),
                      {"best.pth": 16})
    # 没有 model.json 的目录 → skipped，且原因说得清
    os.makedirs(os.path.join(root, "legacy_nojson"))
    presets, skipped = mr.scan(root, REPO)
    assert [p.key for p in presets] == ["first", "second", "third"]
    assert any("model.json" in s["reason"] for s in skipped)
    assert any(s["folder"].endswith("legacy_nojson") for s in skipped)


def test_scan_skips_disabled_and_hidden(tmp_path):
    root = str(tmp_path)
    make_model_folder(root, "off", _strip_spec(key="off", enabled=False),
                      {"best.pth": 16})
    make_model_folder(root, "_private", _strip_spec(key="hidden"), {"best.pth": 16})
    presets, skipped = mr.scan(root, REPO)
    assert presets == []
    assert any("enabled=false" in s["reason"] for s in skipped)


def test_scan_deduplicates_keys(tmp_path):
    root = str(tmp_path)
    make_model_folder(root, "dup_a", _strip_spec(key="same", order=1), {"best.pth": 16})
    make_model_folder(root, "dup_b", _strip_spec(key="same", order=2), {"best.pth": 16})
    presets, skipped = mr.scan(root, REPO)
    assert len(presets) == 1
    assert any("重复" in s["reason"] for s in skipped)


def test_scan_missing_root_is_empty_not_error(tmp_path):
    presets, skipped = mr.scan(os.path.join(str(tmp_path), "nope"), REPO)
    assert presets == [] and skipped == []


def test_builtin_vector_only_present(tmp_path):
    builtin = mr.builtin_presets(str(tmp_path), REPO)
    assert [p.key for p in builtin] == ["vector_only"]
    assert builtin[0].backend == "jsonl"


def test_describe_exposes_role_labels(tmp_path):
    """面板显示"权重/配置/源码"的中文名由 describe() 提供，别让 UI 自己猜 key。"""
    folder = make_model_folder(str(tmp_path), "s", _strip_spec(),
                               {"best.pth": 16})
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    info = preset.describe()
    assert set(info["files"]) == {"weights", "config", "repo"}
    assert info["files"]["weights"]["label"] == "权重"
    assert info["files"]["repo"]["label"] == "源码"
    assert os.path.isabs(info["files"]["weights"]["path"])


# ------------------------------------------------------------------ job.json 展开


def test_to_job_fields_carries_repo_and_options(tmp_path):
    spec = _strip_spec(
        detector_options={"score_thr": 0.15},
        config="cfg.py",
    )
    folder = make_model_folder(str(tmp_path), "strip_case", spec,
                               {"best.pth": 16, "cfg.py": 16})
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    fields = preset.to_job_fields()
    assert fields["detector_profile"] == "strip_s_gzda"
    assert os.path.normpath(fields["detector_repo"]).endswith(
        os.path.join("third_party", "Strip-R-CNN"))
    assert fields["detector_weights"].endswith("best.pth")
    assert fields["detector_config"].endswith(".py")
    assert fields["detector_num_classes"] == 1
    assert fields["detector_options"] == {"score_thr": 0.15}


def test_to_job_fields_lejepa_dot_dir(tmp_path):
    """目录类路径写 '.' 应解析成文件夹自身。"""
    spec = _strip_spec(config="cfg.py", vector={
        "profile": "lejepa", "ckpt": ".", "lejepa_dir": ".",
        "max_new_tokens": 64, "valid_polygons": True,
    })
    folder = make_model_folder(str(tmp_path), "strip_lejepa", spec,
                               {"best.pth": 32, "cfg.py": 16})
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    assert preset.is_available()
    assert os.path.normpath(preset.files["vector_ckpt"]) == os.path.normpath(folder)
    assert os.path.normpath(preset.files["vector_lejepa_dir"]) == os.path.normpath(folder)


# ------------------------------------------------------------------ 迁移


def test_migration_writes_valid_specs(tmp_path):
    """迁移脚本写出的 strip_s_multidomain model.json 必须能被注册表读成可用条目。"""
    from deployment import migrate_model_folders as mig

    root = str(tmp_path)
    os.makedirs(os.path.join(root, "strip_s_multidomain"))
    os.makedirs(os.path.join(root, "strip-r-cnn"))
    os.makedirs(os.path.join(root, "lejepa_j15"))
    os.makedirs(os.path.join(root, "lejepa_vits16_pretrain"))
    with open(os.path.join(root, "strip-r-cnn", "best_mAP_epoch_12.pth"), "wb") as f:
        f.write(b"\0" * 2048)

    assert mig.main(["--models-root", root]) == 0
    presets, skipped = mr.scan(root, REPO)
    keys = {p.key for p in presets}
    assert keys == {"strip_s_multidomain"}, keys
    assert skipped == []
    assert presets[0].is_available(), presets[0].missing()


def test_migration_is_idempotent(tmp_path):
    from deployment import migrate_model_folders as mig
    root = str(tmp_path)
    folder = os.path.join(root, "strip_s_multidomain")
    os.makedirs(folder)
    assert mig.main(["--models-root", root]) == 0
    path = os.path.join(folder, "model.json")
    first = open(path, encoding="utf-8").read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(first.replace("Strip-R-CNN + LeJEPA J15", "我改过的说明"))
    edited = open(path, encoding="utf-8").read()
    assert mig.main(["--models-root", root]) == 0
    assert open(path, encoding="utf-8").read() == edited


def test_add_model_folder_tool(tmp_path, monkeypatch):
    """``add_model_folder.py`` 生成的 model.json 必须能被扫出来（路径写法别写错）。"""
    from deployment import add_model_folder as amf

    target = os.path.join(str(tmp_path), "models")
    os.makedirs(target, exist_ok=True)
    monkeypatch.setattr(amf.mr, "default_models_root", lambda *a, **k: target)
    weights = os.path.join(str(tmp_path), "best.pth")
    with open(weights, "wb") as f:
        f.write(b"\0" * 64)

    rc = amf.main([
        "--name", "strip_fusion", "--backend", "strip_s_gzda",
        "--weights", weights,
        "--config", os.path.join("third_party", "Strip-R-CNN", "configs",
                                 "gzda", "strip_s_gzda.py"),
        "--label", "融合数据集 · Strip-R-CNN-S", "--num-classes", "1",
        "--score-thr", "0.05", "--order", "15",
    ])
    assert rc == 0
    spec = json.load(open(os.path.join(target, "strip_fusion", "model.json"),
                          encoding="utf-8"))
    assert spec["weights"] == "best.pth"          # 相对文件夹，可整包搬机器
    assert spec["config"].startswith("src:")      # 相对源码树
    presets, _ = mr.scan(target, REPO)
    got = {p.key: p for p in presets}["strip_fusion"]
    assert got.order == 15
    assert got.files["weights"] == os.path.join(target, "strip_fusion", "best.pth")


def test_build_models_package_specs_are_valid(tmp_path):
    """网盘包里的 model.json 必须能被注册表读成合法条目（否则用户装完是空的）。"""
    from deployment import build_models_package as bmp

    out = os.path.join(str(tmp_path), "上传")
    assert bmp.main(["--out", out, "--zip"]) == 0
    models_dir = os.path.join(out, "models")
    assert os.path.isfile(os.path.join(out, "models.zip")), "要能直接压出 models.zip"

    presets, skipped = mr.scan(models_dir, REPO)
    assert skipped == [], skipped
    keys = {p.key for p in presets}
    assert {"strip_s_multidomain"} <= keys, keys
    for preset in presets:
        assert preset.spec_error == "", (preset.key, preset.spec_error)
        assert all("未配置" not in m for m in preset.missing()), preset.missing()


def test_models_package_matches_migration(tmp_path):
    """网盘包里的声明必须与迁移脚本补出来的一致（两份不能各写一套）。"""
    from deployment import build_models_package as bmp
    from deployment.migrate_model_folders import LEGACY

    out = os.path.join(str(tmp_path), "上传")
    assert bmp.main(["--out", out]) == 0
    for folder, spec in LEGACY.items():
        path = os.path.join(out, "models", folder, mr.SPEC_FILENAME)
        assert json.load(open(path, encoding="utf-8")) == spec, folder


def test_models_root_can_be_elsewhere(tmp_path, monkeypatch):
    """模型可以放在仓库外（环境变量 / manifest 声明），不必塞进 clone 目录。"""
    elsewhere = os.path.join(str(tmp_path), "D盘-models")
    os.makedirs(elsewhere)
    make_model_folder(elsewhere, "m1", _strip_spec(key="m1"), {"best.pth": 16})

    monkeypatch.setenv(mr.MODELS_ROOT_ENV, elsewhere)
    assert mr.resolve_models_root(REPO) == os.path.normpath(elsewhere)

    # manifest 显式声明优先于环境变量
    assert mr.resolve_models_root(REPO, elsewhere) == os.path.normpath(elsewhere)
    # 声明了但不存在的路径 → 回落到默认，不静默指向空目录
    monkeypatch.delenv(mr.MODELS_ROOT_ENV)
    assert mr.resolve_models_root(REPO, os.path.join(str(tmp_path), "不存在")) == \
        mr.default_models_root(REPO)


# ------------------------------------------------------------------ 两份镜像


def test_registry_mirror_is_byte_identical():
    """插件侧镜像必须与权威文件逐字节相同（否则两边行为会漂移）。"""
    a = os.path.join(REPO, "backend", "contracts", "model_registry.py")
    b = os.path.join(plugin_parent(), "vecrot_qgis", "jobs", "model_registry.py")
    assert open(a, "rb").read() == open(b, "rb").read(), (
        "两份 model_registry.py 不一致：改完请 "
        "cp backend/contracts/model_registry.py "
        "vecrot_qgis/jobs/model_registry.py")


def test_both_sides_scan_identically(tmp_path):
    """同一个 models 根，两侧扫出来的 key / backend / files 必须一致。"""
    from backend.contracts import presets as bp
    from vecrot_qgis.jobs import presets as pp

    root = str(tmp_path)
    make_model_folder(root, "a", _strip_spec(key="strip_a"), {"best.pth": 16})
    make_model_folder(root, "b", _strip_spec(key="strip_b", backend="strip_rcnn"),
                      {"best.pth": 16})
    saved_b = (bp.repo_root(), bp.models_root())
    saved_p = (pp.repo_root(), pp.models_root())
    try:
        bp.refresh_models_root(root)
        pp.refresh_models_root(root)
        a = {p.key: (p.backend, p.num_classes, p.files, p.detector_options)
             for p in bp.PRESETS}
        b = {p.key: (p.backend, p.num_classes, p.files, p.detector_options)
             for p in pp.PRESETS}
        assert a == b
        assert set(a) == {"strip_a", "strip_b", "vector_only"}
    finally:
        bp.refresh_models_root(saved_b[1])
        pp.refresh_models_root(saved_p[1])


# ------------------------------------------------------------------ 后端与调度


def test_lejepa_backend_is_known_profile():
    """lejepa 必须被工厂认识：缺权重时报 VECTOR_CKPT_MISSING 而不是 PROFILE_UNKNOWN。"""
    from backend.vectorizer.backends import VectorizeNotAvailable, build_vectorizer

    backend = build_vectorizer("lejepa", {"vector_ckpt": "/nonexistent/j15"})
    with pytest.raises(VectorizeNotAvailable) as exc:
        backend.prepare()
    assert exc.value.code == "VECTOR_CKPT_MISSING"


def test_unknown_profile_still_rejected():
    from backend.detector.backends import DetectorNotAvailable, build_detector

    with pytest.raises(DetectorNotAvailable) as exc:
        build_detector("definitely_not_a_backend", {})
    assert exc.value.code == "DETECTOR_PROFILE_UNKNOWN"


def test_env_roles_use_three_envs(tmp_path):
    """本分支仅使用 coordinator / detector / vector 三个环境。"""
    from backend.coordinator.runner import Coordinator
    from backend.contracts.jobspec import parse_job_spec

    spec = parse_job_spec({
        "schema_version": "1.0",
        "job_id": "env_role_test",
        "input": {"raster_path": os.path.join(REPO, "x.tif"),
                  "bands_rgb": [1, 2, 3],
                  "aoi_geojson": {"type": "Polygon",
                                  "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
        "inference": {"detector_profile": "strip_s_gzda"},
        "output": {"directory": REPO},
    })
    manifest = {"environments": {"detector": {"python": "/usr/bin/python3"},
                                 "vector": {"python": "/usr/bin/python3"}}}
    coord = Coordinator(spec, manifest, str(tmp_path))
    assert coord._env_role_for("detector", {"profile": "strip_s_gzda"}) == "detector"
    assert coord._env_role_for("detector", {"profile": "strip_rcnn"}) == "detector"
    assert coord._env_role_for("vector", {"profile": "lejepa"}) == "vector"


def test_detector_options_reach_backend(tmp_path):
    """model.json 的阈值必须一路走到后端 options 里（不能被 manifest 默认值盖掉）。"""
    from backend.coordinator.runner import Coordinator
    from backend.contracts.jobspec import parse_job_spec

    spec = parse_job_spec({
        "schema_version": "1.0",
        "job_id": "opts_test",
        "input": {"raster_path": os.path.join(REPO, "x.tif"),
                  "bands_rgb": [1, 2, 3],
                  "aoi_geojson": {"type": "Polygon",
                                  "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
        "inference": {
            "detector_profile": "strip_s_gzda",
            "detector_weights": os.path.join(REPO, "w.pth"),
            "detector_config": os.path.join(REPO, "c.py"),
            "detector_repo": os.path.join(REPO, "third_party", "Strip-R-CNN"),
            "detector_options": {"score_thr": 0.55, "max_per_img": 120},
        },
        "output": {"directory": REPO},
    })
    manifest = {"models": {"detector": {"profile": "strip_s_gzda", "score_thr": 0.05}}}
    got = Coordinator(spec, manifest, str(tmp_path))._detector_options()
    assert got["profile"] == "strip_s_gzda"
    assert got["options"]["score_thr"] == 0.55
    assert got["options"]["max_per_img"] == 120
    assert got["options"]["strip_rcnn_repo"].endswith("Strip-R-CNN")
    assert got["options"]["detector_config"].endswith("c.py")


# ----------------------------------------------------- 轮廓后端（vector 块）


def _lejepa_vector():
    """LeJEPA J15 轮廓后端的 ``vector`` 块。"""
    return {
        "profile": "lejepa",
        "ckpt": "models:lejepa_j15",
        "lejepa_dir": "models:lejepa_vits16_pretrain",
        "max_new_tokens": 64,
        "valid_polygons": True,
    }


def test_vector_block_parses(tmp_path):
    """model.json 的 vector 块要解析成 profile + LeJEPA 文件角色 + options。"""
    spec = _strip_spec(vector=_lejepa_vector(), config="cfg.py")
    folder = make_model_folder(str(tmp_path), "multi", spec, {
        "best.pth": 16, "cfg.py": 8,
        "../lejepa_j15/trainable.pt": 16,
        "../lejepa_j15/arch.json": 8,
        "../lejepa_vits16_pretrain/model.safetensors": 16,
    })
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    assert preset.vector_profile == "lejepa"
    assert preset.vector_options == {"max_new_tokens": 64, "valid_polygons": True}
    assert preset.is_available(), preset.missing()
    for role in ("vector_ckpt", "vector_lejepa_dir"):
        assert role in preset.files, f"缺少角色 {role}"
        assert os.path.isabs(preset.files[role])


def test_vector_block_missing_file_is_reported(tmp_path):
    """声明了 LeJEPA 却缺视觉塔 → 面板必须报缺，而不是等作业跑一半才炸。"""
    spec = _strip_spec(vector=_lejepa_vector(), config="cfg.py")
    folder = make_model_folder(str(tmp_path), "multi", spec, {
        "best.pth": 16, "cfg.py": 8,
        "../lejepa_j15/trainable.pt": 16,
    })
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    assert not preset.is_available()
    assert any("视觉塔" in m for m in preset.missing())


def test_unknown_vector_profile_rejected(tmp_path):
    """写错 profile 名要明确报错，不能静默退回默认。"""
    spec = _strip_spec(vector={"profile": "not_a_backend"})
    folder = make_model_folder(str(tmp_path), "bad", spec, {"best.pth": 16, "cfg.py": 8})
    with pytest.raises(mr.ModelSpecError) as exc:
        mr.load_spec(folder, REPO, str(tmp_path))
    assert "vector.profile" in str(exc.value)


def test_spec_without_vector_block_keeps_manifest_default(tmp_path):
    """老 model.json 不写 vector：vector_profile 保持 None，仍由 manifest 决定。"""
    folder = make_model_folder(str(tmp_path), "old", _strip_spec(),
                               {"best.pth": 16, "cfg.py": 8})
    preset = mr.load_spec(folder, REPO, str(tmp_path))
    assert preset.vector_profile is None
    assert "vector_profile" not in preset.to_job_fields()


def test_vector_fields_reach_job_fields(tmp_path):
    """to_job_fields 要把 LeJEPA 路径与后端参数带进 job.json。"""
    spec = _strip_spec(vector=_lejepa_vector(), config="cfg.py")
    folder = make_model_folder(str(tmp_path), "multi", spec, {
        "best.pth": 16, "cfg.py": 8,
        "../lejepa_j15/trainable.pt": 16,
        "../lejepa_vits16_pretrain/model.safetensors": 16,
    })
    fields = mr.load_spec(folder, REPO, str(tmp_path)).to_job_fields()
    assert fields["vector_profile"] == "lejepa"
    assert fields["vector_options"] == {"max_new_tokens": 64, "valid_polygons": True}
    assert os.path.isabs(fields["vector_ckpt"])
    assert os.path.isabs(fields["vector_lejepa_dir"])


def test_vector_options_reach_backend(tmp_path):
    """model.json 的 vector 块必须一路走到 worker 的 options（含 lejepa_dir）。"""
    from backend.coordinator.runner import Coordinator
    from backend.contracts.jobspec import parse_job_spec

    spec = parse_job_spec({
        "schema_version": "1.0",
        "job_id": "vector_opts_test",
        "input": {"raster_path": os.path.join(REPO, "x.tif"),
                  "bands_rgb": [1, 2, 3],
                  "aoi_geojson": {"type": "Polygon",
                                  "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
        "inference": {
            "detector_profile": "strip_s_gzda",
            "vector_profile": "lejepa",
            "vector_ckpt": os.path.join(REPO, "lejepa_j15"),
            "vector_lejepa_dir": os.path.join(REPO, "lejepa_vits16_pretrain"),
            "vector_options": {"max_new_tokens": 48, "valid_polygons": False},
        },
        "output": {"directory": REPO},
    })
    manifest = {"models": {"vectorizer": {"profile": "lejepa", "max_new_tokens": 64}}}
    got = Coordinator(spec, manifest, str(tmp_path))._vector_options()
    assert got["profile"] == "lejepa"
    assert got["options"]["max_new_tokens"] == 48
    assert got["options"]["valid_polygons"] is False
    assert got["options"]["vector_ckpt"].endswith("lejepa_j15")
    assert got["options"]["lejepa_dir"].endswith("lejepa_vits16_pretrain")
