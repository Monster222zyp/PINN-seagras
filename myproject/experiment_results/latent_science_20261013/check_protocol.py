"""源数据权限、单步更新、恢复与冻结协议检查；不读取真实目标标签、不做目标评估。"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
import h5py
import numpy as np
import torch

import run_latent_closure as run


FIXTURE_VERSION = "protocol_fixture_v1_not_physics"
SOURCE_ROWS = np.r_[np.arange(76), np.arange(152, 228)]
TARGET_ROWS = np.arange(76, 152)


class FixturePhysics(torch.nn.Module):
    """仅用于软件协议测试的可微人工算子，不提供物理证据。"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.calls = 0
        self.register_buffer("grid", torch.linspace(0., 1., config.n_modes, dtype=torch.float64))

    def get_extra_state(self):
        return {"config": asdict(self.config), "PHYSICS_VERSION": FIXTURE_VERSION}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("人工算子的版本/配置不一致")

    def forward(self, raw_x, multiplier=None, frozen_shape=False):
        self.calls += 1
        m = torch.ones_like(raw_x[:, :1]) if multiplier is None else multiplier
        shape_m = torch.ones_like(m) if frozen_shape else m
        theta = torch.deg2rad(raw_x[:, 6:9])
        stem = .5*self.config.rho*raw_x[:, :1]**2*1.2*raw_x[:, 9:10]*raw_x[:, 10:11]
        q = self.config.rho*raw_x[:, :1]**2*raw_x[:, 4:5]*raw_x[:, 11:12]*raw_x[:, 14:15]
        columns = q*m*(theta.sin().abs()/(1+.1*shape_m))**3*(1+.001*self.grid.mean())
        leaf = columns.sum(1, keepdim=True)
        return {"force": stem+leaf, "stem": stem, "leaf": leaf, "columns": columns,
                "tip_angles": theta+.1*shape_m, "equilibrium_residual": torch.zeros_like(theta),
                "modal_coefficients": shape_m[:, :, None]*self.grid[None, None, :],
                "load_parameter": shape_m.expand(-1, 3)}


def equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), "字典字段不一致"
        for key in a:
            try:
                equal(a[key], b[key])
            except AssertionError as exc:
                raise AssertionError(f"字段{key}: {exc}") from exc
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b, "标量/配置不一致"


def rejects(action, exception=(ValueError, FileExistsError, FileNotFoundError, RuntimeError)):
    try:
        action()
    except exception:
        return
    raise AssertionError("本应拒绝的操作被接受")


@contextlib.contextmanager
def source_reads(events):
    """拦截实际HDF5 hyperslab请求，禁止目标X/Y、源Y1:及synthetic读取。"""
    original = h5py.Dataset.__getitem__

    def checked(dataset, key):
        name = dataset.name
        assert "synth" not in name.lower(), "读取了synthetic"
        if name in ("/pinn_data/X_matrix", "/pinn_data/Y_matrix"):
            assert isinstance(key, tuple) and len(key) == 2, "禁止整矩阵读取"
            row_axis = 1 if dataset.shape[1] == 228 else 0
            rows = np.atleast_1d(np.arange(228)[key[row_axis]])
            assert len(rows) and np.isin(rows, SOURCE_ROWS).all(), "读取了目标行"
            width = dataset.shape[1-row_axis]
            columns = np.atleast_1d(np.arange(width)[key[1-row_axis]])
            if name.endswith("Y_matrix"):
                np.testing.assert_array_equal(columns, [0], err_msg="读取了源Y1:")
            events.append({"矩阵": name.rsplit("/", 1)[-1], "行数": len(rows), "列数": len(columns)})
        return original(dataset, key)

    with mock.patch.object(h5py.Dataset, "__getitem__", checked):
        yield


def fixture_file(path, source, poison, transposed=True, synthetic=False):
    # 目标矩阵完全人工构造；原MAT只通过load_source读取源X/Y0。
    x = np.full((228, 17), poison, dtype=np.float64)
    y = np.full((228, 27), poison, dtype=np.float64)
    x[source.row_ids] = source.raw_x
    y[source.row_ids, 0] = source.y0[:, 0]
    with h5py.File(path, "x") as f:
        group = f.create_group("pinn_data")
        group["X_matrix"] = x.T if transposed else x
        group["Y_matrix"] = y.T if transposed else y
        group["config_index"] = np.repeat(np.arange(12), 19)
        if synthetic:
            f.create_group("synthetic80")["forbidden"] = np.array([np.nan])


def load_checked(path, events):
    with source_reads(events):
        return run.load_source(path)


def data_equal(a, b):
    for field in ("raw_x", "y0", "config_ids", "row_ids", "train", "val", "split_provenance"):
        equal(getattr(a, field), getattr(b, field))


def one_step(arm, data, norm, config, api):
    updates = []
    original = torch.optim.AdamW.step

    def capture(optimizer, *args, **kwargs):
        before = [p.detach().clone() for group in optimizer.param_groups for p in group["params"]]
        result = original(optimizer, *args, **kwargs)
        after = [p.detach().clone() for group in optimizer.param_groups for p in group["params"]]
        assert any(not torch.equal(a, b) for a, b in zip(before, after)), "人工测试未产生有效更新"
        updates.append({"before": before, "after": after, "optimizer": copy.deepcopy(optimizer.state_dict())})
        return result

    with mock.patch.object(torch.optim.AdamW, "step", capture):
        checkpoint, history, report, output = run.train_arm(arm, data, norm, config, 1, 2, api)
    assert len(updates) == (0 if arm == "fixed_physics" else 1)
    chosen = min(history, key=lambda row: row["val_force_objective"])
    assert checkpoint["best_epoch"] == chosen["epoch"]
    assert checkpoint["best_val_force_objective"] == chosen["val_force_objective"]
    if updates:
        final_model = run.factory(checkpoint, api)
        with torch.no_grad():
            for parameter, value in zip((p for p in final_model.parameters() if p.requires_grad), updates[-1]["after"]):
                parameter.copy_(value)
            final_output = final_model(torch.as_tensor(data.raw_x)[data.train])
            expected_prior = (float(.02*torch.log(final_output["multiplier"]).square().mean())
                              if arm in ("scalar_load", "neural_frozen", "neural_coupled") else 0.)
        assert history[-1]["train_prior"] == expected_prior, "闭合先验不是0.02 log(m)^2"
        if arm in ("scalar_load", "neural_frozen", "neural_coupled"):
            assert expected_prior > 0, "未在非单位乘子检验闭合先验"
    history = [{k: v for k, v in row.items() if k != "seconds"} for row in history]
    report = {k: v for k, v in report.items() if k != "elapsed_seconds"}
    return checkpoint, history, report, output, updates


def restore_checks(checkpoint, x, directory, api):
    model = run.factory(checkpoint, api)
    path = directory/f"{checkpoint['arm']}_{api.PHYSICS_VERSION}.pt"
    with path.open("xb") as f:
        torch.save(checkpoint, f)
    restored = run.factory(torch.load(path, map_location="cpu", weights_only=False), api)
    equal(model.state_dict(), restored.state_dict())
    equal(restored.config, checkpoint["physics_config"])
    equal(restored.norm, checkpoint["normalization"])
    assert restored.physics.get_extra_state()["config"] == checkpoint["physics_config"]
    with torch.no_grad():
        equal(model(x), restored(x))
    for field, value in (("format_version", -1), ("physics_version", "obsolete"), ("num_parameters", -1)):
        bad = copy.deepcopy(checkpoint)
        bad[field] = value
        rejects(lambda: run.factory(bad, api))
    bad = copy.deepcopy(checkpoint)
    bad["architecture"]["hidden"] = [7, 7]
    rejects(lambda: run.factory(bad, api))
    bad = copy.deepcopy(checkpoint)
    bad["physics_config"]["tolerance"] *= 2
    rejects(lambda: run.factory(bad, api))
    bad = copy.deepcopy(checkpoint)
    del bad["physics_config"]["tolerance"]
    rejects(lambda: run.factory(bad, api))
    bad = copy.deepcopy(checkpoint)
    del bad["state_dict"]["physics._extra_state"]
    rejects(lambda: run.factory(bad, api))
    bad = copy.deepcopy(checkpoint)
    key = "ann" if checkpoint["arm"] == "plain_ann" else "closure"
    bad["normalization"][key]["mean"][0] += 1
    rejects(lambda: run.factory(bad, api))


def formula_checks(data, norm, config, api):
    x = torch.as_tensor(data.raw_x[[0, 25, 100]])
    models = {arm: run.make_model(arm, norm, config, api) for arm in run.ARMS}
    equal(models["neural_frozen"].net.state_dict(), models["neural_coupled"].net.state_dict())
    with torch.no_grad():
        for arm in ("output_gain", "scalar_load"):
            models[arm].g.fill_(.55)
        for arm in ("neural_frozen", "neural_coupled"):
            models[arm].net[-1].bias.fill_(.55)
    baseline = models["fixed_physics"](x)
    equal(baseline["force"], baseline["stem"]+baseline["leaf"])
    for arm in ("fixed_physics", "output_gain", "neural_frozen"):
        model = models[arm]
        first = model(x)
        calls = model.physics.calls
        second = model(x.clone())
        equal(first, second)
        assert model.physics.calls == calls == 1, "未复用m=1缓存"
        m = first["multiplier"]
        if arm == "output_gain":
            equal(first["force"], baseline["force"]*m)
        elif arm == "neural_frozen":
            equal(first["force"], baseline["stem"]+baseline["leaf"]*m)
            equal(first["columns"], baseline["columns"]*m)
            equal(first["tip_angles"], baseline["tip_angles"])
            equal(first["modal_coefficients"], baseline["modal_coefficients"])
            direct = model.physics(x, multiplier=m, frozen_shape=True)
            for key in direct:
                if isinstance(direct[key], torch.Tensor):
                    torch.testing.assert_close(first[key], direct[key], rtol=1e-14, atol=1e-14)
            grad = torch.autograd.grad(first["force"].sum(), model.net[-1].bias)[0]
            assert torch.isfinite(grad).all() and bool(grad.abs().sum() > 0)
        old_calls = model.physics.calls
        model(x[:1])
        assert model.physics.calls == old_calls+1, "缓存错误地复用于不同输入"
        model.load_state_dict(copy.deepcopy(model.state_dict()))
        assert not model._fixed_cache, "恢复state后缓存未清空"
    for arm in ("scalar_load", "neural_coupled"):
        output = models[arm](x)
        equal(output, {**models[arm].physics(x, output["multiplier"], frozen_shape=False),
                       "multiplier": output["multiplier"]})
        assert not torch.equal(output["tip_angles"], baseline["tip_angles"])
    pred = torch.tensor([[.4], [2.], [0.]])
    target = torch.tensor([[.2], [1.2], [0.]])
    scale = 2.
    expected = ((pred-target)/scale).square().mean()
    expected += .35*((pred-target)/target.abs().clamp_min(.08*scale)).square().mean()
    expected += .2*(torch.log1p(pred)-torch.log1p(target)).square().mean()
    torch.testing.assert_close(run.force_objective(pred, target, scale), expected, rtol=0, atol=0)
    return {"公式": "fixed=F1；gain=m·F1；frozen=stem1+m·leaf1；columns=m·columns1；形状保留m=1",
            "缓存": "相同内容只求解一次；不同批量重新求解；恢复state清空缓存",
            "初始化": "neural_frozen与neural_coupled网络逐元素一致", "源损失权重": [1., .35, .2]}


def freeze_checks(directory, data_path, api, events):
    sentinel = directory/"temporary_script_fixture.py"
    sentinel.write_text("# 本检查临时脚本，仅测试冻结哈希\n", encoding="utf-8")
    script_hashes = run.script_hashes

    def hashes():
        return {**script_hashes(), str(sentinel): run.sha256(sentinel)}

    args = SimpleNamespace(outputdir=str(directory/"train_fixture"), data=data_path,
                           baseline=run.BASELINE, epochs=1, patience=2, arms=list(run.ARMS),
                           n_modes=3, n_quad=8, pilot=True)
    run_dir = Path(args.outputdir)
    with mock.patch.object(run, "physics_api", return_value=api), mock.patch.object(run, "script_hashes", side_effect=hashes):
        with source_reads(events), contextlib.redirect_stdout(io.StringIO()):
            run.run_train(args)
        rejects(lambda: run.new_output(run_dir), FileExistsError)
        with source_reads(events), contextlib.redirect_stdout(io.StringIO()):
            rejects(lambda: run.run_train(args), FileExistsError)
        manifest = run.freeze(run_dir)
        equal(run.verify_freeze(run_dir), manifest)
        required = {str(run_dir/"metadata.json"), str(data_path), *hashes()}
        required.update(str(run_dir/arm/"checkpoint.pt") for arm in run.ARMS)
        assert required <= manifest["sha256"].keys()
        rejects(lambda: run.freeze(run_dir), FileExistsError)
        corrupted = []
        for path in (run_dir/"neural_coupled/checkpoint.pt", run_dir/"metadata.json", sentinel, data_path):
            original = path.read_bytes()
            try:
                path.write_bytes(original+b"\nchanged-by-own-test\n")
                rejects(lambda: run.verify_freeze(run_dir))
                # 过期freeze必须在打开HDF5、创建目标输出前被拒绝。
                output = directory/"forbidden_evaluation"
                with mock.patch.object(h5py, "File", side_effect=AssertionError("过期freeze仍打开了数据")):
                    rejects(lambda: run.run_evaluate(SimpleNamespace(run_dir=run_dir, outputdir=output)))
                assert not output.exists()
                corrupted.append(path.name)
            finally:
                path.write_bytes(original)
            run.verify_freeze(run_dir)
        with mock.patch.object(api, "PHYSICS_VERSION", "obsolete"):
            rejects(lambda: run.verify_freeze(run_dir))
        outside = directory.parent.parent/"must_not_create_protocol_output"
        rejects(lambda: run.new_output(outside))
    return {"冻结记录": "六arm checkpoint、完整配置、脚本及数据SHA256",
            "过期拒绝": corrupted+["物理版本"], "目标标签读取": "过期evaluate在HDF5打开前拒绝",
            "覆盖拒绝": "train outputdir与重复freeze均拒绝；仅删除本检查TemporaryDirectory"}


def protected_hashes():
    manifest = json.loads((run.ROOT/"PROTECTED_INPUTS.json").read_text())
    repo = run.PROJECT.parent
    result = {}
    for item in manifest["files"]:
        path = repo/item["path"]
        value = run.sha256(path)
        assert value == item["sha256"], f"受保护文件与既有清单不一致：{path}"
        assert path.stat().st_size == item["bytes"]
        result[str(path)] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=run.ROOT/"protocol_checks.json")
    parser.add_argument("--n-modes", type=int, default=9)
    parser.add_argument("--n-quad", type=int, default=64)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("报告已存在，请显式指定新的--report；不覆盖既有检查证据")
    run.setup()
    start = time.perf_counter()
    report = {"状态": "RUNNING", "说明": "人工目标矩阵用于污染测试；真实MAT仅读取152源X/Y0。未训练正式模型，未评估目标。",
              "执行命令": [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]],
              "检查": [], "真实目标Y读取次数": 0}
    events = []

    def checked(name, action):
        step = time.perf_counter()
        try:
            details = action()
        except Exception as exc:
            report["检查"].append({"名称": name, "状态": "FAIL", "错误类型": type(exc).__name__, "错误": str(exc),
                                   "耗时秒": time.perf_counter()-step})
            raise
        report["检查"].append({"名称": name, "状态": "PASS", "详情": details,
                               "耗时秒": time.perf_counter()-step})
        print(f"PASS {name}", flush=True)
        return details

    try:
        before = checked("受保护文件初始哈希", protected_hashes)
        source = load_checked(run.DATA, events)
        np.testing.assert_array_equal(source.row_ids, SOURCE_ROWS)
        assert (len(source.train), len(source.val)) == (114, 38)
        assert "历史filtered" in source.split_provenance["method"]
        norm = run.normalization(source)
        api_real = run.physics_api()
        api_fixture = SimpleNamespace(BeamConfig=api_real.BeamConfig, LatentDragPhysics=FixturePhysics,
                                      PHYSICS_VERSION=FIXTURE_VERSION)
        config = asdict(api_real.BeamConfig(n_modes=3, n_quad=8))
        with tempfile.TemporaryDirectory(prefix=".protocol_check_", dir=run.ROOT) as scratch:
            directory = Path(scratch)
            datasets = []
            for name, poison, transpose, synthetic in (("control", 0., True, True),
                    ("nan_no_synthetic", np.nan, True, False), ("extreme_rowmajor", 1e150, False, False)):
                path = directory/f"{name}.mat"
                fixture_file(path, source, poison, transpose, synthetic)
                data = load_checked(path, events)
                data_equal(source, data)
                equal(norm, run.normalization(data))
                datasets.append((path, data))

            def split_norm():
                heldout_changed = copy.deepcopy(source)
                heldout_changed.y0[source.val] = 1e100
                heldout_changed.raw_x[source.val, 0] *= 7
                heldout_changed.raw_x[source.val, 3] *= 11
                equal(norm, run.normalization(heldout_changed))
                equal(norm["force_scale"], max(float(source.y0[source.train].std()), 1e-6))
                equal(norm["fitted_original_row_ids"], source.row_ids[source.train].tolist())
                return {"源行数": 152, "训练行数": 114, "验证行数": 38,
                        "训练原始行号": source.row_ids[source.train].tolist(),
                        "验证原始行号": source.row_ids[source.val].tolist(), "历史划分来源": source.split_provenance,
                        "标准化": "只拟合训练X/Y0，修改源验证X/Y0不改变尺度",
                        "污染版本": [p.stem for p, _ in datasets]}
            checked("目标全部Y与源Y1污染不改变数据；历史行映射与train-only尺度", split_norm)

            def updates():
                results = {}
                for arm in run.ARMS:
                    base = one_step(arm, source, norm, config, api_fixture)
                    for path, data in datasets:
                        try:
                            equal(base, one_step(arm, data, run.normalization(data), config, api_fixture))
                        except AssertionError as exc:
                            raise AssertionError(f"{arm}/{path.stem}: {exc}") from exc
                    restore_checks(base[0], torch.as_tensor(source.raw_x[:3]), directory, api_fixture)
                    results[arm] = {"更新次数": len(base[-1]), "选择epoch": base[0]["best_epoch"],
                                    "数据/标准化/更新/验证选择/完整state/预测": "逐元素完全一致"}
                return results
            checked("六arms同初始化单步更新与valchoice不变；缺synthetic可训练；完整factory磁盘往返", updates)
            checked("固定/增益/冻结形状公式、缓存与耦合入口", lambda: formula_checks(source, norm, config, api_fixture))
            checked("训练冻结全链路、过期拒绝及输出目录拒绝覆盖",
                    lambda: freeze_checks(directory, datasets[0][0], api_fixture, events))

            def actual_physics():
                ids = np.array([source.train[0], source.train[60], source.val[0]])
                small = replace(source, raw_x=source.raw_x[ids], y0=source.y0[ids],
                                config_ids=source.config_ids[ids], row_ids=source.row_ids[ids],
                                train=np.array([0, 1]), val=np.array([2]))
                small_norm = run.normalization(small)
                real_config = asdict(api_real.BeamConfig(n_modes=args.n_modes, n_quad=args.n_quad))
                result = one_step("neural_coupled", small, small_norm, real_config, api_real)
                restore_checks(result[0], torch.as_tensor(small.raw_x), directory, api_real)
                model = run.make_model("neural_frozen", small_norm, real_config, api_real)
                with torch.no_grad():
                    model.net[-1].bias.fill_(.45)
                    x = torch.as_tensor(small.raw_x)
                    cached = model(x)
                    direct = model.physics(x, cached["multiplier"], frozen_shape=True)
                    for key in direct:
                        torch.testing.assert_close(cached[key], direct[key], rtol=1e-13, atol=1e-13)
                return {"物理版本": api_real.PHYSICS_VERSION, "完整物理配置": real_config,
                        "原始源行号": small.row_ids.tolist(), "训练/验证行数": [2, 1], "更新次数": 1,
                        "磁盘恢复": "全部state及全部Tensor输出逐元素一致",
                        "冻结形状": "缓存公式与实际physics frozen_shape=True一致",
                        "限制": "仅软件协议小批检查；不替代check_physics门槛或20epoch源smoke"}
            checked("真实物理小源batch单步与完整checkpoint恢复", actual_physics)
        after = checked("受保护文件结束哈希", protected_hashes)
        equal(before, after)
        report["HDF5读取审计"] = {"请求数": len(events), "请求": events,
                                  "允许范围": "仅source原行X及Y0；无真实目标标签、源Y1:或synthetic访问"}
        report["状态"] = "PASS"
    except Exception as exc:
        report["状态"] = "FAIL"
        report["失败原因"] = f"{type(exc).__name__}: {exc}"
        print(report["失败原因"], file=sys.stderr, flush=True)
    finally:
        report["脚本与协议SHA256"] = run.script_hashes()
        report["耗时秒"] = time.perf_counter()-start
        run.dump(args.report, report)
    print(f"{report['状态']} {args.report}", flush=True)
    return 0 if report["状态"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
