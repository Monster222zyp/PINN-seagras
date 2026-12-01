"""只读取源 X 的数值验收；不读取任何 Y、目标 X 或合成数据，不运行训练。"""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import h5py
import numpy as np
import scipy
from scipy.integrate import cumulative_simpson, simpson
import torch
from latent_closure import BeamConfig, LatentDragPhysics, PHYSICS_VERSION, basis

ROOT = Path(__file__).resolve().parent
OWNER = "latent_closure_physics_checks_v1"


def source_inputs(return_metadata=False):
    path = ROOT.parents[1] / "data" / "pinn_training_data.mat"
    with h5py.File(path, "r") as f:
        g = f["pinn_data"]
        shape = g["X_matrix"].shape
        if shape not in ((17, 228), (228, 17)):
            raise ValueError("验收要求原实验 X 为228行、17列")
        has_config = "config_index" in g
        cfg = np.asarray(g["config_index"]).ravel() if has_config else np.repeat(np.arange(12),19)
        if (cfg.shape != (228,) or not np.array_equal(np.unique(cfg), np.arange(12))
                or not np.array_equal(np.unique(cfg, return_counts=True)[1], np.full(12,19))):
            raise ValueError("配置必须为零基0—11，每配置19行")
        keep = np.where(~np.isin(cfg,[4,5,6,7]))[0]
        # HDF5切片直接选择源行；不把目标X读入内存，也不访问Y数据集。
        x = np.asarray(g["X_matrix"][:,keep]).T if shape[0] == 17 else np.asarray(g["X_matrix"][keep,:])
    if x.shape != (152,17):
        raise ValueError("源X必须恰为152行")
    metadata = {
        "path": str(path), "original_row_ids_0based": keep.tolist(),
        "config_ids_0based": cfg[keep].astype(int).tolist(),
        "mapping": "使用config_index" if has_config else "MAT无config_index；按既定原实验12配置×19连续行，排除零基配置4—7",
        "source_X_sha256": hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest(),
        "hash_scope": "仅源X按行排列的float64小端字节；不读取整个MAT计算哈希，以免读取Y字节",
        "accessed_datasets": ["pinn_data/X_matrix（仅源行）"] + (["pinn_data/config_index"] if has_config else []),
    }
    tensor = torch.tensor(x,dtype=torch.float64)
    return (tensor,metadata) if return_metadata else tensor


def independent_residual(x, out, modes, multiplier=1., n_grid=2001):
    """独立密网格Simpson验收，不调用求解器残差、Gauss权重或累积矩阵。

    从输入重新计算a。强式为theta''+a*n·积分_xi^1(g)=0；弱式通过
    独立载荷积分后的内力检验虚功。仅复用解的基函数表示，未投影强式残差。
    """
    grid = np.linspace(0,1,n_grid)
    p, dp, ddp = basis(grid,modes)
    xx = x.detach().numpy()
    all_b = out["modal_coefficients"].detach().numpy().reshape(-1,modes)
    EI = xx[:,3]*xx[:,4]*xx[:,5]**3/12
    qref = 1000*xx[:,4]*xx[:,0]**2*multiplier
    all_a = np.repeat(qref*xx[:,11]**3/EI,3)
    all_th0 = np.deg2rad(xx[:,6:9]).ravel()
    maximum, weakmax, absolute_max, unloaded_max = 0., 0., 0., 0.
    worst_blade, unloaded_count, drag_integrals = 0, 0, []
    min_streamwise, max_norm_error = 0., 0.
    for start in range(0,len(all_b),24):
        b,a,th0 = all_b[start:start+24],all_a[start:start+24],all_th0[start:start+24]
        th = th0[:,None] + b@p.T
        s,c = np.sin(th),np.cos(th)
        normal = np.stack((-s,c),-1)
        g = (-s*abs(s))[...,None]*normal
        gg = cumulative_simpson(g,x=grid,axis=1,initial=0)
        downstream = gg[:,-1:]-gg
        rhs = a[:,None]*(normal*downstream).sum(-1)
        strong = b@ddp.T+rhs
        norms = np.sqrt(simpson(rhs**2,x=grid,axis=1))
        absolute = np.sqrt(simpson(strong**2,x=grid,axis=1))
        loaded = norms > 1e-9
        rel = np.where(loaded,absolute/np.maximum(norms,1e-9),0.)
        if rel.max() > maximum:
            maximum, worst_blade = float(rel.max()), start+int(rel.argmax())
        absolute_max = max(absolute_max,float(absolute.max()))
        if (~loaded).any():
            unloaded_max = max(unloaded_max,float(absolute[~loaded].max()))
        unloaded_count += int((~loaded).sum())
        bend = np.einsum('bq,qn->bqn', b@dp.T,dp)
        work = np.einsum('bq,qn->bqn',rhs,p)
        rw = simpson(bend-work,x=grid,axis=1)
        scale = np.maximum(1.,np.max(np.abs(simpson(bend,x=grid,axis=1)),axis=1))
        weakmax = max(weakmax,float(np.max(np.abs(rw)/scale[:,None])))
        drag_integrals.extend(simpson(g[:,:,0],x=grid,axis=1).tolist())
        min_streamwise = min(min_streamwise,float(g[:,:,0].min()))
        max_norm_error = max(max_norm_error,float(np.max(np.abs(s*s+c*c-1))))
    columns = np.asarray(drag_integrals).reshape(-1,3)*(qref*xx[:,11]*xx[:,14])[:,None]
    stem = .5*1000*xx[:,0]**2*1.2*xx[:,9]*xx[:,10]
    force = columns.sum(1)+stem
    actual = out['force'].detach().numpy().ravel()
    return {"strong_relative_L2_max":maximum,"independent_weak_relative_max":weakmax,
            "strong_absolute_L2_max":absolute_max,"near_zero_load_absolute_L2_max":unloaded_max,
            "near_zero_load_blades":unloaded_count,"relative_norm_floor":1e-9,
            "worst_source_row_index":worst_blade//3,"worst_blade_column":worst_blade%3,
            "independent_force_relative_max":float(np.max(np.abs(force-actual)/np.maximum(np.abs(force),1e-12))),
            "independent_load_absolute_max":float(np.max(np.abs(all_a-out['load_parameter'].detach().numpy().ravel()))),
            "local_streamwise_min":min_streamwise,"tangent_unit_norm_error":max_norm_error,
            "independent_grid_points":n_grid}


def relative(a,b):
    return float(((a-b).abs()/b.abs().clamp_min(1e-12)).max())


def main():
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    started = time.time()
    path = ROOT / "physics_checks.json"
    if path.exists() and json.loads(path.read_text()).get("owner") != OWNER:
        raise FileExistsError("Refusing to overwrite a physics check file owned by another process")
    previous_report = json.loads(path.read_text()) if path.exists() else None
    report = {"owner":OWNER,"PHYSICS_VERSION":PHYSICS_VERSION,
              "status":"BLOCKED", "status_scope":"仅显式9模态/64点、源输入与m∈[0.5,2]数值验收；不包含默认5/32或实验有效性",
              "data_policy":"仅读取152源X；不读取任何Y、目标X或合成文件；不运行训练",
              "thresholds":{"small_load_slope_relative":.01,"strong_relative_L2":.05,
                            "independent_weak_relative":1e-5,"force_discretization_relative":.01,
                            "quadrature_force_relative":.001,"tip_refinement_rad":float(np.deg2rad(.5)),
                            "gradient_relative":1e-4,"independent_grid_strong_change_absolute":1e-5},
              "checks":{}, "failure_history":[],
              "source_hashes":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                               for name in ('latent_closure.py','check_physics.py')},
              "environment":{"python":sys.executable,"python_version":sys.version,"torch":torch.__version__,
                             "numpy":np.__version__,"scipy":scipy.__version__,"torch_threads":torch.get_num_threads(),
                             "thread_env":{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}},
              "说明":"代数收敛、独立强/弱式和离散加密分别检查。强式不投影回原模态；近零载荷单列绝对误差。"}
    if previous_report:
        report['previous_execution'] = {k:previous_report[k] for k in
            ('status','failure','elapsed_seconds','source_hashes','source_resolution_sweep') if k in previous_report}
        report['failure_history'] = previous_report.get('failure_history',[])
        if previous_report.get('failure'):
            report['failure_history'].append({'原因':previous_report['failure'],
                '来源':'上一次实际检查；修复后重跑，不删除失败原因'})
    checks = report["checks"]
    x,metadata = source_inputs(return_metadata=True)
    report['source_input_metadata'] = metadata
    report["source_input_rows"] = len(x)
    report["source_Ca_range"] = [float(x[:,2].min()),float(x[:,2].max())]
    try:
        # 依据全部源X验收5/7/9/11；不根据任何标签选择数值分辨率。
        sample_ids = torch.unique(torch.tensor([int(x[:,2].argmin()),*range(0,len(x),19),*range(18,len(x),19)]))
        samples = x[sample_ids]
        report['diagnostic_sample_source_indices'] = sample_ids.tolist()
        resolution = []
        previous = None
        for modes in [5,7,9,11]:
            model = LatentDragPhysics(BeamConfig(n_modes=modes,n_quad=64))
            out = model(x,torch.full((len(x),1),2.))
            r = independent_residual(x,out,modes,multiplier=2.)
            r.update(n_modes=modes,n_quad=64,multiplier=2.,source_rows=len(x),
                     strong_gate_pass=r['strong_relative_L2_max']<.05)
            if previous is not None:
                r["force_change_from_previous"] = relative(out["force"],previous)
            previous = out["force"]
            resolution.append(r)
        report["source_resolution_sweep"] = resolution
        selected = 9
        cfg = BeamConfig(n_modes=selected,n_quad=64)
        report["recommended_config"] = asdict(cfg)
        p = LatentDragPhysics(cfg)
        outputs, independent = [], []
        allstrong, allweak, allres, allnm = [],[],[],[]
        for coefficient in [.5,1.,2.]:
            out = p(x,torch.full((len(x),1),coefficient))
            outputs.append(out)
            residual = independent_residual(x,out,selected,multiplier=coefficient)
            independent.append(residual)
            allstrong.append(residual["strong_relative_L2_max"])
            allweak.append(residual["independent_weak_relative_max"])
            allres.append(float(out["equilibrium_residual"].max()))
            allnm.append(float(out['equilibrium_residual_Nm'].max()))
            assert all(bool(torch.isfinite(v).all()) for v in out.values()), '源范围输出必须全部有限'
            assert bool((out['force']>=0).all()) and bool((out['columns']>=0).all()), '流向总力和各列阻力不得为负'
        checks["source_coefficient_stress"] = dict(coefficients=[.5,1,2],strong_relative_L2=allstrong,
            independent_weak_relative=allweak,algebraic_max=allres,algebraic_max_Nm=allnm,
            independent_details=independent,load_parameter_range=[float(outputs[0]['load_parameter'].min()),float(outputs[-1]['load_parameter'].max())],
            说明='全部152源行×3角度×3乘子；原Ca列仅作元数据，平衡载荷从有量纲输入独立重算')
        assert max(allstrong)<.05 and max(allweak)<1e-5 and max(allres)<1e-9, '推荐9/64的强式/弱式/代数门槛未通过'
        assert max(r['near_zero_load_absolute_L2_max'] for r in independent)<1e-9, '近零法向载荷绝对残差过大'
        assert max(r['independent_force_relative_max'] for r in independent)<.01, '独立流向积分误差超过1%'
        assert max(r['independent_load_absolute_max'] for r in independent)<1e-10, '无量纲载荷与输入重算不一致'
        # 默认配置的失败是被拒绝的离散设置，不得被总力加密通过掩盖。
        original = LatentDragPhysics(BeamConfig())
        original_residuals = []
        for coefficient in [.5,1.,2.]:
            original_out = original(x,torch.full((len(x),1),coefficient))
            original_residuals.append(independent_residual(x,original_out,5,multiplier=coefficient))
        o532 = original_out
        o564 = LatentDragPhysics(BeamConfig(n_quad=64))(x,torch.full((len(x),1),2.))
        o764 = LatentDragPhysics(BeamConfig(n_modes=7,n_quad=64))(x,torch.full((len(x),1),2.))
        original_strong = max(r['strong_relative_L2_max'] for r in original_residuals)
        checks["original_resolution"] = dict(config=asdict(BeamConfig()),source_rows=len(x),coefficients=[.5,1,2],
            force_5_to_7=relative(o532['force'],o764['force']),quad_32_to_64=relative(o532['force'],o564['force']),
            independent_details=original_residuals,strong_relative_L2_max=original_strong,
            strong_gate_pass=original_strong<.05,说明='默认5/32仅用于接口兼容，必须显式传入9/64；小总力变化不代表局部平衡足够准确')
        report['default_config_status'] = 'PASS' if original_strong<.05 else 'BLOCKED'
        report['rejected_configurations'] = [dict(n_modes=r['n_modes'],n_quad=r['n_quad'],
            strong_relative_L2_max=r['strong_relative_L2_max'],threshold=.05,原因='独立强式L2相对残差超过固定5%门槛')
            for r in resolution if not r['strong_gate_pass']]
        if original_strong>=.05:
            report['rejected_configurations'].insert(0,dict(n_modes=5,n_quad=32,strong_relative_L2_max=original_strong,
                threshold=.05,原因='默认配置不能通过局部平衡验收；保留失败证据，不放宽门槛'))
        refined = LatentDragPhysics(BeamConfig(n_modes=selected+2,n_quad=96))
        quadrature = LatentDragPhysics(BeamConfig(n_modes=selected,n_quad=96))
        modeerr,quaderr,tiperr = [],[],[]
        for coefficient,out in zip([.5,1.,2.],outputs):
            m = torch.full((len(x),1),coefficient)
            om,oq = refined(x,m),quadrature(x,m)
            modeerr.append(relative(out['force'],om['force']))
            quaderr.append(relative(out['force'],oq['force']))
            tiperr.append(float((out['tip_angles']-om['tip_angles']).abs().max()))
        checks['selected_resolution'] = dict(mode_force_relative=modeerr,quad_force_relative=quaderr,tip_angle_change_rad=tiperr,
            说明='全部源X、m=.5/1/2；9/64与11/96比较模态，与9/96比较积分；沿用积分更严格0.1%和末端角0.5度门槛')
        assert max(modeerr)<.01 and max(quaderr)<.001 and max(tiperr)<np.deg2rad(.5), '模态或Gauss积分加密未通过'
        grids = [independent_residual(x,outputs[-1],selected,multiplier=2.,n_grid=n) for n in [1001,2001,4001]]
        grid_changes = [abs(grids[i+1]['strong_relative_L2_max']-grids[i]['strong_relative_L2_max']) for i in range(2)]
        checks['independent_integration_refinement'] = dict(details=grids,strong_change_absolute=grid_changes,
            说明='相同9/64解，独立均匀密网格1001/2001/4001点Simpson；不用求解器Gauss累积矩阵和刚度等式自证')
        assert max(grid_changes)<1e-5 and max(r['independent_force_relative_max'] for r in grids)<.01, '独立高精积分未收敛'
        assert grids[-1]['strong_relative_L2_max']<.05 and grids[-1]['independent_weak_relative_max']<1e-5, '加密独立残差未通过'
        # Analytic signed slope theta_tip-theta0=q_n L^3/(6EI).
        small = x[:1].clone(); small[:,6:9] = torch.tensor([60.,120.,-60.]); small[:,0] = 1e-4
        o = p(small); EI = small[:,3:4]*small[:,4:5]*small[:,5:6]**3/12
        angles = torch.deg2rad(small[:,6:9]); analytic = -1000*small[:,4:5]*small[:,0:1]**2*torch.sin(angles)*torch.sin(angles).abs()*small[:,11:12]**3/(6*EI)
        actual = o['tip_angles']-angles
        error = relative(actual,analytic)
        doubled = small.clone(); doubled[:,11]*=2
        ratio = (p(doubled)['tip_angles']-angles)/actual
        grid = np.linspace(0,1,2001)
        psi,_,_ = basis(grid,selected)
        profile = o['modal_coefficients'].detach().numpy()[0]@psi.T
        signed_load = (analytic*6).numpy()[0]
        exact_profile = signed_load[:,None]*(grid/2-grid**2/2+grid**3/6)
        profile_error = float(np.max(np.abs(profile-exact_profile)/np.abs(analytic.numpy()[0,:,None])))
        th = angles.numpy()[0,:,None]+profile
        normal_displacement = simpson(np.sin(th-angles.numpy()[0,:,None]),x=grid,axis=1)*float(small[0,11])
        exact_displacement = signed_load*float(small[0,11])/8
        displacement_error = float(np.max(np.abs(normal_displacement/exact_displacement-1)))
        length_error = float((ratio/8-1).abs().max())
        checks['small_load'] = dict(signed_slope_relative_error=error,length_doubling_ratio=ratio.tolist(),
            length_cubic_relative_error=length_error,full_angle_profile_relative_error=profile_error,
            signed_tip_displacement_relative_error=displacement_error,
            actual_signed_tip_slope=actual.tolist(),analytic_signed_tip_slope=analytic.tolist(),
            说明='θ0=60/120/−60度；θtip−θ0=q_nL³/(6EI)，法向末端位移=q_nL⁴/(8EI)，长度加倍斜率比8；均保留符号')
        assert max(error,length_error,profile_error,displacement_error)<.01, '小载荷解析解或长度三次方尺度误差超过1%'
        bp,bd,bdd = basis(np.array([0.,1.]),selected)
        boundary = np.concatenate([out['modal_coefficients'].numpy().reshape(-1,selected) for out in outputs])
        checks['boundary_basis'] = dict(root_angle_basis_max=float(abs(bp[0]).max()),free_moment_basis_max=float(abs(bd[1]).max()),
            free_shear_basis_max=float(abs(bdd[1]).max()),solved_root_angle_error=float(np.abs(boundary@bp[0]).max()),
            solved_free_curvature_error=float(np.abs(boundary@bd[1]).max()),solved_free_curvature_derivative_error=float(np.abs(boundary@bdd[1]).max()),
            root_position=[0.,0.],说明='根位置由r(0)=0的积分定义严格满足；根角、自由端弯矩及横向剪力由基函数逐模态满足，自由端内力积分上限为0')
        assert abs(bp[0]).max()<1e-12 and abs(bd[1]).max()<1e-9 and abs(bdd[1]).max()<1e-7, '基函数边界误差超限'
        assert checks['boundary_basis']['solved_free_curvature_derivative_error']<1e-7, '实际解自由端边界误差超限'
        zero = x.clone(); zero[:,0]=0
        oz = p(zero)
        assert float(oz['force'].abs().max())==0 and float((oz['tip_angles']-torch.deg2rad(zero[:,6:9])).abs().max())<1e-12
        stiff = x.clone(); stiff[:,3]*=1e14
        stiff_out = p(stiff)
        q = 1000*stiff[:,4:5]*stiff[:,0:1]**2
        rigid = stiff_out['stem'] + (q*stiff[:,11:12]*stiff[:,14:15]*torch.sin(torch.deg2rad(stiff[:,6:9])).abs()**3).sum(1,keepdim=True)
        checks['limits'] = dict(zero_velocity=True,rigid_force_relative=relative(stiff_out['force'],rigid))
        assert checks['limits']['rigid_force_relative']<1e-9
        mirror = samples.clone(); mirror[:,6:9]*=-1
        period = samples.clone(); period[:,6:9]+=360
        ob,om,op=p(samples),p(mirror),p(period)
        checks['symmetry'] = dict(mirror_force=relative(ob['force'],om['force']),periodic_force=relative(ob['force'],op['force']),mirror_tip=float((ob['tip_angles']+om['tip_angles']).abs().max()),periodic_tip=float((op['tip_angles']-ob['tip_angles']-2*np.pi).abs().max()))
        assert max(checks['symmetry'].values())<1e-9
        m = torch.full((len(samples),1),1.2,requires_grad=True)
        og = p(samples,m)
        grad = torch.autograd.grad(og['force'].sum(),m,retain_graph=True)[0]
        tip_gradient = torch.autograd.grad(og['tip_angles'][:,0].sum(),m)[0]
        force_errors, tip_errors = [], []
        for eps in [1e-4,5e-5]:
            plus,minus = p(samples,m.detach()+eps),p(samples,m.detach()-eps)
            fd=(plus['force']-minus['force'])/(2*eps)
            tip_fd=(plus['tip_angles'][:,0:1]-minus['tip_angles'][:,0:1])/(2*eps)
            force_errors.append(relative(grad,fd))
            tip_errors.append(relative(tip_gradient,tip_fd))
        direct = og['leaf']/m
        checks['gradient'] = dict(central_difference_relative=max(force_errors),force_relative_by_step=force_errors,
            tip_relative_by_step=tip_errors,steps=[1e-4,5e-5],sample_count=len(samples),
            indirect_effect_max_fraction=float(((grad-direct).abs()/direct.abs().clamp_min(1e-12)).max()),
            max_tip_derivative_rad=float(tip_gradient.abs().max()),
            说明='每个±扰动重新从零载荷延拓求平衡；比较总力及第一列末端角对m的一阶导数；总力梯度包括形变反馈')
        assert max(force_errors+tip_errors)<1e-4 and checks['gradient']['indirect_effect_max_fraction']>.01, '隐式梯度中央差分或间接形变检查未通过'
        frozen=p(samples,m,True)
        frozen2=p(samples,m*1.5,True)
        fg=torch.autograd.grad(frozen['force'].sum(),m)[0]
        checks['frozen_shape'] = dict(tip_change=float((frozen['tip_angles']-frozen2['tip_angles']).abs().max()),leaf_scaling=relative(frozen2['leaf'],1.5*frozen['leaf']),gradient=relative(fg,frozen['leaf']/m))
        assert max(checks['frozen_shape'].values())<1e-10
        # 缩小延拓步长，并逐行重算，检查批处理和追踪路径的数值稳定性。
        alternative = LatentDragPhysics(BeamConfig(n_modes=9,n_quad=64,continuation_ratio=1.3,initial_load=.125))
        comparison = alternative(samples,torch.full((len(samples),1),2.))
        baseline = p(samples,torch.full((len(samples),1),2.))
        single = [p(row[None],torch.full((1,1),2.)) for row in samples]
        checks['continuation_consistency'] = dict(force_relative=relative(baseline['force'],comparison['force']),
            tip_absolute_rad=float((baseline['tip_angles']-comparison['tip_angles']).abs().max()),
            batch_single_force_relative=relative(baseline['force'],torch.cat([v['force'] for v in single])),
            说明='确定性零载荷分支，改变延拓步长并比较逐行求解；不能据此证明所有平衡分支唯一或动态稳定')
        assert max(v for k,v in checks['continuation_consistency'].items() if k!='说明')<1e-8, '延拓步长或批处理改变了解分支'
        m=torch.ones((len(x),1),requires_grad=True); st=time.time(); timed=p(x,m); timed['force'].sum().backward()
        report['full_source_forward_backward_seconds']=time.time()-st
        assert m.grad is not None and bool(torch.isfinite(m.grad).all()), '全部源行一阶反传失败'
        for name,digest in report['source_hashes'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, '检查运行期间源码发生变化'
        report['status']='PASS'
        report['结论']='显式9/64通过本次全部数值门槛；默认5/32不足，不应使用默认设置启动训练。通过不代表实验有效、参数可辨识或目标材料泛化。'
    except Exception as exc:
        report['status']='BLOCKED'
        report['failure']=f'{type(exc).__name__}: {exc}'
        report['failure_history'].append({'原因':report['failure'],'来源':'本次实际执行','修复原则':'记录原因，修复实现后重跑；不放宽门槛'})
        raise
    finally:
        report['elapsed_seconds']=time.time()-started
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        print(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))


if __name__ == '__main__':
    main()
