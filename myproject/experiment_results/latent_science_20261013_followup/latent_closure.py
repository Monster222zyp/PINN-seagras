"""Finite-rotation, inextensible cantilever with local normal drag (float64)."""
from dataclasses import asdict, dataclass
import math
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander, legint, legval, legder, legfit
from scipy.optimize import brentq
from scipy.special import eval_jacobi
import torch

PHYSICS_VERSION = "geometrically_exact_normal_drag_jacobi_v1"


@dataclass(frozen=True)
class BeamConfig:
    n_modes: int = 5
    n_quad: int = 32
    tolerance: float = 1e-9
    max_newton: int = 40
    rho: float = 1000.0
    continuation_ratio: float = 1.6
    initial_load: float = 0.25


def basis(x, modes):
    """Equivalent clamped-free basis: orthonormal polynomial curvatures.

    psi'_n=(1-x)^2 sqrt(2n+5) P_n^(4,0)(2x-1); psi_n(0)=0.
    Both free-end moment and shear vanish exactly. Legendre evaluation avoids
    the cancellation of monomial coefficients at higher polynomial degree.
    """
    x = np.asarray(x, dtype=np.float64)
    z, _ = leggauss(max(32, modes+4))
    p, dp, ddp = [], [], []
    for n in range(modes):
        samples = ((1-z)/2)**2 * np.sqrt(2*n+5)*eval_jacobi(n,4,0,z)
        coeff = legfit(z,samples,n+2)
        integ = legint(coeff)*.5
        p.append(legval(2*x-1,integ)-legval(-1,integ))
        dp.append(legval(2*x-1,coeff))
        ddp.append(2*legval(2*x-1,legder(coeff)))
    return np.stack(p,-1),np.stack(dp,-1),np.stack(ddp,-1)


def cantilever_eigenbasis(x, modes):
    """Stable exact cantilever eigenfunction slopes, retained for comparison."""
    x = np.asarray(x, dtype=np.float64)
    roots = np.array([brentq(lambda z: np.cos(z) + 1 / np.cosh(z),
                             (k + .5) * np.pi - .4, (k + .5) * np.pi + .4,
                             xtol=1e-14) for k in range(modes)])
    e = np.exp(-roots)
    den = 1 - e * e + 2 * e * np.sin(roots)
    minus = (2 * e * (np.sin(roots) - np.cos(roots)) - 2 * e * e) / den
    sigma = 1 - minus
    z = x[..., None] * roots
    hp = .5 * minus * np.exp(z)
    hm = .5 * (1 + sigma) * np.exp(-z)
    psi = hp - hm + np.sin(z) + sigma * np.cos(z)
    dpsi = roots * (hp + hm + np.cos(z) - sigma * np.sin(z))
    ddpsi = roots**2 * (hp - hm - np.sin(z) - sigma * np.cos(z))
    return psi, dpsi, ddpsi


def integration_matrix(x, w):
    """Integrate Gauss-node interpolant from zero to each Gauss node."""
    q = len(x)
    v = legvander(2 * x - 1, q - 1)
    ints = np.empty((q, q))
    for k in range(q):
        c = np.zeros(k + 1)
        c[k] = 1
        ic = legint(c)
        ints[:, k] = .5 * (legval(2*x-1, ic) - legval(-1, ic))
    return (ints * (2*np.arange(q)+1)) @ (v.T * w)


class EquilibriumError(RuntimeError):
    pass


class LatentDragPhysics(torch.nn.Module):
    def __init__(self, config: BeamConfig | None = None):
        super().__init__()
        self.config = config or BeamConfig()
        c = self.config
        if c.n_modes < 1 or c.n_quad < 2*c.n_modes or c.tolerance <= 0:
            raise ValueError("Invalid beam discretization/tolerance")
        z, w = leggauss(c.n_quad)
        x, w = (z+1)/2, w/2
        p, dp, _ = basis(x, c.n_modes)
        for name, value in dict(xi=x, weights=w, psi=p, dpsi=dp,
                                cumulative=integration_matrix(x,w),
                                stiffness=dp.T @ (w[:,None]*dp),
                                psi_tip=basis(np.array([1.]),c.n_modes)[0][0]).items():
            self.register_buffer(name, torch.tensor(value, dtype=torch.float64))

    def get_extra_state(self):
        return {"config": asdict(self.config), "PHYSICS_VERSION": PHYSICS_VERSION}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Checkpoint physics version/config mismatch; instantiate saved BeamConfig first")

    def _residual(self, b, theta0, load, jacobian=True):
        theta = theta0[:,None] + b @ self.psi.T
        s, c = torch.sin(theta), torch.cos(theta)
        n = torch.stack((-s,c),dim=-1)
        t = torch.stack((c,s),dim=-1)
        g = (-s*s.abs())[...,None]*n
        # v[q,n,d] = integral_0^xi n_d psi_n dxi
        v = torch.einsum('qr,brd,rn->bqnd',self.cumulative,n,self.psi)
        q = torch.einsum('q,bqd,bqnd->bn',self.weights,g,v)
        residual = b @ self.stiffness.T - load[:,None]*q
        if not jacobian:
            return residual
        dg = (-2*s.abs()*c)[...,None]*n + (s*s.abs())[...,None]*t
        part1 = torch.einsum('q,bqd,qj,bqnd->bnj',self.weights,dg,self.psi,v)
        # Exchange integration order for the variation of v.
        downstream = torch.einsum('qr,q,bqd->brd',self.cumulative,self.weights,g)
        part2 = -torch.einsum('brd,brd,rn,rj->bnj',downstream,t,self.psi,self.psi)
        jac = self.stiffness[None] - load[:,None,None]*(part1+part2)
        return residual, jac

    @torch.no_grad()
    def _solve(self, theta0, load):
        # Always start from the unloaded solution: deterministic branch tracking.
        b = torch.zeros((len(load),self.config.n_modes),dtype=load.dtype,device=load.device)
        if not len(load):
            return b
        maximum = float(load.max())
        stages = [0.] if maximum == 0 else [min(maximum,self.config.initial_load)]
        while stages[-1] < maximum:
            stages.append(min(maximum, stages[-1]*self.config.continuation_ratio))
        for cap in stages:
            a = load.clamp_max(cap)
            converged = False
            for iteration in range(self.config.max_newton):
                r,j = self._residual(b,theta0,a)
                norm = r.abs().amax(dim=1)
                active = norm > self.config.tolerance
                if not bool(active.any()):
                    converged = True
                    break
                try:
                    step = torch.linalg.solve(j, r[...,None]).squeeze(-1)
                except RuntimeError as exc:
                    raise EquilibriumError(f"Singular Newton Jacobian at load cap {cap}") from exc
                scale = torch.ones_like(load)
                # Independent damped Newton line search for each blade.
                accepted = ~active
                candidate = b.clone()
                for _ in range(24):
                    trial = b - scale[:,None]*step
                    nr = self._residual(trial,theta0,a,False).abs().amax(dim=1)
                    ok = (~accepted) & (nr < norm*(1-1e-4*scale))
                    candidate[ok] = trial[ok]
                    accepted |= ok
                    if bool(accepted.all()):
                        break
                    scale[~accepted] *= .5
                if not bool(accepted.all()):
                    bad = torch.where(~accepted)[0].tolist()
                    raise EquilibriumError(f"Newton line search failed: cap={cap}, rows={bad}, residual={norm[~accepted].tolist()}")
                b = candidate
            if not converged:
                r = self._residual(b,theta0,a,False)
                if float(r.abs().max()) > self.config.tolerance:
                    raise EquilibriumError(f"Newton limit: cap={cap}, max_residual={float(r.abs().max())}")
        return b

    def forward(self, raw_x, multiplier=None, frozen_shape=False):
        if raw_x.ndim != 2 or raw_x.shape[1] != 17 or raw_x.dtype != torch.float64:
            raise ValueError("raw_x must be float64 [N,17]")
        if raw_x.device != self.psi.device or self.psi.dtype != torch.float64:
            raise ValueError("Physics module and inputs must share device and float64 dtype")
        m = torch.ones_like(raw_x[:,0:1]) if multiplier is None else multiplier
        if m.shape != (len(raw_x),1) or m.dtype != torch.float64 or m.device != raw_x.device:
            raise ValueError("multiplier must be float64 [N,1] on raw_x device")
        if not bool(torch.isfinite(raw_x).all()) or not bool(torch.isfinite(m).all()) or bool((m<=0).any()):
            raise ValueError("Inputs must be finite; multiplier strictly positive")
        u,E,h,t,L,Nc = [raw_x[:,i:i+1] for i in (0,3,4,5,11,14)]
        if bool((u<0).any()) or bool((E<=0).any()) or bool((h<=0).any()) or bool((t<=0).any()) or bool((L<=0).any()) or bool((Nc<0).any()):
            raise ValueError("Require U,Nc>=0 and E,h,t,L>0")
        theta0 = torch.deg2rad(raw_x[:,6:9]).reshape(-1)
        EI = E*h*t**3/12
        # q_ref = .5*rho*Cd_leaf*h*U², with Cd_leaf=2*m.
        qref = self.config.rho*h*u**2
        mshape = torch.ones_like(m) if frozen_shape else m
        load = (qref*mshape*L**3/EI).expand(-1,3).reshape(-1)
        bstar = self._solve(theta0.detach(),load.detach())
        # Exact first derivative of converged discrete equilibrium (not second derivatives).
        residual,jac = self._residual(bstar,theta0,load)
        b = bstar - torch.linalg.solve(jac.detach(),residual[...,None]).squeeze(-1)
        theta = theta0[:,None] + b @ self.psi.T
        cols = (torch.sin(theta).abs()**3 @ self.weights).reshape(-1,3)*qref*m*L*Nc
        stem = .5*self.config.rho*u**2*1.2*raw_x[:,9:10]*raw_x[:,10:11]
        leaf = cols.sum(dim=1,keepdim=True)
        eq = self._residual(b,theta0,load,False).abs().amax(dim=1).reshape(-1,3)
        return dict(force=stem+leaf,stem=stem,leaf=leaf,columns=cols,
                    tip_angles=(theta0+b@self.psi_tip).reshape(-1,3),
                    equilibrium_residual=eq,equilibrium_residual_Nm=eq*EI/L,
                    modal_coefficients=b.reshape(-1,3,self.config.n_modes),
                    load_parameter=load.reshape(-1,3))
