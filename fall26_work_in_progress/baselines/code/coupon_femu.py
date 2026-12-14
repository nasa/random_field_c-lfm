"""Touminet gauge FEMU with the deterministic x52 force enforced by elimination.

Run on the original export directory. Truth and stored predictions are unnecessary.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from dic_reference.femu import GaussianHyperfit, Matern, PriorCoordinates, Variogram
from dic_reference.mechanics import Load, Mechanics, Mesh, TrialError

WIDTH = 20/43
NU = .387
INITIAL = Matern(.1**2, .10, 1.)


def strip(x, y):
    X, Y = np.meshgrid(x, y, indexing="ij")
    p = np.arange(X.size).reshape(X.shape)
    a, b, c, d = p[:-1,:-1], p[1:,:-1], p[1:,1:], p[:-1,1:]
    triangles = np.concatenate([np.stack((a,b,c),axis=-1).reshape(-1,3),
                                np.stack((a,c,d),axis=-1).reshape(-1,3)])
    return Mesh(np.column_stack((X.ravel(),Y.ravel())), triangles)


def rigid_basis(points):
    p = np.zeros((2*len(points),3))
    p[::2,0], p[1::2,1] = 1., 1.
    p[::2,2], p[1::2,2] = points[:,1], -points[:,0]
    return p


def project_rigid(displacement, points, valid):
    p = rigid_basis(points)
    keep = np.repeat(valid,2)
    c = np.linalg.lstsq(p[keep], displacement.reshape(-1)[keep],rcond=None)[0]
    return (displacement.ravel() - p@c).reshape(-1,2)


def calibration(data, manifest):
    target = int(manifest["noise"]["trace_index"])
    indices = data["noload_repeat_index"]
    raw_pairs = data["noload_repeat_pair"]
    used = np.flatnonzero(indices == target)
    if len(used) != 1:
        raise ValueError("Cannot identify the corruption trace from metadata.")
    shared = np.isin(raw_pairs, raw_pairs[used[0]]).any(axis=1)
    keep = np.flatnonzero(~shared)
    if not len(keep):
        raise ValueError("No repeat with disjoint raw frames for noise calibration.")
    repeats = np.asarray(data["noload_repeats"][keep],float)
    coefficients = []
    for c in range(2):
        field = repeats[...,c]
        field = field - np.nanmean(field,axis=(1,2),keepdims=True)
        sigma = float(np.sqrt(np.nanmean(field**2)))
        rhos = []
        for a,b in ((field[:,1:,:],field[:,:-1,:]),(field[:,:,1:],field[:,:,:-1])):
            finite = np.isfinite(a) & np.isfinite(b)
            a,b = a[finite],b[finite]
            rho = np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))
            rhos.append(float(np.clip(rho,-.98,.98)))
        coefficients.append((sigma,*rhos))
    return dict(trace_excluded=target, calibration_traces=indices[keep].astype(int).tolist(),
                raw_frame_pairs=raw_pairs[keep].astype(int).tolist(), coefficients=coefficients)


def ar_precision(n,rho):
    d = np.full(n,1+rho*rho)
    d[[0,-1]] = 1.
    return sparse.diags((-rho*np.ones(n-1),d,-rho*np.ones(n-1)),(-1,0,1),format="csr")/(1-rho*rho)


class NoisePrecision:
    """Marginal two-component sensor precision. The Schur complement integrates out missing values."""
    def __init__(self, shape, mask, coefficients, diagonal):
        self.parts = []
        mask = mask.ravel()
        for sigma, rx, ry in coefficients:
            if diagonal:
                rx, ry = 0.,0.
            Q = sparse.kron(ar_precision(shape[0],rx),ar_precision(shape[1],ry),format="csr")/sigma**2
            Qo = Q[mask][:,mask].tocsr()
            if (~mask).any():
                cross = Q[mask][:,~mask].tocsr()
                chol = cho_factor(Q[~mask][:,~mask].toarray(),lower=True)
            else:
                cross, chol = None,None
            self.parts.append((Qo,cross,chol))

    def __call__(self,r):
        columns = []
        for comp,(Q,B,chol) in enumerate(self.parts):
            x = r[:,comp]
            y = Q@x
            if B is not None:
                y -= B @ cho_solve(chol,B.T@x)
            columns.append(y)
        return np.column_stack(columns)


class Observation:
    def __init__(self,mesh, points, mask, values, select, weighting):
        self.N = sparse.kron(mesh.interpolate(points[mask]),sparse.eye(2),format="csr")
        self.R = np.linalg.qr(rigid_basis(points[mask]),mode="reduced")[0]
        self.select = select[mask]
        self.weighting = weighting
        flat = values[mask].ravel()
        self.measured = (flat-self.R@(self.R.T@flat)).reshape(-1,2)[self.select]

    def evaluate(self,u):
        predicted = self.N@u
        aligned = predicted-self.R@(self.R.T@predicted)
        diff = aligned.reshape(-1,2)[self.select]-self.measured
        weighted = self.weighting(diff)
        g = np.zeros_like(aligned)
        g.reshape(-1,2)[self.select] = weighted
        return .5*np.sum(diff*weighted), self.N.T@(g-self.R@(self.R.T@g))


def observations(data, manifest, nx, ny, diagonal):
    # The generator uses these exact nodes; the archive stores rounded float32 coordinates.
    x, y = np.linspace(0,1,44), np.linspace(0,WIDTH,21)
    X,Y = np.meshgrid(x,y,indexing="ij")
    for name, expected in (("xs", x), ("ys", y), ("X", X), ("Y", Y)):
        if data[name].shape != expected.shape or not np.allclose(data[name], expected, rtol=0, atol=1e-7):
            raise ValueError(f"The sensor coordinates in {name} differ from the x52 gauge.")
    points = np.column_stack((X.ravel(),Y.ravel()))
    mask = data["in_mask"].astype(bool)
    values = np.stack((data["in_ux"],data["in_uy"]),axis=-1).astype(float)
    gx, gy = np.linspace(0,1,nx+1),np.linspace(0,WIDTH,ny+1)
    mesh = strip(gx,gy)
    model = Mechanics(mesh,NU,"plane_stress")
    nodal_trace, fixed = [], []
    basis = np.stack([np.interp(y,gy,unit) for unit in np.eye(len(gy))],axis=1)
    for idx, xend in [(0,0.),(-1,1.)]:
        valid = mask[idx]
        if np.linalg.matrix_rank(basis[valid]) < len(gy):
            raise ValueError("End displacement trace underdetermined at the requested resolution.")
        v = np.linalg.lstsq(basis[valid],values[idx,valid],rcond=None)[0]
        nodes = np.flatnonzero(mesh.xy[:,0]==xend)
        fixed.extend((2*nodes[:,None]+np.arange(2)).ravel())
        nodal_trace.extend(v.ravel())
    load = Load(np.asarray(fixed),np.asarray(nodal_trace),np.zeros(2*mesh.n))
    noise = calibration(data,manifest)
    # The axial end observations determine the trace; the likelihood uses the remaining sites.
    interior = (X>0) & (X<1)
    weights = NoisePrecision(mask[1:-1].shape,mask[1:-1],noise["coefficients"],diagonal)
    obs = Observation(mesh,points,mask.ravel(),values.reshape(-1,2),interior.ravel(),weights)
    return model,load,obs,points,noise


class Conditional:
    """Eliminate the additive constant in log E to satisfy F=width exactly at every trial."""
    def __init__(self,model,load,observed,prior):
        self.model, self.load, self.obs = model,load,observed
        self.coords = PriorCoordinates(model.mesh,prior)
        self.r = self.coords.from_field(np.ones(model.mesh.n))
        self.rr = self.r@self.r

    def center(self,z):
        return z - self.r*((self.r@z)/self.rr)

    def terms(self,z):
        z = self.center(z)
        raw = self.coords.to_field(z)
        state = self.model.solve(raw,self.load)
        force,fu,fm = state.section_force(WIDTH,[1.,0.])
        if force <= 0 or not np.isfinite(force):
            raise TrialError("Nonpositive tensile force at this trial.")
        shift = np.log(WIDTH/force)
        z_scaled = z + shift*self.r
        q = self.coords.core(z_scaled)
        weight = (self.r@q)/force
        data_cost, gu = self.obs.evaluate(state.u)
        prior_cost = .5*(z_scaled@q)
        adj = state.inverse_tangent(gu-weight*fu,transpose=True)
        grad = q + self.coords.transpose(-weight*fm-state.parameter_transpose(adj))
        return data_cost+prior_cost,self.center(grad),raw+shift,float(data_cost),float(prior_cost)

    def fit(self,start,maxiter=1800):
        z0 = self.center(self.coords.from_field(start))
        base = self.terms(z0)
        penalty = 1e6*max(1.,abs(base[0]))
        rejected = 0
        def fun(z):
            nonlocal rejected
            try:
                t = self.terms(z)
                return t[0], t[1]
            except TrialError:
                rejected += 1
                dz = z-z0
                return base[0]+penalty*(1+.5*(dz@dz)),penalty*dz
        fit = minimize(fun,z0,jac=True,method="L-BFGS-B",
                       options={"maxiter":maxiter,"maxcor":24,"ftol":1e-11,"gtol":1e-6,"maxls":45})
        total,g,m,misfit,prior_cost = self.terms(fit.x)
        return m,dict(success=bool(fit.success),iterations=int(fit.nit),message=str(fit.message),
                      objective=float(total),kinematic=float(misfit),prior_cost=float(prior_cost),
                      transformed_grad_inf=float(abs(g).max()),rejected_trials=rejected)


def run(npz_path,manifest_path,outdir,nx=22,ny=10,diagonal=False,fixed_only=False,hybrid=False):
    t0 = perf_counter()
    prefix = f"femu_{nx}x{ny}_{'diagonal' if diagonal else 'spatial'}"
    if fixed_only and hybrid:
        raise ValueError("Choose fixed prior or hybrid updating.")
    if fixed_only: prefix += "_fixed"
    if hybrid: prefix += "_hybrid"
    out = Path(outdir)
    out.mkdir(parents=True,exist_ok=True)
    manifest = json.loads(Path(manifest_path).read_text())
    with np.load(npz_path,allow_pickle=False) as data:
        model,load,obs,points,noise = observations(data,manifest,nx,ny,diagonal)
    mesh = model.mesh
    estimator = (GaussianHyperfit(mesh,np.zeros(mesh.n),(INITIAL.variance,.5)) if hybrid
                 else Variogram(mesh.xy,bins=16))
    history = []
    m = np.zeros(mesh.n)
    prior = INITIAL
    # Directional check without clean displacements, actual injected noise, or truth.
    cond = Conditional(model,load,obs,prior)
    rng = np.random.default_rng(824)
    z = cond.center(cond.coords.from_field(.02*rng.normal(size=mesh.n)))
    v = rng.normal(size=mesh.n); v /= np.linalg.norm(v)
    step = 2e-4
    val, grad, *_ = cond.terms(z)
    fd = (cond.terms(z+step*v)[0]-cond.terms(z-step*v)[0])/(2*step)
    fd_err = abs(fd-grad@v)/max(1.,abs(fd),abs(grad@v))
    if fd_err > 3e-5:
        raise AssertionError(f"Exact-force adjoint check failed: {fd_err}")
    status = "outer iteration limit"
    final = False
    for k in range(17):
        cond = Conditional(model,load,obs,prior)
        m,row = cond.fit(m)
        row["hyperparameters"] = dict(variance=float(prior.variance),ell=float(prior.ell),nu=float(prior.nu))
        row["log_field_sd"] = float(np.std(m))
        history.append(row)
        print(prefix,k,"prior",prior,"log field SD",row["log_field_sd"],"kinematic",row["kinematic"],
              "iterations",row["iterations"],flush=True)
        if not row["success"]:
            status = "conditional optimizer stopped"
            break
        if fixed_only:
            status = "conditional MAP converged"
            break
        if final or k==16:
            status = "empirical Bayes converged" if final else "outer iteration limit"
            break
        try:
            upd,report = estimator.fit(m,prior)
        except (ValueError,RuntimeError) as exc:
            status = ("hybrid" if hybrid else "variogram") + " update stopped: " + str(exc)
            break
        change = max(abs(np.log(upd.ell/prior.ell)),abs(np.log(upd.variance/prior.variance)))
        final = upd.nu==prior.nu and change <= .05
        row["hybrid" if hybrid else "variogram"] = report
        row["log_change"] = float(change)
        prior = upd
    state = model.solve(m,load)
    force = state.section_force(WIDTH,[1.,0.])[0]
    N = mesh.interpolate(points)
    info = dict(run=prefix,status=status,nx=nx,ny=ny,noise=noise,diagonal=diagonal,
                initial_prior=INITIAL.__dict__,hyper_method=("fixed" if fixed_only else "hybrid" if hybrid else "variogram"),
                history=history,force=float(force),
                force_target=WIDTH,gradient_check_relative=float(fd_err),seconds=perf_counter()-t0)
    if abs(force/WIDTH-1)>1e-7:
        raise AssertionError("Force closure failed.")
    np.savez_compressed(out/(prefix+".npz"),xy=mesh.xy,triangles=mesh.cells,m=m,u=state.u.reshape(-1,2),
                        sensor_E=np.exp(N@m).reshape(44,21),sensor_u=(N@state.u.reshape(-1,2)).reshape(44,21,2))
    (out/(prefix+".json")).write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print(prefix,status,"solves",len(history),"iterations",sum(r["iterations"] for r in history),
          "force",force,"adjoint",fd_err,flush=True)
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("export",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--nx",type=int,default=22); p.add_argument("--ny",type=int,default=10)
    p.add_argument("--diagonal",action="store_true"); p.add_argument("--fixed-only",action="store_true")
    p.add_argument("--hybrid",action="store_true",help="hybrid MAP with log-variance SD 0.5")
    a=p.parse_args()
    run(a.export/"x52_specimen.npz",a.export/"manifest.json",a.output,a.nx,a.ny,a.diagonal,a.fixed_only,a.hybrid)
