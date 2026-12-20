"""Experimental tiny real gas-phase B3LYP electronic Hessian response.

Project the same GGA kernel on occupied–MO products, add the original PySCF
Coulomb/exchange functional, solve all right-hand sides together, and check the
unmodified PySCF equation before using the answer. No global PySCF changes.
"""
from __future__ import annotations

import math
import time
import numpy as np


class Unavailable(ValueError):
    """A guarded case belongs to the stock solver."""


def _require(value, message):
    if not value:
        raise Unavailable(message)


def _product_kernel(mf, grids, c, occ, co):
    """Return V_xc (MO/OCC projection) for the density from first-order MOs.

    If X is the MO response, dm(X) = 2(C X Co.T + transpose).
    For each site define T=(p*q, grad(p*q)) formed from MO p and occupied q.
    Then d(rho,grad rho)=4*T X and projected dV_xc = 4*T.T W f_xc T X.
    """
    from pyscf.dft.numint import BLKSIZE
    ni = mf._numint
    mol = mf.mol
    _, _, fxc = ni.cache_xc_kernel(mol, grids, mf.xc, c, occ, 0, max_memory=64)
    ng = len(grids.weights)
    _require(fxc.shape == (4, 4, ng) and np.isfinite(fxc).all(), "nonfinite/non-GGA kernel")
    dim = c.shape[1]*co.shape[1]
    k = np.zeros((dim, dim))
    n0 = 0
    block = 2048//BLKSIZE*BLKSIZE
    for ao, _, weights, _ in ni.block_loop(mol, grids, c.shape[0], 1, blksize=block):
        n1 = n0 + len(weights)
        mo, mo_occ = np.matmul(ao,c), np.matmul(ao,co)
        t = np.empty((4, len(weights), dim))
        t[0] = (mo[0,:,:,None]*mo_occ[0,:,None,:]).reshape(len(weights),dim)
        for d in (1,2,3):
            t[d] = (mo[d,:,:,None]*mo_occ[0,:,None,:]
                    +mo[0,:,:,None]*mo_occ[d,:,None,:]).reshape(len(weights),dim)
        f = fxc[:,:,n0:n1]*weights[None,None,:]
        # Implement the four-by-four density-component contraction in
        # row-major blocks, then use one matrix multiply for the grid sum.
        u = np.matmul(f.transpose(2,0,1), t.transpose(1,0,2)).transpose(1,0,2)
        k += t.reshape(-1,dim).T @ np.ascontiguousarray(u).reshape(-1,dim)
        n0 = n1
    _require(n0 == ng and np.isfinite(k).all(), "incomplete/nonfinite XC projection")
    return 4*k


def _perturbations(mol, h1ao, c, co):
    # Construct dS/dR for each displaced nucleus using the two AO-centre
    # contributions; h1ao comes directly from PySCF make_h1.
    nao = c.shape[0]
    ds = -mol.intor("int1e_ipovlp", comp=3)
    offsets = mol.aoslice_by_atom()
    h, s = [], []
    for a, (_, _, p0, p1) in enumerate(offsets):
        ss = np.zeros((3,nao,nao))
        ss[:,p0:p1,:] += ds[:,p0:p1,:]
        ss[:,:,p0:p1] += ds[:,p0:p1,:].transpose(0,2,1)
        s.append(c.T@ss@co)
        h.append(c.T@np.asarray(h1ao[a])@co)
    return np.concatenate(h), np.concatenate(s)


def _density_jk(mf, c, co, hyb, x):
    tmp = (c @ x @ co.T)*2
    vj,vk = mf.get_jk(mf.mol, tmp+tmp.transpose(0,2,1), hermi=1)
    return c.T@(vj-(hyb*.5)*vk)@co


def _well_conditioned_solve(a,b):
    _require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite response system")
    _require(np.max(np.abs(a-a.T)) < 1e-8, "asymmetric response system")
    eig = np.linalg.eigvalsh((a+a.T)*.5)
    _require(eig[0] > 1e-5 and eig[-1]/eig[0] < 1e7, "unstable/ill-conditioned response")
    return np.linalg.solve(a,b)


def projected_response(mf, eps, c, occ, h1ao):
    import pyscf
    from pyscf.hessian import rhf
    mol = mf.mol
    _require(pyscf.__version__ == "2.15.1", "unvalidated PySCF version")
    _require(type(mf) is pyscf.dft.rks.RKS and not mol.spin and mol.charge == 0,
             "only small neutral closed-shell RKS")
    _require(mf.xc.lower() == "b3lyp" and not mf.do_nlc() and not mol.has_ecp(),
             "only unmodified B3LYP without NLC or ECP")
    _require(c.ndim == 2 and c.shape[0] == c.shape[1] and 2 <= c.shape[0] <= 24,
             "outside 2-24 AO prototype bound")
    _require(np.isrealobj(c) and np.isrealobj(eps) and np.isfinite(c).all()
             and np.isfinite(eps).all() and np.all(np.isin(occ,[0,2])), "non-real/fractional SCF")
    idxo = np.flatnonzero(occ==2)
    idxv = np.flatnonzero(occ==0)
    _require(0<len(idxo)<len(c), "empty response sector")
    o,v = len(idxo),len(idxv)
    gap = eps[idxv,None]-eps[None,idxo]
    _require(np.min(gap)>1e-4, "near-closed gap")
    co = c[:,idxo]
    tol = float(mf.conv_tol_cpscf)
    _require(0<tol and math.isfinite(tol), "invalid original response tolerance")
    grids = getattr(mf,"second_grids",None)
    if grids is None:
        grids = mf.grids
    _require(grids.coords is not None and 0<len(grids.coords)<=100000,
             "response grid unbuilt or too big")
    om,_,hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc,mol.spin)
    _require(om==0 and np.isfinite(hyb) and 0<hyb<1, "unvalidated exchange functional")
    timings={}
    t=time.perf_counter()
    kxc = _product_kernel(mf,grids,c,occ,co)
    timings["xc_s"]=time.perf_counter()-t
    n=o*v
    vd=(idxv[:,None]*o+np.arange(o)).reshape(-1)
    kk=kxc[np.ix_(vd,vd)].copy()
    x = np.zeros((min(12,n),len(c),o))
    t=time.perf_counter()
    for lo in range(0,n,len(x)):
        count=min(len(x),n-lo)
        batch=x[:count]
        batch.fill(0)
        j=np.arange(lo,lo+count)
        batch[np.arange(count),idxv[j//o],j%o]=1
        # Each response call yields a row of output coefficients for one
        # input unit vector; the operator's matrix uses those as columns.
        kk[:,lo:lo+count] += _density_jk(mf,c,co,hyb,batch)[:,idxv,:].reshape(count,n).T
    timings["jk_s"]=time.perf_counter()-t
    kk[np.diag_indices(n)] += gap.reshape(-1)
    hs1,ss1=_perturbations(mol,h1ao,c,co)
    hs1 -= ss1*eps[idxo]
    response=np.zeros_like(ss1)
    response[:,idxo,:]=-.5*ss1[:,idxo,:]
    xc_occ = (response.reshape(len(response),-1)@kxc.T).reshape(response.shape)
    ws=hs1+xc_occ+_density_jk(mf,c,co,hyb,response)
    response[:,idxv,:]=_well_conditioned_solve(kk,-ws[:,idxv,:].reshape(len(ws),n).T).T.reshape(-1,v,o)

    # Certify against the stock PySCF operator, not the matrix just solved.
    # Gate the Frobenius norm for the entire block in its preconditioned
    # units at the *unscaled* conv_tol_cpscf (stock uses tol * block atoms).
    t=time.perf_counter()
    stock = rhf.gen_vind(mf,c,occ)
    fs = hs1 + stock(response)
    residual=(fs[:,idxv,:]+gap*response[:,idxv,:])/gap
    absolute=float(np.max(np.abs(residual*gap)))
    error=float(np.linalg.norm(residual))
    timings["stock_gate_s"]=time.perf_counter()-t
    _require(np.isfinite(error) and error<=tol, "stock response residual %.3g > %.3g"%(error,tol))
    e_occ = fs[:,idxo,:] + response[:,idxo,:]*(eps[idxo,None]-eps[None,idxo])
    _require(np.isfinite(e_occ).all(),"nonfinite orbital-energy derivative")
    ao = (c @ response).reshape(mol.natm,3,len(c),o)
    return list(ao), list(e_occ.reshape(mol.natm,3,o,o)), dict(
        algorithm="projected-direct", response_residual_norm=error, residual_max_hartree=absolute,
        response_target=tol, nao=len(c), **timings)


def attach(hess_obj, log):
    """Only change this instance. Every guard falls back to stock."""
    # This exists only in the isolated cloned lab executable.
    try:
        if __package__:
            from . import nuclear_gram_lab as ng
        else:
            import nuclear_gram_lab as ng
        try_gram=ng.guarded(hess_obj,ng.build())
    except (ImportError,AttributeError,ValueError,OSError) as exc:
        log("EXPERIMENTAL_NUCLEAR_GRAM fallback: "+str(exc))
    else:
        stock_partial=hess_obj.partial_hess_elec
        def guarded_partial(*args,**kwargs):
            start=time.perf_counter()
            try:
                result=try_gram(*args,**kwargs)
            except (AttributeError,ValueError,MemoryError) as exc:
                log("EXPERIMENTAL_NUCLEAR_GRAM fallback: "+str(exc))
                return stock_partial(*args,**kwargs)
            log("EXPERIMENTAL_NUCLEAR_GRAM result partial_s=%.9f"%(time.perf_counter()-start))
            return result
        hess_obj.partial_hess_elec=guarded_partial
    stock=hess_obj.solve_mo1
    def solve(eps,c,occ,h1ao,fx=None,atmlst=None,max_memory=4000,verbose=None):
        try:
            _require(fx is None and (atmlst is None or list(atmlst)==list(range(hess_obj.mol.natm))),
                     "custom/partial response")
            _require(hess_obj.level_shift==0 and not hess_obj.grid_response,"shifted/grid-response Hessian")
            m,e,diag=projected_response(hess_obj.base,eps,c,occ,h1ao)
        except (Unavailable, np.linalg.LinAlgError, MemoryError) as exc:
            log("EXPERIMENTAL_HESS_RESPONSE fallback: "+str(exc))
            return stock(eps,c,occ,h1ao,fx,atmlst,max_memory,verbose)
        import json
        log("EXPERIMENTAL_HESS_RESPONSE result "+json.dumps(diag,sort_keys=True))
        return m,e
    hess_obj.solve_mo1=solve

