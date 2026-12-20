"""Bounded CPU low-singlet state-averaged CASSCF single point."""
from __future__ import annotations
import math

if __package__:
    from . import casscf_sp as base, sa_natural, sa_pair_diagnostics as pair
else:
    import casscf_sp as base, sa_natural, sa_pair_diagnostics as pair

METHOD = "SA-CASSCF"
SCHEMA = "molviz.sa-casscf-sp/1"
POLICY = "lowest-isolated-singlets-by-energy"
WEIGHTS = "casscf_state_weights"
KEYS = (*base.KEYS, WEIGHTS)
MAX_AO = 32
MAX_ACTIVE = 4
SPIN_TOL = 1e-8
GAP = 1e-6
FD_STEP = 1e-4
FD_TOL = 1e-5

def requested(method):
    return str(method or "").strip().upper() == METHOD

def settings(raw, nelec=None):
    if type(raw) is not dict:
        raise ValueError("SA-CASSCF options must be an object")
    weights = raw.get(WEIGHTS)
    occ = raw.get(sa_natural.OPTION,False)
    if type(occ) is not bool:
        raise ValueError("casscf_natural_occupations must be true or false")
    want_pair = pair.requested(raw,METHOD,"sp","pyscf")
    ref = base.settings({k:v for k,v in raw.items() if k not in (WEIGHTS,sa_natural.OPTION,pair.OPTION)},nelec)
    if want_pair:
        ref[pair.OPTION] = True
    if occ:
        ref[sa_natural.OPTION] = True
    ids = ref[base.KEYS[1]]
    if len(ids) > MAX_ACTIVE or ids[-1] > MAX_AO:
        raise ValueError("SA-CASSCF accepts at most 4 active orbitals and initial indices at most 32")
    if (type(weights) is not list or len(weights) not in (2,3)
            or any(type(w) not in (int,float) or not .05 <= w <= .95 for w in weights)
            or any(a < b for a,b in zip(weights,weights[1:]))
            or abs(math.fsum(weights)-1) > 1e-12):
        raise ValueError("SA-CASSCF requires two or three declared non-increasing weights in [0.05,0.95] summing to one")
    return dict(ref, **{WEIGHTS:weights.copy()})

scope = base.scope

def label(opts,basis):
    n,ids = (opts[k] for k in base.KEYS)
    return "SA-CASSCF(%d,%d) weighted objective/%s" % (n,len(ids),basis)

def _scalar(x):
    return type(x) in (int,float) and math.isfinite(x)

def _small(x,limit):
    return _scalar(x) and 0 <= x <= limit

def _dimensions(ncas,n):
    m = n//2
    z = math.comb(ncas,m)
    return z, z*z - math.comb(ncas,m+1)*math.comb(ncas,m-1)

def verify(record,opts,result):
    if (type(record) is not dict or record.get("schema") != SCHEMA or record.get("backend_version") != base.VERSION
            or record.get("root_policy") != POLICY or record.get("optimized_shared_orbitals") is not True
            or record.get("converged") is not True or result.get("job_type") != "sp"
            or result.get("device") != "cpu" or result.get("method") != METHOD or result.get("scf_method") != "RHF"
            or result.get("scf_converged") is not True or result.get("ecp") != {} or result.get("ecp_core") != {}
            or result.get("scf_integral_model") != {"kind":"conventional"}
            or result.get("charge") != 0 or result.get("mult") != 1):
        raise ValueError("Missing verified shared-orbitals SA-CASSCF model")
    ne,nao = record.get("total_electrons"),result.get("nao")
    opts = settings(opts,ne)
    n,ids,w = (opts[k] for k in KEYS)
    ncas = len(ids)
    nc = (ne-n)//2 if type(ne) is int else -1
    _,ns = _dimensions(ncas,n)
    if (type(ne) is not int or type(nao) is not int or not ncas <= nao <= MAX_AO
            or ids[-1] > nao or not 0 <= nc <= nao-ncas or len(w)>ns
            or record.get("initial_rhf_orbitals") != ids
            or any(type(i) is not int for i in record["initial_rhf_orbitals"])):
        raise ValueError("SA-CASSCF orbital and electron partition does not match")
    nrot = nc*ncas+(nao-nc-ncas)*(nc+ncas)
    for key,val in (("active_electrons",n),("inactive_doubly_occupied",nc),
                    ("singlet_dimension",ns),("orbital_rotation_count",nrot)):
        if type(record.get(key)) is not int or record[key] != val:
            raise ValueError("SA-CASSCF model size mismatch: "+key)
    for key,lim in (("weighted_orbital_gradient_norm",base.MC_GRAD),
                    ("weighted_gradient_linearity_error",1e-9),("rhf_gradient_norm",1e-7),
                    ("max_ci_overlap_error",1e-9),("weighted_density_trace_error",1e-8)):
        if not _small(record.get(key),lim):
            raise ValueError("Failed SA-CASSCF numerical gate: "+key)
    rows = record.get("roots")
    if type(rows) is not list or len(rows)!=len(w):
        raise ValueError("Wrong number of singlet energies")
    es = []
    root_keys={"root","weight","energy_hartree","ci_residual_hartree","singlet_residual",
                "ci_norm_error","active_density_trace_error","orbital_gradient_norm",
                "nearest_singlet_separation_hartree"}
    for i,(p,weight) in enumerate(zip(rows,w),1):
        if (type(p) is not dict or set(p) != root_keys or type(p["root"]) is not int or p["root"] != i
                or not _scalar(p["weight"]) or p["weight"] != weight or not _scalar(p["energy_hartree"])):
            raise ValueError("Malformed ordered SA-CASSCF root")
        es.append(p["energy_hartree"])
        if (not _small(p["ci_residual_hartree"],base.CI_RES) or not _small(p["singlet_residual"],SPIN_TOL)
                or not _small(p["ci_norm_error"],1e-9) or not _small(p["active_density_trace_error"],1e-8)
                or not _small(p["orbital_gradient_norm"],1e6)
                or not _scalar(p["nearest_singlet_separation_hartree"])
                or p["nearest_singlet_separation_hartree"] < GAP):
            raise ValueError("Unverified singlet root eigenpair or separation")
    if any(b-a<GAP for a,b in zip(es,es[1:])):
        raise ValueError("Selected singlet roots are degenerate or unordered")
    e = record.get("weighted_objective_hartree")
    if (not _scalar(e) or not _scalar(result.get("energy")) or result["energy"]!=e
            or not _scalar(record.get("rhf_energy_hartree"))
            or abs(math.fsum(v*ee for v,ee in zip(w,es))-e)>1e-9):
        raise ValueError("SA-CASSCF weighted objective differs from weighted state energies")
    probes = record.get("orbital_fd_probes")
    if type(probes) is not list or (not 1 <= len(probes) <= min(2,nrot) if nrot else probes != []):
        raise ValueError("Missing or excess SA-CASSCF finite-difference stationarity probes")
    seen = set()
    for q in probes:
        if type(q) is not dict or set(q) != {"packed_index","step_radian","central_gradient_hartree_per_radian",
                                         "fine_central_gradient_hartree_per_radian"}:
            raise ValueError("Malformed orbital probe")
        idx,a,b = (q[k] for k in ("packed_index","central_gradient_hartree_per_radian","fine_central_gradient_hartree_per_radian"))
        if (type(idx) is not int or not 0<=idx<nrot or idx in seen or q["step_radian"] != FD_STEP
                or not all(_scalar(t) and abs(t)<=FD_TOL for t in (a,b)) or abs(a-b)>2e-6):
            raise ValueError("SA-CASSCF weighted near-stationarity check failed")
        seen.add(idx)
    sa_natural.verify(record,opts.get(sa_natural.OPTION,False),base.CI_RES,SPIN_TOL,GAP)
    pair.verify(record,opts.get(pair.OPTION,False))
    return record

def _spin_matrix(ncas,n,action):
    """Pinned spin action injected for synthetic Fourier/matrix checks."""
    import numpy as np
    comb,ns = _dimensions(ncas,n)
    z = comb*comb
    S2 = np.column_stack([np.asarray(action(v.reshape(comb,comb))).ravel()
                          for v in np.eye(z)])
    if not np.isrealobj(S2) or not np.isfinite(S2).all() or np.max(np.abs(S2-S2.T))>1e-12:
        raise ArithmeticError("Invalid active-space spin-square operator")
    vals,vecs = np.linalg.eigh(S2)
    low = np.abs(vals)<1e-9
    possibles = [s*(s+1) for s in range(min(n//2, ncas-n//2)+1)]
    if np.count_nonzero(low)!=ns or any(min(abs(a-v) for a in possibles)>1e-8 for v in vals):
        raise ArithmeticError("S² spectrum or exact singlet rank mismatch")
    return vecs[:,low]

def _eigensystem(H,Q,nroots):
    import numpy as np
    H=np.asarray(H)
    if (H.shape!=(Q.shape[0],)*2 or not np.isrealobj(H) or not np.isfinite(H).all()
            or np.max(np.abs(H-H.T))>1e-10):
        raise ArithmeticError("Invalid unpenalized CAS Hamiltonian")
    HQ=H@Q
    P=Q.T@HQ
    if np.linalg.norm(HQ-Q@P,ord=np.inf)>1e-9:
        raise ArithmeticError("CAS Hamiltonian does not preserve the singlet subspace")
    es,V=np.linalg.eigh(P)
    if len(es)<nroots:
        raise ValueError("Number of roots exceeds the exact singlet dimension")
    # If the requested manifold is proper, also check the first excluded singlet.
    sep=[float(np.min(np.abs(np.delete(es,i)-es[i]))) for i in range(nroots)]
    if not np.isfinite(es).all() or min(sep)<GAP:
        raise ArithmeticError("Selected singlet energies are not isolated")
    return es[:nroots], Q@V[:,:nroots], sep

def solve(mol,opts,*,gradient_state=False):
    import numpy as np
    import pyscf
    from pyscf import scf,mcscf
    from pyscf.fci import direct_spin1,spin_op
    if pyscf.__version__!=base.VERSION:
        raise ValueError("SA-CASSCF requires PySCF "+base.VERSION)
    ne,nao=int(mol.nelectron),int(mol.nao_nr())
    accepted=settings(opts,ne)
    n,ids,w=(accepted[k] for k in KEYS)
    ncas,nr=len(ids),len(w)
    comb,ns=_dimensions(ncas,n)
    nc=(ne-n)//2
    if ids[-1]>nao or nao>MAX_AO or nc+ncas>nao or nr>ns:
        raise ValueError("Unsupported declared SA-CASSCF AO basis or singlet dimension")
    mf=scf.RHF(mol)
    if type(mf) is not scf.hf.RHF or getattr(mf,"with_df",None) is not None or mol.symmetry:
        raise ValueError("Expected symmetry-off conventional RHF")
    mf.chkfile=None
    mf.conv_tol,mf.conv_tol_grad,mf.max_cycle,mf.level_shift=base.SCF_TOL,1e-8,100,0.0
    ehf=float(mf.kernel())
    if not mf.converged:
        raise ArithmeticError("SA-CASSCF RHF reference did not converge")
    C,eps,occ=map(np.asarray,(mf.mo_coeff,mf.mo_energy,mf.mo_occ))
    if (C.shape!=(nao,nao) or eps.shape!=(nao,) or not np.isrealobj(C) or not np.isrealobj(eps)
            or not np.isfinite(C).all() or not np.isfinite(eps).all() or not math.isfinite(ehf)
            or not np.array_equal(occ,np.r_[np.full(ne//2,2),np.zeros(nao-ne//2)])
            or np.min(eps[ne//2:])-np.max(eps[:ne//2])<1e-7):
        raise ArithmeticError("Invalid or ambiguous initial RHF occupied/virtual partition")
    rhf_grad=float(np.linalg.norm(mf.get_grad(C,occ)))
    if not _small(rhf_grad,1e-7):
        raise ArithmeticError("Final RHF gradient failed verification")
    selected=np.array([i in ids for i in range(1,nao+1)])
    for m,e in ((selected[:ne//2],eps[:ne//2]),(selected[ne//2:],eps[ne//2:])):
        if m.any() and (~m).any() and np.min(np.abs(e[m,None]-e[~m]))<1e-7:
            raise ArithmeticError("Degenerate orbital group crosses selected CAS boundary")
    nel=(n//2,n//2)
    def spin_action(v):
        return spin_op.contract_ss(v,ncas,nel)
    Q=_spin_matrix(ncas,n,spin_action)
    def cas_h(h1,h2):
        addr,H=direct_spin1.pspace(h1,h2,ncas,nel,np=comb**2)
        if not np.array_equal(addr,np.arange(comb**2)):
            raise ArithmeticError("Full determinant ordering missing")
        return H
    class DenseSinglet(direct_spin1.FCISolver):
        def kernel(self,h1,h2,norb,nelec,ci0=None,nroots=None,ecore=0,**kwargs):
            if norb!=ncas or tuple(nelec)!=nel or nroots!=nr:
                raise ValueError("Native SA optimizer changed the requested CI space")
            es,V,_=_eigensystem(cas_h(h1,h2),Q,nr)
            self.eci=es+ecore
            self.ci=[np.ascontiguousarray(v.reshape(comb,comb)).view(direct_spin1.FCIvector) for v in V.T]
            self.converged=[True]*nr
            return self.eci,self.ci
        # Same exact singlet solver for SA micro-orbital updates; don't dispatch
        # through self.kernel since the native SA wrapper intercepts that name.
        approx_kernel=kernel
    mc=mcscf.CASSCF(mf,ncas,nel,ncore=nc,frozen=None)
    mc.chkfile=None
    mc.conv_tol,mc.conv_tol_grad,mc.max_cycle_macro=base.MC_TOL,base.MC_GRAD,50
    if gradient_state:
        mc.conv_tol,mc.conv_tol_grad,mc.max_cycle_macro=1e-12,5e-8,120
    mc.canonicalization=mc.internal_rotation=mc.natorb=False
    mc.fcisolver=DenseSinglet(mol)
    mc.fcisolver.spin=0
    mc=mc.state_average_(w.copy())
    mo0=mc.sort_mo(ids,mo_coeff=C,base=1)
    weighted,_,ci,mo,_=mc.kernel(mo_coeff=mo0)
    if not mc.converged:
        raise ArithmeticError("Shared state-averaged orbitals did not converge")
    mo=np.asarray(mo)
    if (mo.shape!=(nao,nao) or not np.isrealobj(mo) or not np.isfinite(mo).all()
            or np.max(np.abs(mo.T@mf.get_ovlp()@mo-np.eye(nao)))>1e-8
            or not isinstance(ci,(list,tuple)) or len(ci)!=nr):
        raise ArithmeticError("Invalid common orbital or state vectors")
    h1,ecore=mc.get_h1eff(mo)
    h2=mc.get_h2eff(mo)
    hfinal=cas_h(h1,h2)
    ef,exact_vectors,sep=_eigensystem(hfinal,Q,nr)
    native=np.asarray(mc.e_states)
    if native.shape!=(nr,) or not np.isrealobj(native) or not np.isfinite(native).all() or np.max(np.abs(native-(ef+ecore)))>1e-9:
        raise ArithmeticError("Native state energies do not match final shared-orbital singlet spectrum")
    if gradient_state:
        exact=[np.ascontiguousarray(col.reshape(comb,comb)).view(direct_spin1.FCIvector) for col in exact_vectors.T]
        pol_overlap=min(abs(float(np.vdot(c,d))) for c,d in zip(ci,exact))
        pol_shift=max(abs(native-(ef+ecore)))
        if pol_overlap<.9999 or pol_shift>1e-9:
            raise ArithmeticError("Final exact CI rediagonalization changed the ordered SA states")
        ci=exact
        native=ef+ecore
        weighted=math.fsum(a*float(b) for a,b in zip(w,native))
    hcontract=direct_spin1.absorb_h1e(h1,h2,ncas,nel,.5)
    per,dm1,dm2,grads,flattened=[],[],[],[],[]
    eris=mc.ao2mo(mo)
    for i,cf in enumerate(ci):
        v=np.asarray(cf)
        if v.shape!=(comb,comb) or not np.isrealobj(v) or not np.isfinite(v).all():
            raise ArithmeticError("Invalid CI vector for an accepted singlet")
        d1,d2=direct_spin1.make_rdm12(v,ncas,nel)
        dm1.append(d1)
        dm2.append(d2)
        g=np.asarray(mc.get_grad(mo,(d1,d2),eris=eris))
        grads.append(g)
        flattened.append(v.ravel())
        action=direct_spin1.contract_2e(hcontract,v,ncas,nel)
        per.append(dict(root=i+1,weight=w[i],energy_hartree=float(native[i]),
            ci_residual_hartree=float(np.linalg.norm(action-(native[i]-ecore)*v)),
            singlet_residual=float(np.linalg.norm(spin_action(v))),
            ci_norm_error=abs(float(np.linalg.norm(v))-1),
            active_density_trace_error=abs(float(np.trace(d1))-n),
            orbital_gradient_norm=float(np.linalg.norm(g)),
            nearest_singlet_separation_hartree=sep[i]))
    D1,D2=(np.einsum("i,i...->...",w,np.asarray(ds)) for ds in (dm1,dm2))
    g=np.asarray(mc.get_grad(mo,(D1,D2),eris=eris))
    if not np.isfinite(g).all() or not np.isfinite(grads).all():
        raise ArithmeticError("Nonfinite state-averaged orbital gradients")
    gd=np.einsum("i,ij->j",w,np.asarray(grads))
    flat=np.asarray(flattened)
    probes=[]
    rotation_indices=np.argwhere(mc.uniq_var_indices(nao,nc,ncas,None))
    if len(rotation_indices)!=len(g):
        raise ArithmeticError("Independent orbital rotation index mismatch")
    if len(g):
        important=sorted({int(np.argmax(abs(g))),int(np.argmax(np.max(np.abs(grads),axis=0)))})
        def objective(m):
            hh,ee=mc.get_h1eff(m)
            xx,_,_=_eigensystem(cas_h(hh,mc.get_h2eff(m)),Q,nr)
            return math.fsum(v*float(z+ee) for v,z in zip(w,xx))
        for k in important:
            a,b=rotation_indices[k]
            vals=[]
            for h in (FD_STEP,FD_STEP/2):
                ee=[]
                for sign in (-1,1):
                    f=mo.copy()
                    c,s=math.cos(h),sign*math.sin(h)
                    f[:,b]=c*mo[:,b]+s*mo[:,a]
                    f[:,a]=c*mo[:,a]-s*mo[:,b]
                    ee.append(objective(f))
                vals.append((ee[1]-ee[0])/(2*h))
            probes.append(dict(packed_index=k,step_radian=FD_STEP,
                central_gradient_hartree_per_radian=vals[0],fine_central_gradient_hartree_per_radian=vals[1]))
    evidence=dict(schema=SCHEMA,backend_version=base.VERSION,root_policy=POLICY,converged=True,
        optimized_shared_orbitals=True,total_electrons=ne,active_electrons=n,
        initial_rhf_orbitals=ids,inactive_doubly_occupied=nc,singlet_dimension=ns,orbital_rotation_count=len(g),
        weighted_objective_hartree=float(weighted),rhf_energy_hartree=ehf,
        rhf_gradient_norm=rhf_grad,weighted_orbital_gradient_norm=float(np.linalg.norm(g)),
        weighted_gradient_linearity_error=float(np.linalg.norm(g-gd)),
        max_ci_overlap_error=float(np.max(np.abs(flat@flat.T-np.eye(nr)))),
        weighted_density_trace_error=abs(float(np.trace(D1))-n),orbital_fd_probes=probes,roots=per)
    if accepted.get(sa_natural.OPTION):
        evidence[sa_natural.FIELD]=sa_natural.build(evidence,hfinal,ecore,flat,dm1,D1)
        if accepted.get(pair.OPTION):
            evidence[pair.FIELD]=pair.build(evidence[sa_natural.FIELD])
    ans=evidence,int(mf.cycles)
    if not gradient_state: return ans
    return (*ans,mf,mc,mo0,mo,ci,dm1,dm2,D1,D2,float(pol_overlap),float(pol_shift))
