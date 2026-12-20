"""Real full spin-conserving TDHF with fixed-cavity fast-only C-PCM response.

The ground state is equilibrated at epsilon_static. A different optical
dielectric changes the derivative of the reaction field, never that SCF.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from molviz import uhf_static_alpha as st, uhf_cpcm_alpha as eq, uhf_dynamic_alpha as dyn
from molviz import cpcm_alpha as closed
from molviz.dynamic_alpha import _read, _json, _keys, _finite, _vector, _digest, ERR_CODES

INPUT = "molviz.uhf-cpcm-noneq-dynamic-solute-polarizability-task/1"
OUTPUT = "molviz.uhf-cpcm-noneq-dynamic-solute-polarizability-result/1"
MODEL = "fixed-SWIG equilibrium-static UHF / full spin-conserving TDHF plus fast C-PCM kernel"
FIELD = eq.FIELD
CONVENTION = "real clamped-nuclei solute dipole response to cos(omega t); epsilon_optical fixed; omega=0 is fast-branch continuation"
PIN, BOHR_A, MIN_EIG, MAX_COND = st.PIN, st.BOHR_A, st.MIN_EIG, st.MAX_COND
MAX_FRACTION = dyn.MAX_FRACTION
UHFAlphaError, require, counts = st.UHFAlphaError, st.require, st.counts
_FIN = ("basis", "charge", "multiplicity", "atoms")
_CAV = ("lebedev_points", "radii_angstrom")


def task_static(t):
    return dict(schema=eq.INPUT, dielectric=t["epsilon_static"], **{k:t[k] for k in (*_FIN,*_CAV)})


def normalize(t):
    require(_keys(t,("schema",*_FIN,*_CAV,"epsilon_static","epsilon_optical","photon_energies_hartree"))
            and t["schema"]==INPUT and all(_finite(t[k]) for k in ("epsilon_static","epsilon_optical"))
            and 1<=t["epsilon_optical"]<=t["epsilon_static"]<=120,
            "need explicit fixed cavity and 1 <= epsilon_optical <= epsilon_static <= 120", "E_USAGE")
    b=eq.normalize(task_static(t))
    d=dyn.normalize(dict(schema=dyn.INPUT,photon_energies_hartree=t["photon_energies_hartree"],**{k:b[k] for k in _FIN}))
    return dict(schema=INPUT,**{k:b[k] for k in (*_FIN,*_CAV)},epsilon_static=b["dielectric"],
                epsilon_optical=float(t["epsilon_optical"]),photon_energies_hartree=d["photon_energies_hartree"])


def ramp(eps):
    f=1-1/eps
    return [eps] if f==0 else [1/(1-f*k/6) for k in range(1,6)]+[eps]


def header(t):
    return dict(eq.header(task_static(t)),schema=OUTPUT,task_sha256=_digest(t),method=MODEL,field_coupling=FIELD,
                convention=CONVENTION,epsilon_static=t["epsilon_static"],epsilon_optical=t["epsilon_optical"],
                max_first_pole_fraction=MAX_FRACTION)


def verify(t,o):
    h=header(t);d=h["rotations"]
    stats=("energy_hartree","ao_min_overlap","orbital_residual","s2","min_orbital_gap_ha")
    require(_keys(o,(*h,*stats,"ground_density_sha256","scf_branch","pcm","stability","frequency_poles_ha",
                         "mode_dipole_projections","tensors")) and all(_json(o[k])==_json(v) for k,v in h.items()),
            "dynamic UHF/PCM method, reference or request receipt mismatch")
    sha=lambda s:type(s) is str and len(s)==64 and set(s)<=set("0123456789abcdef")
    near=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=2e-9)
    stable=lambda v:_vector(v,d) and v==sorted(v) and v[0]>=MIN_EIG and v[-1]<=MAX_COND*v[0]
    require(all(_finite(o[k]) for k in stats) and o["ao_min_overlap"]>=1e-6 and 0<=o["orbital_residual"]<=1e-7
            and o["min_orbital_gap_ha"]>=1e-5 and -1e-6<=o["s2"]-h["spin_target_s2"]<=.15
            and sha(o["ground_density_sha256"]), "unqualified stationary SCF receipt")
    branch=o["scf_branch"];r=ramp(t["epsilon_static"])
    require(type(branch) is list and len(branch)==len(r),"missing static dielectric ramp")
    for eps,v in zip(r,branch):
        require(_keys(v,("eps","minimum_occupied_overlap","s2")) and _finite(v["eps"]) and v["eps"]==eps
                and _finite(v["minimum_occupied_overlap"]) and .97<=v["minimum_occupied_overlap"]<=1+1e-8
                and _finite(v["s2"]) and -1e-6<=v["s2"]-h["spin_target_s2"]<=.15,"invalid static reference branch")
    c=o["pcm"]; fs=1-1/t["epsilon_static"];ff=1-1/t["epsilon_optical"]
    ch=("surface_sha256","patches","f_static","f_optical","ground_potential","q_equilibrium_static",
        "q_fast_at_ground","q_slow_frozen","equilibrium_half_interaction_hartree","normalized_surface_eig_bounds",
        "surface_solve_residual","native_static_layer_error","native_optical_kernel_error","fast_kernel_max_cross_spin_ha")
    require(_keys(c,ch) and sha(c["surface_sha256"]) and type(c["patches"]) is int and
            0<c["patches"]<=len(t["atoms"])*t["lebedev_points"],"wrong fixed-cavity receipt")
    N=c["patches"];q0=c["q_equilibrium_static"];qf=c["q_fast_at_ground"];qs=c["q_slow_frozen"];v=c["ground_potential"]
    require(all(_finite(c[k]) for k in ("f_static","f_optical",*ch[8:9],*ch[10:])) and near(c["f_static"],fs) and near(c["f_optical"],ff)
            and all(_vector(x,N) for x in (q0,qf,qs,v))
            and _vector(c["normalized_surface_eig_bounds"],2)
            and 1e-10<=c["normalized_surface_eig_bounds"][0]<=c["normalized_surface_eig_bounds"][1]
                <=1e9*c["normalized_surface_eig_bounds"][0]
            and all(0<=c[k]<=1e-8 for k in ch[10:13])
            and c["fast_kernel_max_cross_spin_ha"]>=0,"bad fixed cavity or native-layer checks")
    require(all(near(x,y+z) and near(y,(ff/fs)*x if fs else 0.) for x,y,z in zip(q0,qf,qs))
            and (fs or max(map(abs,q0),default=0.)<1e-10)
            and c["equilibrium_half_interaction_hartree"]<=1e-9
            and near(c["equilibrium_half_interaction_hartree"],.5*math.fsum(x*y for x,y in zip(v,q0))),
            "frozen/fast charge split cannot reconstruct equilibrium reference")
    x=o["stability"]
    spec=("real_optical_ha","imaginary_ha","real_equilibrium_ha","real_frozen_ha")
    bound=("optical_kernel_eig_bounds","equilibrium_kernel_eig_bounds")
    err=("hessian_max_skew","kinetic_metric_residual","mode_eigen_residual")
    require(_keys(x,(*spec,*bound,*err)) and all(stable(x[k]) for k in spec) and
           all(_vector(x[k],2) and x[k][0]<=x[k][1]<=1e-9 for k in bound)
           and all(_finite(x[k]) and 0<=x[k]<=1e-8 for k in err),"failed real/imaginary UHF stability or reciprocity")
    t0=ff/fs if fs else 0.
    require(all(near(y,t0*z) for y,z in zip(x[bound[0]],x[bound[1]]))
            and c["fast_kernel_max_cross_spin_ha"]<=abs(x[bound[0]][0])+2e-9
            and all(es<=eo+2e-9 and eo<=ef+2e-9 for es,eo,ef in zip(x[spec[2]],x[spec[0]],x[spec[3]])),
            "optical kernel out of the fixed-to-equilibrium envelope")
    p=o["frequency_poles_ha"];y=o["mode_dipole_projections"]
    require(_vector(p,d) and p==sorted(p) and p[0]>=MIN_EIG*(1-1e-8)
            and type(y) is list and len(y)==d and all(_vector(row,3) for row in y),"bad complete finite-basis pole spectrum")
    for i in (0,-1):
        a,b=x[spec[0]],x[spec[1]]
        require(math.sqrt(a[0]*b[0])*(1-1e-7)<=p[i]<=math.sqrt(a[-1]*b[-1])*(1+1e-7),"invalid pole outside stable operator bounds")
    res=o["tensors"];w=t["photon_energies_hartree"]
    require(type(res) is list and len(res)==len(w),"wrong dynamic tensor sample count")
    for omega,v in zip(w,res):
        require(_keys(v,("photon_energy_hartree","alpha_au","isotropic_alpha_au","direct_solve_delta_au","linear_residual"))
                and _finite(v["photon_energy_hartree"]) and v["photon_energy_hartree"]==omega
                and omega<=MAX_FRACTION*p[0] and _finite(v["isotropic_alpha_au"])
                and all(_finite(v[k]) and 0<=v[k]<=1e-8 for k in ("direct_solve_delta_au","linear_residual")),
                "out-of-window dynamic tensor or failed solve")
        A=v["alpha_au"]
        require(type(A) is list and len(A)==3 and all(_vector(row,3) for row in A),"bad Cartesian tensor")
        for j in range(3):
            for k in range(3):
                require(near(A[j][k],2*math.fsum(a[j]*a[k]/((p0-omega)*(p0+omega)) for a,p0 in zip(y,p))),
                        "spectral closure failed for frequency/Cartesian component")
        require(near(v["isotropic_alpha_au"],sum(A[i][i] for i in range(3))/3),"wrong isotropic tensor")
    return o


def solve(t, *, _return_stable_mode_primitives=False, _return_placzek_geometry_primitives=False):
    import numpy as np
    import pyscf
    from scipy import linalg
    from pyscf import df,gto,lib,scf
    from pyscf.solvent import pcm

    require(pyscf.__version__==PIN and all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h
            for m,h in ((pcm,eq.PCM_SHA),(scf.hf,st.HF_SHA),(scf.uhf,st.UHF_SHA))),
            "requires pinned PySCF HF/UHF/PCM backend", "E_ENGINE_MISSING")
    lib.num_threads(1)
    n,_,spin,na,nb,d=counts(t);ab=[na,nb]
    es,ef=t["epsilon_static"],t["epsilon_optical"];fs,ff=1-1/es,1-1/ef
    mol=gto.M(atom=[(x["symbol"],np.asarray(x["position_angstrom"])/BOHR_A) for x in t["atoms"]],
              unit="Bohr",basis=t["basis"],charge=0,spin=spin,symmetry=False,cart=False,
              parse_arg=False,verbose=0,max_memory=350)
    require(mol.nao_nr()==n and mol.nelec==(na,nb) and not mol.ecp and not mol.pseudo,"backend basis or spin mismatch")
    tref=scf.uhf.UHF(mol);mf=pcm.pcm_for_scf(scf.uhf.UHF(mol))
    ws=mf.with_solvent
    def setup(s,eps):
        s.eps=eps;s.method="C-PCM";s.surface_discretization_method="SWIG";s.lebedev_order=eq.RULES[t["lebedev_points"]]
        s.radii_table=pcm.modified_Bondi.copy()
        for key,val in t["radii_angstrom"].items():s.radii_table[st.Z[key]]=val/BOHR_A
        s.frozen=False;s.equilibrium_solvation=True;s.build()
    # Never assign the optical dielectric to the ground-state solvent object.
    setup(ws,es);surface_hash=_digest(closed.base._surface(ws));N=len(ws.surface["grid_coords"])
    require(0<N<=len(t["atoms"])*t["lebedev_points"],"bad fixed SWIG mesh")
    ma=lambda A:float(np.max(abs(A),initial=0))
    for m in (tref,mf):
        m.chkfile=None;m.conv_tol=1e-13;m.conv_tol_grad=5e-9;m.max_cycle=140;m.diis_space=12
    tref.kernel();require(tref.converged,"vacuum initializer did not converge","E_NOCONV")
    dm=tref.make_rdm1();occ0=[c[:,o>0] for c,o in zip(tref.mo_coeff,tref.mo_occ)]
    S0=tref.get_ovlp();branch=[]
    for epsi in ramp(es):
        ws.eps=epsi;ws.build()
        require(_digest(closed.base._surface(ws))==surface_hash,"static ramp changed the fixed cavity")
        E=float(mf.kernel(dm0=dm));require(mf.converged,"static-dielectric SCF did not converge","E_NOCONV")
        occ1=[c[:,o>0] for c,o in zip(mf.mo_coeff,mf.mo_occ)]
        require([x.shape[1] for x in occ1]==ab,"ramp changed spin occupations","E_NOCONV")
        smin=min(float(np.linalg.svd(x.T@S0@y,compute_uv=False)[-1]) for x,y in zip(occ0,occ1) if x.shape[1])
        s2=float(mf.spin_square()[0])
        require(smin>=.97 and -1e-6<=s2-spin*(spin+2)/4<=.15,"static ramp left near-reference spin branch","E_NOCONV")
        branch.append(dict(eps=epsi,minimum_occupied_overlap=smin,s2=s2))
        occ0=occ1;dm=mf.make_rdm1()
    C=np.array(mf.mo_coeff);occ=np.array(mf.mo_occ);e=np.array(mf.mo_energy)
    require(C.shape==(2,n,n) and np.isrealobj(C) and all(np.array_equal(O,np.arange(n)<k) for O,k in zip(occ,ab)),
            "integer real canonical UHF required","E_NOCONV")
    dm=mf.make_rdm1();ds=dm.sum(axis=0);wp,V=ws.kernel(ds);iq=ws._intermediates
    require(ws.eps==es and not ws.frozen and ws.equilibrium_solvation and _digest(closed.base._surface(ws))==surface_hash,
            "static reference model changed")
    O=tref.get_ovlp();lo=float(linalg.eigvalsh(O)[0]);F=tref.get_fock(dm=dm)+V
    ro=max(max(ma(c.T@O@c-np.eye(n)),ma(c.T@f@c-np.diag(ep))) for c,f,ep in zip(C,F,e))
    s2=float(mf.spin_square()[0])
    require(lo>=1e-6 and ro<=1e-7 and -1e-6<=s2-spin*(spin+2)/4<=.15,"unqualified stationary equilibrium UHF","E_NOCONV")
    Co=[c[:,:k] for c,k in zip(C,ab)];Cv=[c[:,k:] for c,k in zip(C,ab)]
    gap=np.concatenate([(u[k:,None]-u[None,:k]).ravel() for u,k in zip(e,ab)])
    require(gap.min()>=1e-5,"equilibrium orbital gap too small","E_NOCONV")
    S=np.asarray(iq["S"])
    require(S.shape==(N,N) and np.diag(S).min()>0 and ma(S-S.T)<=1e-12 and ma(S-iq["K"])<=1e-12
            and ma(iq["R"]+fs*np.eye(N))<=2e-12,"not pinned conductor-like PCM boundary")
    z=1/np.sqrt(np.diag(S));Q=z[:,None]*S*z
    ee=linalg.eigvalsh((Q+Q.T)/2)
    require(ee[0]>=1e-10 and ee[-1]<=1e9*ee[0],"unstable fixed C-PCM surface","E_NOCONV")
    chol=linalg.cho_factor((Q+Q.T)/2)
    def inv(y):
        return z[:,None]*linalg.cho_solve(chol,z[:,None]*y) if y.ndim==2 else z*linalg.cho_solve(chol,z*y)
    fake=gto.fakemol_for_charges(ws.surface["grid_coords"],expnt=np.asarray(ws.surface["charge_exp"])**2)
    T=df.incore.aux_e2(mol,fake,intor="int3c2e_sph",aosym="s1").reshape(n,n,N)
    v0=ws.v_grids_n-np.einsum("pqg,qp->g",T,ds)
    Sv=inv(v0);q0=-fs*Sv;qf=-ff*Sv;qs=-(fs-ff)*Sv
    v_expect=-np.einsum("pqg,g->pq",T,q0)
    nl=max(ma(q0-iq["q_sym"]),ma(v0-iq["v_grids"]),ma(V-v_expect),abs(wp-.5*(v0@q0)),abs(mf.scf_summary["e_solvent"]-wp))
    require(nl<=1e-8 and ma(T-T.transpose(1,0,2))<=2e-10,"static charge or variational half-energy mismatch","E_NOCONV")
    with mol.with_common_orig(mol.atom_coords().mean(axis=0)):
        rr=mol.intor("int1e_r",comp=3)
    B=np.concatenate([np.array([v.T@op@o for op in rr]).reshape(3,-1).T for v,o in zip(Cv,Co)])
    U=np.concatenate([np.einsum("pa,pqg,qi->gai",v,T,o,optimize=True).reshape(N,-1) for v,o in zip(Cv,Co)],axis=1)
    X=inv(U);bound=max(ma(S@q0+fs*v0),ma(S@qf+ff*v0),ma(S@qs+(fs-ff)*v0),ma(S@X-U))
    Kplus=-2*(U.T@X);Kfast=ff*Kplus;Kstatic=fs*Kplus
    eri=mol.intor("int2e",aosym="s1").reshape((n,)*4)
    real0=np.diag(gap);imag=np.diag(gap);terms=[]
    for k in range(2):
        for v in Cv[k].T:
            for o in Co[k].T:
                p=np.outer(v,o);dr=p+p.T;di=p-p.T
                j=np.einsum("pqrs,rs->pq",eri,dr);xr=np.einsum("prqs,rs->pq",eri,dr)
                xi=np.einsum("prqs,rs->pq",eri,di);col=len(terms)
                real0[:,col]+=np.concatenate([(Cv[l].T@(j-xr if l==k else j)@Co[l]).ravel() for l in range(2)])
                imag[:,col]+=np.concatenate([(-Cv[l].T@xi@Co[l]).ravel() if l==k else np.zeros(Cv[l].shape[1]*Co[l].shape[1]) for l in range(2)])
                terms.append(dr)
    optical=real0+Kfast;static=real0+Kstatic
    skew=max(ma(m-m.T) for m in (optical,static,real0,imag,Kfast,Kstatic))
    sym=lambda a:(a+a.T)/2
    eb={k:linalg.eigvalsh(sym(a)) for k,a in (("real_optical_ha",optical),("real_equilibrium_ha",static),("real_frozen_ha",real0))}
    em,V=linalg.eigh(sym(imag));eb["imaginary_ha"]=em
    sbf=linalg.eigvalsh(sym(Kfast))[[0,-1]];sbs=linalg.eigvalsh(sym(Kstatic))[[0,-1]]
    require(bound<=1e-8 and skew<=1e-8 and max(sbf[-1],sbs[-1])<=1e-9
            and all(v[0]>=MIN_EIG and v[-1]<=MAX_COND*v[0] for v in eb.values()),
            "singular or unstable equilibrium/frozen/optical spin-conserving Hessian","E_NOCONV")
    # Independently compare the projected real kernel with stock optical PCM's AO action.
    native_fast=pcm.PCM(mol);setup(native_fast,ef)
    require(_digest(closed.base._surface(native_fast))==surface_hash and ws.eps==es,
            "optical and static cavities differ or reference dielectric drifted")
    probe=linalg.solve(sym(optical),B,assume_a="pos")
    dp=np.einsum("kpq,ka->apq",np.array(terms),probe)
    native=np.asarray(native_fast._B_dot_x(dp))
    projected=np.concatenate([np.einsum("pa,kpq,qi->kai",v,native,o).reshape(3,-1).T for v,o in zip(Cv,Co)])
    native_error=ma(projected-Kfast@probe)
    require(native_error<=1e-8,"fast PCM derivative failed stock AO cross-check","E_NOCONV")
    P=(V*np.sqrt(em))@V.T;G=sym(P@sym(optical)@P);lam,V0=linalg.eigh(G)
    require(lam[0]>0 and lam[0]>=MIN_EIG**2*(1-1e-8),"bad optical dynamical spectrum","E_NOCONV")
    poles=np.sqrt(lam);Y=V0.T@P@B
    met=ma(P@P-imag);res=ma(G@V0-V0*lam)
    require(max(met,res)<=1e-8,"mode or metric closure failed","E_NOCONV")
    invm=linalg.solve(sym(imag),np.eye(d),assume_a="pos");tensors=[]
    for omega in t["photon_energies_hartree"]:
        require(omega<=MAX_FRACTION*poles[0],"frequency %.8g Ha exceeds 75%% of first optical TDHF pole %.8g Ha"%(omega,poles[0]),"E_USAGE")
        A=2*(Y.T@(Y/((poles-omega)*(poles+omega))[:,None]))
        R=sym(optical-omega**2*invm);x=linalg.solve(R,B,assume_a="pos")
        linear=ma(R@x-B);delta=ma(A-2*(B.T@x))
        require(max(linear,delta)<=1e-8,"frequency-domain response failed residual/closure","E_NOCONV")
        tensors.append(dict(photon_energy_hartree=omega,alpha_au=A.tolist(),isotropic_alpha_au=float(np.trace(A)/3),
                            direct_solve_delta_au=delta,linear_residual=linear))
    cut=na*(n-na)
    c=dict(surface_sha256=surface_hash,patches=N,f_static=fs,f_optical=ff,ground_potential=v0.tolist(),
            q_equilibrium_static=q0.tolist(),q_fast_at_ground=qf.tolist(),q_slow_frozen=qs.tolist(),
            equilibrium_half_interaction_hartree=float(wp),normalized_surface_eig_bounds=ee[[0,-1]].tolist(),
            surface_solve_residual=bound,native_static_layer_error=nl,native_optical_kernel_error=native_error,
            fast_kernel_max_cross_spin_ha=ma(Kfast[:cut,cut:]))
    h=dict(**{k:v.tolist() for k,v in eb.items()},optical_kernel_eig_bounds=sbf.tolist(),
           equilibrium_kernel_eig_bounds=sbs.tolist(),hessian_max_skew=skew,kinetic_metric_residual=met,mode_eigen_residual=res)
    receipt=verify(t,dict(header(t),energy_hartree=E,ao_min_overlap=lo,orbital_residual=ro,s2=s2,min_orbital_gap_ha=float(gap.min()),
        ground_density_sha256=_digest(dm.tolist()),scf_branch=branch,pcm=c,stability=h,frequency_poles_ha=poles.tolist(),
        mode_dipole_projections=Y.tolist(),tensors=tensors))
    if _return_placzek_geometry_primitives:
        # This is private: JSON consumers continue to receive only the old
        # public alpha receipt. Geometry data certify a distinct derivative job.
        return receipt,(mol,Co,ws.surface)
    if _return_stable_mode_primitives:
        # Private shared physically identical stable model; public alpha never exposes its workers or allows near-pole solves.
        with mol.with_common_orig(mol.atom_coords().mean(axis=0)+np.array([.19,-.37,.23])):
            shifted=mol.intor("int1e_r",comp=3)
        B2=np.concatenate([np.array([v.T@u@o for u in shifted]).reshape(3,-1).T for v,o in zip(Cv,Co)])
        return receipt,(sym(optical),sym(imag),P,(V/np.sqrt(em))@V.T,V0,B,ma(B2-B))
    return receipt


def worker(ipath, opath):
    try:
        value = solve(normalize(_read(ipath, 32*1024)))
        env = dict(ok=True, data=value)
    except UHFAlphaError as exc:
        env = dict(ok=False, error=dict(code=exc.code, message=str(exc)[:450]))
    except ImportError:
        env = dict(ok=False, error=dict(code="E_ENGINE_MISSING", message="pinned numerical CPU backend unavailable"))
    except (ValueError, OSError, ArithmeticError, RuntimeError, IndexError, TypeError, MemoryError) as exc:
        env = dict(ok=False, error=dict(code="E_COMPUTE", message=("UHF worker refused: "+type(exc).__name__)[:450]))
    Path(opath).write_bytes(_json(env))
    return 0 if env["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 180,
            "dynamic UHF/PCM response is Linux CPU only, timeout 1–180 s", "E_USAGE")
    try:
        spec = normalize(_read(task, 32*1024) if isinstance(task, (str, os.PathLike)) else task)
    except UHFAlphaError:
        raise
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise UHFAlphaError("E_INPUT", str(exc)[:450]) from None
    try:
        py = pyscf_executable(pyscf_python)
    except (OSError, TypeError, ValueError):
        raise UHFAlphaError("E_ENGINE_MISSING", "cannot execute selected PySCF backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-cpcm-optical-alpha-") as work:
        root = Path(work)
        inp, out, conf = (root/x for x in ("request.json", "result.json", "pyscf_config.py"))
        inp.write_bytes(_json(spec))
        conf.write_text("# stock PySCF", encoding="ascii")
        env = dict(PATH=os.environ.get("PATH", os.defpath), HOME=work, TMPDIR=work, PYSCF_TMPDIR=work,
                   PYSCF_CONFIG_FILE=str(conf), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        try:
            p = subprocess.run([py, "-I", "-B", str(Path(__file__).resolve()), "--worker",
                                str(inp), str(out)], env=env, cwd=work, timeout=timeout,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise UHFAlphaError("E_TIMEOUT", "dynamic UHF/PCM response worker timed out") from None
        except OSError:
            raise UHFAlphaError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 224*1024, private=True)
            if p.returncode == 0 and _keys(r, ("ok", "data")) and r["ok"] is True:
                return verify(spec, r["data"])
            require(p.returncode == 1 and _keys(r, ("ok", "error")) and r["ok"] is False
                    and _keys(r["error"], ("code", "message")) and r["error"]["code"] in ERR_CODES
                    and type(r["error"]["message"]) is str and 0 < len(r["error"]["message"]) <= 450,
                    "uncommitted or malformed UHF result")
            raise UHFAlphaError(r["error"]["code"], r["error"]["message"])
        except UHFAlphaError:
            raise
        except (OSError, ValueError, TypeError, ArithmeticError, RecursionError, IndexError):
            raise UHFAlphaError("E_COMPUTE", "dynamic response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uhf-cpcm-dynamic-polarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
