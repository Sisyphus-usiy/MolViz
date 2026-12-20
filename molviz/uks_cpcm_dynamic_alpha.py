"""Pure semilocal real spin-conserving UKS/adiabatic TDDFT with fixed-cavity fast-only C-PCM response.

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
from molviz import uhf_static_alpha as st, uks_static_alpha as ks, uks_cpcm_alpha as eq, uks_dynamic_alpha as dyn
from molviz import uhf_cpcm_dynamic_alpha as prior
from molviz import cpcm_alpha as closed
from molviz.dynamic_alpha import _read, _json, _keys, _finite, _vector, _digest, ERR_CODES

INPUT = "molviz.uks-cpcm-noneq-dynamic-solute-polarizability-task/1"
OUTPUT = "molviz.uks-cpcm-noneq-dynamic-solute-polarizability-result/1"
MODEL = "fixed-SWIG equilibrium-static UKS / full spin-conserving adiabatic semilocal TDDFT plus fast C-PCM kernel"
FIELD = eq.FIELD
CONVENTION = "real clamped-nuclei solute dipole response to cos(omega t); epsilon_optical fixed; omega=0 is fast-branch continuation"
PIN, BOHR_A, MIN_EIG, MAX_COND = st.PIN, st.BOHR_A, st.MIN_EIG, st.MAX_COND
MAX_FRACTION = prior.MAX_FRACTION
UHFAlphaError, require, counts = st.UHFAlphaError, st.require, st.counts
_FIN = ("basis", "charge", "multiplicity", "atoms", "xc", "grid")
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


ramp = prior.ramp


def header(t):
    return dict(eq.header(task_static(t)),schema=OUTPUT,task_sha256=_digest(t),method=MODEL,field_coupling=FIELD,
                convention=CONVENTION,epsilon_static=t["epsilon_static"],epsilon_optical=t["epsilon_optical"],
                continuum="fixed SWIG C-PCM; static-equilibrated reference and fast optical derivative only",
                charge_response="frozen slow reference charge plus instantaneous optical component",
                observable="undamped solute-only finite-basis UKS dynamic electric dipole polarizability",
                max_first_pole_fraction=MAX_FRACTION)


def verify(t,o):
    h=header(t);d=h["rotations"]
    stats=("energy_hartree","ao_min_overlap","orbital_residual","s2","min_orbital_gap_ha")
    require(_keys(o,(*h,*stats,"ground_density_sha256","scf_branch","pcm","stability","frequency_poles_ha",
                         "mode_dipole_projections","tensors","quadrature","spin_xc")) and all(_json(o[k])==_json(v) for k,v in h.items()),
            "dynamic UKS/PCM method, reference or request receipt mismatch")
    sha=lambda s:type(s) is str and len(s)==64 and set(s)<=set("0123456789abcdef")
    near=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=2e-9)
    stable=lambda v:_vector(v,d) and v==sorted(v) and v[0]>=MIN_EIG and v[-1]<=MAX_COND*v[0]
    require(all(_finite(o[k]) for k in stats) and o["ao_min_overlap"]>=1e-6 and 0<=o["orbital_residual"]<=1e-7
            and o["min_orbital_gap_ha"]>=1e-5 and -1e-6<=o["s2"]-h["spin_target_s2"]<=.2
            and sha(o["ground_density_sha256"]), "unqualified stationary SCF receipt")
    branch=o["scf_branch"];r=ramp(t["epsilon_static"])
    require(type(branch) is list and len(branch)==len(r),"missing static dielectric ramp")
    for eps,v in zip(r,branch):
        require(_keys(v,("eps","minimum_occupied_overlap","s2")) and _finite(v["eps"]) and v["eps"]==eps
                and _finite(v["minimum_occupied_overlap"]) and .97<=v["minimum_occupied_overlap"]<=1+1e-8
                and _finite(v["s2"]) and -1e-6<=v["s2"]-h["spin_target_s2"]<=.2,"invalid static reference branch")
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
    g=o["quadrature"]
    require(_keys(g,("grid_sha256","point_count","rho_integrals","xc_energy_hartree","xc_energy_closure"))
            and sha(g["grid_sha256"]) and type(g["point_count"]) is int and 0<g["point_count"]<=36000
            and _vector(g["rho_integrals"],2) and all(abs(x-y)<.02 for x,y in zip(g["rho_integrals"],h["spin_electrons"]))
            and _finite(g["xc_energy_hartree"]) and _finite(g["xc_energy_closure"]) and 0<=g["xc_energy_closure"]<=1e-7,
            "unverified, unlocked, or wrong spin XC quadrature")
    xc=o["spin_xc"]
    xck=("max_fxc_ha","opposite_spin_max_fxc_ha","native_analytic_action_error",
         "operator_origin_shift_error","imaginary_native_action_error")
    require(_keys(xc,xck) and all(_finite(xc[k]) for k in xck)
            and 0<xc[xck[1]]<=xc[xck[0]] and 0<=xc[xck[2]]<=2e-7
            and all(0<=xc[k]<=1e-8 for k in xck[3:]),
            "unverified full spin fxc or unphysical imaginary scalar coupling")
    x=o["stability"]
    spec=("real_optical_ha","imaginary_ha","real_equilibrium_ha","real_frozen_ha")
    bound=("optical_kernel_eig_bounds","equilibrium_kernel_eig_bounds")
    err=("hessian_max_skew","kinetic_metric_residual","mode_eigen_residual")
    require(_keys(x,(*spec,*bound,*err)) and all(stable(x[k]) for k in spec) and
           all(_vector(x[k],2) and x[k][0]<=x[k][1]<=1e-9 for k in bound)
           and all(_finite(x[k]) and 0<=x[k]<=1e-8 for k in err),"failed real/imaginary UKS stability or reciprocity")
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
    import pyscf,numpy as np
    from scipy import linalg
    from pyscf import df,gto,lib,scf
    from pyscf.solvent import pcm
    from pyscf.dft import numint,gen_grid,libxc,uks,radi
    from pyscf.scf import _response_functions
    ms=(libxc,numint,uks,gen_grid,_response_functions,scf.hf,scf.uhf,pcm)
    require(pyscf.__version__==PIN and libxc.__version__==ks.LIBXC_PIN and all(
              hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h
              for m,h in zip(ms,(*ks.MODULE_PINS,eq.PCM_SHA))),
              "pinned PySCF 2.15.1, stock UKS and PCM with LibXC 7.1.2 CPU sources required","E_ENGINE_MISSING")
    lib.num_threads(1)
    es,ef=t["epsilon_static"],t["epsilon_optical"];fs,ff=1-1/es,1-1/ef
    n,ne,spin,a,b,d=counts(t);ab=[a,b]
    mol=gto.M(atom=[(x["symbol"],np.asarray(x["position_angstrom"])/BOHR_A) for x in t["atoms"]],unit="Bohr",basis=t["basis"],
              charge=0,spin=spin,symmetry=False,cart=False,parse_arg=False,verbose=0,max_memory=350)
    require(mol.nao_nr()==n and mol.nelec==(a,b) and not mol.ecp and not mol.pseudo,"basis or spin changed in backend")
    xc,typ,nv=ks.XCS[t["xc"]]; ds0=[u*(n-u) for u in ab]
    tref=uks.UKS(mol);ts=uks.UKS(mol)
    grd=tref.grids
    grd.atom_grid=ks.GRID[t["grid"]];grd.prune=None;grd.radi_method=radi.treutler_ahlrichs
    grd.radii_adjust=radi.treutler_atomic_radii_adjust;grd.becke_scheme=gen_grid.original_becke
    grd.build(with_non0tab=True)
    def stamp():
        return hashlib.sha256(np.asarray(grd.coords,dtype="<f8").tobytes()+np.asarray(grd.weights,dtype="<f8").tobytes()).hexdigest()
    gd=stamp();ng=len(grd.weights)
    require(0<ng<=36000 and np.isfinite(grd.weights).all() and np.isfinite(grd.coords).all(),"invalid solute XC quadrature")
    for m in (tref,ts):
        m.grids=grd;m.xc=xc;m.nlc=0;m.small_rho_cutoff=0.;m._numint.libxc=libxc
        require(not libxc.is_hybrid_xc(m.xc) and not m.do_nlc() and libxc.xc_type(m.xc)==typ,"unexpected or hybrid XC")
    mf=pcm.pcm_for_scf(ts);ws=mf.with_solvent
    def setup(w,eps):
        w.eps=eps;w.method="C-PCM";w.surface_discretization_method="SWIG";w.lebedev_order=eq.RULES[t["lebedev_points"]]
        w.radii_table=pcm.modified_Bondi.copy()
        for s,r in t["radii_angstrom"].items():w.radii_table[st.Z[s]]=r/BOHR_A
        w.frozen=False;w.equilibrium_solvation=True;w.build()
    setup(ws,es);surface_hash=_digest(closed.base._surface(ws));N=len(ws.surface["grid_coords"])
    require(0<N<=len(t["atoms"])*t["lebedev_points"],"unexpected surface size")
    for m in (tref,mf):
        m.chkfile=None;m.conv_tol=1e-13;m.conv_tol_grad=5e-9;m.max_cycle=140;m.diis_space=12
    tref.kernel(); require(tref.converged,"vacuum initializer did not converge","E_NOCONV")
    dm=tref.make_rdm1(); occ0=[c[:,o>0] for c,o in zip(tref.mo_coeff,tref.mo_occ)]
    S0=tref.get_ovlp()
    ramp_points=ramp(es)
    branch=[]
    for eps in ramp_points:
        ws.eps=eps;ws.build()
        require(_digest(closed.base._surface(ws))==surface_hash,"ramp changed fixed cavity")
        E=float(mf.kernel(dm0=dm));require(mf.converged,"equilibrium C-PCM spin SCF did not converge at dielectric %.8g"%eps,"E_NOCONV")
        occ1=[c[:,o>0] for c,o in zip(mf.mo_coeff,mf.mo_occ)]
        require([x.shape[1] for x in occ1]==[a,b],"ramp spin occupation changed","E_NOCONV")
        ov0=min(float(np.linalg.svd(x.T@S0@y,compute_uv=False)[-1]) for x,y in zip(occ0,occ1) if x.shape[1])
        spin0=float(mf.spin_square()[0])
        require(ov0>=.97 and -1e-6<=spin0-spin*(spin+2)/4<=.2,"ramp left near-reference spin branch","E_NOCONV")
        branch.append(dict(eps=eps,minimum_occupied_overlap=ov0,s2=spin0))
        occ0=occ1;dm=mf.make_rdm1()
    require(_digest(closed.base._surface(ws))==surface_hash and not ws.frozen and ws.equilibrium_solvation and stamp()==gd
            and mf.grids is grd and mf.xc==xc,"cavity or XC quadrature changed during SCF")
    C=np.array(mf.mo_coeff); occ=np.array(mf.mo_occ); e=np.array(mf.mo_energy)
    ma=lambda A:float(np.max(abs(A),initial=0))
    require(C.shape==(2,n,n) and np.isrealobj(C) and all(np.array_equal(O,np.arange(n)<k) for O,k in zip(occ,ab)),"integer canonical UKS required","E_NOCONV")
    dm=mf.make_rdm1();ds=np.sum(dm,axis=0);wp,V=ws.kernel(ds);iq=ws._intermediates
    O=tref.get_ovlp();lo=float(linalg.eigvalsh(O)[0]); F=tref.get_fock(dm=dm)+V
    ro=max(max(ma(c.T@O@c-np.eye(n)),ma(c.T@f@c-np.diag(ep))) for c,f,ep in zip(C,F,e))
    s2=float(mf.spin_square()[0]);require(lo>=1e-6 and ro<=1e-7 and -1e-6<=s2-spin*(spin+2)/4<=.2,"nonstationary spin solution","E_NOCONV")
    Co=[c[:,:k] for c,k in zip(C,ab)]; Cv=[c[:,k:] for c,k in zip(C,ab)]
    gap=np.concatenate([(u[k:,None]-u[None,:k]).ravel() for u,k in zip(e,ab)]);require(gap.min()>=1e-5,"orbital gap too small","E_NOCONV")
    S=np.asarray(iq["S"]); f=fs
    require(S.shape==(N,N) and float(np.diag(S).min())>0 and ma(S-S.T)<=1e-12 and ma(S-iq["K"])<=1e-12
            and ma(iq["R"]+f*np.eye(N))<=2e-12,"not pinned conductor-like PCM boundary")
    z=1/np.sqrt(np.diag(S)); Q=z[:,None]*S*z; ee=linalg.eigvalsh((Q+Q.T)/2)
    require(ee[0]>=1e-10 and ee[-1]<=1e9*ee[0],"unstable C-PCM surface operator","E_NOCONV")
    ch=linalg.cho_factor((Q+Q.T)/2)
    def inv(y):
        return z[:,None]*linalg.cho_solve(ch,z[:,None]*y) if y.ndim==2 else z*linalg.cho_solve(ch,z*y)
    fake=gto.fakemol_for_charges(ws.surface["grid_coords"],expnt=np.asarray(ws.surface["charge_exp"])**2)
    T=df.incore.aux_e2(mol,fake,intor="int3c2e_sph",aosym="s1").reshape(n,n,N)
    v0=ws.v_grids_n-np.einsum("pqg,qp->g",T,ds)
    y0=inv(v0);q0=-fs*y0;qf=-ff*y0;qs=-(fs-ff)*y0
    expect=-np.einsum("pqg,g->pq",T,q0)
    bres=max(ma(S@q0+fs*v0),ma(S@qf+ff*v0),ma(S@qs+(fs-ff)*v0))
    nl=max(ma(q0-iq["q_sym"]),ma(v0-iq["v_grids"]),ma(V-expect),abs(wp-.5*(v0@q0)),abs(mf.scf_summary["e_solvent"]-wp))
    require(nl<=1e-8 and bres<=1e-8 and ma(T-T.transpose(1,0,2))<=2e-10,"PCM native variational half-energy or boundary mismatch","E_NOCONV")
    center=mol.atom_coords().mean(axis=0)
    with mol.with_common_orig(center): r=mol.intor("int1e_r",comp=3)
    with mol.with_common_orig(center+np.array([.31,-.23,.17])): r2=mol.intor("int1e_r",comp=3)
    project=lambda r:np.concatenate([np.array([v.T@op@o for op in r]).reshape(3,-1).T for v,o in zip(Cv,Co)])
    B=project(r);origin=ma(B-project(r2))
    U=np.concatenate([np.einsum("pa,pqg,qi->gai",v,T,o,optimize=True).reshape(N,-1) for v,o in zip(Cv,Co)],axis=1)
    X=inv(U); bound=max(bres,ma(S@X-U))
    unit=-2*(U.T@X);Kfast=ff*unit;Kstatic=fs*unit
    ni=tref._numint
    xcM=np.zeros((d,d));dens=np.zeros(2); Ex=0.; chunk=512
    for start in range(0,ng,chunk):
        xgrid=grd.coords[start:start+chunk]; w=grd.weights[start:start+chunk]
        ao=ni.eval_ao(mol,xgrid,deriv=nv>1);ao0=ao if nv==1 else ao[0]
        p=np.array([ni.eval_rho(mol,ao,z0,xctype=typ,hermi=1) for z0 in dm])
        e0,_,f0,_=ni.eval_xc_eff(xc,p,deriv=2,xctype=typ,spin=1)
        require(f0.shape==(2,nv,2,nv,len(w)) and np.isfinite(f0).all(),"singular LibXC spin kernel grid block","E_NOCONV")
        rho=p if nv==1 else p[:,0,:];dens+=rho@w;Ex+=float(e0@(w*rho.sum(axis=0)))
        Ugrid=[]
        for v,o in zip(Cv,Co):
            V=ao0@v; O=ao0@o
            zgrid=[(V[:,:,None]*O[:,None,:]).reshape(len(w),-1)]
            if nv>1:
                for dd in ao[1:4]:
                    zgrid.append(((dd@v)[:,:,None]*O[:,None,:]+V[:,:,None]*(dd@o)[:,None,:]).reshape(len(w),-1))
            Ugrid.append(2*np.stack(zgrid,axis=0))
        for i in range(2):
            s=slice(0,ds0[0]) if i==0 else slice(ds0[0],d)
            for j in range(2):
                ss0=slice(0,ds0[0]) if j==0 else slice(ds0[0],d)
                Z=np.einsum("xyp,ypb,p->xpb",f0[i,:,j,:,:],Ugrid[j],w,optimize=True)
                xcM[s,ss0]+=.5*(Ugrid[i].reshape(-1,ds0[i]).T@Z.reshape(-1,ds0[j]))
    ec=float(abs(Ex-mf.scf_summary["exc"]))
    require(ec<=1e-7 and ma(dens-ab)<.02,"XC energies or spin density counts disagree at locked grid")
    eri=mol.intor("int2e",aosym="s1").reshape((n,)*4); Mh=np.diag(gap);Mi=np.diag(gap);terms=[];spins=[]
    for k in range(2):
        for v in Cv[k].T:
            for o in Co[k].T:
                vo=np.outer(v,o);dP=vo+vo.T
                j=np.einsum("pqrs,rs->pq",eri,dP);col=len(terms)
                Mh[:,col]+=np.concatenate([(Cv[l].T@j@Co[l]).ravel() for l in (0,1)])
                terms.append(dP);spins.append(k)
    real0=Mh+xcM;imag=Mi
    optical=real0+Kfast;static=real0+Kstatic
    skew=max(ma(m-m.T) for m in (optical,static,real0,imag,Kfast,Kstatic,xcM))
    sym=lambda a:(a+a.T)/2
    eb={k:linalg.eigvalsh(sym(a)) for k,a in (("real_optical_ha",optical),("real_equilibrium_ha",static),("real_frozen_ha",real0))}
    em,V=linalg.eigh(sym(imag));eb["imaginary_ha"]=em
    sbf=linalg.eigvalsh(sym(Kfast))[[0,-1]];sbs=linalg.eigvalsh(sym(Kstatic))[[0,-1]]
    require(bound<=1e-8 and skew<=1e-8 and max(sbf[-1],sbs[-1])<=1e-9
            and all(v[0]>=MIN_EIG and v[-1]<=MAX_COND*v[0] for v in eb.values()),
            "singular or unstable equilibrium/frozen/optical spin-conserving UKS Hessian","E_NOCONV")
    # Independently compare the projected real kernel with stock optical PCM's AO action.
    native_fast=pcm.PCM(mol);setup(native_fast,ef)
    require(_digest(closed.base._surface(native_fast))==surface_hash and ws.eps==es,
            "optical and static cavities differ or reference dielectric drifted")
    probe=linalg.solve(sym(optical),B,assume_a="pos")
    dp=np.einsum("kpq,ka->apq",np.array(terms),probe)
    native=np.asarray(native_fast._B_dot_x(dp))
    projected=np.concatenate([np.einsum("pa,kpq,qi->kai",v,native,o).reshape(3,-1).T for v,o in zip(Cv,Co)])
    native_error=ma(projected-Kfast@probe)
    # Probe the separately evaluated semilocal response, including the
    # cross-spin fxc and, for PBE, all three density-gradient components.
    dsprobe=np.zeros((2,3,n,n))
    for k,(spin_index,transition) in enumerate(zip(spins,terms)):
        dsprobe[spin_index]+=probe[k,:,None,None]*transition
    kresp=tref.gen_response(mo_coeff=C,mo_occ=occ,hermi=1,with_j=True,with_nlc=False)(dsprobe)
    projected_xc_j=np.concatenate([np.einsum("pa,kpq,qi->kai",v,native_ao,o).reshape(3,-1).T
                                  for v,native_ao,o in zip(Cv,kresp,Co)])
    jres=ma(projected_xc_j-(real0-imag)@probe)
    imag_probe=np.zeros((2,2,n,n))
    for i in range(2):
        r=np.outer(Cv[i][:,0],Co[i][:,0]);imag_probe[i,i]=r-r.T
    imag_native=ma(tref.gen_response(mo_coeff=C,mo_occ=occ,hermi=2,with_j=True,with_nlc=False)(imag_probe))
    imag_native=max(imag_native,ma(native_fast._B_dot_x(imag_probe.sum(axis=0))))
    require(native_error<=1e-8 and jres<=2e-7 and imag_native<=1e-8 and origin<=1e-8
            and stamp()==gd and ws.eps==es and mf.grids is grd and mf.xc==xc and _digest(closed.base._surface(ws))==surface_hash,
            "stock kernel, imaginary cancellation, origin, or static grid identity failed","E_NOCONV")
    P=(V*np.sqrt(em))@V.T;G=sym(P@sym(optical)@P);lam,V0=linalg.eigh(G)
    require(lam[0]>0 and lam[0]>=MIN_EIG**2*(1-1e-8),"bad optical dynamical spectrum","E_NOCONV")
    poles=np.sqrt(lam);Y=V0.T@P@B
    met=ma(P@P-imag);res=ma(G@V0-V0*lam)
    require(max(met,res)<=1e-8,"mode or metric closure failed","E_NOCONV")
    invm=linalg.solve(sym(imag),np.eye(d),assume_a="pos");tensors=[]
    for omega in t["photon_energies_hartree"]:
        require(omega<=MAX_FRACTION*poles[0],"frequency %.8g Ha exceeds 75%% of first optical UKS/TDDFT pole %.8g Ha"%(omega,poles[0]),"E_USAGE")
        A=2*(Y.T@(Y/((poles-omega)*(poles+omega))[:,None]))
        R=sym(optical-omega**2*invm);x=linalg.solve(R,B,assume_a="pos")
        linear=ma(R@x-B);delta=ma(A-2*(B.T@x))
        require(max(linear,delta)<=1e-8,"frequency-domain response failed residual/closure","E_NOCONV")
        tensors.append(dict(photon_energy_hartree=omega,alpha_au=A.tolist(),isotropic_alpha_au=float(np.trace(A)/3),
                            direct_solve_delta_au=delta,linear_residual=linear))
    cut=ds0[0]
    c=dict(surface_sha256=surface_hash,patches=N,f_static=fs,f_optical=ff,ground_potential=v0.tolist(),
            q_equilibrium_static=q0.tolist(),q_fast_at_ground=qf.tolist(),q_slow_frozen=qs.tolist(),
            equilibrium_half_interaction_hartree=float(wp),normalized_surface_eig_bounds=ee[[0,-1]].tolist(),
            surface_solve_residual=bound,native_static_layer_error=nl,native_optical_kernel_error=native_error,
            fast_kernel_max_cross_spin_ha=ma(Kfast[:cut,cut:]))
    h=dict(**{k:v.tolist() for k,v in eb.items()},optical_kernel_eig_bounds=sbf.tolist(),
           equilibrium_kernel_eig_bounds=sbs.tolist(),hessian_max_skew=skew,kinetic_metric_residual=met,mode_eigen_residual=res)
    quad=dict(grid_sha256=gd,point_count=ng,rho_integrals=dens.tolist(),xc_energy_hartree=Ex,xc_energy_closure=ec)
    fxc=dict(max_fxc_ha=ma(xcM),opposite_spin_max_fxc_ha=ma(xcM[:cut,cut:]),native_analytic_action_error=jres,
             operator_origin_shift_error=origin,imaginary_native_action_error=imag_native)
    receipt=verify(t,dict(header(t),quadrature=quad,spin_xc=fxc,energy_hartree=E,ao_min_overlap=lo,orbital_residual=ro,s2=s2,min_orbital_gap_ha=float(gap.min()),
        ground_density_sha256=_digest(dm.tolist()),scf_branch=branch,pcm=c,stability=h,frequency_poles_ha=poles.tolist(),
        mode_dipole_projections=Y.tolist(),tensors=tensors))
    if _return_placzek_geometry_primitives:
        return receipt,(mol,Co,ws.surface)
    if _return_stable_mode_primitives:
        # Preserve the prior public tensor route. The dedicated line solver
        # consumes only these private full spin-coupled stable mode primitives.
        return receipt,(sym(optical),sym(imag),P,(V/np.sqrt(em))@V.T,V0,B,origin)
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
        env = dict(ok=False, error=dict(code="E_COMPUTE", message=("UKS worker refused: "+type(exc).__name__)[:450]))
    Path(opath).write_bytes(_json(env))
    return 0 if env["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 180,
            "dynamic UKS/PCM response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uks-cpcm-optical-alpha-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "dynamic UKS/PCM response worker timed out") from None
        except OSError:
            raise UHFAlphaError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 224*1024, private=True)
            if p.returncode == 0 and _keys(r, ("ok", "data")) and r["ok"] is True:
                return verify(spec, r["data"])
            require(p.returncode == 1 and _keys(r, ("ok", "error")) and r["ok"] is False
                    and _keys(r["error"], ("code", "message")) and r["error"]["code"] in ERR_CODES
                    and type(r["error"]["message"]) is str and 0 < len(r["error"]["message"]) <= 450,
                    "uncommitted or malformed UKS result")
            raise UHFAlphaError(r["error"]["code"], r["error"]["message"])
        except UHFAlphaError:
            raise
        except (OSError, ValueError, TypeError, ArithmeticError, RecursionError, IndexError):
            raise UHFAlphaError("E_COMPUTE", "dynamic response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uks-cpcm-dynamic-polarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
