"""A commensurate nuclear half-reciprocal point from a real doubled Γ supercell."""
from __future__ import annotations
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
if __package__:
    from . import pbc_kmesh_phonons as K
else:
    _s=importlib.util.spec_from_file_location("_periodic_kfold",Path(__file__).with_name("pbc_kmesh_phonons.py"))
    K=importlib.util.module_from_spec(_s);_s.loader.exec_module(K)
G=K.G;C=K.C
PBCError=C.PBCError
ck=K.ck
TASK="molviz.pbc-pbe-nuclear-half-q/1"
RESULT="molviz.pbc-pbe-nuclear-half-q-result/1"
MODEL="PBE/GTH-SZV/FFTDF UniformGrids; real doubled electronic Gamma; one commensurate nuclear half-reciprocal q"
NATIVE_H=.008
SCALAR_H=.010
LIMITS=dict(raw_force_stationary=8e-5,baseline_matching_energy_Ha=3e-8,baseline_matching_force_Ha_per_bohr=3e-7,
    baseline_bands_Ha=5e-7,baseline_exchange_density=2e-7,baseline_exchange_fock=2e-7,baseline_exchange_overlap=1e-8,
    matching_native_scalar_energy_Ha=3e-8,baseline_odd_gradient_Ha_per_bohr=2e-7,
    paired_force_exchange_Ha_per_bohr=2e-6,paired_energy_exchange_Ha=3e-8,reciprocity_Ha_per_bohr2=2e-4,
    raw_cross_Ha_per_bohr2=2e-4,step_Ha_per_bohr2=3e-4,independent_curvature_Ha_per_bohr2=4e-4,
    refined_curvature_Ha_per_bohr2=7e-4,independent_odd_first_Ha_per_bohr=2e-6,
    observed_odd_density_min=1e-5,mode_absolute_eigenvalue_floor_au=5e-8)


def normalize(t):
    ck(type(t) is dict and t.get("schema")==TASK and "nuclear_q" in t and "reference_electronic_kmesh" in t
       and "electronic_kmesh" not in t,"provide explicit primitive half-q and reference electronic mesh","E_USAGE")
    ref=reference_task(t)
    q=t["nuclear_q"];j=ref["electronic_kmesh"].index(2)
    ck(C._numbers(q,3) and q==[-.5 if s==j else 0. for s in range(3)],
       "only the single negative half-reciprocal q aligned with the selected doubled row is supported; q=Gamma is a different workflow","E_USAGE")
    return dict({s:v for s,v in ref.items() if s not in ("nuclear_q","electronic_kmesh")},
        schema=TASK,reference_electronic_kmesh=ref["electronic_kmesh"],nuclear_q=[float(v) for v in q])


def reference_task(t):
    b={k:v for k,v in t.items() if k not in ("nuclear_q","reference_electronic_kmesh")}
    b.update(schema=K.TASK,electronic_kmesh=t["reference_electronic_kmesh"],nuclear_q=[0.,0.,0.])
    return K.normalize(b)


def maxabs(x):return float(abs(x).max())


def setup(t):
    import numpy as np
    j=t["reference_electronic_kmesh"].index(2)
    A0=np.asarray(t["cell_vectors_angstrom"])/G.BOHR
    X=np.asarray([r["fractional"] for r in t["atoms"]])@A0
    A=A0.copy();A[j]*=2
    R=np.vstack((X,X+A0[j]))
    I=np.eye(6)
    V=np.vstack((I,-I))/np.sqrt(2);U=np.vstack((I,I))/np.sqrt(2)
    p=np.r_[np.arange(6,12),np.arange(6)]
    W=1/np.sqrt(np.repeat(t["mass_amu"],3)*G.MASS_U)
    return j,A,A0,R,U,V,p,W


class Engine:
    def __init__(self,t):
        self.ref=K.Engine(reference_task(t))
        self.np=self.ref.np
        self.t=t
        self.j,self.A,_,self.X,_,_,_,_=setup(t)
        self.iA=self.np.linalg.inv(self.A)
        self.syms=self.ref.s+self.ref.s
        self.ne=self.ref.ne*2

    def point(self,x,m,native,root=None,undistorted=False):
        np=self.np;e=self.ref
        m=np.asarray(m,dtype=int).copy();m[self.j]*=2
        coords=((np.asarray(x)@self.iA)%1)@self.A
        c=e.gto.Cell()
        c.unit="bohr";c.a=self.A;c.atom=[(s,r.tolist()) for s,r in zip(self.syms,coords)]
        c.dimension=3;c.charge=c.spin=0;c.symmetry=c.cart=False;c.basis=e.B;c.pseudo=e.P;c.mesh=m
        c.exp_to_discard=None;c.precision=1e-8;c.max_memory=250;c.verbose=0;c.build()
        nd=c.nao_nr();kg=np.zeros((1,3))
        ck(c.natm==4 and c.nelectron==self.ne and nd<=48 and self.ne//2<nd and np.prod(m)*nd<=2_100_000,
           "unsupported finite doubled supercell dimensions","E_USAGE")
        mf=e.dft.KRKS(c,kpts=kg,xc="PBE",exxdiv=None) if native else e.dft.RKS(c,kpt=kg[0],xc="PBE",exxdiv=None)
        ck(type(mf) is (e.dft.krks.KRKS if native else e.dft.rks.RKS),
           "unexpected additional electronic symmetry constraint or backend","E_COMPUTE")
        mf.with_df=e.df.FFTDF(c,kpts=kg);mf.with_df.mesh=c.mesh.copy()
        mf.grids=e.grids(c);mf.grids.mesh=c.mesh.copy()
        mf.small_rho_cutoff=0.;mf.nlc="";mf.chkfile=None
        mf.init_guess="minao" if native else "1e"
        mf.conv_tol=5.e-14;mf.conv_tol_grad=3.e-9;mf.max_cycle=130
        guess=None;cross=None
        if root is not None:
            g,O=root
            S=c.pbc_intor("int1e_ovlp",kpt=kg[0])
            cross=e.gto.intor_cross("int1e_ovlp",g,c,kpt=kg[0])
            z=np.linalg.solve(S,cross.T.conj()@O)
            l,U=np.linalg.eigh(z.T.conj()@S@z)
            ck(l.min()>.95,"doubled occupied subspace transport lost rank")
            z=z@(U/np.sqrt(l))@U.T.conj()
            guess=(2*z@z.T.conj()).real
            if native:guess=guess[None,:,:]
        E=float(mf.kernel(dm0=guess))
        ck(mf.converged and math.isfinite(E) and all(np.array_equal(a,m) for a in (c.mesh,mf.with_df.mesh,mf.grids.mesh)),
           "native/doubled scalar SCF failed exact finite-grid convergence")
        occ=np.asarray(mf.mo_occ).reshape(nd);es=np.asarray(mf.mo_energy).reshape(nd)
        ck(np.isfinite(es).all() and np.isin(occ,[0,2]).all() and occ.sum()==self.ne,"invalid common doubled Gamma occupation")
        o=occ==2
        M=np.asarray(mf.mo_coeff).reshape(nd,nd)
        ck(np.isfinite(M).all() and maxabs(M.imag)<1e-9,"nonreal or nonfinite doubled Gamma reference")
        O=M[:,o]
        D=np.asarray(mf.make_rdm1()).reshape(nd,nd);S=np.asarray(mf.get_ovlp()).reshape(nd,nd)
        ck(max(maxabs(a-a.T.conj()) for a in (D,S))<1e-8 and np.linalg.eigvalsh(S).min()>1e-8,
           "non-Hermitian or rank-losing doubled AO matrices")
        rho=mf.get_rho(dm=D[None,:,:] if native else D)
        ne=float(np.trace(D@S).real)
        qe=float(np.dot(rho,mf.grids.weights).real)
        orb=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
        over=1. if root is None else float(np.linalg.svd(root[1].T.conj()@cross@O,compute_uv=False).min())
        gap=float(es[~o].min()-es[o].max())
        J=np.r_[np.arange(nd//2,nd),np.arange(nd//2)]
        R=dict(engine="stock-doubled-Gamma-KRKS" if native else "stock-doubled-Gamma-RKS",
            actual_cell_bohr=c.a.tolist(),actual_atom_positions_bohr=c.atom_coords().tolist(),actual_mesh=c.mesh.tolist(),
            scaled_electronic_k=[0.,0.,0.],total_supercell_energy_Ha=E,total_valence_electrons=ne,
            fft_xc_electrons=qe,gap_Ha=gap,occupied_overlap=over,orbital_residual=orb,actual_nao=nd,
            energy_bands_Ha=es.tolist(),occupations=occ.tolist(),
            raw_density_copy_asymmetry=maxabs(D-D[np.ix_(J,J)]),reference_exchange_sector_bands_and_charge=None)
        live_quality(R,self.ne)
        if native:
            p=mf.nuc_grad_method()
            ck(type(p) is e.grad and p.grid_response is False and p.grids is None,
               "stock fixed-uniform-grid supercell KRKS gradient not selected","E_ENGINE_MISSING")
            grad=np.asarray(p.kernel())
            ck(grad.shape==(4,3) and not np.iscomplexobj(grad) and np.isfinite(grad).all(),
               "nonfinite stock supercell analytic Cartesian gradients")
            R["energy_gradient_Ha_per_bohr"]=grad.ravel().tolist()
        if undistorted:
            F=np.asarray(mf.get_fock()).reshape(nd,nd)
            I=np.eye(nd//2);levels=[];charges=[]
            for sign in (1,-1):
                W=np.vstack((I,sign*I))/np.sqrt(2)
                w,U=np.linalg.eigh(W.T@S@W)
                T=U/np.sqrt(w)
                levels.append(np.linalg.eigvalsh(T.T@W.T@F@W@T).tolist())
                charges.append(float(np.trace(W.T@D@S@W).real))
            R["reference_exchange_sector_bands_and_charge"]=dict(eigenvalues_Ha=levels,electron_count=charges,
                 fock_copy_asymmetry=maxabs(F-F[np.ix_(J,J)]),overlap_copy_asymmetry=maxabs(S-S[np.ix_(J,J)]))
        return R,(c,O)


def live_quality(R,ne):
    ck(0<=R["orbital_residual"]<=G.LIMITS["ground_gradient"] and
       G.LIMITS["occupied_overlap"]<=R["occupied_overlap"]<=1+1e-8 and
       R["gap_Ha"]>=G.LIMITS["gap"] and abs(R["total_valence_electrons"]-ne)<G.LIMITS["electron_trace"] and
       abs(R["fft_xc_electrons"]-ne)<=G.LIMITS["grid_ne_relative"]*ne,
       "gapped closed-shell supercell state, charge, or signed-branch guard failed")


def factor(H,W,e):
    import numpy as np
    D=W[:,None]*(H+H.T)/2*W[None,:]
    if e is None:
        lam,Z=np.linalg.eigh(D)
    else:
        ck(type(e) is dict and set(e)=={"signed_eigenvalues_au","mass_weighted_modes_as_columns"},
           "missing independent signed-direction eigenspace","E_COMPUTE")
        Z=np.asarray(e["mass_weighted_modes_as_columns"])
        lam=np.asarray(e["signed_eigenvalues_au"])
        ck(Z.shape==(6,6) and lam.shape==(6,) and np.isfinite(Z).all() and np.isfinite(lam).all()
           and maxabs(Z.T@Z-np.eye(6))<1e-11 and maxabs(D@Z-Z*lam)<1e-12 and np.all(np.diff(lam)>=0),
           "unphysical odd eigenspace or eigenvalue certificate","E_COMPUTE")
    U=W[:,None]*Z
    U/=np.linalg.norm(U,axis=0)
    return D,lam,Z,U


def controls(U,lam):
    # Fixed selection rules, not assumed acoustic or optical character at the boundary.
    import numpy as np
    idx=tuple(dict.fromkeys([int(np.argmin(abs(lam))),int(np.argmax(abs(lam)))]))
    if len(idx)==1:idx=(idx[0],5 if idx[0]!=5 else 0)
    directions=[(str(i),U[:,i]) for i in range(6)]
    for label,_v in (("u05",U[:,0]+U[:,5]),("u14",U[:,1]-U[:,4])):
        directions.append((label,_v/np.linalg.norm(_v)))
    return idx,directions


def raw_force_columns(p,tag="f"):
    import numpy as np
    return np.column_stack([(np.asarray(p[f"{tag}{i}p"]["energy_gradient_Ha_per_bohr"])
                            -np.asarray(p[f"{tag}{i}m"]["energy_gradient_Ha_per_bohr"]))/(2*NATIVE_H) for i in range(6)])


def solve(t):
    import numpy as np
    t=normalize(t);e=Engine(t)
    j,A,A0,X,U,V,P,W=setup(t)
    mesh=t["mesh"];refined=t["refined_mesh"]
    ps,pm,_=e.ref.point(e.ref.X,mesh,True)
    points={}
    def point(n,pos,nat,grid,anchor=None,cent=False):
        try:r,h=e.point(pos,grid,nat,anchor,undistorted=cent)
        except PBCError as exc:raise PBCError(exc.code,f"{n}: {exc}") from None
        points[n]=r;return r,h
    n0,r=point("native0",X,True,mesh,cent=True)
    z=maxabs(np.asarray(n0["energy_gradient_Ha_per_bohr"]))
    ck(z<=LIMITS["raw_force_stationary"],f"undistorted doubled supercell is not stationary for selected finite electronic model; max raw force={z:.12g} Ha/bohr")
    s0,s=point("scalar0",X,False,mesh,cent=True)
    nb=ps["nao"]
    for center,native in ((n0,True),(s0,False)):
        _point_verify(center,X,t,mesh,native,True,2*nb)
        B=np.sort(center["reference_exchange_sector_bands_and_charge"]["eigenvalues_Ha"],axis=-1)
        ck(maxabs(B-np.sort(pm["actual_orbital_eigenvalues_Ha"],axis=-1))<LIMITS["baseline_bands_Ha"] and
           abs(center["total_supercell_energy_Ha"]-2*ps["E_Ha"])<LIMITS["baseline_matching_energy_Ha"],
           "doubled baseline disagrees with actual primitive electronic mesh before displacement")
    ck(maxabs(np.asarray(n0["energy_gradient_Ha_per_bohr"])-np.tile(ps["gradient_Ha_per_bohr"],2))<LIMITS["baseline_matching_force_Ha_per_bohr"],
       "undistorted native doubled copy force does not match primitive reference")
    # Full signed odd columns. No acoustic projection is applied to these six coordinates.
    for i in range(6):
        for sign,ch in ((-1,"m"),(1,"p")):
            point(f"f{i}{ch}",X+sign*NATIVE_H*V[:,i].reshape(4,3),True,mesh,r)
    F=raw_force_columns(points)
    H=V.T@F
    d,lam,Z,u=factor(H,W,None)
    idx,scalar_dirs=controls(u,lam)
    for i in idx:
        for sign,ch in ((-1,"m"),(1,"p")):
            point(f"h{i}{ch}",X+sign*(NATIVE_H/2)*(V@u[:,i]).reshape(4,3),True,mesh,r)
    for k,q in scalar_dirs:
        for sign,ch in ((-1,"m"),(1,"p")):
            point(f"e{k}{ch}",X+sign*SCALAR_H*(V@q).reshape(4,3),False,mesh,s)
    _,s2=point("refined0",X,False,refined,cent=True)
    for i in idx:
        for sign,ch in ((-1,"m"),(1,"p")):
            point(f"r{i}{ch}",X+sign*SCALAR_H*(V@u[:,i]).reshape(4,3),False,refined,s2)
    return dict(task_sha256=C._digest(t),engine_version=C.PYSCF_VERSION,tables=e.ref.tables,
        points=points,primitive_reference=dict(state=ps,model=pm),
        directions=dict(signed_eigenvalues_au=lam.tolist(),mass_weighted_modes_as_columns=Z.tolist()))


def _point_verify(R,x,t,grid,native,center,nao):
    import numpy as np
    j,A,_,_,_,_,_,_=setup(t);m=list(grid);m[j]*=2
    p=(np.asarray(x)@np.linalg.inv(A))%1
    xyz=p@A
    ne=2*sum(C.CORE[q["symbol"]] for q in t["atoms"])
    keys={"engine","actual_cell_bohr","actual_atom_positions_bohr","actual_mesh","scaled_electronic_k",
          "total_supercell_energy_Ha","total_valence_electrons","fft_xc_electrons","gap_Ha","occupied_overlap",
          "orbital_residual","actual_nao","energy_bands_Ha","occupations","raw_density_copy_asymmetry","reference_exchange_sector_bands_and_charge"}
    if native:keys.add("energy_gradient_Ha_per_bohr")
    ck(type(R) is dict and set(R)==keys and R["engine"]==("stock-doubled-Gamma-KRKS" if native else "stock-doubled-Gamma-RKS")
       and R["actual_mesh"]==m and R["scaled_electronic_k"]==[0.,0.,0.] and R["actual_nao"]==nao,
       "wrong actual electronic/supercell configuration","E_COMPUTE")
    def close(u,v):
        u=np.asarray(u)
        return u.shape==v.shape and np.isfinite(u).all() and maxabs(u-v)<1e-10
    ck(close(R["actual_cell_bohr"],A) and close(R["actual_atom_positions_bohr"],xyz),
       "incorrect doubled Cartesian geometry for signed nuclear point","E_COMPUTE")
    occ=np.asarray(R["occupations"]);lev=np.asarray(R["energy_bands_Ha"])
    fields=("total_supercell_energy_Ha","total_valence_electrons","fft_xc_electrons","gap_Ha","occupied_overlap","orbital_residual","raw_density_copy_asymmetry")
    ck(all(type(R[k]) in (int,float) and math.isfinite(R[k]) for k in fields) and R["raw_density_copy_asymmetry"]>=0 and
       occ.shape==lev.shape==(nao,) and np.isfinite(lev).all() and np.isin(occ,[0,2]).all() and occ.sum()==ne and
       abs((lev[occ==0].min()-lev[occ==2].max())-R["gap_Ha"])<1e-13,"incorrect doubled electronic branch proof","E_COMPUTE")
    live_quality(R,ne)
    if native:ck(C._numbers(R["energy_gradient_Ha_per_bohr"],12),"invalid twelve-component analytic gradient","E_COMPUTE")
    s=R["reference_exchange_sector_bands_and_charge"]
    if center:
        ck(type(s) is dict and set(s)=={"eigenvalues_Ha","electron_count","fock_copy_asymmetry","overlap_copy_asymmetry"},
           "reference geometry missing actual even/odd electronic sector data","E_COMPUTE")
        bands=np.asarray(s["eigenvalues_Ha"])
        ck(bands.shape==(2,nao//2) and np.isfinite(bands).all() and
           C._numbers(s["electron_count"],2) and max(abs(v-ne/2) for v in s["electron_count"])<1e-7 and
           0<=s["fock_copy_asymmetry"]<LIMITS["baseline_exchange_fock"] and
           0<=s["overlap_copy_asymmetry"]<LIMITS["baseline_exchange_overlap"] and
           R["raw_density_copy_asymmetry"]<LIMITS["baseline_exchange_density"] and
           maxabs(np.sort(bands.ravel())-np.sort(lev.ravel()))<LIMITS["baseline_bands_Ha"],
           "undistorted electronic parity/branch comparison fails")
    else:ck(s is None,"odd nuclear displacement must not use a parity-constrained electronic witness","E_COMPUTE")


def primitive_check(t,r,A0,X,nao):
    import numpy as np
    p=r["state"];k=r["model"];ref=reference_task(t)
    G._validate_record(p,K._base(ref),("primitive",X,t["mesh"],True,None))
    q=np.zeros((2,3));q[1,t["reference_electronic_kmesh"].index(2)]=-.5
    bands=np.asarray(k["actual_orbital_eigenvalues_Ha"]);o=np.asarray(k["actual_orbital_occupations"])
    ne=sum(C.CORE[v["symbol"]] for v in t["atoms"])
    ck(k["engine"]=="primitive-native-KRKS" and k["actual_nao"]==nao and k["actual_mesh"]==t["mesh"] and
       k["total_atom_count"]==2 and k["actual_uniform_weights"]==[.5,.5] and
       maxabs(np.asarray(k["actual_scaled_k"])-q)<1e-12 and maxabs(np.asarray(k["actual_cell_bohr"])-A0)<1e-12 and
       maxabs(np.asarray(k["actual_atom_xyz_bohr"])-X)<1e-11 and
       bands.shape==o.shape==(2,nao) and np.isfinite(bands).all() and np.isin(o,[0,2]).all()
       and np.all(o.sum(axis=1)==ne) and k["total_cell_E_Ha"]==p["E_Ha"] and
       abs(p["gap_Ha"]-(bands[o==0].min()-bands[o==2].max()))<1e-13 and
       max(abs(x-ne) for x in k["raw_k_electron_traces"])<G.LIMITS["electron_trace"],
       "primitive undistorted two-electronic-k reference does not reproduce its exact model","E_COMPUTE")
    return bands,p


def derive(t,w):
    import numpy as np
    j,A,A0,X,U,V,P,mass=setup(t)
    ck(type(w) is dict and set(w)=={"task_sha256","engine_version","tables","points","primitive_reference","directions"}
       and w["task_sha256"]==C._digest(t) and w["engine_version"]==C.PYSCF_VERSION,"bad half-q task provenance","E_COMPUTE")
    ne=sum(C.CORE[k["symbol"]] for k in t["atoms"])
    T=w["tables"];symbols=set(k["symbol"] for k in t["atoms"])
    ck(type(T) is dict and set(T)==symbols,"missing exact periodic GTH sector tables","E_COMPUTE")
    for k,v in T.items():
        ck(type(v) is dict and set(v)=={"basis_name","basis_shells","pseudo_name","pseudo_parameters","table_sha256"} and
           v["basis_name"]==t["basis"][k] and v["pseudo_name"]==t["pseudopotentials"][k] and
           v["table_sha256"]==C._digest([v["basis_shells"],v["pseudo_parameters"]]) and
           sum(v["pseudo_parameters"][0])==C.CORE[k],"incorrect GTH basis/pseudopotential model receipt","E_COMPUTE")
    na=sum(C._table_ao_count(T[k["symbol"]]["basis_shells"]) for k in t["atoms"])
    p=w["points"];mesh=t["mesh"];refined=t["refined_mesh"]
    for key,grid,kind in (("native0",mesh,True),("scalar0",mesh,False),("refined0",refined,False)):
        _point_verify(p[key],X,t,grid,kind,True,2*na)
    primitive,q0=primitive_check(t,w["primitive_reference"],A0,X[:2],na)
    g0=np.asarray(p["native0"]["energy_gradient_Ha_per_bohr"]);gprim=np.asarray(q0["gradient_Ha_per_bohr"])
    Band=max(maxabs(np.sort(primitive,axis=-1)-np.sort(p[k]["reference_exchange_sector_bands_and_charge"]["eigenvalues_Ha"],axis=-1)) for k in ("native0","scalar0"))
    B_E=max(abs(p[k]["total_supercell_energy_Ha"]-2*q0["E_Ha"]) for k in ("native0","scalar0"))
    Bg=maxabs(g0-np.tile(gprim,2))
    ck(Band<LIMITS["baseline_bands_Ha"] and B_E<LIMITS["baseline_matching_energy_Ha"] and
       Bg<LIMITS["baseline_matching_force_Ha_per_bohr"],"undistorted doubled baseline does not reproduce frozen electronic sampling")
    expected={"native0","scalar0","refined0"}
    for i in range(6):
        for s,c in ((-1,"m"),(1,"p")):
            n=f"f{i}{c}";expected.add(n)
            _point_verify(p[n],X+s*NATIVE_H*V[:,i].reshape(4,3),t,mesh,True,False,2*na)
    F=raw_force_columns(p);H=V.T@F
    D,lam,Z,d=factor(H,mass,w["directions"])
    selected,dirs=controls(d,lam)
    half=[]

    for i in selected:
        for s,c in ((-1,"m"),(1,"p")):
            n=f"h{i}{c}";expected.add(n)
            _point_verify(p[n],X+s*(NATIVE_H/2)*(V@d[:,i]).reshape(4,3),t,mesh,True,False,2*na)
            n=f"r{i}{c}";expected.add(n)
            _point_verify(p[n],X+s*SCALAR_H*(V@d[:,i]).reshape(4,3),t,refined,False,False,2*na)
        h=(np.asarray(p[f"h{i}p"]["energy_gradient_Ha_per_bohr"])-np.asarray(p[f"h{i}m"]["energy_gradient_Ha_per_bohr"]))/NATIVE_H
        half.append(maxabs(h-F@d[:,i]))
    Hs=(H+H.T)/2
    En=lambda key:p[key]["total_supercell_energy_Ha"]
    cur={};dref={};perr=[];Serr=[]
    for k,v in dirs:
        for s,c in ((-1,"m"),(1,"p")):
            n=f"e{k}{c}";expected.add(n)
            _point_verify(p[n],X+s*SCALAR_H*(V@v).reshape(4,3),t,mesh,False,False,2*na)
        delta=(En("e"+k+"p")-En("e"+k+"m"))/(2*SCALAR_H)
        serr=abs(delta-float((V@v)@g0));Serr.append(serr)
        h=((En("e"+k+"p")-En("scalar0"))+(En("e"+k+"m")-En("scalar0")))/SCALAR_H**2
        native=float(v@Hs@v)
        perr.append(abs(h-native))
        cur[k]=dict(independent_total_cell_scalar_curvature_Ha_per_bohr2=h,native_projected_Ha_per_bohr2=native,
            signed_total_energy_first_slope_Ha_per_bohr=delta,normalized_cartesian_direction=v.tolist())
        if k.isdigit():
            ck(h*native>0,"native vs independent scalar disagree in sign for a commensurate odd mode")
    for i in selected:
        h=((En(f"r{i}p")-En("refined0"))+(En(f"r{i}m")-En("refined0")))/SCALAR_H**2
        dref[str(i)]=h
    ck(set(p)==expected,"incorrect set of signed and refined proof points","E_COMPUTE")
    exchange=[]
    for i in range(6):
        a=np.asarray(p[f"f{i}p"]["energy_gradient_Ha_per_bohr"])
        b=np.asarray(p[f"f{i}m"]["energy_gradient_Ha_per_bohr"])
        exchange.append(maxabs(a-b[P]))
    e_sym=max(abs(En(f"f{i}p")-En(f"f{i}m")) for i in range(6))
    cross=U.T@F
    drift=max(abs(dref[str(i)]-cur[str(i)]["native_projected_Ha_per_bohr2"]) for i in selected)
    asym=max(p[n]["raw_density_copy_asymmetry"] for n in p if n.startswith("f") or n.startswith("e"))
    checks=dict(raw_force_stationary=maxabs(g0),baseline_matching_energy_Ha=B_E,baseline_matching_force_Ha_per_bohr=Bg,
       baseline_bands_Ha=Band,matching_native_scalar_energy_Ha=abs(En("native0")-En("scalar0")),
       baseline_odd_gradient_Ha_per_bohr=maxabs(V.T@g0),paired_force_exchange_Ha_per_bohr=max(exchange),
       paired_energy_exchange_Ha=e_sym,reciprocity_Ha_per_bohr2=maxabs(H-H.T),raw_cross_Ha_per_bohr2=maxabs(cross),
       step_Ha_per_bohr2=max(half),independent_curvature_Ha_per_bohr2=max(perr),refined_curvature_Ha_per_bohr2=drift,
       independent_odd_first_Ha_per_bohr=max(Serr))
    for k,v in checks.items():ck(v<=LIMITS[k],f"{k}={v:.12g} exceeds its declared finite numerical gate {LIMITS[k]:.12g}")
    ck(asym>=LIMITS["observed_odd_density_min"],"odd orbital response did not leave the even electronic reference within the validated observation floor")
    # A diagnostic—not a rigorous infinite-grid or model error bound.
    mu=6*maxabs(mass)**2*max(checks[k] for k in ("reciprocity_Ha_per_bohr2","raw_cross_Ha_per_bohr2",
        "step_Ha_per_bohr2","independent_curvature_Ha_per_bohr2","refined_curvature_Ha_per_bohr2"))
    ck(min(abs(lam))>max(LIMITS["mode_absolute_eigenvalue_floor_au"],2*mu),
       "at least one signed boundary eigenvalue is unresolved relative to finite numerical controls")
    norms=np.sqrt(abs(lam))*G.AU_TO_CM
    out=[]
    for i in range(6):
        z=dict(signed_dynamical_eigenvalue_au=float(lam[i]),is_imaginary=bool(lam[i]<0),
            real_frequency_cm_inverse=float(norms[i] if lam[i]>0 else 0.),
            imaginary_magnitude_cm_inverse=float(norms[i] if lam[i]<0 else 0.),
            normalized_mass_weighted_primitive_mode=Z[:,i].tolist(),
            actual_supercell_cartesian_pattern_per_unit_mass_weighted_coordinate=(V@(mass*Z[:,i])).reshape(4,3).tolist())
        out.append(z)
    return dict(ok=True,schema=RESULT,task=t,model=MODEL,
       energy_normalization="total doubled-cell energy per normalized odd supercell displacement, not half the energy",
       odd_basis_supercell_cartesian=V.tolist(),paired_even_basis_supercell_cartesian=U.tolist(),
       signed_doubled_force_constant_columns_Ha_per_bohr2=F.tolist(),
       raw_odd_force_constant_matrix_Ha_per_bohr2=H.tolist(),raw_even_from_odd_leakage_Ha_per_bohr2=cross.tolist(),
       signed_modes=out,mass_weighted_odd_dynamical_matrix_au=D.tolist(),minimum_mode_sign_diagnostic_margin_au=float(mu),
       refined_scalar_curvature_Ha_per_bohr2=dref,independent_scalar_directions=cur,half_step_checked_modes=list(selected),
       controls=checks,limits=dict(LIMITS),maximum_observed_odd_density_copy_asymmetry=asym,signed_receipt=w,
       scope="one commensurate nuclear half-q of physical primitive repeat, no uniform acoustic projection of odd modes; pointwise finite electronic sampled model, not dispersion, pressure or whole stability")


def _worker(a,b):
    try:r=dict(ok=True,data=solve(C._read_json(a)))
    except PBCError as ex:r=dict(ok=False,error=dict(code=ex.code,message=str(ex)[:460]))
    except ImportError:r=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="pinned KRKS doubled-cell derivative backend unavailable"))
    except (ValueError,RuntimeError,OSError,ArithmeticError,TypeError,IndexError,AttributeError,MemoryError) as ex:
        r=dict(ok=False,error=dict(code="E_COMPUTE",message=f"commensurate odd derivative backend failed ({type(ex).__name__})"))
    with Path(b).open("xb") as f:f.write(C._canonical(r))
    return 0 if r["ok"] else 1


def run(task,*,pyscf_python=None,timeout=1150):
    from .standalone_backend import pyscf_executable
    ck(sys.platform.startswith("linux") and type(timeout) in (float,int) and 1<=timeout<=1800,
       "commensurate half-q is Linux CPU and a 1–1800 s timeout","E_USAGE")
    try:t=normalize(C._read_json(task) if isinstance(task,(str,os.PathLike)) else task)
    except (ValueError,TypeError,OSError) as e:
        if isinstance(e,PBCError):raise
        raise PBCError("E_INPUT","invalid bounded explicit half-q input") from None
    try:py=pyscf_executable(pyscf_python)
    except (ValueError,OSError,TypeError):raise PBCError("E_ENGINE_MISSING","selected pinned periodic CPU backend unavailable") from None
    with tempfile.TemporaryDirectory(prefix="molviz-nuclear-halfq-") as d:
        P=Path(d);a=P/"input.json";b=P/"output.json";c=P/"pyscf_config.py"
        a.write_bytes(C._canonical(t));c.write_text("# pinned PySCF\n",encoding="ascii")
        ev=dict(PATH=os.environ.get("PATH",os.defpath),HOME=d,TMPDIR=d,PYSCF_TMPDIR=d,PYSCF_CONFIG_FILE=str(c),
                OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:z=subprocess.run([py,"-IB",str(Path(__file__).resolve()),"_worker",str(a),str(b)],cwd=d,env=ev,capture_output=True,timeout=timeout)
        except (ValueError,OSError):raise PBCError("E_ENGINE_MISSING","cannot launch pinned commensurate doubled-cell backend") from None
        except subprocess.TimeoutExpired:raise PBCError("E_TIMEOUT","actual signed odd derivative backend timed out") from None
        ck(b.exists() and b.stat().st_size<=C.MAX_BYTES,"missing/oversized commensurate mode receipt","E_COMPUTE")
        try:r=C._read_json(b)
        except (OSError,ValueError):raise PBCError("E_COMPUTE","malformed signed supercell result") from None
        ck(type(r) is dict and set(r) in ({"ok","data"},{"ok","error"}),"bad commensurate mode worker envelope","E_COMPUTE")
        if r["ok"] is True and z.returncode==0:
            try:return derive(t,r["data"])
            except PBCError:raise
            except (ValueError,ArithmeticError,TypeError,IndexError,KeyError,RuntimeError):raise PBCError("E_COMPUTE","inconsistent half-q receipt or mode certificate") from None
        e=r.get("error")
        ck(r["ok"] is False and z.returncode!=0 and type(e) is dict and type(e.get("message")) is str
           and e.get("code") in ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE"),
           "malformed commensurate worker failure","E_COMPUTE")
        raise PBCError(e["code"],e["message"])


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="_worker":sys.exit(2)
    sys.exit(_worker(sys.argv[2],sys.argv[3]))
