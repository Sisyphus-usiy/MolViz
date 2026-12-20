"""Neutral stable semilocal UKS equilibrium C-PCM solute-only static alpha."""
from __future__ import annotations
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from molviz import uhf_static_alpha as st, uks_static_alpha as ks, uhf_cpcm_alpha as uhf, cpcm_alpha as closed
from molviz.dynamic_alpha import _read,_json,_keys,_finite,_vector,_digest,ERR_CODES

INPUT="molviz.uks-cpcm-solute-static-polarizability-task/1"
OUTPUT="molviz.uks-cpcm-solute-static-polarizability-result/1"
MODEL="pure semilocal collinear UKS / fixed-SWIG equilibrium C-PCM"
FIELD="solute only: electron +F.r and nuclei -F.sum(ZR); no external apparent-charge source"
PCM_SHA=closed.PCM_SHA
PIN,BOHR_A=st.PIN,st.BOHR_A
RULES={50:11,110:17,194:23}
MIN_EIG,MAX_COND=st.MIN_EIG,st.MAX_COND
UHFAlphaError,require,counts=st.UHFAlphaError,st.require,st.counts

def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms","xc","grid","dielectric","lebedev_points","radii_angstrom"))
           and t["schema"]==INPUT,"expected neutral fixed-cavity semilocal UKS solute response","E_USAGE")
    common=["basis","charge","multiplicity","atoms"]
    surface=uhf.normalize(dict(schema=uhf.INPUT,**{k:t[k] for k in common+["dielectric","lebedev_points","radii_angstrom"]}))
    gas=ks.normalize(dict(schema=ks.INPUT,**{k:t[k] for k in common+["xc","grid"]}))
    return dict(surface,schema=INPUT,xc=gas["xc"],grid=gas["grid"])

def header(t):
    return dict(ks.header(t),schema=OUTPUT,method=MODEL,field_coupling=FIELD,pyscf_pcm_source_sha256=PCM_SHA,
        continuum="equilibrium linear electrostatic C-PCM; geometry and SWIG radii, widths and weights clamped",
        charge_response="self-consistent relaxed apparent charges versus fixed zero-field apparent charges",
        observable="clamped-nuclei solute static electric dipole polarizability in atomic units; no apparent-charge dipole")

def verify(t,v):
    H=header(t);d=H["rotations"]
    extra=("ao_min_overlap","orbital_residual","s2","min_orbital_gap_ha","pcm","hessian_spectra","delta_au","screen_kernel_bounds",
           "rhs","relaxed","fixed_zero_field_charges","energy_hartree","scf_branch","quadrature","spin_xc")
    require(_keys(v,(*H,*extra)) and all(_json(v[k])==_json(q) for k,q in H.items()),"wrong method, solute field or request")
    require(all(_finite(v[k]) for k in (*extra[:4],"energy_hartree")) and v["ao_min_overlap"]>=1e-6 and 0<=v["orbital_residual"]<=1e-7
            and v["min_orbital_gap_ha"]>=1e-5 and -1e-6<=v["s2"]-H["spin_target_s2"]<=.2,"irregular solvent UKS reference")
    branch=v["scf_branch"]
    require(type(branch) is list and 1<=len(branch)<=8,"missing PCM SCF branch")
    prev=0.
    for pt in branch:
        require(_keys(pt,("eps","min_spin_occupied_subspace","s2")) and _finite(pt["eps"]) and prev<pt["eps"]<=t["dielectric"]
                and _finite(pt["min_spin_occupied_subspace"]) and .97<=pt["min_spin_occupied_subspace"]<=1+1e-8
                and _finite(pt["s2"]) and -1e-6<=pt["s2"]-H["spin_target_s2"]<=.2,"lost spin-occupied branch")
        prev=pt["eps"]
    require(prev==t["dielectric"],"nonfinal dielectric on SCF branch")
    r=v["pcm"]; keys=("surface_sha256","patches","f","half_interaction_energy_ha","potential","q","boundary_bounds","boundary_residual","native_layer_error","response_crosscheck","asymmetry")
    require(_keys(r,keys) and type(r["surface_sha256"]) is str and len(r["surface_sha256"])==64 and set(r["surface_sha256"])<=set("0123456789abcdef")
            and type(r["patches"]) is int and 0<r["patches"]<=len(t["atoms"])*t["lebedev_points"],"bad cavity identity")
    n=r["patches"]; near=lambda a,b:math.isclose(a,b,abs_tol=2e-9,rel_tol=1e-9)
    require(_finite(r["f"]) and near(r["f"],1-1/t["dielectric"]) and _vector(r["potential"],n) and _vector(r["q"],n)
            and _finite(r["half_interaction_energy_ha"]) and r["half_interaction_energy_ha"]<=1e-9
            and near(r["half_interaction_energy_ha"],.5*math.fsum(a*b for a,b in zip(r["potential"],r["q"])))
            and _vector(r["boundary_bounds"],2) and 1e-10<=r["boundary_bounds"][0]<=r["boundary_bounds"][1]<=1e9*r["boundary_bounds"][0]
            and all(_finite(r[k]) and 0<=r[k]<=1e-8 for k in keys[-4:]),"ill-conditioned or inconsistent C-PCM charge layer")
    g=v["quadrature"]; gd=g.get("grid_sha256") if type(g) is dict else None
    require(_keys(g,("grid_sha256","point_count","rho_integrals","xc_energy_hartree","xc_energy_closure"))
        and type(gd) is str and len(gd)==64 and set(gd)<=set("0123456789abcdef") and type(g["point_count"]) is int
        and 0<g["point_count"]<=36000 and _vector(g["rho_integrals"],2)
        and all(abs(a-b)<.02 for a,b in zip(g["rho_integrals"],H["spin_electrons"]))
        and _finite(g["xc_energy_hartree"]) and _finite(g["xc_energy_closure"]) and 0<=g["xc_energy_closure"]<=1e-7,
        "unverified locked solute UKS XC grid")
    k=v["spin_xc"]; xkeys=("max_fxc_ha","opposite_spin_max_fxc_ha","native_analytic_action_error","operator_origin_shift_error","imaginary_native_action_error")
    require(_keys(k,xkeys) and all(_finite(k[q]) for q in xkeys) and 0<k[xkeys[1]]<=k[xkeys[0]]
            and 0<=k[xkeys[2]]<=2e-7 and all(0<=k[q]<=1e-8 for q in xkeys[-2:]),"unverified spin fxc or origin")
    p=v["hessian_spectra"]
    def spectrum(x):
        return _vector(x,d) and x==sorted(x) and MIN_EIG<=x[0] and x[-1]<=MAX_COND*x[0]
    require(_keys(p,("relaxed","frozen","imag")) and all(spectrum(x) for x in p.values()),"bad orbital stability evidence")
    sb=v["screen_kernel_bounds"];require(_vector(sb,2) and sb[0]<=sb[1]<=1e-9,"reaction kernel not negative semidefinite")
    def matrix(x,n):
        return type(x) is list and len(x)==n and all(_vector(row,3) for row in x)
    B=v["rhs"];require(matrix(B,d) and matrix(v["delta_au"],3),"rhs or difference tensor malformed")
    for k in ("relaxed","fixed_zero_field_charges"):
        x=v[k]
        require(_keys(x,("alpha_au","solution","implicit_linear_residual")) and matrix(x["alpha_au"],3) and matrix(x["solution"],d)
                and _finite(x["implicit_linear_residual"]) and 0<=x["implicit_linear_residual"]<=1e-8,"malformed polarizability receipt")
        A=x["alpha_au"]; X=x["solution"]
        for i in range(3):
            for j in range(3):
                require(near(A[i][j],A[j][i]) and near(A[i][j],2*math.fsum(a[i]*b[j] for a,b in zip(B,X))),"tensor closure/reciprocity failed")
    D=v["delta_au"]
    for i in range(3):
        for j in range(3):
            require(near(D[i][j],v["relaxed"]["alpha_au"][i][j]-v["fixed_zero_field_charges"]["alpha_au"][i][j]),"reaction difference mismatch")
    for w in ((1,0,0),(0,1,0),(0,0,1),(1,1,1),(1,-1,1)):
        require(math.fsum(w[i]*D[i][j]*w[j] for i in range(3) for j in range(3))>=-2e-9,"invalid reaction response")
    if t["dielectric"]==1:
        require(max(map(abs,r["q"]))<1e-10 and max(abs(z) for y in D for z in y)<1e-9 and max(map(abs,sb))<1e-10,"vacuum dielectric has nonzero reaction")
    return v

def solve(t):
    import pyscf,numpy as np
    from scipy import linalg
    from pyscf import df,gto,lib,scf
    from pyscf.solvent import pcm
    from pyscf.dft import numint,gen_grid,libxc,uks,radi
    from pyscf.scf import _response_functions
    ms=(libxc,numint,uks,gen_grid,_response_functions,scf.hf,scf.uhf,pcm)
    require(pyscf.__version__==PIN and libxc.__version__==ks.LIBXC_PIN and all(
              hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h
              for m,h in zip(ms,(*ks.MODULE_PINS,PCM_SHA))),
              "pinned PySCF 2.15.1, stock UKS and PCM with LibXC 7.1.2 CPU sources required","E_ENGINE_MISSING")
    lib.num_threads(1)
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
    ws.eps=t["dielectric"];ws.method="C-PCM";ws.surface_discretization_method="SWIG";ws.lebedev_order=RULES[t["lebedev_points"]]
    ws.radii_table=pcm.modified_Bondi.copy()
    for s,r in t["radii_angstrom"].items():ws.radii_table[st.Z[s]]=r/BOHR_A
    ws.frozen=False;ws.equilibrium_solvation=True;ws.build()
    surf=closed.base._surface(ws); sm=_digest(surf); N=len(ws.surface["grid_coords"])
    require(0<N<=len(t["atoms"])*t["lebedev_points"],"unexpected surface size")
    for m in (tref,mf):
        m.chkfile=None;m.conv_tol=1e-13;m.conv_tol_grad=5e-9;m.max_cycle=140;m.diis_space=12
    tref.kernel(); require(tref.converged,"vacuum initializer did not converge","E_NOCONV")
    dm=tref.make_rdm1(); occ0=[c[:,o>0] for c,o in zip(tref.mo_coeff,tref.mo_occ)]
    S0=tref.get_ovlp()
    f0=1-1/t["dielectric"]; ramp=[t["dielectric"]] if f0==0 else [1/(1-f0*k/6) for k in range(1,6)]+[t["dielectric"]]
    branch=[]
    for eps in ramp:
        ws.eps=eps;ws.build()
        require(_digest(closed.base._surface(ws))==sm,"ramp changed fixed cavity")
        E=float(mf.kernel(dm0=dm));require(mf.converged,"equilibrium C-PCM spin SCF did not converge at dielectric %.8g"%eps,"E_NOCONV")
        occ1=[c[:,o>0] for c,o in zip(mf.mo_coeff,mf.mo_occ)]
        require([x.shape[1] for x in occ1]==[a,b],"ramp spin occupation changed","E_NOCONV")
        ov0=min(float(np.linalg.svd(x.T@S0@y,compute_uv=False)[-1]) for x,y in zip(occ0,occ1) if x.shape[1])
        spin0=float(mf.spin_square()[0])
        require(ov0>=.97 and -1e-6<=spin0-spin*(spin+2)/4<=.2,"ramp left near-reference spin branch","E_NOCONV")
        branch.append(dict(eps=eps,min_spin_occupied_subspace=ov0,s2=spin0))
        occ0=occ1;dm=mf.make_rdm1()
    require(_digest(closed.base._surface(ws))==sm and not ws.frozen and ws.equilibrium_solvation and stamp()==gd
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
    S=np.asarray(iq["S"]); f=1-1/t["dielectric"]
    require(S.shape==(N,N) and float(np.diag(S).min())>0 and ma(S-S.T)<=1e-12 and ma(S-iq["K"])<=1e-12
            and ma(iq["R"]+f*np.eye(N))<=2e-12,"not pinned conductor-like PCM boundary")
    z=1/np.sqrt(np.diag(S)); Q=z[:,None]*S*z; ee=linalg.eigvalsh((Q+Q.T)/2)
    require(ee[0]>=1e-10 and ee[-1]<=1e9*ee[0],"unstable C-PCM surface operator","E_NOCONV")
    ch=linalg.cho_factor((Q+Q.T)/2)
    def inv(y):
        return z[:,None]*linalg.cho_solve(ch,z[:,None]*y) if y.ndim==2 else z*linalg.cho_solve(ch,z*y)
    fake=gto.fakemol_for_charges(ws.surface["grid_coords"],expnt=np.asarray(ws.surface["charge_exp"])**2)
    T=df.incore.aux_e2(mol,fake,intor="int3c2e_sph",aosym="s1").reshape(n,n,N)
    v0=ws.v_grids_n-np.einsum("pqg,qp->g",T,ds);q=-f*inv(v0)
    expect=-np.einsum("pqg,g->pq",T,q)
    bres=ma(S@q+f*v0)
    nl=max(ma(q-iq["q_sym"]),ma(v0-iq["v_grids"]),ma(V-expect),abs(wp-.5*(v0@q)),abs(mf.scf_summary["e_solvent"]-wp))
    require(nl<=1e-8 and bres<=1e-8 and ma(T-T.transpose(1,0,2))<=2e-10,"PCM native variational half-energy or boundary mismatch","E_NOCONV")
    center=mol.atom_coords().mean(axis=0)
    with mol.with_common_orig(center): r=mol.intor("int1e_r",comp=3)
    with mol.with_common_orig(center+np.array([.31,-.23,.17])): r2=mol.intor("int1e_r",comp=3)
    project=lambda r:np.concatenate([np.array([v.T@op@o for op in r]).reshape(3,-1).T for v,o in zip(Cv,Co)])
    B=project(r);origin=ma(B-project(r2))
    U=np.concatenate([np.einsum("pa,pqg,qi->gai",v,T,o,optimize=True).reshape(N,-1) for v,o in zip(Cv,Co)],axis=1)
    X=inv(U); Hs=-2*f*(U.T@X)
    er=max(bres,ma(S@X-U));sb=linalg.eigvalsh((Hs+Hs.T)/2)[[0,-1]]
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
    Mh=Mh+xcM; Mr=Mh+Hs; asym=max(ma(x-x.T) for x in (Mr,Mh,Mi,Hs,xcM))
    vals={k:linalg.eigvalsh((x+x.T)/2) for k,x in (("relaxed",Mr),("frozen",Mh),("imag",Mi))}
    require(asym<=1e-8 and sb[1]<=1e-9 and er<=1e-8 and origin<=1e-8 and all(v[0]>=MIN_EIG and v[-1]<=MAX_COND*v[0] for v in vals.values()),
            "singular response or unstable solvated UKS Hessian","E_NOCONV")
    def calc(h):
        x=linalg.solve((h+h.T)/2,B,assume_a="pos")
        resp=2*(B.T@x); residual=ma(h@x-B)
        require(residual<=1e-8,"polarizability solve did not close","E_NOCONV")
        return dict(alpha_au=resp.tolist(),solution=x.tolist(),implicit_linear_residual=residual)
    relaxed=calc(Mr); frozen=calc(Mh); dx=np.asarray(relaxed["alpha_au"])-frozen["alpha_au"]
    dP=np.einsum("kpq,ka->apq",terms,relaxed["solution"]); native=np.asarray(ws._B_dot_x(dP))
    native_proj=np.concatenate([np.einsum("pa,kpq,qi->kai",v,native,o).reshape(3,-1).T for v,o in zip(Cv,Co)])
    cross=ma(native_proj-Hs@np.asarray(relaxed["solution"]))
    probe=np.asarray(relaxed["solution"]);dp=np.zeros((2,3,n,n))
    for k,(i,P) in enumerate(zip(spins,terms)):dp[i]+=probe[k,:,None,None]*P
    kresp=tref.gen_response(mo_coeff=C,mo_occ=occ,hermi=1,with_j=True,with_nlc=False)(dp)
    kp=np.concatenate([np.einsum("pa,kpq,qi->kai",v,z0,o).reshape(3,-1).T for v,z0,o in zip(Cv,kresp,Co)])
    jres=ma(kp-(Mh-Mi)@probe)
    # An imaginary orbital perturbation has no scalar density, hence acts neither
    # on pure semilocal XC/Hartree nor on the electrostatic surface.
    dI=np.zeros((2,2,n,n))
    for i in range(2):
        vo=np.outer(Cv[i][:,0],Co[i][:,0]);dI[i,i]=vo-vo.T
    ia=ma(tref.gen_response(mo_coeff=C,mo_occ=occ,hermi=2,with_j=True,with_nlc=False)(dI))
    ia=max(ia,ma(ws._B_dot_x(dI.sum(axis=0))))
    require(cross<=1e-8 and jres<=2e-7 and ia<=1e-8 and stamp()==gd and _digest(closed.base._surface(ws))==sm
            and linalg.eigvalsh((dx+dx.T)/2)[0]>=-2e-9,"joint XC or PCM derivative or reaction sign failed","E_NOCONV")
    boundary=dict(surface_sha256=sm,patches=N,f=f,half_interaction_energy_ha=float(wp),potential=v0.tolist(),q=q.tolist(),
                  boundary_bounds=ee[[0,-1]].tolist(),boundary_residual=er,native_layer_error=nl,response_crosscheck=cross,asymmetry=asym)
    quad=dict(grid_sha256=gd,point_count=ng,rho_integrals=dens.tolist(),xc_energy_hartree=Ex,xc_energy_closure=float(ec))
    xprobe=dict(max_fxc_ha=ma(xcM),opposite_spin_max_fxc_ha=ma(xcM[:ds0[0],ds0[0]:]),
                native_analytic_action_error=jres,operator_origin_shift_error=origin,imaginary_native_action_error=ia)
    return verify(t,dict(header(t),ao_min_overlap=lo,orbital_residual=ro,s2=s2,min_orbital_gap_ha=float(min(gap)),pcm=boundary,
                         hessian_spectra={k:u.tolist() for k,u in vals.items()},delta_au=dx.tolist(),screen_kernel_bounds=sb.tolist(),
                         rhs=B.tolist(),relaxed=relaxed,fixed_zero_field_charges=frozen,energy_hartree=E,scf_branch=branch,quadrature=quad,spin_xc=xprobe))


def worker(ipath, opath):
    try:
        value = solve(normalize(_read(ipath, 32*1024)))
        env = dict(ok=True, data=value)
    except UHFAlphaError as exc:
        env = dict(ok=False, error=dict(code=exc.code, message=str(exc)[:450]))
    except ImportError:
        env = dict(ok=False, error=dict(code="E_ENGINE_MISSING", message="pinned numerical CPU backend unavailable"))
    except (ValueError, OSError, ArithmeticError, RuntimeError, IndexError, TypeError, MemoryError) as exc:
        env = dict(ok=False, error=dict(code="E_COMPUTE", message=("UKS C-PCM worker refused: "+type(exc).__name__)[:450]))
    Path(opath).write_bytes(_json(env))
    return 0 if env["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 180,
            "UKS C-PCM response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uks-cpcm-alpha-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "UKS C-PCM response worker timed out") from None
        except OSError:
            raise UHFAlphaError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 128*1024, private=True)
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
            raise UHFAlphaError("E_COMPUTE", "UKS C-PCM response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uks-cpcm-polarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
