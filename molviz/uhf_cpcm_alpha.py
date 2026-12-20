"""Stable collinear UHF/explicit fixed-SWIG C-PCM, solute-only static alpha."""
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
from molviz import uhf_static_alpha as st, cpcm_alpha as closed
from molviz.dynamic_alpha import _read,_json,_keys,_finite,_vector,_digest,ERR_CODES

INPUT="molviz.uhf-cpcm-solute-static-polarizability-task/1"
OUTPUT="molviz.uhf-cpcm-solute-static-polarizability-result/1"
MODEL="pinned equilibrium C-PCM, explicit fixed SWIG cavity, real collinear UHF"
FIELD="solute only: electron +F.r and nuclei -F.sum(ZR); no external apparent-charge source"
PCM_SHA=closed.PCM_SHA
PIN,BOHR_A=st.PIN,st.BOHR_A
RULES={50:11,110:17,194:23}
MIN_EIG,MAX_COND=st.MIN_EIG,st.MAX_COND
UHFAlphaError,require,counts=st.UHFAlphaError,st.require,st.counts

def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms","dielectric","lebedev_points","radii_angstrom"))
           and t["schema"]==INPUT and type(t["charge"]) is int and t["charge"]==0 and _finite(t["dielectric"])
           and 1<=t["dielectric"]<=120 and type(t["lebedev_points"]) is int and t["lebedev_points"] in RULES,
           "expected neutral explicit-cavity C-PCM UHF doublet/triplet, epsilon 1–120 and 50/110/194 points","E_USAGE")
    bare=st.normalize(dict(schema=st.INPUT,**{k:t[k] for k in ("basis","charge","multiplicity","atoms")}))
    ats=bare["atoms"];ra=t["radii_angstrom"]
    require(len(ats)<=4 and len(ats)*t["lebedev_points"]<=440 and type(ra) is dict
            and set(ra)=={x["symbol"] for x in ats} and all(_finite(v) and .8<=v<=3.5 for v in ra.values()),
            "need exact element radii .8–3.5 Å and ≤4 centres/440 raw SWIG patches","E_USAGE")
    pp=[x["position_angstrom"] for x in ats]
    require(all(math.dist(x,y)>=.55 for i,x in enumerate(pp) for y in pp[:i]),"C-PCM centre separation <.55 Å","E_USAGE")
    return dict(bare,schema=INPUT,dielectric=float(t["dielectric"]),radii_angstrom={k:float(v) for k,v in sorted(ra.items())},
                lebedev_points=t["lebedev_points"])

def header(t):
    return dict(st.header(t),schema=OUTPUT,method=MODEL,field_coupling=FIELD,pyscf_pcm_source_sha256=PCM_SHA)

def verify(t,v):
    H=header(t);d=H["rotations"]
    extra=("ao_min_overlap","orbital_residual","s2","min_orbital_gap_ha","pcm","hessian_spectra","delta_au","screen_kernel_bounds",
           "rhs","relaxed","fixed_zero_field_charges","energy_hartree","scf_branch")
    require(_keys(v,(*H,*extra)) and all(_json(v[k])==_json(q) for k,q in H.items()),"wrong method, solute field or request")
    require(all(_finite(v[k]) for k in (*extra[:4],"energy_hartree")) and v["ao_min_overlap"]>=1e-6 and 0<=v["orbital_residual"]<=1e-7
            and v["min_orbital_gap_ha"]>=1e-5 and -1e-6<=v["s2"]-H["spin_target_s2"]<=.15,"irregular UHF reference")
    branch=v["scf_branch"]
    require(type(branch) is list and 1<=len(branch)<=8,"missing PCM SCF branch")
    prev=0.
    for pt in branch:
        require(_keys(pt,("eps","min_spin_occupied_subspace","s2")) and _finite(pt["eps"]) and prev<pt["eps"]<=t["dielectric"]
                and _finite(pt["min_spin_occupied_subspace"]) and .97<=pt["min_spin_occupied_subspace"]<=1+1e-8
                and _finite(pt["s2"]) and -1e-6<=pt["s2"]-H["spin_target_s2"]<=.15,"lost spin-occupied branch")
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
    require(pyscf.__version__==PIN and all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h
               for m,h in ((pcm,PCM_SHA),(scf.hf,st.HF_SHA),(scf.uhf,st.UHF_SHA))),"pinned PySCF HF/UHF/PCM backend required","E_ENGINE_MISSING")
    lib.num_threads(1)
    n,ne,spin,a,b,d=counts(t);ab=[a,b]
    mol=gto.M(atom=[(x["symbol"],np.asarray(x["position_angstrom"])/BOHR_A) for x in t["atoms"]],unit="Bohr",basis=t["basis"],
              charge=0,spin=spin,symmetry=False,cart=False,parse_arg=False,verbose=0,max_memory=350)
    require(mol.nao_nr()==n and mol.nelec==(a,b) and not mol.ecp and not mol.pseudo,"basis or spin changed in backend")
    tref=scf.uhf.UHF(mol);mf=pcm.pcm_for_scf(scf.uhf.UHF(mol));ws=mf.with_solvent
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
        require(ov0>=.97 and -1e-6<=spin0-spin*(spin+2)/4<=.15,"ramp left near-reference spin branch","E_NOCONV")
        branch.append(dict(eps=eps,min_spin_occupied_subspace=ov0,s2=spin0))
        occ0=occ1;dm=mf.make_rdm1()
    require(_digest(closed.base._surface(ws))==sm and not ws.frozen and ws.equilibrium_solvation,"cavity changed during SCF")
    C=np.array(mf.mo_coeff); occ=np.array(mf.mo_occ); e=np.array(mf.mo_energy)
    ma=lambda A:float(np.max(abs(A),initial=0))
    require(C.shape==(2,n,n) and np.isrealobj(C) and all(np.array_equal(O,np.arange(n)<k) for O,k in zip(occ,ab)),"integer canonical UHF required","E_NOCONV")
    dm=mf.make_rdm1();ds=np.sum(dm,axis=0);wp,V=ws.kernel(ds);iq=ws._intermediates
    O=tref.get_ovlp();lo=float(linalg.eigvalsh(O)[0]); F=tref.get_fock(dm=dm)+V
    ro=max(max(ma(c.T@O@c-np.eye(n)),ma(c.T@f@c-np.diag(ep))) for c,f,ep in zip(C,F,e))
    s2=float(mf.spin_square()[0]);require(lo>=1e-6 and ro<=1e-7 and -1e-6<=s2-spin*(spin+2)/4<=.15,"nonstationary spin solution","E_NOCONV")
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
    with mol.with_common_orig(mol.atom_coords().mean(axis=0)): r=mol.intor("int1e_r",comp=3)
    B=np.concatenate([np.array([v.T@op@o for op in r]).reshape(3,-1).T for v,o in zip(Cv,Co)])
    U=np.concatenate([np.einsum("pa,pqg,qi->gai",v,T,o,optimize=True).reshape(N,-1) for v,o in zip(Cv,Co)],axis=1)
    X=inv(U); Hs=-2*f*(U.T@X)
    er=max(bres,ma(S@X-U));sb=linalg.eigvalsh((Hs+Hs.T)/2)[[0,-1]]
    eri=mol.intor("int2e",aosym="s1").reshape((n,)*4); Mh=np.diag(gap);Mi=np.diag(gap);terms=[]
    for k in range(2):
        for v in Cv[k].T:
            for o in Co[k].T:
                vo=np.outer(v,o);dP=vo+vo.T;dI=vo-vo.T
                j=np.einsum("pqrs,rs->pq",eri,dP); gx=np.einsum("prqs,rs->pq",eri,dP)
                gi=np.einsum("prqs,rs->pq",eri,dI);col=len(terms)
                Mh[:,col]+=np.concatenate([(Cv[l].T@(j-gx if l==k else j)@Co[l]).ravel() for l in (0,1)])
                Mi[:,col]+=np.concatenate([(-Cv[l].T@gi@Co[l]).ravel() if l==k else np.zeros(Cv[l].shape[1]*Co[l].shape[1]) for l in (0,1)])
                terms.append(dP)
    Mr=Mh+Hs; asym=max(ma(x-x.T) for x in (Mr,Mh,Mi,Hs))
    vals={k:linalg.eigvalsh((x+x.T)/2) for k,x in (("relaxed",Mr),("frozen",Mh),("imag",Mi))}
    require(asym<=1e-8 and sb[1]<=1e-9 and er<=1e-8 and all(v[0]>=MIN_EIG and v[-1]<=MAX_COND*v[0] for v in vals.values()),"singular response or unstable solvated UHF Hessian","E_NOCONV")
    def calc(h):
        x=linalg.solve((h+h.T)/2,B,assume_a="pos")
        resp=2*(B.T@x); residual=ma(h@x-B)
        require(residual<=1e-8,"polarizability solve did not close","E_NOCONV")
        return dict(alpha_au=resp.tolist(),solution=x.tolist(),implicit_linear_residual=residual)
    relaxed=calc(Mr); frozen=calc(Mh); dx=np.asarray(relaxed["alpha_au"])-frozen["alpha_au"]
    dP=np.einsum("kpq,ka->apq",terms,relaxed["solution"]); native=np.asarray(ws._B_dot_x(dP))
    native_proj=np.concatenate([np.einsum("pa,kpq,qi->kai",v,native,o).reshape(3,-1).T for v,o in zip(Cv,Co)])
    cross=ma(native_proj-Hs@np.asarray(relaxed["solution"]))
    require(cross<=1e-8 and linalg.eigvalsh((dx+dx.T)/2)[0]>=-2e-9,"reaction-field derivative or sign failed","E_NOCONV")
    boundary=dict(surface_sha256=sm,patches=N,f=f,half_interaction_energy_ha=float(wp),potential=v0.tolist(),q=q.tolist(),
                  boundary_bounds=ee[[0,-1]].tolist(),boundary_residual=er,native_layer_error=nl,response_crosscheck=cross,asymmetry=asym)
    return verify(t,dict(header(t),ao_min_overlap=lo,orbital_residual=ro,s2=s2,min_orbital_gap_ha=float(min(gap)),pcm=boundary,
                         hessian_spectra={k:u.tolist() for k,u in vals.items()},delta_au=dx.tolist(),screen_kernel_bounds=sb.tolist(),
                         rhs=B.tolist(),relaxed=relaxed,fixed_zero_field_charges=frozen,energy_hartree=E,scf_branch=branch))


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
            "UHF C-PCM response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-cpcm-alpha-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "UHF C-PCM response worker timed out") from None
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
            raise UHFAlphaError("E_COMPUTE", "dynamic response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uhf-cpcm-polarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
