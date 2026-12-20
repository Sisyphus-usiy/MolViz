"""Nuclear Gamma force constants on a real explicit two-point electronic PBE mesh."""
from __future__ import annotations
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
if __package__:
    from . import pbc_gamma_phonons as G
else:
    _spec=importlib.util.spec_from_file_location("_pbc_mechanics",Path(__file__).with_name("pbc_gamma_phonons.py"))
    G=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(G)
C=G.C
PBCError=C.PBCError
ck=G.ck
TASK="molviz.pbc-pbe-kmesh-nuclear-gamma-force-constants/1"
RESULT="molviz.pbc-pbe-kmesh-nuclear-gamma-force-constants-result/1"
MODEL="PBE/GTH-SZV/FFTDF UniformGrids; explicit equal-weight electronic 2-point mesh; fixed-cell nuclear Gamma"
FOLD={"density_copy_symmetry":2.e-7,"fock_copy_symmetry":2.e-7,"overlap_copy_symmetry":1.e-8,"folded_parity_electrons":1.e-7,
      "matching_folded_bands_Ha":5.e-7,"signed_scalar_first_force_Ha_per_bohr":2.e-6}


def normalize(r):
    ck(type(r) is dict and r.get("schema")==TASK and "kpoint" not in r and "nuclear_q" in r and "electronic_kmesh" in r,
       "explicit electronic two-point mesh, nuclear Gamma, and fixed-cell task required","E_USAGE")
    q=r["nuclear_q"];k=r["electronic_kmesh"]
    ck(C._numbers(q,3) and q==[0,0,0] and type(k) is list and len(k)==3 and all(type(v) is int and v in (1,2) for v in k)
       and math.prod(k)==2,"exactly one doubled electronic mesh axis, nuclear Gamma only","E_USAGE")
    b=_base(r);u=dict(b);u.pop("kpoint")
    return dict(u,schema=TASK,electronic_kmesh=list(k),nuclear_q=[0.,0.,0.])


def _base(t):
    q={k:v for k,v in t.items() if k not in ("electronic_kmesh","nuclear_q")}
    q.update(schema=G.TASK,kpoint=[0.,0.,0.])
    return G.normalize(q)


def _mx(x):return float(abs(x).max())


class Engine(G.Engine):
    def __init__(self,t):
        super().__init__(_base(t))
        self.kdim=t["electronic_kmesh"]
        self.axis=self.kdim.index(2)
        self.nominal=self.np.zeros((2,3));self.nominal[1,self.axis]=-.5
        self.nao=None

    def select(self,x,mesh,native):
        np=self.np
        p=(np.asarray(x)@self.Ainv)%1
        a=self.A.copy();m=np.asarray(mesh,dtype=int).copy();species=self.s
        if not native:
            coords=np.concatenate((p@a,p@a+a[self.axis]))
            species=self.s+self.s
            a[self.axis]*=2.;m[self.axis]*=2
        else:coords=p@a
        g=self.gto.Cell()
        g.unit="bohr";g.a=a;g.atom=[(s,r.tolist()) for s,r in zip(species,coords)];g.dimension=3
        g.charge=g.spin=0;g.symmetry=g.cart=False;g.basis=self.B;g.pseudo=self.P;g.mesh=m
        g.exp_to_discard=None;g.precision=1e-8;g.max_memory=220;g.verbose=0;g.build()
        e=self.ne*(1 if native else 2)
        no=g.nao_nr()
        ck(g.nelectron==e and no%(1 if native else 2)==0 and e//2<no<=48 and np.prod(mesh)*no<=2_000_000,
           "bounded paired unfolded/folded actual AO model required","E_USAGE")
        K=g.make_kpts(self.kdim if native else [1,1,1],wrap_around=True,with_gamma_point=True,
                    space_group_symmetry=False,time_reversal_symmetry=False)
        actual=g.get_scaled_kpts(K)
        ck(type(K) is np.ndarray and actual.shape==(2 if native else 1,3) and
           _mx(actual-(self.nominal if native else np.zeros((1,3))))<1e-12,"incorrect actual k sampling or zone folding","E_COMPUTE")
        return g,p,K

    def point(self,x,mesh,native,ref=None):
        np=self.np
        g,f,K=self.select(x,mesh,native)
        Nk=len(K);no=g.nao_nr();E0=self.ne*(1 if native else 2)
        k=self.dft.KRKS(g,kpts=K,xc="PBE",exxdiv=None) if native else self.dft.RKS(g,kpt=K[0],xc="PBE",exxdiv=None)
        ck(type(k) is (self.dft.krks.KRKS if native else self.dft.rks.RKS),
           "unexpected reduced or smearing engine for folding test","E_COMPUTE")
        k.with_df=self.df.FFTDF(g,kpts=K);k.with_df.mesh=g.mesh.copy()
        k.grids=self.grids(g);k.grids.mesh=g.mesh.copy();k.small_rho_cutoff=0.;k.nlc=""
        k.chkfile=None;k.conv_tol=5.e-14;k.conv_tol_grad=3.e-9;k.max_cycle=130
        k.init_guess="minao" if native else "1e"
        refx=None;guess=None
        if ref is not None:
            old,occ=ref
            S0=g.pbc_intor("int1e_ovlp",kpts=K)
            refx=self.gto.intor_cross("int1e_ovlp",old,g,kpts=K)
            pieces=[]
            for S,q,ob in zip(S0,refx,occ):
                z=np.linalg.solve(S,q.T.conjugate()@ob)
                z0=z.T.conjugate()@S@z
                w,J=np.linalg.eigh(z0);ck(w.min()>.95,"tracked occupied subspace transport lost rank")
                U=z@(J/np.sqrt(w))@J.T.conjugate()
                pieces.append(2*U@U.T.conjugate())
            guess=np.asarray(pieces) if native else pieces[0].real
        E=float(k.kernel(dm0=guess))
        if not native:E*=.5
        ck(k.converged and math.isfinite(E) and all(np.array_equal(z,g.mesh) for z in (k.with_df.mesh,k.grids.mesh)),
           "periodic paired PBE did not converge on the exact declared grid")
        e=np.asarray(k.mo_energy).reshape(Nk,no);occup=np.asarray(k.mo_occ).reshape(Nk,no)
        ck(np.isfinite(e).all() and np.isin(occup,[0,2]).all() and (occup.sum(axis=1)==E0).all(),
           "incomplete equal integer occupations on all sampled sectors")
        ob=occup==2
        M=np.asarray(k.mo_coeff).reshape(Nk,no,no)
        O=np.stack([m[:,occupy] for m,occupy in zip(M,ob)])
        ck(np.isfinite(M).all() and _mx(M[0].imag)<1e-9,"nonreal Gamma or nonfinite Bloch orbitals")
        D=np.asarray(k.make_rdm1()).reshape(Nk,no,no);S=np.asarray(k.get_ovlp()).reshape(Nk,no,no)
        ck(max(_mx(Q-Q.swapaxes(-1,-2).conjugate()) for Q in (D,S))<1e-8 and
           min(float(np.linalg.eigvalsh(ss).min()) for ss in S)>1e-8,"non-Hermitian/rank-losing Bloch density/overlap")
        trace=[float(np.trace(d@s).real) for d,s in zip(D,S)]
        ck(max(abs(q-E0) for q in trace)<G.LIMITS["electron_trace"],"per-sector charge failed")
        rho=k.get_rho(dm=D if native else D[0]);quad=float(np.dot(rho,k.grids.weights).real)
        gap=float(np.min(e[~ob])-np.max(e[ob]))
        res=float(np.linalg.norm(k.get_grad(k.mo_coeff,k.mo_occ)))
        over=[1. for _ in K] if ref is None else [float(np.linalg.svd(u.T.conjugate()@q@v,compute_uv=False).min())
                                                for u,q,v in zip(ref[1],refx,O)]
        fold_factor=1 if native else 2
        state=dict(positions_fractional=f.tolist(),E_Ha=E,gap_Ha=gap,orbital_residual=res,
            occupied_overlap=min(over),fft_xc_electrons=quad/fold_factor,
            ao_electrons=sum(trace)/(Nk*fold_factor),nao=no//fold_factor)
        proof=dict(engine="primitive-native-KRKS" if native else "doubled-supercell-Gamma-RKS",
             actual_mesh=g.mesh.tolist(),actual_cell_bohr=g.a.tolist(),actual_atom_xyz_bohr=g.atom_coords().tolist(),
             actual_scaled_k=g.get_scaled_kpts(K).tolist(),actual_uniform_weights=[1/Nk]*Nk,
             total_atom_count=g.natm,actual_nao=no,total_cell_E_Ha=E*fold_factor,raw_k_electron_traces=trace,
             signed_sector_occupied_overlap=over,actual_orbital_occupations=occup.tolist(),actual_orbital_eigenvalues_Ha=e.tolist())
        try:G._record_quality(state,self.ne)
        except PBCError as ex:raise PBCError(ex.code,f"{ex}; residual={res:.12g}, overlap={min(over):.12g}, gap={gap:.12g}") from None
        if native:
            gd=k.nuc_grad_method()
            ck(type(gd) is self.grad and gd.grid_response is False and gd.grids is None,
               "stock unreduced KRKS analytic fixed-uniform-grid force not present","E_ENGINE_MISSING")
            g0=np.asarray(gd.kernel())
            ck(g0.shape==(2,3) and not np.iscomplexobj(g0) and np.isfinite(g0).all(),"invalid analytic Bloch force")
            state["gradient_Ha_per_bohr"]=g0.ravel().tolist()
        else:
            J=np.eye(no//2);P=np.r_[np.arange(no//2,no),np.arange(no//2)]
            F=np.asarray(k.get_fock())
            pvals=[];ne=[]
            for sgn in (1.,-1.):
                B=np.vstack((J,sgn*J))/np.sqrt(2)
                sp=B.T@S[0]@B; fp=B.T@F@B
                vals,W=np.linalg.eigh(sp);ck(vals.min()>1.e-8,"folded parity overlap lost rank")
                w=W/np.sqrt(vals)
                pvals.append(np.linalg.eigvalsh(w.T@fp@w).tolist())
                ne.append(float(np.trace(B.T@D[0]@S[0]@B).real))
            proof.update(translation_permutation=P.tolist(),folded_sector_eigenvalues_Ha=pvals,folded_sector_electrons=ne,
                folded_density_copy_symmetry=_mx(D[0]-D[0][np.ix_(P,P)]),
                folded_fock_copy_symmetry=_mx(F-F[np.ix_(P,P)]),
                folded_overlap_copy_symmetry=_mx(S[0]-S[0][np.ix_(P,P)]))
            _fold_checks(proof,self.ne)
        return state,proof,(g,O)


def _fold_checks(p,ne):
    for k in ("density","fock","overlap"):
        v=p["folded_"+k+"_copy_symmetry"]
        ck(type(v) in (int,float) and 0<=v<=FOLD[k+"_copy_symmetry"],"doubled control lost primitive translational "+k)
    w=p["folded_sector_electrons"]
    ck(C._numbers(w,2) and max(abs(v-ne) for v in w)<FOLD["folded_parity_electrons"],"doubled scalar control lost equal parity occupations")


def _validate_proof(t,raw,trace):
    import numpy as np
    N=t["electronic_kmesh"].index(2)
    A=np.asarray(t["cell_vectors_angstrom"])/G.BOHR
    ne=sum(C.CORE[r["symbol"]] for r in t["atoms"])
    actual_pair=np.zeros((2,3));actual_pair[1,N]=-.5
    *_,order=G.spec(t)
    model_keys={"engine","actual_mesh","actual_cell_bohr","actual_atom_xyz_bohr","actual_scaled_k","actual_uniform_weights","total_atom_count",
                "actual_nao","total_cell_E_Ha","raw_k_electron_traces","signed_sector_occupied_overlap","actual_orbital_occupations","actual_orbital_eigenvalues_Ha"}
    fold_keys={"translation_permutation","folded_sector_eigenvalues_Ha","folded_sector_electrons",
               "folded_density_copy_symmetry","folded_fock_copy_symmetry","folded_overlap_copy_symmetry"}
    ck(type(trace) is dict and set(trace)=={w[0] for w in order},"incomplete actual Bloch and doubly repeated receipts","E_COMPUTE")
    for n,_,mesh,native,_ in order:
        q=raw[n];r=trace[n]
        ck(type(r) is dict and set(r)==(model_keys if native else model_keys|fold_keys),
           "unexpected signed-point k/folding receipt fields: "+n,"E_COMPUTE")
        a=A.copy();m=list(mesh);npos=np.asarray(q["positions_fractional"])@A
        k=actual_pair if native else np.zeros((1,3));count=len(k);fac=1 if native else 2
        if not native:
            a[N]*=2
            m[N]*=2
            npos=np.concatenate((npos,npos+A[N]))
        nbas=q["nao"]*fac
        def matrix(x,ref):
            x=np.asarray(x)
            return x.shape==ref.shape and np.isfinite(x).all() and _mx(x-ref)<3e-11
        ck(r["engine"]==("primitive-native-KRKS" if native else "doubled-supercell-Gamma-RKS") and
           r["actual_mesh"]==m and r["actual_uniform_weights"]==[1/count]*count and
           r["total_atom_count"]==2*fac and r["actual_nao"]==nbas and
           matrix(r["actual_cell_bohr"],a) and matrix(r["actual_atom_xyz_bohr"],npos) and matrix(r["actual_scaled_k"],k) and
           type(r["total_cell_E_Ha"]) in (int,float) and abs(r["total_cell_E_Ha"]/fac-q["E_Ha"])<1e-13,
           "actual cell/mesh/position/explicit k/energy normalization mismatch: "+n,"E_COMPUTE")
        o=np.asarray(r["actual_orbital_occupations"]);e=np.asarray(r["actual_orbital_eigenvalues_Ha"])
        ck(e.shape==o.shape==(count,nbas) and np.isfinite(e).all() and np.isin(o,[0,2]).all()
           and (o.sum(axis=1)==ne*fac).all(),"incorrect signed point actual band occupations: "+n,"E_COMPUTE")
        gap=float(e[o==0].min()-e[o==2].max())
        ck(abs(gap-q["gap_Ha"])<1e-13 and C._numbers(r["raw_k_electron_traces"],count)
           and max(abs(v-ne*fac) for v in r["raw_k_electron_traces"])<G.LIMITS["electron_trace"]
           and C._numbers(r["signed_sector_occupied_overlap"],count) and
           all(G.LIMITS["occupied_overlap"]<=v<=1+1e-8 for v in r["signed_sector_occupied_overlap"])
           and abs(min(r["signed_sector_occupied_overlap"])-q["occupied_overlap"])<1e-14,
           "incorrect global sampled gap, signed tracked branch or k occupancy: "+n,"E_COMPUTE")
        if not native:
            _fold_checks(r,ne)
            p=np.asarray(r["folded_sector_eigenvalues_Ha"])
            ck(r["translation_permutation"]==list(range(nbas//2,nbas))+list(range(nbas//2)) and
               p.shape==(2,nbas//2) and np.isfinite(p).all() and
               _mx(np.sort(p.ravel())-np.sort(e.ravel()))<2e-7,
               "doubled Gamma control not resolved into two translation sectors: "+n,"E_COMPUTE")
    match={}
    for i,j in (("native0","scalar0"),("native_shift","scalar_shift")):
        a=np.asarray(trace[i]["actual_orbital_eigenvalues_Ha"])
        b=np.asarray(trace[j]["folded_sector_eigenvalues_Ha"])
        d=_mx(np.sort(a,axis=-1)-np.sort(b,axis=-1))
        ck(d<=FOLD["matching_folded_bands_Ha"],"primitive/folded control disagree in resolved even or odd Bloch bands")
        match[i]=d
    return match


def derive(t,r):
    import numpy as np
    ck(type(r) is dict and set(r)=={"version","task_sha256","points","tables","kfold_proofs"} and
       r["version"]==C.PYSCF_VERSION and r["task_sha256"]==C._digest(t),"incompatible nuclear Gamma k-mesh result","E_COMPUTE")
    b=_base(t)
    g=G.derive(b,dict(version=r["version"],task_sha256=C._digest(b),points=r["points"],tables=r["tables"]))
    match=_validate_proof(t,r["points"],r["kfold_proofs"])
    P=r["points"]
    # Match the first derivative too, not just even two-point energy differences.
    _,_,V,_,_,_,_=G.spec(t)
    gg=np.asarray(P["native0"]["gradient_Ha_per_bohr"])
    fdelta=max(abs((P[f"e{i}p"]["E_Ha"]-P[f"e{i}m"]["E_Ha"])/(2*G.SE)-float(V[:,i]@gg)) for i in range(3))
    ck(fdelta<FOLD["signed_scalar_first_force_Ha_per_bohr"],"native forces disagree with signed folded direct-energy first slopes")
    g.update(schema=RESULT,model=MODEL,task=t,signed_backend_receipt=r)
    g["controls"].update(max_periodic_sector_fold_difference_Ha=max(match.values()),
           signed_scalar_first_force_Ha_per_bohr=fdelta)
    g["limits"].update(FOLD)
    g["folded_scalar_optical_block_Ha_per_bohr2"]=g.pop("scalar_RKS_optical_block_Ha_per_bohr2")
    g["explicit_fold_checks"]={"actual_unreduced_primitive_weights":[.5,.5],"primitive_to_supercell_energy_factor":.5,
        "doubled_real_space_lattice_row_0_based":t["electronic_kmesh"].index(2),
        "even_and_odd_sector_center_band_difference_Ha":match,
        "stock_scalar_route":"doubled real-space repeat, only electronic Gamma, independently converged RKS",
        "scalar_first_derivative_scales":"two repeated copies move together; use half the supercell total energy for primitive units"}
    g["scope"].update(electronic_point="explicit two points in one declared reciprocal lattice direction; no symmetry reduction",
      nuclear_q="Gamma of the supplied physical two-atom repeat, not the folded scalar reference supercell",
      limits="finite sampled k mesh and numerical quadratures; no all-k convergence, pressure relaxation, dispersion, bandgap prediction, or full mechanical stability")
    return g


def solve(t):
    import numpy as np
    t=normalize(t);e=Engine(t)
    *_,plan=G.spec(t)
    P={};M={};roots={}
    for n,x,mesh,native,seed in plan:
        if seed=="shifted_native0":
            roots[seed]=(e.select(x,mesh,True)[0],roots["native0"][1])
        try:p,q,o=e.point(x,mesh,native,roots[seed] if seed else None)
        except PBCError as ex:raise PBCError(ex.code,f"{n}: {ex}") from None
        P[n]=p;M[n]=q
        if n in ("native0","scalar0","refined0","scalar_shift"):roots[n]=o
        if n in ("native0","native_shift"):
            z=float(np.max(abs(np.asarray(p["gradient_Ha_per_bohr"]))))
            ck(z<=G.LIMITS["stationarity"],f"{n} is not stationary for this actual electronic mesh; maximum force {z:.12g} Ha/bohr")
    return dict(points=P,tables=e.tables,kfold_proofs=M,version=C.PYSCF_VERSION,task_sha256=C._digest(t))


def _worker(inp,out):
    try:r=dict(ok=True,data=solve(C._read_json(inp)))
    except PBCError as e:r=dict(ok=False,error=dict(code=e.code,message=str(e)[:450]))
    except ImportError:r=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="pinned stock k-sampled KRKS/PBC derivative is unavailable"))
    except (ValueError,RuntimeError,OSError,ArithmeticError,TypeError,IndexError,AttributeError,MemoryError) as e:
        r=dict(ok=False,error=dict(code="E_COMPUTE",message=f"periodic k-sampled derivative backend failed ({type(e).__name__})"))
    with Path(out).open("xb") as f:f.write(C._canonical(r))
    return 0 if r["ok"] else 1


def run(task,*,pyscf_python=None,timeout=1050):
    from .standalone_backend import pyscf_executable
    ck(sys.platform.startswith("linux") and type(timeout) in (int,float) and 1<=timeout<=1800,
       "k-mesh nuclear Gamma modes require Linux CPU and 1–1800 s timeout","E_USAGE")
    try:t=normalize(C._read_json(task) if isinstance(task,(str,os.PathLike)) else task)
    except (OSError,ValueError,TypeError) as e:
        if isinstance(e,PBCError):raise
        raise PBCError("E_INPUT","invalid bounded electronic-k sampled nuclear Gamma task") from None
    try:py=pyscf_executable(pyscf_python)
    except (ValueError,OSError,TypeError):raise PBCError("E_ENGINE_MISSING","cannot use selected pinned periodic CPU backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-kmesh-phonons-") as d:
        P=Path(d);a=P/"input.json";b=P/"output.json";c=P/"pyscf_config.py"
        a.write_bytes(C._canonical(t));c.write_text("# pinned PySCF\n",encoding="ascii")
        ev=dict(PATH=os.environ.get("PATH",os.defpath),HOME=d,TMPDIR=d,PYSCF_TMPDIR=d,PYSCF_CONFIG_FILE=str(c),
                OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:z=subprocess.run([py,"-IB",str(Path(__file__).resolve()),"_worker",str(a),str(b)],cwd=d,env=ev,capture_output=True,timeout=timeout)
        except (ValueError,OSError):raise PBCError("E_ENGINE_MISSING","cannot launch pinned periodic CPU backend") from None
        except subprocess.TimeoutExpired:raise PBCError("E_TIMEOUT","k-sampled nuclear Gamma derivative backend timed out") from None
        ck(b.exists() and b.stat().st_size<=C.MAX_BYTES,"missing/oversized k-sampled derivative result","E_COMPUTE")
        try:r=C._read_json(b)
        except (OSError,ValueError):raise PBCError("E_COMPUTE","invalid actual k/folded-scalar receipt") from None
        ck(type(r) is dict and set(r) in ({"ok","data"},{"ok","error"}),"invalid k-sampled derivative envelope","E_COMPUTE")
        if r.get("ok") is True and z.returncode==0:
            try:return derive(t,r["data"])
            except PBCError:raise
            except (ValueError,RuntimeError,ArithmeticError,TypeError,IndexError,KeyError):raise PBCError("E_COMPUTE","malformed verified k/folding payload") from None
        e=r.get("error")
        ck(r.get("ok") is False and z.returncode!=0 and type(e) is dict and e.get("code") in
           ("E_INPUT","E_USAGE","E_NOCONV","E_COMPUTE","E_ENGINE_MISSING") and type(e.get("message")) is str,
           "invalid k-sampled derivative backend error","E_COMPUTE")
        raise PBCError(e["code"],e["message"])


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="_worker":sys.exit(2)
    sys.exit(_worker(sys.argv[2],sys.argv[3]))
