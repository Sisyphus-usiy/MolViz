"""Separate length-gauge electric transition between two real shared-orbital CAS singlets."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import casscf_gradient as C, sa_casscf_gradient as G, sa_casscf as S
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import casscf_gradient as C, sa_casscf_gradient as G, sa_casscf as S

INPUT="molviz.sa-casscf-electric-transition/1"
RESULT="molviz.sa-casscf-electric-transition-result/1"
Error=C.Error
GAP=G.GAP
NORM=G.NORM
SHIFT=(.37,-.51,.29)


def normalize(t):
    C._need(type(t) is dict and t.get("schema")==INPUT,"requires explicit length-gauge SA-CASSCF transition schema","E_USAGE")
    return dict(G.normalize(dict(t,schema=G.INPUT)),schema=INPUT)


def _phase(A):
    import numpy as np
    return A if A.ravel()[int(np.argmax(np.abs(A)))]>=0 else -A


def _opts(t):
    return G._opts(t)


def _summary(t,native):
    import numpy as np
    ne,n,c,k,p=C._dims(t); d=len(p); m=len(t["atoms"]); w=np.asarray(t["state_weights"])
    q=native["sa_reference"]; e=q["weighted_objective_hartree"]
    C._need(C._num(e),"missing weighted SA objective")
    ground=C._old_receipt(n,e,t["basis"]);ground["method"]="SA-CASSCF"
    try:
        S.verify(q,_opts(t),ground)
    except (TypeError,ValueError,KeyError) as ex:
        raise Error("E_COMPUTE","invalid state-average reference: "+str(ex)) from ex
    C._need(q["total_electrons"]==ne and q["weighted_orbital_gradient_norm"]<=NORM and
            C._num(native["ci_rediagonalization_min_overlap"]) and
            .9999<=native["ci_rediagonalization_min_overlap"]<=1+1e-9 and
            C._num(native["ci_rediagonalization_max_shift_hartree"]) and
            0<=native["ci_rediagonalization_max_shift_hartree"]<=1e-9,
            "weighted SA branch is not resolved and stationary","E_NOCONV")
    r=C._array(native["xyz_bohr"],(m,3));O=C._array(native["ao_overlap"],(n,n))
    R=C._array(native["rhf_canonical_coefficients"],(n,n))
    Y=C._array(native["initial_partitioned_coefficients"],(n,n))
    M=C._array(native["optimized_coefficients"],(n,n))
    ids=[j-1 for j in t["active_rhf_orbitals"]]
    rest=[j for j in range(n) if j not in ids]
    C._need(np.max(abs(r-C._center(t)))<=1e-12 and np.max(abs(O-O.T))<1e-10
            and min(np.linalg.eigvalsh(O))>1e-8
            and all(np.max(abs(V.T@O@V-np.eye(n)))<1e-8 for V in (R,Y,M))
            and np.max(abs(Y-R[:,rest[:c]+ids+rest[c:]]))<1e-10,
            "wrong geometry, orbital metric, or requested active-space assignment")
    align=float(C._min_overlap(Y[:,c:c+k],O,M[:,c:c+k]))
    closed=float(C._min_overlap(Y[:,:c],O,M[:,:c]))
    C._need(min(align,closed)>=C.MIN_OVERLAP,"averaged orbitals changed the declared active/core character","E_NOCONV")
    F=native["curvature"]
    D=C._array(F["lowest_three_singlet_energies_hartree"],(3,))
    C._need(F["pairs"]==[list(z) for z in p] and F["steps_rad"]==list(C.HESS_STEPS) and
            type(F["n_scalar"]) is int and F["n_scalar"]==1+4*d*d and
            C._num(F["smallest_singlet_probe_gap_hartree"]) and
            GAP<=F["smallest_singlet_probe_gap_hartree"]<=min(np.diff(D)) and
            np.max(abs(D[:2]-[a["energy_hartree"] for a in q["roots"]]))<1e-9 and
            C._num(F["weighted_center_energy_hartree"]) and abs(w@D[:2]-e)<1e-9 and
            abs(F["weighted_center_energy_hartree"]-e)<1e-9,
            "weighted singlet energies, gap, or angular-stencil provenance failed","E_NOCONV")
    e0=native["fixed_rhf_weighted_casci_energy_hartree"]
    C._need(C._num(e0) and e<=e0+1e-9,"weighted optimized energy above its unrelaxed reference","E_NOCONV")
    h0,h1=C._array(F["hessian"],(2,d,d));g0,g1=C._array(F["gradient"],(2,d))
    if d:
        delta=float(np.linalg.norm(h0-h1,ord=2))
        lo=[float(np.linalg.eigvalsh(a)[0]) for a in (h0,h1)]
        C._need(max(np.max(abs(a-a.T)) for a in (h0,h1))<1e-10 and
                max(np.linalg.norm(a) for a in (g0,g1))<=5e-6 and
                min(lo)>=max(2e-5,2*delta),
                "averaged CI-relaxed electronic curvature unstable or unresolved: "+str(lo),"E_NOCONV")
    else:
        delta=lo=None
    A,B=C._array(native["phase_convention_ci"],(2,k,k))
    V=np.stack((A.ravel(),B.ravel()))
    C._need(np.max(abs(V@V.T-np.eye(2)))<1e-10 and
            all(np.max(abs(U-U.T))<1e-9 and np.array_equal(U,_phase(U)) for U in (A,B)),
            "ordered phase-labeled CIs are not orthonormal real singlets")
    H=C._array(native["active_hamiltonian"],(k*k,k*k))
    ec=native["core_energy_hartree"]
    C._need(C._num(ec) and np.max(abs(H-H.T))<1e-10 and
            np.max(abs(V@H-(D[:2]-ec)[:,None]*V))<1e-8,
            "reported CI vectors are not eigenstates of the actual common active Hamiltonian")
    T=C._singlet_basis(k)
    C._need(np.max(abs(np.linalg.eigvalsh(T.T@H@T)[:3]+ec-D))<1e-9,
            "active Hamiltonian ordering differs from the lowest three singlet energies")
    gam=C._array(native["directional_rdm_bra1_ket2"],(k,k))
    rev=C._array(native["directional_rdm_bra2_ket1"],(k,k))
    ov=float(np.vdot(A,B))
    # Opposite-spin determinant coefficients A[p,q] encode |p alpha;q beta>.
    # gamma[p,q] = <A|a_q^† a_p|B>; work in both directions and do not symmetrize.
    C._need(np.max(abs(gam-(B@A.T+B.T@A)))<1e-10 and
            np.max(abs(rev-gam.T))<1e-10 and abs(np.trace(gam)-2*ov)<1e-10,
            "directional transition 1-RDM not bound to both actual CI states")
    active=M[:,c:c+k]
    P=active@gam@active.T
    if c:
        P+=2*ov*M[:,:c]@M[:,:c].T
    Z=np.asarray([C.Z[a["symbol"]] for a in t["atoms"]])
    origins=C._array(native["dipole_origins_bohr"],(2,3))
    ops=C._array(native["ao_position_integrals"],(2,3,n,n))
    C._need(np.max(abs(origins[0]-r.mean(axis=0)))<1e-12 and
            np.max(abs(origins[1]-origins[0]-SHIFT))<1e-12 and
            np.max(abs(ops-ops.transpose(0,1,3,2)))<1e-10 and
            np.max(abs(ops[1]-ops[0]+np.asarray(SHIFT)[:,None,None]*O))<1e-9,
            "length-gauge AO position matrices failed origin-shift identity")
    el=-np.einsum("tapq,qp->ta",ops,P)
    nu=ov*np.einsum("n,tna->ta",Z,r[None,:,:]-origins[:,None,:])
    mu=el+nu
    dq=float(Z.sum()*ov-np.trace(P@O))
    delta=float(np.max(abs(mu[1]-mu[0])))
    C._need(abs(dq)<1e-10 and delta<1e-9 and np.max(abs(nu))<1e-9,
            "orthogonal-state transition failed net-charge or origin closure")
    gap=float(D[1]-D[0]); line=float(mu[0]@mu[0])
    return dict(bra_root=1,ket_root=2,root_energies_hartree=D[:2].tolist(),
                weighted_objective_hartree=e,excitation_energy_hartree=gap,
                electronic_dipole_e_bohr=el[0].tolist(),nuclear_dipole_e_bohr=nu[0].tolist(),
                total_transition_dipole_e_bohr=mu[0].tolist(),line_strength_e2_bohr2=line,
                length_gauge_isotropic_absorption_oscillator_strength=(2/3)*gap*line,
                dipole_norm_below_1e_8_e_bohr=bool(line<1e-16),
                phase_convention="largest absolute CI coefficient nonnegative for each local real root; vector sign not observable",
                origin_shift_error_e_bohr=delta,transition_charge_e=dq,ci_overlap=ov,
                active_overlap_min=align,inactive_overlap_min=closed,orbital_rotation_count=d,
                orbital_curvature_minima_hartree_per_radian_squared=lo,
                length_gauge_only=True,state_specific_force=False,spectrum=False)


def verify(t,r):
    C._need(type(r) is dict and set(r)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"}
            and r["ok"] is True and r["schema"]==RESULT and r["request"]==t and r["request_sha256"]==C._digest(t)
            and r["pyscf_version"]==C.PYSCF_VERSION,
            "length-gauge transition result does not bind its exact task or PySCF release")
    C._need(C._equivalent(_summary(t,r["native"]),r["summary"]),
            "length-gauge transition summary conflicts with native CI/dipole evidence")
    return r


def _compute(t):
    import numpy as np
    import pyscf
    from pyscf import gto
    from pyscf.fci import direct_spin1
    C._need(pyscf.__version__==C.PYSCF_VERSION,"requires exact PySCF "+C.PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    ne,n,c,k,p=C._dims(t)
    mol=gto.M(atom=[(a["symbol"],x) for a,x in zip(t["atoms"],C._center(t))],
              unit="Bohr",basis=t["basis"],charge=0,spin=0,cart=False,symmetry=False,
              verbose=0,max_memory=600,parse_arg=False)
    C._need(mol.nelectron==ne and mol.nao_nr()==n and not mol.ecp and not mol.cart,"unexpected all-electron AO model")
    ref,_,mf,mc,Y,M,ci,_,_,_,_,align,delta=S.solve(mol,_opts(t),gradient_state=True)
    A,B=(_phase(np.asarray(X)) for X in ci)
    h1,ec=mc.get_h1eff(M);h2=mc.get_h2eff(M)
    ids,H=direct_spin1.pspace(h1,h2,k,(1,1),np=k*k)
    C._need(np.array_equal(ids,np.arange(k*k)),"full determinant ordering unavailable")
    gam=direct_spin1.trans_rdm1(A,B,k,(1,1)); rev=direct_spin1.trans_rdm1(B,A,k,(1,1))
    w=t["state_weights"]
    fixed=G._weighted_hessian(mol,Y,c,k,[],w)["weighted_center_energy_hartree"]
    curv=G._weighted_hessian(mol,M,c,k,p,w)
    R=mol.atom_coords(); o=R.mean(axis=0)
    origins=[o,o+SHIFT]; ops=[]
    for x in origins:
        with mol.with_common_orig(x):
            ops.append(mol.intor_symmetric("int1e_r",comp=3).tolist())
    r=dict(sa_reference=ref,xyz_bohr=R.tolist(),ao_overlap=np.asarray(mf.get_ovlp()).tolist(),
        rhf_canonical_coefficients=np.asarray(mf.mo_coeff).tolist(),initial_partitioned_coefficients=Y.tolist(),
        optimized_coefficients=M.tolist(),ci_rediagonalization_min_overlap=align,ci_rediagonalization_max_shift_hartree=delta,
        curvature=curv,fixed_rhf_weighted_casci_energy_hartree=fixed,phase_convention_ci=[A.tolist(),B.tolist()],
        core_energy_hartree=float(ec),active_hamiltonian=H.tolist(),directional_rdm_bra1_ket2=gam.tolist(),
        directional_rdm_bra2_ket1=rev.tolist(),dipole_origins_bohr=[x.tolist() for x in origins],ao_position_integrals=ops)
    return dict(schema=RESULT,ok=True,pyscf_version=pyscf.__version__,request=t,request_sha256=C._digest(t),
                native=r,summary=_summary(t,r))


def _worker(i,o):
    try: a=_compute(normalize(C._read(i)))
    except Error as e: a=dict(ok=False,error=dict(code=e.code,message=str(e)[:650]))
    except ImportError: a=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="selected worker lacks PySCF/SciPy"))
    except ArithmeticError as e: a=dict(ok=False,error=dict(code="E_NOCONV",message=str(e)[:650]))
    except Exception as e: a=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:650]))
    Path(o).write_bytes(C._canonical(a))
    return int(not a["ok"])


def run(task,*,pyscf_python=None,timeout=180):
    C._need(sys.platform.startswith(("linux", "win")) and C._num(timeout) and 1<=timeout<=300,
            "SA-CASSCF electric transition supports Linux/Windows CPU and 1–300 seconds","E_USAGE")
    try: t=normalize(C._read(task) if isinstance(task,(str,os.PathLike)) else task)
    except Error: raise
    except (OSError,ValueError,TypeError,RecursionError) as e: raise Error("E_INPUT",str(e)) from e
    py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-sa-casscf-electric-transition-") as d:
        i,o,c=(Path(d)/f for f in ("task.json","result.json","config.py"))
        i.write_bytes(C._canonical(t));c.write_text("# Stock PySCF settings.\n",encoding="utf-8")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(c),PYSCF_TMPDIR=d,TMPDIR=d)
        try:
            stat=subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(o)],
                                cwd=d,env=env,capture_output=True,check=False,timeout=timeout)
        except subprocess.TimeoutExpired as e: raise Error("E_TIMEOUT","SA electric transition worker timed out") from e
        except OSError as e: raise Error("E_ENGINE_MISSING","could not execute PySCF backend") from e
        try:
            a=C._read(o)
            C._need(type(a) is dict and type(a.get("ok")) is bool and a["ok"] is (stat.returncode==0),
                    "invalid SA electric transition worker status")
            if a["ok"]: return verify(t,a)
            b=a["error"]
            C._need(type(b) is dict and set(b)=={"code","message"} and type(b["message"]) is str and
                    b["code"] in {"E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"},"invalid worker failure receipt")
            raise Error(b["code"],b["message"])
        except Error: raise
        except (OSError,TypeError,ValueError,KeyError,RecursionError) as e:
            raise Error("E_COMPUTE","invalid SA electric transition receipt: "+str(e)) from e


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal SA-CASSCF electric transition worker request required")
    raise SystemExit(_worker(*sys.argv[2:]))
