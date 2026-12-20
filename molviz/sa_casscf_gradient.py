"""Bounded two-lowest-singlet analytic nuclear gradient of the weighted SA objective."""
from __future__ import annotations
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import casscf_gradient as C, sa_casscf as S
else:
    from . import casscf_gradient as C, sa_casscf as S

INPUT="molviz.sa-casscf-analytic-gradient/1"
RESULT="molviz.sa-casscf-analytic-gradient-result/1"
Error=C.Error
GAP=1e-4
NORM=2e-7


def normalize(t):
    C._need(type(t) is dict and t.get("schema")==INPUT and t.get("method")=="SA-CASSCF" and
            "state_weights" in t,
            "SA-CASSCF gradient requires its own explicit weighted-objective schema","E_USAGE")
    a=dict(t,method="CASSCF",schema=C.INPUT)
    w=a.pop("state_weights")
    a=C.normalize(a)  # exact gas RHF AO/geometry scope, 2e and 2–3 active orbitals
    C._need(type(w) is list and len(w)==2 and all(C._num(v) and .05<=v<=.95 for v in w)
            and w[0]>=w[1] and abs(math.fsum(w)-1)<=1e-12,
            "specify two positive non-increasing fixed weights, summing to one","E_USAGE")
    return dict(a,schema=INPUT,method="SA-CASSCF",state_weights=list(map(float,w)))


def _opts(t):
    return dict(C._opts(t),casscf_state_weights=t["state_weights"])


def _weighted_surface(h,g,nuc,c,k,w):
    """Lowest two isolated singlet energies for fixed real orbitals."""
    import numpy as np
    a=slice(c,c+k)
    x=h[a,a].copy(); e=nuc
    for i in range(c):
        x+=2*g[a,a,i,i]-g[a,i,i,a]
        e+=2*h[i,i]
        for j in range(c): e+=2*g[i,i,j,j]-g[i,j,j,i]
    eye=np.eye(k)
    H=(np.einsum("pr,qs->pqrs",x,eye)+np.einsum("pr,qs->pqrs",eye,x)
       +g[a,a,a,a].transpose(0,2,1,3)).reshape(k*k,k*k)
    T=C._singlet_basis(k)
    spectrum=np.linalg.eigvalsh(T.T@H@T)+e
    sep=float(min(np.diff(spectrum[:3])))
    C._need(np.isfinite(spectrum).all() and sep>=GAP,
            "two reported singlets are not isolated from each other and the first excluded singlet","E_NOCONV")
    return float(w@spectrum[:2]),spectrum[:3].tolist(),sep


def _weighted_hessian(mol,M,c,k,p,w):
    import numpy as np
    from scipy.linalg import expm
    from pyscf import ao2mo
    n=len(M); d=len(p)
    y=M.T@(mol.intor_symmetric("int1e_kin")+mol.intor_symmetric("int1e_nuc"))@M
    z=np.asarray(ao2mo.kernel(mol,M,compact=False)).reshape((n,)*4)
    nuc=mol.energy_nuc(); w=np.asarray(w)
    energy,roots,gap=_weighted_surface(y,z,nuc,c,k,w)
    gaps=[gap]
    l,r=zip(*p) if p else ([],[])
    def f(x):
        A=np.zeros((n,n));A[l,r]=x;A[r,l]=-x
        U=expm(A)[:,:c+k]
        g=np.einsum("pqrs,pi,qj,rk,sl->ijkl",z,U,U,U,U,optimize=True)
        h=U.T@y@U
        E,_,b=_weighted_surface(h,g,nuc,c,k,w)
        gaps.append(b)
        return E
    hs=[]; gs=[]
    for s in C.HESS_STEPS:
        h=np.zeros((d,d));g=np.zeros(d); q=s*np.eye(d)
        for i in range(d):
            aa,bb=f(q[i]),f(-q[i])
            h[i,i]=(aa+bb-2*energy)/s**2; g[i]=(aa-bb)/(2*s)
            for j in range(i):
                a,b=q[i],q[j]
                h[i,j]=h[j,i]=(f(a+b)+f(-a-b)-f(a-b)-f(-a+b))/(4*s*s)
        hs.append(h.tolist()); gs.append(g.tolist())
    return dict(pairs=[list(z) for z in p],steps_rad=list(C.HESS_STEPS),n_scalar=len(gaps),
                weighted_center_energy_hartree=energy,lowest_three_singlet_energies_hartree=roots,
                smallest_singlet_probe_gap_hartree=min(gaps),hessian=hs,gradient=gs)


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
            native["native_weighted_result"] is True and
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
    for z in (2,4):
        R=C._array(native[f"root_active_rdm{z//2}"],(2,)+(k,)*z)
        V=C._array(native[f"native_weighted_active_rdm{z//2}"],(k,)*z)
        C._need(np.max(abs(np.einsum("i,i...->...",w,R)-V))<=1e-10,
                "native derivative active density does not use its two declared weights")
        if z==2:
            C._need(np.max(abs(R-R.transpose(0,2,1)))<=1e-9 and
                    np.max(abs(np.trace(R,axis1=1,axis2=2)-2))<=1e-8,
                    "incorrect spin-summed root density trace")
    a=C._array(native["weighted_gradient_hartree_per_bohr"],(m,3))
    net=a.sum(axis=0); torque=np.cross(r-r.mean(axis=0),a).sum(axis=0)
    C._need(np.max(abs(net))<=2e-7 and np.max(abs(torque))<=2e-7,
            "analytic weighted SA Cartesian gradient fails raw rigid-motion closure")
    return dict(weighted_objective_hartree=e,method="SA-CASSCF",state_weights=w.tolist(),
                two_singlet_energies_hartree=D[:2].tolist(),weighted_gradient_hartree_per_bohr=a.tolist(),
                weighted_force_hartree_per_bohr=(-a).tolist(),active_overlap_min=align,inactive_overlap_min=closed,
                relaxation_vs_fixed_common_rhf_orbitals_hartree=float(e-e0),orbital_rotation_count=d,
                orbital_curvature_minima_hartree_per_radian_squared=lo,orbital_hessian_step_difference=delta,
                weighted_analytic_nuclear_gradient=True,individual_state_derivatives=False,
                nuclear_hessian_or_optimization=False,pulay_included=True,
                gradient_sum_hartree_per_bohr=net.tolist(),centroid_torque_hartree=torque.tolist())


def verify(t,r):
    C._need(type(r) is dict and set(r)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"}
            and r["ok"] is True and r["schema"]==RESULT and r["request"]==t and r["request_sha256"]==C._digest(t)
            and r["pyscf_version"]==C.PYSCF_VERSION,
            "weighted SA result does not bind its exact task or PySCF release")
    C._need(C._equivalent(_summary(t,r["native"]),r["summary"]),
            "weighted SA summary conflicts with native state/objective/gradient evidence")
    return r


def _compute(t):
    import numpy as np
    import pyscf
    from pyscf import gto
    from pyscf.grad.casscf import Gradients
    C._need(pyscf.__version__==C.PYSCF_VERSION,"SA-CASSCF gradient requires PySCF "+C.PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    ne,n,c,k,p=C._dims(t)
    mol=gto.M(atom=[(a["symbol"],x) for a,x in zip(t["atoms"],C._center(t))],
              unit="Bohr",basis=t["basis"],charge=0,spin=0,cart=False,symmetry=False,
              verbose=0,max_memory=600,parse_arg=False)
    C._need(mol.nelectron==ne and mol.nao_nr()==n and not mol.ecp and not mol.cart,"actual SA AO model differs")
    ref,_,mf,mc,Y,M,ci,d1,d2,D1,D2,align,delta=S.solve(mol,_opts(t),gradient_state=True)
    w=t["state_weights"]
    fixed=_weighted_hessian(mol,np.asarray(Y),c,k,[],w)["weighted_center_energy_hartree"]
    H=_weighted_hessian(mol,M,c,k,p,w)
    actual=np.asarray(mc.fcisolver.weights)
    D1n,D2n=mc.fcisolver.make_rdm12(ci,k,(1,1))
    C._need(np.array_equal(w,actual) and np.max(abs(D1-D1n))<=1e-10 and np.max(abs(D2-D2n))<=1e-10,
            "actual native weighted reduced-density matrices differ")
    # The released quantity is only the stationary weighted functional, not
    # a state's Lagrangian response. The stock SA state=None branch delegates
    # to this variational kernel, whose RDM callback is the exact weighted one
    # just checked above. Its root-specific wrapper rejects unequal weights
    # regardless of state; we never invoke that root-specific infrastructure.
    grad=Gradients(mc)
    C._need(grad.base is mc and grad.__class__.__module__=="pyscf.grad.casscf",
            "expected direct variational analytic weighted-objective kernel")
    d=np.asarray(grad.kernel(mo_coeff=M,ci=ci))
    C._need(np.isrealobj(d) and np.isfinite(d).all(),"invalid native weighted SA analytic derivative")
    raw=dict(sa_reference=ref,native_weighted_result=True,xyz_bohr=mol.atom_coords().tolist(),
             ao_overlap=np.asarray(mf.get_ovlp()).tolist(),rhf_canonical_coefficients=np.asarray(mf.mo_coeff).tolist(),
             initial_partitioned_coefficients=np.asarray(Y).tolist(),optimized_coefficients=M.tolist(),
             curvature=H,fixed_rhf_weighted_casci_energy_hartree=fixed,
             ci_rediagonalization_min_overlap=align,ci_rediagonalization_max_shift_hartree=delta,
             root_active_rdm1=np.asarray(d1).tolist(),root_active_rdm2=np.asarray(d2).tolist(),
             native_weighted_active_rdm1=D1n.tolist(),native_weighted_active_rdm2=D2n.tolist(),
             weighted_gradient_hartree_per_bohr=d.tolist())
    return dict(ok=True,schema=RESULT,request=t,request_sha256=C._digest(t),pyscf_version=C.PYSCF_VERSION,
                native=raw,summary=_summary(t,raw))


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
            "SA-CASSCF gradient supports Linux/Windows CPU and 1–300 seconds","E_USAGE")
    try: t=normalize(C._read(task) if isinstance(task,(str,os.PathLike)) else task)
    except Error: raise
    except (OSError,ValueError,TypeError,RecursionError) as e: raise Error("E_INPUT",str(e)) from e
    py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-sa-casscf-gradient-") as d:
        i,o,c=(Path(d)/f for f in ("task.json","result.json","config.py"))
        i.write_bytes(C._canonical(t));c.write_text("# Stock PySCF settings.\n",encoding="utf-8")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(c),PYSCF_TMPDIR=d,TMPDIR=d)
        try:
            stat=subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(o)],
                                cwd=d,env=env,capture_output=True,check=False,timeout=timeout)
        except subprocess.TimeoutExpired as e: raise Error("E_TIMEOUT","weighted SA gradient worker timed out") from e
        except OSError as e: raise Error("E_ENGINE_MISSING","could not execute PySCF backend") from e
        try:
            a=C._read(o)
            C._need(type(a) is dict and type(a.get("ok")) is bool and a["ok"] is (stat.returncode==0),
                    "invalid weighted SA worker status")
            if a["ok"]: return verify(t,a)
            b=a["error"]
            C._need(type(b) is dict and set(b)=={"code","message"} and type(b["message"]) is str and
                    b["code"] in {"E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"},"invalid worker failure receipt")
            raise Error(b["code"],b["message"])
        except Error: raise
        except (OSError,TypeError,ValueError,KeyError,RecursionError) as e:
            raise Error("E_COMPUTE","invalid weighted SA receipt: "+str(e)) from e


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal SA-CASSCF gradient worker request required")
    raise SystemExit(_worker(*sys.argv[2:]))
