"""Bracketing one fixed-ray, tracked EOM-EE-CCSD bond-coordinate minimum.

The one-dimensional local result is not an unrestricted molecular minimum.
The existing vertical and numerical Cartesian derivative options are unchanged.
"""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import eom_cartesian as P
else:
    import importlib.util
    _s=importlib.util.spec_from_file_location("_molviz_eom_cartesian",Path(__file__).with_name("eom_cartesian.py"))
    P=importlib.util.module_from_spec(_s)
    _s.loader.exec_module(P)

INPUT="molviz.eom-ccsd-constrained-bond-relax/1"
RESULT="molviz.eom-ccsd-constrained-bond-relax-result/1"
FAMILY="EOM-EE-CCSD relaxed restricted laboratory-fixed bond ray"
MODEL=P.METHOD
Error=P.EOMCartesianError
MAX_BYTES=4*1024*1024
MAX_DELTA=.035     # Maximum separation from closest accepted electronic geometry, bohr
S=(.002,.001)      # Exact old Cartesian derivative's already-qualified signed steps
MIN_CURVATURE=.025
MAX_CURVATURE_DRIFT=.006
MAX_ROOT_PROJECT_DISAGREEMENT=8e-7
MAX_STATIONARITY=2e-6
MAX_PATH_STEP_DRIFT=1e-5
ADJACENT_GATES=(.995,.995,.985) # minimum occ/vir polar singular value, selected amplitude overlap
INITIAL_GATES=(.960,.960,.915)
EDGE_TOL=5e-4


def _norm(v):
    return math.sqrt(math.fsum(float(x)**2 for x in v))


def _need(c,msg,code="E_COMPUTE"):
    if not c:
        raise Error(code,msg)


def _read(path,cap=MAX_BYTES):
    with open(path,"rb") as f:
        raw=f.read(cap+1)
    if len(raw)>cap:
        raise ValueError("EOM bond relaxation JSON exceeds size bound")
    return json.loads(raw,object_pairs_hook=P._pairs)


def _derive_task_bare(t,at=None):
    return dict(schema=P.INPUT,method=MODEL,basis=t["basis"],charge=t["charge"],
                multiplicity=t["multiplicity"],atoms=t["atoms"] if at is None else at,root=t["root"])


def normalize(t):
    keys={"schema","method","basis","charge","multiplicity","root","atoms","coordinate","max_points"}
    _need(type(t) is dict and set(t)==keys and t["schema"]==INPUT and t["method"]==MODEL,
          "declare only the supported explicit EOM-EE-CCSD constrained bond task schema","E_USAGE")
    bb=P.normalize(_derive_task_bare(t))
    d=t["coordinate"]
    _need(type(d) is dict and set(d)=={"kind","fixed_atom","moving_atom","bounds_bohr"}
          and d["kind"]=="fixed-bond-ray" and all(type(d[k]) is int and 1<=d[k]<=len(bb["atoms"])
            for k in ("fixed_atom","moving_atom")) and d["fixed_atom"]!=d["moving_atom"]
          and P._list(d["bounds_bohr"],2),"declare distinct 1-based fixed and moving atoms and two ordered bounds","E_USAGE")
    lo,hi=map(float,d["bounds_bohr"])
    _need(type(t["max_points"]) is int and 5<=t["max_points"]<=28,
          "declare a budget of 5..28 accepted center evaluations","E_USAGE")
    x=P._center(bb)
    q0=math.dist(x[d["fixed_atom"]-1],x[d["moving_atom"]-1])
    _need(1.06<=lo<q0<hi<=6.5 and .035<=hi-lo<=.37 and
          min(q0-lo,hi-q0)>=.008 and max(q0-lo,hi-q0)<=.25,
          "start must be strictly inside a positive, local bond interval of width .035.. .37 bohr","E_USAGE")
    return dict(t,atoms=bb["atoms"],coordinate=dict(d,bounds_bohr=[lo,hi]))


def _frame(t):
    fixed,moving=(t["coordinate"][k]-1 for k in ("fixed_atom","moving_atom"))
    x=P._center(_derive_task_bare(t))
    d=[b-a for a,b in zip(x[fixed],x[moving])]
    q0=_norm(d)
    lo,hi=t["coordinate"]["bounds_bohr"]
    return dict(input_bohr=x,unit=[v/q0 for v in d],origin=x[fixed],
                fixed=fixed,moving=moving,q0=q0,lo=lo+max(S),hi=hi-max(S),
                domain_lo=lo,domain_hi=hi)


def _positions(f,q):
    x=[a.copy() for a in f["input_bohr"]]
    # Preserve exact base input floats for its own physical anchor.
    if q != f["q0"]:
        x[f["moving"]]=[u+q*v for u,v in zip(f["origin"],f["unit"])]
    return x


def _geometry_task(t,x):
    return P.normalize(_derive_task_bare(t,[dict(symbol=r["symbol"],xyz_angstrom=[P.BOHR_ANG*q for q in p])
                                          for r,p in zip(t["atoms"],x)]))


def _validate_path(t,f):
    # All distances to fixed atoms are convex quadratics in q; checking their
    # exact interval minima prevents a collision between the accepted samples.
    moving=f["moving"]
    u=f["unit"]
    a=f["origin"]
    lo=f["domain_lo"]
    hi=f["domain_hi"]
    for i,p in enumerate(f["input_bohr"]):
        if i==moving:
            continue
        v=[b-z for b,z in zip(p,a)]
        q=min(hi,max(lo,math.fsum(b*z for b,z in zip(v,u))))
        d=_norm(b-q*z for b,z in zip(v,u))*P.BOHR_ANG
        _need(d>.552,"requested bond path or displaced samples approach atom contact","E_USAGE")
        _need(max(math.dist(_positions(f,q0)[moving],p) for q0 in (lo,hi))*P.BOHR_ANG<11.98,
              "requested path leaves the bounded molecular model","E_USAGE")


def _three(vals,delta):
    left,right=vals
    return ((right[0]-left[0])/(2*delta),(right[1]-left[1])/(2*delta),(right[2]-left[2])/(2*delta))


def _diff(x,native):
    co=_three(native[0:2],S[0])
    fi=_three(native[2:4],S[1])
    y=[(4*b-a)/3 for a,b in zip(co,fi)]
    drift=max(abs(b-a) for a,b in zip(co,fi))
    k=[(native[2*i][2]+native[2*i+1][2]-2*x[2])/h**2 for i,h in enumerate(S)]
    c=(4*k[1]-k[0])/3
    _need(drift<=MAX_PATH_STEP_DRIFT and abs(y[0]+y[1]-y[2])<=3e-10,
          "fixed-ray energy derivative did not stabilize for both signed steps","E_NOCONV")
    return y,drift,k,c


def _sep(r,k):
    g=r["eigenvalues_hartree"]
    return min(abs(g[k]-v) for i,v in enumerate(g) if i!=k)


def _bridge(aa,bb,no):
    """Physical cross-AO polar transport of the selected amplitudes."""
    import numpy as np
    from pyscf import gto
    m,C,a,_=aa
    n,D,b,_=bb
    cross=gto.intor_cross("int1e_ovlp",m,n)
    po,so=P._frame(C[:,:no].T@cross@D[:,:no])
    pv,sv=P._frame(C[:,no:].T@cross@D[:,no:])
    nv=C.shape[1]-no
    k=no*nv
    s=b[:k].reshape(no,nv)
    z=b[k:].reshape(no,no,nv,nv)
    v1=po@s@pv.T
    v2=np.einsum("ik,jl,ac,bd,klcd->ijab",po,po,pv,pv,z,optimize=True)
    u=np.r_[v1.ravel(),v2.ravel()]
    return [so,sv,float(abs(a@u)/np.linalg.norm(u))]


def _match(value,cut):
    return P._list(value,3) and all(l<=r<=1.+1e-7 for r,l in zip(value,cut))


def _match_energy(r0,r1,idx,frac):
    return abs(r0["eigenvalues_hartree"][idx]-r1["eigenvalues_hartree"][idx])<=frac*_sep(r0,idx)


def _closest(past,q):
    return min(range(len(past)),key=lambda i:(abs(past[i]["q_bohr"]-q),i))


def _summary(task,evidence):
    _need(type(evidence) is dict and set(evidence)=={"trace","answer_index","final_cartesian","bracket"},
          "missing certified coordinate search trace and Cartesian endpoint")
    f=_frame(task)
    _validate_path(task,f)
    base=_derive_task_bare(task)
    idx=task["root"]-1
    trace=evidence["trace"]
    ans=evidence["answer_index"]
    _need(type(trace) is list and 5<=len(trace)<=task["max_points"] and type(ans) is int and 0<=ans<len(trace),
          "missing bounded converged search history")
    seen=[]
    summary=[]
    for i,r in enumerate(trace):
        keys={"q_bohr","center","samples","parent_index","initial_bridge","adjacent_bridge"}
        _need(type(r) is dict and set(r)==keys,"incomplete continuation evidence")
        q=r["q_bohr"]
        _need(P._number(q) and f["lo"]<=q<=f["hi"] and q not in seen,"nonlocal or duplicate trial coordinate")
        native=r["center"]
        energies,se=P._audit_native(base,native,_positions(f,q),None)
        if not i:
            _need(q==f["q0"] and r["parent_index"] is None and r["initial_bridge"] is None and r["adjacent_bridge"] is None,
                  "first accepted geometry is not the declared global reference")
        else:
            j=_closest(trace[:i],q)
            _need(type(r["parent_index"]) is int and r["parent_index"]==j and abs(trace[j]["q_bohr"]-q)<=MAX_DELTA+1e-10
                  and _match(r["initial_bridge"],INITIAL_GATES) and _match(r["adjacent_bridge"],ADJACENT_GATES)
                  and _match_energy(trace[0]["center"],native,idx,.74)
                  and _match_energy(trace[j]["center"],native,idx,.45),
                  "EOM state failed initial and adjacent reference continuation","E_NOCONV")
        rows=r["samples"]
        _need(type(rows) is list and len(rows)==4,"incomplete signed ray stencil")
        pts=[]
        for row,(h,sgn) in zip(rows,((h,s) for h in S for s in (-1,1))):
            _need(type(row) is dict and set(row)=={"offset_bohr","native"} and P._same(row["offset_bohr"],h*sgn),
                  "misbound ray displacement")
            u=q+h*sgn
            _need(f["domain_lo"]-2e-12<=u<=f["domain_hi"]+2e-12,
                  "directional scalar sample crossed the declared bond domain")
            vals,_=P._audit_native(base,row["native"],_positions(f,u),native)
            pts.append(vals)
        dv,ds,rawcur,c=_diff(energies,pts)
        summary.append((q,energies,dv,ds,rawcur,c))
        seen.append(q)
    lo,hi=f["lo"],f["hi"]
    _need(P._same(evidence["bracket"],[lo,hi]) and lo in seen and hi in seen,
          "local minimum lacks a verified full declared bracket")
    q,v,d,dt,k,c=summary[ans]
    L,H=summary[seen.index(lo)],summary[seen.index(hi)]
    _need(lo+EDGE_TOL<q<hi-EDGE_TOL,
          "resolved stationary point too close to the inner allowed bond search boundary","E_NOCONV")
    _need(L[2][2]<-2e-5 and H[2][2]>2e-5 and abs(d[2])<=MAX_STATIONARITY,
          "missing signed local bracket or sufficiently small on-path slope","E_NOCONV")
    _need(min(k)>MIN_CURVATURE and c>MIN_CURVATURE and abs(k[0]-k[1])<=MAX_CURVATURE_DRIFT,
          "no resolved positive two-step constrained curvature","E_NOCONV")
    _need(v[2]<=summary[0][1][2]+5e-10 and min(L[1][2],H[1][2])>v[2]+1e-7,
          "constrained endpoint did not lower the verified bracket energies","E_NOCONV")
    seq=sorted(summary,key=lambda z:z[0])
    for z,y in zip(seq,seq[1:]):
        dx=y[0]-z[0]; dg=y[2][2]-z[2][2]
        avg=(z[2][2]+y[2][2])*.5
        et=y[1][2]-z[1][2]-dx*avg
        _need(dg>=.01*dx-4e-7 and abs(et)<=.0018*dx+7e-9,
              "sampled branch lost derivative monotonicity or adjacent scalar energy consistency","E_NOCONV")
    final=_positions(f,q)
    ct=_geometry_task(task,final)
    cartdata=P.verify(ct,evidence["final_cartesian"])
    for k0 in cartdata["native"]["samples"]:
        xyz=k0["native"]["geometry_bohr"]
        d0=math.dist(xyz[f["fixed"]],xyz[f["moving"]])
        _need(f["domain_lo"]-2e-12<=d0<=f["domain_hi"]+2e-12,
              "Cartesian endpoint witness crossed the declared physical bond domain")
    cart=cartdata["summary"]
    cm=cart["excited_total_energy_hartree"]
    _need(abs(cm-v[2])<=3e-9 and abs(cart["excitation_gap_hartree"]-v[1])<=3e-9,
          "final Cartesian root does not reproduce the constrained energy","E_NOCONV")
    kinds=("ground_gradient_hartree_per_bohr","gap_gradient_hartree_per_bohr","excited_total_gradient_hartree_per_bohr")
    pro=[math.fsum(a*b for a,b in zip(cart[k0][f["moving"]],f["unit"])) for k0 in kinds]
    _need(max(abs(a-b) for a,b in zip(pro,d))<=MAX_ROOT_PROJECT_DISAGREEMENT and abs(pro[2])<=MAX_STATIONARITY,
          "qualified Cartesian ray derivative did not reproduce independent signed ray derivative","E_NOCONV")
    Z=[a.copy() for a in cart[kinds[2]]]
    Z[f["moving"]]=[x-pro[2]*u for x,u in zip(Z[f["moving"]],f["unit"])]
    perpendicular=_norm(v for z in Z for v in z)
    return dict(status="accepted_constrained_local_minimum",
        method=MODEL,family=FAMILY,spin="singlet",scope="only one declared bond length along fixed input ray",
        fixed_atom_1based=f["fixed"]+1,moving_atom_1based=f["moving"]+1,
        initial_length_bohr=f["q0"],final_length_bohr=q,
        declared_bond_domain_bohr=[f["domain_lo"],f["domain_hi"]],
        verified_inner_root_bracket_bohr=[lo,hi],
        original_ray_unit_vector=f["unit"],initial_excited_total_energy_hartree=summary[0][1][2],
        final_ccsd_ground_energy_hartree=v[0],final_gap_hartree=v[1],final_excited_total_energy_hartree=v[2],
        geometry_angstrom=[dict(symbol=r["symbol"],
             xyz_angstrom=[u*P.BOHR_ANG for u in p] if i==f["moving"] else r["xyz_angstrom"])
             for i,(r,p) in enumerate(zip(task["atoms"],final))],
        signed_steps_bohr=list(S),signed_path_derivative_ground_gap_total_hartree_per_bohr=d,
        final_path_curvature_hartree_per_bohr2=c,cartesian_projection_ground_gap_total_hartree_per_bohr=pro,
        off_path_full_gradient_norm_hartree_per_bohr=perpendicular,
        cartesian_witness_force_hartree_per_bohr=cart["excited_total_force_hartree_per_bohr"],
        # No three-dimensional stationary/optimize semantics.
        is_unrestricted_minimum=False,is_analytic_gradient=False,removed_forces_or_moved_frozen_atoms=False,
        accepted_center_evaluations=len(trace),
        min_original_selected_root_overlap=min(z["initial_bridge"][2] for z in trace[1:]),
        min_adjacent_selected_root_overlap=min(z["adjacent_bridge"][2] for z in trace[1:]),
        explicitly_optimized_coordinate_only=True)


def verify(task,row):
    keys={"schema","ok","request","request_sha256","backend_version","evidence","summary"}
    _need(type(row) is dict and set(row)==keys and row["ok"] is True and row["schema"]==RESULT and
          row["request"]==task and row["request_sha256"]==P._digest(task) and row["backend_version"]==P.PYSCF_VERSION,
          "unbound constrained EOM request/result")
    _need(P._same(_summary(task,row["evidence"]),row["summary"]),
          "reported fixed-ray EOM minimum does not reconstruct from its scientific evidence")
    return row


def _compute(task):
    from scipy.optimize import brentq
    base=_derive_task_bare(task)
    f=_frame(task)
    _validate_path(task,f)
    q0,lo,hi=(f[k] for k in ("q0","lo","hi"))
    trace=[]
    fcache={}
    arenas=[]
    k=task["root"]-1
    def eval_q(q):
        q=float(q)
        if q in fcache:
            return fcache[q][1]
        _need(len(trace)<task["max_points"],
              "accepted point budget exhausted before verified constrained minimum","E_NOCONV")
        xyz=_positions(f,q)
        S0,cur=P._surface(base,xyz)
        parent=oi=ai=None
        if trace:
            parent=_closest(trace,q)
            _need(abs(q-trace[parent]["q_bohr"])<=MAX_DELTA+1e-10,
                  "unsampled continuation jump exceeded the accepted-neighbor bound","E_NOCONV")
            no=S0["occupied"]
            oi=_bridge(arenas[0],cur,no)
            ai=_bridge(arenas[parent],cur,no)
            _need(_match(oi,INITIAL_GATES) and _match(ai,ADJACENT_GATES) and
                  _match_energy(trace[0]["center"],S0,k,.74) and _match_energy(trace[parent]["center"],S0,k,.45),
                  "initial-root or adjacent-root transport or energy window lost","E_NOCONV")
        native=[]
        pts=[]
        for h in S:
            for sign in (-1,1):
                xyz2=_positions(f,q+sign*h)
                sr,_=P._surface(base,xyz2,cur)
                en,_=P._audit_native(base,sr,xyz2,S0)
                pts.append(en)
                native.append(dict(offset_bohr=sign*h,native=sr))
        energies,_=P._audit_native(base,S0,xyz,None)
        d,ds,kk,cc=_diff(energies,pts)
        rec=dict(q_bohr=q,center=S0,samples=native,parent_index=parent,initial_bridge=oi,adjacent_bridge=ai)
        fcache[q]=(len(trace),d[2])
        trace.append(rec);arenas.append(cur)
        return d[2]
    eval_q(q0)
    # Walk the two sides of the whole declared interval with hard continuation
    # step size before looking for a bracket root. Nothing is published on failure.
    for end in (lo,hi):
        walk=max(2,math.ceil(abs(end-q0)/MAX_DELTA))
        for i in range(1,walk+1):
            eval_q(end if i==walk else q0+(end-q0)*i/walk)
    _need(eval_q(lo)<-2e-5 and eval_q(hi)>2e-5,
          "no interior minimum bracketed by opposite physical slope signs on the declared ray","E_NOCONV")
    ordered=sorted(fcache)
    small=[(a,b) for a,b in zip(ordered,ordered[1:]) if fcache[a][1]<=0<=fcache[b][1]]
    # When a sample has exactly zero slope, neighboring sign intervals share
    # the same zero endpoint. Never turn this into a false multiple solution.
    zeros=[a for a in ordered if abs(fcache[a][1])<=1e-12]
    if len(zeros)==1 and all(zeros[0] in pair for pair in small):
        q=zeros[0]
    else:
        _need(len(small)==1,"multiple sampled crossings of the constrained slope","E_NOCONV")
        aa,bb=small[0]
        q=float(brentq(eval_q,aa,bb,xtol=4e-8,maxiter=36))
    eval_q(q)
    ct=_geometry_task(task,_positions(f,q))
    cart=P._compute(ct)
    e=dict(trace=trace,answer_index=fcache[q][0],bracket=[lo,hi],final_cartesian=cart)
    summary=_summary(task,e)
    return dict(ok=True,schema=RESULT,request=task,request_sha256=P._digest(task),
                backend_version=P.PYSCF_VERSION,evidence=e,summary=summary)


def _worker(ip,op):
    try:
        r=_compute(normalize(_read(ip,65536)))
    except ImportError:
        r=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="selected interpreter lacks pinned scientific backend"))
    except Error as exc:
        r=dict(ok=False,error=dict(code=exc.code,message=str(exc)))
    except Exception as exc:
        r=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(exc).__name__+": "+str(exc))[:440]))
    Path(op).write_bytes(P._canonical(r))
    return int(not r["ok"])


def run(task,*,pyscf_python=None,timeout=420):
    _need(sys.platform.startswith(("linux", "win")) and P._number(timeout) and 1<=timeout<=720,
          "bounded EOM fixed-ray relaxation supports Linux/Windows CPU with a 1..720 second time limit","E_USAGE")
    try:
        t=normalize(_read(task,65536) if isinstance(task,(str,os.PathLike)) else task)
        _validate_path(t,_frame(t))
    except Error:
        raise
    except (OSError,UnicodeError,ValueError,TypeError) as exc:
        raise Error("E_INPUT",str(exc)) from exc
    backend=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-eom-fixed-bond-relax-") as w:
        ip,op,conf=(Path(w)/n for n in ("task.json","receipt.json","pyscf_conf.py"))
        ip.write_bytes(P._canonical(t))
        conf.write_text("# Stock PySCF settings.\n",encoding="utf-8")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(conf),PYSCF_TMPDIR=w,TMPDIR=w)
        try:
            child=subprocess.run([backend,"-B","-I",str(Path(__file__).absolute()),"--worker",str(ip),str(op)],
                             env=env,cwd=w,timeout=timeout,capture_output=True,check=False)
        except KeyboardInterrupt as exc:
            raise Error("E_CANCELLED","cancelled before a constrained minimum was published") from exc
        except subprocess.TimeoutExpired as exc:
            raise Error("E_TIMEOUT","time expired before a constrained minimum was published") from exc
        except OSError as exc:
            raise Error("E_ENGINE_MISSING","cannot start pinned PySCF interpreter") from exc
        try:
            r=_read(op)
            _need(type(r) is dict and type(r.get("ok")) is bool and r["ok"] is (child.returncode==0),
                  "unbound or partial worker result")
            if r["ok"]:
                return verify(t,r)
            err=r["error"]
            _need(type(err) is dict and set(err)=={"code","message"} and type(err["message"]) is str and
                  err["code"] in {"E_INPUT","E_USAGE","E_NOCONV","E_COMPUTE","E_ENGINE_MISSING"},
                  "failed worker did not return a typed error")
            raise Error(err["code"],err["message"][:500])
        except Error:
            raise
        except (OSError,ValueError,TypeError,KeyError,UnicodeError,OverflowError,RecursionError) as exc:
            raise Error("E_COMPUTE","invalid or incomplete constrained EOM result") from exc


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal EOM bond relaxation worker invocation requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))

