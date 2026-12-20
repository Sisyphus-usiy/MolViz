"""Pinned native singlet EOM-EE-CCSD length-gauge transition strengths."""
from __future__ import annotations
import math

OPTION = "eom_oscillator_strengths"
SCHEMA = "molviz.eom-ee-ccsd-length-gauge/1"
F_RESOLUTION = 1e-12
LEFT_TOL = 1e-8
LAMBDA_TOL = 1e-8
TRACE_TOL = 1e-8
ORIGIN_TOL = 1e-8
BIO_TOL = 1e-8
SEPARATION = 1e-6
SHIFT_BOHR = (0.271,-0.637,0.123)

def _number(v):
    return type(v) in (int,float) and math.isfinite(v) and abs(v)<1e8

def _vec(v):
    return type(v) is list and len(v)==3 and all(_number(z) for z in v)

def _bound(v,mx):
    return _number(v) and 0<=v<=mx

def _strength(gap,a,b):
    raw=(2/3)*gap*math.fsum(x*y for x,y in zip(a,b))
    if not _number(raw) or raw < -F_RESOLUTION:
        raise ArithmeticError("Significant negative or nonfinite length-gauge oscillator strength")
    value=raw if raw>F_RESOLUTION else None
    return raw,value,"resolved" if value is not None else "below_resolution"

def summarize(roots,rows,origin,lambda_residual,biorthogonality):
    """Strictly validate receipt, recompute strengths from left/right dipoles."""
    if (type(roots) is not list or not roots or type(rows) is not list or len(rows)!=len(roots)
            or not _vec(origin) or not _bound(lambda_residual,LAMBDA_TOL)
            or not _bound(biorthogonality,BIO_TOL)):
        raise ValueError("Missing length-gauge normalization, origin or ground Lambda evidence")
    out=[]
    expected_keys={"root","gap_hartree","dipole_0n_au","dipole_n0_au",
                   "shifted_dipole_0n_au","shifted_dipole_n0_au",
                   "left_residual_hartree","transition_trace_0n","transition_trace_n0"}
    for p,e in zip(rows,roots):
        if (type(p) is not dict or set(p)!=expected_keys
                or type(p["root"]) is not int or e["root"]!=p["root"]
                or not _number(p["gap_hartree"]) or p["gap_hartree"]<=0 or p["gap_hartree"]!=e["gap_hartree"]
                or not _number(e["nearest_root_separation_hartree"]) or e["nearest_root_separation_hartree"]<SEPARATION
                or not _bound(p["left_residual_hartree"],LEFT_TOL)
                or any(not _number(p[k]) or abs(p[k])>TRACE_TOL for k in ("transition_trace_0n","transition_trace_n0"))):
            raise ValueError("Length-gauge root pairing or left transition checks failed")
        a,b,ap,bp=(p[k] for k in ("dipole_0n_au","dipole_n0_au","shifted_dipole_0n_au","shifted_dipole_n0_au"))
        if (not all(map(_vec,(a,b,ap,bp)))
                or max(math.dist(a,ap),math.dist(b,bp))>ORIGIN_TOL):
            raise ValueError("Transition position moments are not stable under origin translation")
        try:
            raw,f,status=_strength(p["gap_hartree"],a,b)
        except ArithmeticError as exc:
            raise ValueError(str(exc)) from None
        out.append(dict(p,signed_oscillator_contraction_raw=raw,oscillator_strength=f,
                        strength_status=status))
    return dict(schema=SCHEMA,gauge="length",initial_state="CCSD-ground",
        lambda_converged=True,lambda_residual_hartree=lambda_residual,
        max_biorthogonality_error=biorthogonality,origin_bohr=origin,
        translated_origin_delta_bohr=list(SHIFT_BOHR),oscillator_resolution=F_RESOLUTION,roots=out)

def verify(doc,roots):
    if type(doc) is not dict or type(doc.get("roots")) is not list:
        raise ValueError("missing length-gauge oscillator receipt")
    drop={"signed_oscillator_contraction_raw","oscillator_strength","strength_status"}
    if any(type(r) is not dict for r in doc["roots"]):
        raise ValueError("malformed oscillator roots")
    raw=[{k:v for k,v in r.items() if k not in drop} for r in doc["roots"]]
    expected=summarize(roots,raw,doc.get("origin_bohr"),doc.get("lambda_residual_hartree"),
                       doc.get("max_biorthogonality_error"))
    # JSON-canonical typed comparison prevents true == 1 coercion in receipts.
    import json
    if json.dumps(expected,sort_keys=True,allow_nan=False)!=json.dumps(doc,sort_keys=True,allow_nan=False):
        raise ValueError("Length-gauge oscillator metadata or values differ from recomputed evidence")
    return expected

def _left_vectors(V,R,G):
    """Packed left amplitudes from exact Euclidean duals and spin metric."""
    import numpy as np
    V,R,G=map(np.asarray,(V,R,G))
    nr,d=R.shape
    if (V.shape!=(d,d) or G.shape!=(d,d) or not all(np.isrealobj(a) and np.isfinite(a).all() for a in (V,R,G))
            or np.max(np.abs(G-G.T))>1e-11):
        raise ArithmeticError("Invalid packed EOM spin metric or eigenvectors")
    gw=np.linalg.eigvalsh(G)
    if gw[0]<=1e-8 or gw[-1]/gw[0]>1e4:
        raise ArithmeticError("Singular or ill-conditioned EOM amplitude metric")
    all_right=V.copy()
    all_right[:,:nr]=R.T
    if np.linalg.cond(all_right)>1e4:
        raise ArithmeticError("Biorthogonal expansion has ill-conditioned right eigensystem")
    # L^T G V = [I | 0]; use solves, never assume G=I or use squared R dipoles.
    euclidean_dual=np.linalg.solve(all_right.T,np.eye(d)[:,:nr])
    L=np.linalg.solve(G,euclidean_dual).T
    if not np.isfinite(L).all() or np.max(np.abs(L@G@R.T-np.eye(nr)))>BIO_TOL:
        raise ArithmeticError("Packed singlet biorthogonality failed")
    return L

def solve(eom,imds,eris,roots,full_right,right):
    import numpy as np
    from pyscf.cc import eom_rccsd
    c=eom._cc
    l1,l2=c.solve_lambda(eris=eris)
    if not c.converged_lambda or not all(np.isrealobj(v) and np.isfinite(v).all() for v in (l1,l2)):
        raise ArithmeticError("Ground-state RCCSD Lambda did not converge")
    imds.make_ee_left(c)
    la=eom_rccsd._lambda_residual(eom,imds,l1,l2)
    lambda_res=float(np.linalg.norm(eom.amplitudes_to_vector(*la)))
    if not _bound(lambda_res,LAMBDA_TOL):
        raise ArithmeticError("Ground-state Lambda equations failed their final residual check")
    d=eom.vector_size()
    axes=[eom.vector_to_amplitudes(v) for v in np.eye(d)]
    B1=np.array([a.ravel() for a,_ in axes])
    B2=np.array([b.ravel() for _,b in axes])
    T2=np.array([(2*b-b.transpose(0,1,3,2)).ravel() for _,b in axes])
    G=2*(B1@B1.T)+T2@B2.T
    L=_left_vectors(full_right,right,G)
    lr=np.array([[eom_rccsd._ee_singlet_dot(*eom.vector_to_amplitudes(l),
                    *eom.vector_to_amplitudes(r)) for r in right] for l in L])
    overlap=float(np.max(np.abs(lr-np.eye(len(roots)))))
    if not _bound(overlap,BIO_TOL):
        raise ArithmeticError("Native spin-summed left/right overlap failed")
    cmo=c.mo_coeff
    mol=eom.mol
    charges=mol.atom_charges()
    origin=np.einsum("z,zx->x",charges,mol.atom_coords())/float(charges.sum())
    def one_body(o):
        with mol.with_common_orig(o):
            ao=mol.intor_symmetric("int1e_r",comp=3)
        return np.einsum("xpq,pi,qj->xij",ao,cmo,cmo)
    ints,shifted=(one_body(o) for o in (origin,origin+np.array(SHIFT_BOHR)))
    eom.e=np.array([row["gap_hartree"] for row in roots])
    eom.v=np.asarray(right)
    eom.v_left=L
    native=eom.transition_dipole()
    if (type(native) is not tuple or len(native)!=2 or
            not all(np.isrealobj(v) and v.shape==(len(roots),3) and np.isfinite(v).all() for v in native)):
        raise ArithmeticError("Native EOM transition dipoles are invalid")
    rows=[]
    for i,(l,r,p) in enumerate(zip(L,right,roots)):
        gap=p["gap_hartree"]
        ll=np.asarray(eom.l_matvec(l.copy(),imds))
        if ll.shape!=l.shape or not np.isrealobj(ll) or not np.isfinite(ll).all():
            raise ArithmeticError("Native left EOM action is invalid")
        lerr=float(np.linalg.norm(ll-gap*l))
        dn,dr=eom.eeccsd_trans_rdm1(r,l)
        if not all(v.shape==(len(cmo),)*2 and np.isrealobj(v) and np.isfinite(v).all() for v in (dn,dr)):
            raise ArithmeticError("EOM transition one-particle densities are malformed")
        a,b,ap,bp=[np.einsum("xpq,qp->x",ints0,x) for ints0,x in
                    ((ints,dn),(ints,dr),(shifted,dn),(shifted,dr))]
        if max(np.linalg.norm(a-native[0][i]),np.linalg.norm(b-native[1][i]))>1e-9:
            raise ArithmeticError("Native dipoles differ from checked transition-density contractions")
        rows.append(dict(root=i+1,gap_hartree=gap,dipole_0n_au=a.tolist(),dipole_n0_au=b.tolist(),
                         shifted_dipole_0n_au=ap.tolist(),shifted_dipole_n0_au=bp.tolist(),
                         left_residual_hartree=lerr,transition_trace_0n=float(np.trace(dn)),
                         transition_trace_n0=float(np.trace(dr))))
    return summarize(roots,rows,origin.tolist(),lambda_res,overlap)
