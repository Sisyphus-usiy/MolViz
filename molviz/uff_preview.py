"""Scoped UFF coordinate previews and explicit molecule-fragment pose handling."""
from dataclasses import dataclass
from hashlib import sha256
import math
import numpy as np

from . import uff
from .structure import Molecule

def _freeze(value):
    """Convert supported model metadata to immutable content without keeping arrays."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return ("array-objects", value.shape, _freeze(value.tolist()))
        return ("array", value.dtype.str, value.shape, sha256(value.tobytes()).digest())
    if type(value) is dict:
        q=[(_freeze(k), _freeze(v)) for k,v in value.items()]
        return tuple(sorted(q,key=repr))
    if isinstance(value, (tuple,list)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, (set,frozenset)):
        return tuple(sorted((_freeze(v) for v in value),key=repr))
    if isinstance(value,np.generic):
        return _freeze(value.item())
    if isinstance(value,(str,int,bool,float,type(None))):
        return value
    if hasattr(value,"__dict__"):
        return (id(value),_freeze(vars(value)))
    return (type(value).__qualname__,id(value))

def molecule_stamp(mol):
    # Explicit force-field/nuclear input, not unrelated calculated output.
    names=("charge","mult","path","fmt","route","header","gen_basis","gen_ecp",
           "gjf_tail","gjf_atom_signature","site_model","_site_model","embedding",
           "_embedding","_sdf_unsupported_bond_types","bonds_from_file")
    return (
        tuple((id(a),a.sym,bool(a.frozen),a.charge,a.label) for a in mol.atoms),
        _freeze(np.array(mol.coords(),dtype=float)),
        _freeze(mol.bonds),_freeze(getattr(mol,"bond_orders",{})),
        tuple((n,_freeze(getattr(mol,n,None))) for n in names),
    )

def check_coords(mol, candidate):
    x=np.array(candidate,dtype=float)
    if x.shape!=(mol.n_atoms(),3) or not len(x) or not np.isfinite(x).all() or len(np.unique(x,axis=0))!=len(x):
        raise ValueError("Invalid finite, distinct candidate Cartesian coordinates")
    original=mol.coords()
    locks=[i for i,a in enumerate(mol.atoms) if a.frozen]
    if locks and not np.array_equal(original[locks],x[locks]):
        raise ValueError("UFF candidate attempted to change locked coordinates")
    return tuple(tuple(float(v) for v in a) for a in x)

@dataclass(frozen=True, eq=False)
class Preview:
    owner: object
    stamp: tuple
    context: tuple
    symbols: tuple
    original: tuple
    candidate: tuple
    mode: str
    reason: str
    summary: tuple

    def applicable(self, mol, context):
        if mol is not self.owner or context != self.context or molecule_stamp(mol) != self.stamp:
            return False
        try:
            return check_coords(mol,self.candidate) == self.candidate
        except Exception:
            return False

def preview(mol, stamp, context, result, mode):
    candidate=check_coords(mol,result["candidate_coords"])
    original=tuple(tuple(float(v) for v in a) for a in mol.coords())
    return Preview(mol,stamp,context,tuple(a.sym for a in mol.atoms),original,candidate,mode,
                   str(result["reason"]),tuple((k,result.get(k)) for k in
                   ("initial_energy","energy","steps","max_grad","full_max_grad",
                    "centroid_drift","fit_rotation_residual","fragment_count")))

def clusters(mol):
    n=mol.n_atoms()
    adj=[set() for _ in range(n)]
    for i,j in mol.bonds:
        if not isinstance(i,(int,np.integer)) or not isinstance(j,(int,np.integer)) or                 not (0<=i<n and 0<=j<n) or i==j or j in adj[i]:
            raise ValueError("Invalid or duplicate molecular edge")
        adj[i].add(j);adj[j].add(i)
    groups=[];unique=set()
    for i in range(n):
        if i in unique:continue
        L=[i];unique.add(i);K=[]
        while L:
            j=L.pop();K.append(j)
            for a in sorted(adj[j]):
                if a not in unique:unique.add(a);L.append(a)
        groups.append(tuple(sorted(K)))
    return tuple(groups)

def _alignment(x, y):
    A=x-x.mean(axis=0);B=y-y.mean(axis=0)
    U,s,Vh=np.linalg.svd(A.T@B)
    if len(s)<2 or s[1]<=max(1.e-8,1.e-6*s[0]):
        raise ValueError("The labeled fragment does not define two resolved frame directions")
    k=np.eye(3);k[-1,-1]=1.0 if np.linalg.det(U@Vh)>0 else -1.0
    Q=U@k@Vh
    return A@Q+y.mean(axis=0),Q

def preserve_fragment_pose(mol, *, maxsteps=200, gtol=1.e-3, etol=1.e-6, cancelled=None):
    """Explicit local opt-in on separate uncharged closed-shell labeled fragments.

    Only isolated intra-fragment UFF objectives are minimized. Returns a detached
    candidate with input centroids and best-fit proper orientations preserved
    after each internal relaxation. Never asserts whole-system convergence.
    """
    def nope(reason, **v):
        return dict(reason=reason, converged=False, overall_converged=False, internal_converged=False,
                    committed=False, previewable=False, candidate_coords=None, **v)
    if cancelled is not None and cancelled():return nope("cancelled")
    coords=np.array(mol.coords(),dtype=float)
    n=mol.n_atoms()
    if (not n or coords.shape!=(n,3) or not np.isfinite(coords).all() or len(np.unique(coords,axis=0))!=n):
        return nope("invalid_input")
    if mol.charge or mol.mult!=1 or any(a.charge for a in mol.atoms):
        return nope("pose_charge_spin")
    if any(a.frozen for a in mol.atoms):return nope("pose_locked")
    if any(a.sym not in uff._PARAMS for a in mol.atoms):return nope("unsupported_atoms")
    if getattr(mol,"_sdf_unsupported_bond_types",()):return nope("unsupported_bonds")
    try:G=clusters(mol)
    except (TypeError,ValueError):return nope("invalid_input")
    if len(G)<2:return nope("pose_one_fragment")
    if any(len(i)<3 for i in G):return nope("pose_frame")
    if n>256:return nope("pose_scope")
    identity=coords.copy()
    local=[];centroid_error=0.;fit_error=0.
    for I in G:
        if cancelled is not None and cancelled():return nope("cancelled", fragments=tuple(local))
        x=coords[list(I)]
        try:_alignment(x,x)
        except (ValueError,np.linalg.LinAlgError):return nope("pose_frame")
        m=Molecule();m.bond_orders={}
        ix={j:i for i,j in enumerate(I)}
        for j in I:
            a=mol.atoms[j]
            m.add_atom(a.sym,coords[j].copy(),charge=a.charge)
            m.atoms[-1].label=a.label
        for i,j in mol.bonds:
            if i not in ix or j not in ix:continue
            m.add_bond(ix[i],ix[j])
            v=(getattr(mol,"bond_orders",{}) or {}).get((min(i,j),max(i,j)),1)
            if v!=1:m.bond_orders[(min(ix[i],ix[j]),max(ix[i],ix[j]))]=v
        r=uff.relax(m,maxsteps=maxsteps,gtol=gtol,etol=etol,inplace=False,cancelled=cancelled)
        local.append(dict(atom_indices=I,reason=r["reason"],steps=r["steps"],max_grad=r["max_grad"]))
        if not r["overall_converged"]:
            return nope("cancelled" if r["reason"]=="cancelled" else "pose_fragment_failure",
                        fragments=tuple(local))
        try:
            y,Q=_alignment(r["molecule"].coords(),x)
            _,res=_alignment(y,x)
        except (ValueError,np.linalg.LinAlgError):return nope("pose_frame")
        g=float(np.max(np.abs(uff._eval(uff._build(m),y,need_grad=True)[1])))
        dc=float(np.linalg.norm(y.mean(axis=0)-x.mean(axis=0)))
        dr=float(np.linalg.norm(res-np.eye(3)))
        if not (math.isfinite(g) and g<gtol and dc<5.e-10 and dr<5.e-8):
            return nope("pose_frame")
        centroid_error=max(centroid_error,dc);fit_error=max(fit_error,dr)
        local[-1]["max_grad"]=g
        local[-1]["internal_rms_angstrom"]=float(np.sqrt(np.mean(np.sum((y-x)**2,axis=1))))
        identity[list(I)]=y
    if cancelled is not None and cancelled():return nope("cancelled", fragments=tuple(local))
    for k,I in enumerate(G):
        for J in G[k+1:]:
            d0=np.linalg.norm(coords[np.array(I)[:,None]]-coords[np.array(J)[None,:]],axis=-1)
            d=np.linalg.norm(identity[np.array(I)[:,None]]-identity[np.array(J)[None,:]],axis=-1)
            if (d<.5).any() or (d0<.5).any():return nope("pose_close_contact", fragments=tuple(local))
    final=check_coords(mol,identity)
    topo=uff._build(mol)
    E0=float(uff._eval(topo,coords,need_grad=False)[0])
    E,raw=uff._eval(topo,identity,need_grad=True)
    if not (math.isfinite(E0) and math.isfinite(E) and np.isfinite(raw).all()):
        return nope("nonfinite")
    return dict(reason="pose_internal", converged=False, overall_converged=False, internal_converged=True,
                committed=False, previewable=not np.array_equal(coords,identity), candidate_coords=final,
                steps=sum(r["steps"] for r in local), fragments=tuple(local), fragment_count=len(local),
                initial_energy=E0, energy=float(E), max_grad=max(r["max_grad"] for r in local),
                full_max_grad=float(np.max(np.abs(raw))), gtol=float(gtol), convergence_scope="fragment_internal",
                centroid_drift=centroid_error,fit_rotation_residual=fit_error)
