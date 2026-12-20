#!/usr/bin/env python3
"""Narrow, audited Linux RHF Boys–Bernardi fixed-geometry interaction gradient."""
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

if __package__:
    from .pyscf_source_id import source_sha256
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from pyscf_source_id import source_sha256

CP_SHA="52f93e626395e881940594ecead01cd0d99a3dc23d8c9dc0a09676bceff88ea1"
RHF_GRAD_SHA="9710884b946757285dfa34bb6c59dbe38f9f14a9929c876ac958c8d27056375e"
RHF_SCF_SHA="2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738"
SCHEMA="molviz.rhf-counterpoise-gradient-result/1"
VERSION="2.15.1"
FIXTURES={
    "b59a9760668ea16a5c848deb5bacf8fc4d8a0ac318ebb8c0fb230db6f8e886cb":"helium-dimer-631g",
    "59ae05b60290a8bf361d3de5ade4b91a981042e8cc9ee39bccae2d0f9a3a87c9":"hydrogen-dimer-interleaved-sto3g",
}
MAX_REQUEST=64*1024
MAX_RECEIPT=256*1024
MAX_JSON_DEPTH=32
MAX_NUMBER_LITERAL=80
ERROR_CODES=("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE","E_TIMEOUT")
ENERGY_TOL=1e-13
GRAD_TOL=1e-9
NATIVE_DENSE=4e-8
RIGID_TOL=3e-8
CURVATURE_FLOOR=1e-5
GRADIENT_COMPONENTS=("kinetic_AO_motion","attraction_AO_motion","attraction_nucleus_motion",
                     "coulomb_AO_motion","exchange_AO_motion","metric_Pulay","real_nuclei_repulsion")


class CounterpoiseGradientError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code=code


def fail(code, message):
    raise CounterpoiseGradientError(code,message)


def require(condition,what,code="E_COMPUTE"):
    if not condition:
        fail(code,what)


def maxabs(a):
    import numpy as np
    return float(np.max(np.abs(a),initial=0.))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha_source(module):
    return source_sha256(module.__spec__.origin)


def full_eri_centre(first, mask):
    """first = derivative wrt position of bra AO center i, not electronic gradient."""
    a=first*mask[None,:,None,None,None]
    return a+a.transpose(0,2,1,3,4)+a.transpose(0,3,4,1,2)+a.transpose(0,3,4,2,1)


def full_1e_centre(first,mask):
    a=first*mask[None,:,None]
    return a+a.transpose(0,2,1)


def gradient_combinations(g):
    d,a0,b0,a,b=(g[k] for k in ("dimer_AB","monomer_A_own","monomer_B_own",
                                "monomer_A_dimer_basis","monomer_B_dimer_basis"))
    return dict(uncorrected_interaction=d-a0-b0,bsse_correction=a0+b0-a-b,
                counterpoise_interaction=d-a-b)


def dense_fock(p, eri):
    import numpy as np
    return np.einsum("ijkl,kl->ij",eri,p)-.5*np.einsum("ikjl,kl->ij",eri,p)


def dense_curvature(c_occ,c_vir,fock,eri):
    """Orbital-rotation real restricted energy Hessian on the entire v×o block."""
    import numpy as np
    nv,no=c_vir.shape[1],c_occ.shape[1]
    if nv==0:
        return np.empty((0,0))
    foo=c_occ.T@fock@c_occ
    fvv=c_vir.T@fock@c_vir
    def col(x):
        x=x.reshape(nv,no)
        q=2*c_vir@x@c_occ.T
        return (4*(fvv@x-x@foo+c_vir.T@dense_fock(q+q.T,eri)@c_occ)).ravel()
    return np.column_stack([col(x) for x in np.eye(nv*no)])


def explicit_gradients(mol,p,w):
    """Independent AO Lagrangian contractions, no call to any gradient driver."""
    import numpy as np
    s1=-mol.intor("int1e_ipovlp",comp=3)
    t1=-mol.intor("int1e_ipkin",comp=3)
    v1=-mol.intor("int1e_ipnuc",comp=3)
    eri1=-mol.intor("int2e_ip1",comp=3,aosym="s1")
    n=mol.nao_nr()
    z=mol.atom_charges()
    xyz=mol.atom_coords()
    owners=mol.aoslice_by_atom()[:,2:]
    ans={k:[] for k in GRADIENT_COMPONENTS}
    for j,(lo,hi) in enumerate(owners):
        mask=(np.arange(n)>=lo)&(np.arange(n)<hi)
        # Nuclear source motion is distinct from moving AOs with the same index.
        # A ghost has Z=0 but all the masked AO, metric and two-electron terms.
        operator=np.zeros_like(t1)
        if z[j]:
            with mol.with_rinv_origin(xyz[j]):
                one=mol.intor("int1e_iprinv",comp=3)
            operator=-z[j]*(one+one.transpose(0,2,1))
        nuclear=np.zeros(3)
        for i in range(mol.natm):
            if i!=j and z[j] and z[i]:
                dr=xyz[j]-xyz[i]
                nuclear-=z[i]*z[j]*dr/np.linalg.norm(dr)**3
        contracted=lambda op,m:np.einsum("xij,ij->x",op,m)
        v=full_eri_centre(eri1,mask)
        items=(contracted(full_1e_centre(t1,mask),p),
               contracted(full_1e_centre(v1,mask),p),contracted(operator,p),
               .5*np.einsum("ij,kl,xijkl->x",p,p,v),
               -.25*np.einsum("ij,kl,xikjl->x",p,p,v),
               -contracted(full_1e_centre(s1,mask),w),nuclear)
        for label,x in zip(GRADIENT_COMPONENTS,items):
            ans[label].append(x)
    return {k:np.asarray(g) for k,g in ans.items()}


def _physical(spec, cp, *, header=None):
    import numpy as np
    import pyscf
    from pyscf import gto, lib, scf
    from pyscf.grad import rhf as native_grad
    from pyscf.scf import hf as native_hf
    require(pyscf.__version__==VERSION and sha_source(native_grad)==RHF_GRAD_SHA
            and sha_source(native_hf)==RHF_SCF_SHA,"unexpected native RHF source/version","E_ENGINE_MISSING")
    lib.num_threads(1)
    rows=np.array([a["position_angstrom"] for a in spec["atoms"]])/cp.BOHR_A
    counts=len(rows)
    raw_energy={}
    old_audit={}
    role_receipt={}
    all_g={}
    ghost_dropped={}
    for role,mol,ov,h,old in cp._models(spec,gto):
        mf=scf.RHF(mol)
        require(type(mf) is native_hf.RHF and getattr(mf,"with_df",None) is None
                and getattr(mf,"with_x2c",None) is None and not mf.do_disp() and not mf.do_gcp(),
                "not conventional all-electron RHF: "+role)
        mf.chkfile=None
        mf.conv_tol,mf.conv_tol_grad,mf.max_cycle=ENERGY_TOL,GRAD_TOL,100
        mf.init_guess="1e"
        e=float(mf.kernel())
        c,occ,eps=map(np.asarray,(mf.mo_coeff,mf.mo_occ,mf.mo_energy))
        require(mf.converged and np.isfinite(e) and not np.iscomplexobj(c) and not np.iscomplexobj(eps)
                and np.isfinite(c).all() and np.isfinite(eps).all() and np.isin(occ,[0,2]).all()
                and list(occ)==sorted(occ,reverse=True) and int(occ.sum())==mol.nelectron,
                "wrong/unstable RHF occupations: "+role,"E_NOCONV")
        co,cv=c[:,occ==2],c[:,occ==0]
        p=2*co@co.T
        eri=mol.intor("int2e",aosym="s1")
        wcore=dense_fock(p,eri)
        fock=h+wcore
        w=2*co@(co.T@fock@co)@co.T
        density_def=maxabs(p@ov@p-2*p)
        orbit_res=float(np.linalg.norm(mf.get_grad(c,occ)))
        fock_res=maxabs(fock@c-(ov@c)*eps)
        gap=float(eps[occ==0].min()-eps[occ==2].max()) if cv.shape[1] else None
        e_el=float(np.einsum("ij,ij->",p,h+.5*wcore))
        require(abs(e-e_el-old["nuclear_repulsion_hartree"])<2e-10
                and maxabs(c.T@ov@c-np.eye(len(occ)))<2e-8 and fock_res<1e-8 and orbit_res<1e-8
                and (gap is None or gap>=.03),"dense RHF energy, metric, gap or orbital stationarity failed: "+role,"E_NOCONV")
        curvature=dense_curvature(co,cv,fock,eri)
        cureig=np.linalg.eigvalsh(.5*(curvature+curvature.T)).tolist()
        require(maxabs(curvature-curvature.T)<5e-9 and
                (not cureig or cureig[0]>=CURVATURE_FLOOR),
                "no positive local real restricted variational curvature: "+role,"E_NOCONV")
        gradient=mf.nuc_grad_method()
        require(type(gradient) is native_grad.Gradients and gradient.mol is mol,
                "not exactly the pinned conventional natively differentiated model")
        indices=old["ao_centre_ids"]
        native=np.asarray(gradient.kernel(atmlst=list(range(mol.natm))))
        parts=explicit_gradients(mol,p,w)
        dense=sum(parts.values())
        require(native.shape==(mol.natm,3) and np.isfinite(native).all()
                and all(np.isfinite(a).all() for a in parts.values())
                and maxabs(native-dense)<NATIVE_DENSE,"all-centre native/dense AO derivative mismatch: "+role)
        all_grad=np.zeros((counts,3))
        all_grad[indices]=native
        ghost=[i for i in indices if i not in old["real_atom_ids"]]
        dropped=all_grad.copy()
        dropped[ghost]=0
        for i in ghost:
            k=indices.index(i)
            require(not np.any(parts["attraction_nucleus_motion"][k])
                    and not np.any(parts["real_nuclei_repulsion"][k]),"nonzero nuclear force on zero-charge ghost")
        tr=maxabs(all_grad.sum(axis=0))
        rot=maxabs(np.cross(rows-rows.mean(axis=0),all_grad).sum(axis=0))
        require(tr<RIGID_TOL and rot<RIGID_TOL,"whole role energy is not translation/rotation covariant: "+role)
        old.update(converged=True,electronic_energy_hartree=e_el,n_occupied=int((occ==2).sum()),
                   density_trace_electrons=float(np.trace(p@ov)),density_metric_idempotency_max=density_def,
                   frobenius_orbital_gradient=orbit_res,homo_lumo_gap_hartree=gap)
        raw_energy[role]=e
        old_audit[role]=old
        all_g[role]=all_grad
        ghost_dropped[role]=dropped
        role_receipt[role]=dict(ao_centre_ids=indices,real_atom_ids=old["real_atom_ids"],ghost_atom_ids=ghost,
              local_real_restricted_curvature_eigenvalues_hartree=cureig, fock_canonical_max_hartree=fock_res,
              atom_major_gradient_hartree_per_bohr=all_grad.tolist(),
              dense_terms_on_ao_centre_ids_hartree_per_bohr={k:v.tolist() for k,v in parts.items()},
              analytic_dense_max_hartree_per_bohr=maxabs(native-dense),
              gradient_translation_max_hartree_per_bohr=tr,torque_max_hartree=rot)
    # The previously validated native receipt remains truthful: its historical
    # tolerance is the outer ceiling, stricter actual controls are in this private report.
    cp.verify(spec,dict(cp._header(spec),energies_hartree=raw_energy,calculation_audits=old_audit,
                      **cp._derived(raw_energy)))
    derived=gradient_combinations(all_g)
    corrected=derived["counterpoise_interaction"]
    dropped=gradient_combinations(ghost_dropped)["counterpoise_interaction"]
    require(maxabs(corrected.sum(axis=0))<3*RIGID_TOL
            and maxabs(np.cross(rows-rows.mean(axis=0),corrected).sum(axis=0))<3*RIGID_TOL,
            "CP total force contradicts rigid-motion covariance")
    return dict(_header(spec,cp) if header is None else header,
                energies_hartree=raw_energy,calculation_audits=old_audit,roles=role_receipt,
                **cp._derived(raw_energy),
                combined_gradients_hartree_per_bohr={k:v.tolist() for k,v in derived.items()},
                counterpoise_force_hartree_per_bohr=(-corrected).tolist(),
                deliberately_dropped_ghost_gradient_hartree_per_bohr=dropped.tolist())



def _legacy():
    # Backend Python may not have MolViz installed. The only module it loads
    # is the pinned adjacent legacy source from the selected frontend wheel.
    path=Path(__file__).with_name("counterpoise.py")
    require(path.is_file() and source_sha256(path)==CP_SHA,
            "counterpoise base model source pin mismatch")
    if __package__:
        from . import counterpoise as cp
    else:
        spec=spec_from_file_location("_molviz_pinned_counterpoise_base",path)
        require(spec is not None and spec.loader is not None,"counterpoise base module unavailable")
        cp=module_from_spec(spec)
        spec.loader.exec_module(cp)
    require(sha_source(cp)==CP_SHA and cp.VERSION==VERSION,
            "loaded counterpoise base model source pin mismatch")
    return cp


def _normalize(data,cp):
    try:
        spec=cp.normalize(data)
    except cp.CounterpoiseError as exc:
        fail("E_USAGE",str(exc))
    require(digest(cp._json(spec)) in FIXTURES,
            "counterpoise-gradient is limited to the two exact frozen normalized He2/H2-dimer fixtures",
            "E_USAGE")
    return spec


def _header(spec,cp):
    sha=digest(cp._json(spec))
    return dict(schema=SCHEMA,ok=True,fixture_id=FIXTURES[sha],request=spec,request_sha256=sha,
                base_model_source_sha256=CP_SHA,pyscf_version=VERSION,
                native_rhf_gradient_source_sha256=RHF_GRAD_SHA,native_rhf_scf_source_sha256=RHF_SCF_SHA,
                method="conventional-all-electron-RHF",angular_representation="spherical",device="cpu",
                energy_units="hartree",coordinate_units="bohr",gradient_units="hartree/bohr",
                force_sign="force = negative gradient",
                property="fixed-geometry-Boys-Bernardi-counterpoise-interaction-energy-gradient",
                native_scf_conv_tol_hartree=ENERGY_TOL,native_scf_conv_tol_grad=GRAD_TOL)


def _number(x,message):
    require(type(x) in (int,float) and abs(x)<=1e8 and math.isfinite(x),message)
    return float(x)


def _keys(row, keys, message):
    require(type(row) is dict and set(row)==set(keys),message)


def _vector(row,n,message):
    require(type(row) is list and len(row)==n,message)
    return [_number(x,message) for x in row]


def _indices(actual,expected,message):
    require(type(actual) is list and all(type(i) is int for i in actual)
            and actual==expected,message)


def _array(rows,n,message):
    require(type(rows) is list and len(rows)==n,message)
    return [_vector(r,3,message) for r in rows]


def _maxdiff(x,y):
    return max((abs(u-v) for a,b in zip(x,y) for u,v in zip(a,b)),default=0.)


def _translation(g):
    return max(abs(math.fsum(v)) for v in zip(*g))


def _torque(pos,g):
    centre=[math.fsum(c)/len(pos) for c in zip(*pos)]
    lever=[[v-c for v,c in zip(row,centre)] for row in pos]
    angles=[(r[1]*d[2]-r[2]*d[1],r[2]*d[0]-r[0]*d[2],r[0]*d[1]-r[1]*d[0])
            for r,d in zip(lever,g)]
    return _translation(angles)


def _difference(x,y,z):
    return [[math.fsum((a,-b,-c)) for a,b,c in zip(u,v,w)] for u,v,w in zip(x,y,z)]


def _four(x,y,z,t):
    return [[math.fsum((a,b,-c,-d)) for a,b,c,d in zip(u,v,w,k)] for u,v,w,k in zip(x,y,z,t)]


FROZEN_SHELLS={
    "6-31g": (([38.421634,5.77803,1.241774],[.040139739345788156,.26124609704061125,.7931846246302486]),
              ([.297964],[1.])),
    "sto-3g": (([3.42525091,.62391373,.1688554],[.15432897070298393,.5353281424384733,.44463454202535485]),),
}
AUDIT_NUMBERS=("ao_kinetic_vs_full_block_max_hartree","ao_overlap_vs_full_block_max",
               "density_metric_idempotency_max","density_trace_electrons","electronic_energy_hartree",
               "frobenius_orbital_gradient","hcore_vs_real_nuclei_max_hartree",
               "nuclear_repulsion_hartree","overlap_min_eigenvalue")
AUDIT_KEYS=(*AUDIT_NUMBERS,"ao_centre_ids","real_atom_ids","ao_count","centres","converged","electron_count",
            "homo_lumo_gap_hartree","n_occupied","nuclear_charges")
ROLE_KEYS=("ao_centre_ids","real_atom_ids","ghost_atom_ids","local_real_restricted_curvature_eigenvalues_hartree",
           "fock_canonical_max_hartree","atom_major_gradient_hartree_per_bohr",
           "dense_terms_on_ao_centre_ids_hartree_per_bohr","analytic_dense_max_hartree_per_bohr",
           "gradient_translation_max_hartree_per_bohr","torque_max_hartree")
DERIVED=("uncorrected_interaction","bsse_correction","counterpoise_interaction")
TOP_KEYS=("energies_hartree","calculation_audits","roles","combined_gradients_hartree_per_bohr",
          "counterpoise_force_hartree_per_bohr","deliberately_dropped_ghost_gradient_hartree_per_bohr",
          *(s+"_hartree" for s in DERIVED))


def _nuclear_grad(pos,i,real,charges):
    pieces=[[],[],[]]
    if i in real:
        for j in real:
            if j==i:
                continue
            d=[a-b for a,b in zip(pos[i],pos[j])]
            f=-charges[i]*charges[j]/math.dist(pos[i],pos[j])**3
            for k,x in enumerate(d):
                pieces[k].append(f*x)
    return [math.fsum(c) for c in pieces]


def verify(spec,data,cp=None):
    """Fail-closed full typed receipts, with mathematical recomputation at the caller."""
    if cp is None:
        cp=_legacy()
    spec=_normalize(spec,cp)
    head=_header(spec,cp)
    _keys(data,(*head,*TOP_KEYS),"unknown or incomplete counterpoise-gradient receipt fields")
    for key,expected in head.items():
        value=data[key]
        require(type(value) is type(expected) and cp._json(value)==cp._json(expected),
                "counterpoise-gradient exact model, units, solver or frozen input differ: "+key)
    energy,audits,roles=(data[k] for k in ("energies_hartree","calculation_audits","roles"))
    for q in (energy,audits,roles):
        _keys(q,cp.ROLES,"counterpoise-gradient needs all five typed roles")
    n=len(spec["atoms"])
    pos=[[a/cp.BOHR_A for a in at["position_angstrom"]] for at in spec["atoms"]]
    charges=[cp.Z[at["symbol"]] for at in spec["atoms"]]
    g={}
    drop={}
    for name,(active,real) in cp._plans(spec).items():
        _number(energy[name],"nonfinite or boolean role energy")
        r=audits[name]
        _keys(r,AUDIT_KEYS,"unknown or incomplete role energy/AO audit: "+name)
        for k in AUDIT_NUMBERS:
            _number(r[k],"nonfinite or boolean role scalar: "+k)
        nao=len(active)*len(FROZEN_SHELLS[spec["basis"]])
        ne=sum(charges[i] for i in real)
        no=ne//2
        require(r["converged"] is True and type(r["ao_count"]) is int and r["ao_count"]==nao
                and type(r["electron_count"]) is int and r["electron_count"]==ne
                and type(r["n_occupied"]) is int and r["n_occupied"]==no,
                "typed RHF basis/electronic state differs: "+name)
        _indices(r["ao_centre_ids"],active,"typed atom order or AO ownership differs")
        _indices(r["real_atom_ids"],real,"typed real nucleus ownership differs")
        _indices(r["nuclear_charges"],[charges[i] if i in real else 0 for i in active],"typed nuclear charges differ")
        gap=r["homo_lumo_gap_hartree"]
        require((nao==no and gap is None) or (nao>no and _number(gap,"invalid virtual gap")>=.03),
                "missing or invented RHF gap")
        cs=r["centres"]
        require(type(cs) is list and len(cs)==len(active),"incomplete AO centre list")
        for i,centre in zip(active,cs):
            _keys(centre,("id","symbol","ghost","coordinates_bohr","shells"),"unknown AO centre receipt")
            require(type(centre["id"]) is int and centre["id"]==i and centre["ghost"] is (i not in real)
                    and type(centre["symbol"]) is str and centre["symbol"]==spec["atoms"][i]["symbol"],
                    "wrong typed AO identity/ghost flag")
            xyz=_vector(centre["coordinates_bohr"],3,"bad typed AO coordinates")
            require(_maxdiff((xyz,),(pos[i],))<=1e-10,"AO centre moved off the requested fixed geometry")
            shells=centre["shells"]
            base=FROZEN_SHELLS[spec["basis"]]
            require(type(shells) is list and len(shells)==len(base),"incomplete frozen AO shells")
            for sh,(exps,coeff) in zip(shells,base):
                _keys(sh,("angular","kappa","exponents","coefficients"),"unknown AO shell receipt")
                require(type(sh["angular"]) is int and sh["angular"]==0 and
                        type(sh["kappa"]) is int and sh["kappa"]==0,
                        "not the verified spherical s-shell convention")
                e=_vector(sh["exponents"],len(exps),"nonfinite shell exponent")
                c=_vector(sh["coefficients"],len(coeff),"nonfinite shell coefficient")
                require(e==exps and _maxdiff((c,),(coeff,))<2e-12,"frozen basis numeric fingerprint differs")
        role=roles[name]
        _keys(role,ROLE_KEYS,"unknown or incomplete gradient role fields: "+name)
        ghosts=[i for i in active if i not in real]
        for k,q in (("ao_centre_ids",active),("real_atom_ids",real),("ghost_atom_ids",ghosts)):
            _indices(role[k],q,"gradient role ordered ownership differs: "+name)
        cur=_vector(role["local_real_restricted_curvature_eigenvalues_hartree"],(nao-no)*no,"invalid RHF curvature spectrum")
        require(cur==sorted(cur) and (not cur or cur[0]>=CURVATURE_FLOOR)
                and 0<=_number(role["fock_canonical_max_hartree"],"invalid canonical residual")<1e-8
                and 0<=r["frobenius_orbital_gradient"]<1e-8,
                "positive local restricted curvature/stationarity evidence missing")
        field=_array(role["atom_major_gradient_hartree_per_bohr"],n,"invalid finite all-atom gradient")
        require(all(field[i]==[0.,0.,0.] for i in range(n) if i not in active),"own-basis omitted row is nonzero")
        g[name]=field
        drop[name]=[[0.,0.,0.] if i in ghosts else row for i,row in enumerate(field)]
        raw=role["dense_terms_on_ao_centre_ids_hartree_per_bohr"]
        _keys(raw,GRADIENT_COMPONENTS,"unknown or incomplete dense gradient terms")
        terms={k:_array(raw[k],len(active),"nonfinite or invalid dense gradient term: "+k) for k in raw}
        dense=[[math.fsum(v[j][k] for v in terms.values()) for k in range(3)] for j in range(len(active))]
        for j,i in enumerate(active):
            nuclear=terms["real_nuclei_repulsion"][j]
            require(_maxdiff((nuclear,),(_nuclear_grad(pos,i,real,charges),))<2e-10,
                    "real-only nuclear-repulsion gradient is inconsistent")
            if i in ghosts:
                require(terms["attraction_nucleus_motion"][j]==nuclear==[0.,0.,0.],
                        "ghost unexpectedly carries an explicit nuclear-source gradient")
        err=_maxdiff(dense,[field[i] for i in active])
        trans,rot=_translation(field),_torque(pos,field)
        for key,calc,tol in (("analytic_dense_max_hartree_per_bohr",err,NATIVE_DENSE),
                             ("gradient_translation_max_hartree_per_bohr",trans,RIGID_TOL),
                             ("torque_max_hartree",rot,RIGID_TOL)):
            reported=_number(role[key],"invalid magnitude: "+key)
            require(0<=reported<tol and calc<tol and abs(reported-calc)<2e-10,
                    "dense contraction or rigid-invariance receipt inconsistent: "+key)
    for k in DERIVED:
        _number(data[k+"_hartree"],"nonfinite/boolean derived role energy")
    cp.verify(spec,dict(cp._header(spec),energies_hartree=energy,calculation_audits=audits,
                       **{k+"_hartree":data[k+"_hartree"] for k in DERIVED}))
    d,a0,b0,ag,bg=(g[k] for k in cp.ROLES)
    c=_difference(d,ag,bg)
    combined=dict(uncorrected_interaction=_difference(d,a0,b0),bsse_correction=_four(a0,b0,ag,bg),
                  counterpoise_interaction=c)
    _keys(data["combined_gradients_hartree_per_bohr"],DERIVED,"unknown or missing derived gradient")
    for key,calc in combined.items():
        reported=_array(data["combined_gradients_hartree_per_bohr"][key],n,"invalid derived gradient numbers")
        require(_maxdiff(reported,calc)<2e-10,"derived signed gradient arithmetic mismatch: "+key)
    force=_array(data["counterpoise_force_hartree_per_bohr"],n,"invalid counterpoise force")
    require(_maxdiff(force,[[-x for x in row] for row in c])<2e-10 and _translation(c)<3*RIGID_TOL
            and _torque(pos,c)<3*RIGID_TOL,"CP force sign or rigid-motion closure differs")
    wrong=_difference(drop[cp.ROLES[0]],drop[cp.ROLES[3]],drop[cp.ROLES[4]])
    negative=_array(data["deliberately_dropped_ghost_gradient_hartree_per_bohr"],n,"invalid drop-ghost comparison")
    require(_maxdiff(wrong,negative)<2e-10 and _maxdiff(wrong,c)>3e-7,
            "ghost contribution not resolved in the gradient or negative control")
    return data


def _invalid_constant(value):
    raise ValueError("invalid JSON numeric constant: "+value)


def _finite_float(text):
    if len(text)>MAX_NUMBER_LITERAL:
        raise ValueError("counterpoise-gradient JSON floating literal exceeds its bound")
    value=float(text)
    if not math.isfinite(value):
        raise ValueError("counterpoise-gradient JSON floating literal must be finite")
    return value


def _short_integer(text):
    if len(text)>MAX_NUMBER_LITERAL:
        raise ValueError("counterpoise-gradient JSON integer literal exceeds its bound")
    return int(text)


def _preflight_json_depth(text):
    # The byte cap alone does not prevent nested input from reaching the
    # decoder recursion limit. Only delimiters outside quoted strings count.
    quoted=False
    escaped=False
    depth=0
    for char in text:
        if quoted:
            if escaped:
                escaped=False
            elif char=="\\":
                escaped=True
            elif char=='"':
                quoted=False
        elif char=='"':
            quoted=True
        elif char in "[{":
            depth+=1
            if depth>MAX_JSON_DEPTH:
                raise ValueError("counterpoise-gradient JSON nesting exceeds its bound")
        elif char in "]}":
            depth-=1
            if depth<0:
                raise ValueError("counterpoise-gradient JSON has unmatched delimiters")


def _read(path,max_bytes,cp,*,private_receipt=False):
    # The foreign backend cannot direct the caller to read a different path
    # or make the success check block on a FIFO. Ordinary input references can
    # continue to use a supplied symlink to a regular task file.
    flags=os.O_RDONLY|getattr(os,"O_BINARY",0)|getattr(os,"O_NONBLOCK",0)
    if private_receipt:
        flags|=getattr(os,"O_NOFOLLOW",0)
    with os.fdopen(os.open(path,flags),"rb") as f:
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size>max_bytes:
            raise ValueError("counterpoise-gradient JSON must be a bounded regular file")
        raw=f.read(max_bytes+1)
    if len(raw)>max_bytes:
        raise ValueError("counterpoise-gradient JSON exceeds bounded receipt/request size")
    text=raw.decode("utf-8-sig")
    _preflight_json_depth(text)
    try:
        return json.loads(text,object_pairs_hook=cp._unique,parse_constant=_invalid_constant,
                          parse_float=_finite_float,parse_int=_short_integer)
    except RecursionError as exc:
        raise ValueError("counterpoise-gradient JSON decoder recursion exceeded its bound") from exc


def _worker(input_path,output_path):
    try:
        cp=_legacy()
        spec=_normalize(_read(input_path,MAX_REQUEST,cp),cp)
        out=verify(spec,_physical(spec,cp),cp)
        envelope=dict(ok=True,data=out)
    except ImportError:
        envelope=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="PySCF/NumPy gradient backend unavailable"))
    except CounterpoiseGradientError as exc:
        envelope=dict(ok=False,error=dict(code=exc.code,message=str(exc)[:500]))
    except Exception as exc:
        envelope=dict(ok=False,error=dict(code="E_COMPUTE",
            message=("counterpoise-gradient worker refused: "+type(exc).__name__+": "+str(exc))[:500]))
    Path(output_path).write_text(json.dumps(envelope,sort_keys=True,separators=(",",":"),allow_nan=False),encoding="utf-8")
    return 0 if envelope["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    require(sys.platform.startswith(("linux", "win")) and type(timeout) in (int,float) and 1<=timeout<=180,
            "counterpoise-gradient requires CPU and timeout in 1..180 seconds","E_USAGE")
    cp=_legacy()
    try:
        raw=_read(task,MAX_REQUEST,cp) if isinstance(task,(str,os.PathLike)) else task
    except (ValueError,TypeError,OSError) as exc:
        fail("E_INPUT",str(exc)[:500])
    spec=_normalize(raw,cp)
    from .standalone_backend import pyscf_executable
    try:
        py=pyscf_executable(pyscf_python)
    except (OSError,ValueError,TypeError):
        fail("E_ENGINE_MISSING","cannot execute selected counterpoise-gradient PySCF interpreter")
    with tempfile.TemporaryDirectory(prefix="molviz-counterpoise-gradient-") as work:
        root=Path(work)
        job,output,conf=(root/name for name in ("request.json","worker.json","pyscf_config.py"))
        job.write_bytes(cp._json(spec))
        conf.write_text("# stock PySCF settings\n",encoding="ascii")
        env=dict(PATH=os.environ.get("PATH",os.defpath),HOME=work,OMP_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYSCF_CONFIG_FILE=str(conf),
                 PYSCF_TMPDIR=work,TMPDIR=work)
        try:
            done=subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),
                                 "--worker-v1",str(job),str(output)],cwd=work,env=env,
                                 timeout=timeout,check=False,stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            fail("E_TIMEOUT","counterpoise-gradient worker timed out")
        except OSError:
            fail("E_ENGINE_MISSING","cannot execute selected counterpoise-gradient PySCF interpreter")
        try:
            envelope=_read(output,MAX_RECEIPT,cp,private_receipt=True)
            require(type(envelope) is dict and type(envelope.get("ok")) is bool,
                    "wrong counterpoise-gradient worker status receipt")
            if envelope["ok"]:
                _keys(envelope,("ok","data"),"unknown or incomplete success envelope")
                require(done.returncode==0,"uncommitted counterpoise-gradient result")
                return verify(spec,envelope["data"],cp)
            _keys(envelope,("ok","error"),"unknown or partial failure envelope")
            require(done.returncode==1,"uncommitted counterpoise-gradient error")
            error=envelope["error"]
            _keys(error,("code","message"),"wrong typed error")
            require(type(error["code"]) is str and error["code"] in ERROR_CODES and
                    type(error["message"]) is str and 0<len(error["message"])<=500,"unreadable gradient error")
            fail(error["code"],error["message"])
        except CounterpoiseGradientError:
            raise
        except (OSError,ValueError,TypeError,KeyError) as exc:
            fail("E_COMPUTE","counterpoise-gradient worker receipt refused: "+str(exc)[:350])


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker-v1":
        raise SystemExit("internal counterpoise-gradient worker requires --worker-v1 INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
