"""Conventional small-molecule two-layer subtractive QM:QM energy and analytic gradient."""
from __future__ import annotations
from collections import Counter
import math
import numpy as np

BOHR=.529177210903
LOW=("RHF","STO-3G")
HIGH=("MP2","6-31G")
ELEMENTS={"H":(1,1),"C":(6,4),"O":(8,2)}
BOND={"CC":(1.32,1.80),"CH":(.88,1.25),"CO":(1.25,1.64),"HO":(.78,1.18)}
# Detect undeclared covalent-scale contacts, not a general bond inferencer.
NONEDGE={"CC":1.86,"CH":1.28,"CO":1.70,"HH":.77,"HO":1.20,"OO":1.72}
REQUEST="molviz.prototype.gas-qmqm-oniom-bridge/1"

def need(v,m):
    if not v: raise ValueError(m)

def real(x):
    return type(x) in (float,int) and abs(x)<1e10


class ScientificError(ValueError):
    pass


def physical(ok,message):
    if not ok:
        raise ScientificError(message)

def connect(vertices,edges):
    s=set(vertices)
    if not s:return False
    x=next(iter(s)); seen={x}; todo=[x]
    near={v:set() for v in s}
    for a,b in edges:
        if a in s and b in s:
            near[a].add(b);near[b].add(a)
    while todo:
        t=todo.pop()
        for y in near[t]-seen:
            seen.add(y);todo.append(y)
    return seen==s

def normalize(t):
    need(type(t) is dict and set(t)=={"schema","atoms","bonds","model_atoms","hydrogen_link","charge","multiplicity","levels"}
         and t["schema"]==REQUEST,"explicit bounded two-layer ONIOM request required")
    need(type(t["charge"]) is int and t["charge"]==0 and type(t["multiplicity"]) is int and
         t["multiplicity"]==1,"only neutral real/model gas closed-shell singlet")
    lv=t["levels"]
    need(type(lv) is dict and set(lv)=={"low","high"} and lv["low"]==list(LOW) and lv["high"] in [list(LOW),list(HIGH)],
         "allowed levels: RHF/STO-3G low, MP2/6-31G high or exact RHF/STO-3G equality control")
    atoms=t["atoms"]
    need(type(atoms) is list and 6<=len(atoms)<=13,"require 6–13 explicit real H/C/O atoms")
    n=len(atoms)
    symbol=[]
    xyz=[]
    for a in atoms:
        need(type(a) is dict and set(a)=={"symbol","xyz_angstrom"} and type(a["symbol"]) is str and a["symbol"] in ELEMENTS
             and type(a["xyz_angstrom"]) is list and len(a["xyz_angstrom"])==3
             and all(real(x) and abs(x)<25 for x in a["xyz_angstrom"]),"invalid explicit real atom")
        symbol.append(a["symbol"])
        xyz.append(a["xyz_angstrom"])
    R=np.asarray(xyz,dtype=float)
    need(type(t["bonds"]) is list,"explicit real single bond list required")
    edges=[]
    deg=Counter()
    for b in t["bonds"]:
        need(type(b) is list and len(b)==2 and all(type(i) is int and 0<=i<n for i in b) and b[0]!=b[1],
             "bad real single edge")
        c=tuple(sorted(b));need(c not in edges,"duplicate real edge")
        edges.append(c)
        for i in c:deg[i]+=1
    need(connect(range(n),edges),"disconnected real graph is outside covalent bridge scope")
    need(all(deg[i]==ELEMENTS[x][1] for i,x in enumerate(symbol)),"declared closed-shell real graph has wrong valence")
    inside=t["model_atoms"]
    need(type(inside) is list and 3<=len(inside)<n and
         all(type(j) is int and 0<=j<n for j in inside) and len(inside)==len(set(inside)),
         "explicit distinct proper model atom indices required")
    inside=tuple(inside) # do not reorder H/QM tasks or silently choose any H
    S=set(inside);outside=set(range(n))-S
    tag=t["hydrogen_link"]
    need(type(tag) is dict and set(tag)=={"kept_carbon","exterior_carbon","proportion"},"exact explicit proportional H-link declaration required")
    a,b,p=tag["kept_carbon"],tag["exterior_carbon"],tag["proportion"]
    need(type(a) is int and type(b) is int and a in S and b in outside and symbol[a]==symbol[b]=="C",
         "only one real C–C boundary with kept and exterior carbon indices")
    need(real(p) and .57<=p<=.79,"link proportion must be explicitly fixed in [0.57,0.79]")
    cross=[q for q in edges if (q[0] in S)!=(q[1] in S)]
    cut=tuple(sorted((a,b)))
    need(cross==[cut] and connect(S,edges) and connect(outside,edges) and
         not connect(range(n),[q for q in edges if q!=cut]),
         "selected cut must be the only real covalent non-ring bridge across the declared model boundary")
    P=(1.-p)*R[a]+p*R[b]
    for i,j in edges:
        pair="".join(sorted((symbol[i],symbol[j])))
        need(pair in BOND,"unsupported real bond type for all-electron closed-shell test scope")
        lo,hi=BOND[pair]
        need(lo<np.linalg.norm(R[i]-R[j])<hi,"declared real covalent bond length outside tested domain")
    need(.88<np.linalg.norm(P-R[a])<1.22,"proportional C–H cap length outside supported range")
    for j in inside:
        if j!=a:
            floor=.80 if symbol[j]=="H" else 1.25
            need(np.linalg.norm(P-R[j])>floor,"generated link hydrogen collides with a retained atom")
    for i in range(n):
        for j in range(i):
            if (j,i) not in edges:
                z="".join(sorted((symbol[i],symbol[j])))
                need(np.linalg.norm(R[i]-R[j])>NONEDGE[z],"undeclared real covalent-scale contact or collision")
    model=tuple(symbol[x] for x in inside)+("H",)
    need(sum(ELEMENTS[s][0] for s in model)%2==0 and sum(ELEMENTS[s][0] for s in symbol)%2==0,
         "selected real/model composition not an even-electron neutral system")
    return R/BOHR,tuple(symbol),inside,model,a,b,float(p),tuple(lv["high"])

def pull(delta,inside,a,b,γ,n):
    G=np.zeros((n,3))
    G[list(inside)]+=delta[:-1]
    G[a]+=(1.-γ)*delta[-1]
    G[b]+=γ*delta[-1]
    return G

def mol_model(symbol,positions,basis):
    from pyscf import gto
    m=gto.M(atom=list(zip(symbol,positions)),unit="Bohr",basis=basis,charge=0,spin=0,
            cart=False,symmetry=False,verbose=0,max_memory=500,parse_arg=False)
    need(not m.ecp and not m.cart and m.nelectron%2==0 and 0<m.nelectron//2<m.nao_nr()<=44,
         "conventional spherical basis and closed-shell small AO limit required")
    return m


def dense_vo_response(obj,Xvo,ledger):
    """Exact small closed-shell CPHF solve in gradient's canonical MO gauge."""
    from pyscf import ao2mo
    m=obj.mol; mf=obj._scf
    nvir,nocc=Xvo.shape
    occ=np.asarray(mf.mo_occ)
    C=np.asarray(mf.mo_coeff)
    V=C[:,occ==0];O=C[:,occ==2]
    gaps=np.asarray(mf.mo_energy)[occ==0,None]-np.asarray(mf.mo_energy)[None,occ==2]
    d=nvir*nocc
    physical(d<=400 and gaps.min()>.05,"dense VO CPHF scope or gap exceeded")
    eri=ao2mo.general(m,(V,O,V,O),compact=False).reshape(nvir,nocc,nvir,nocc)
    eri_vvoo=ao2mo.general(m,(V,V,O,O),compact=False).reshape(nvir,nvir,nocc,nocc).transpose(0,2,1,3)
    kernel=(4*eri-eri_vvoo-eri.transpose(0,3,2,1)).reshape(d,d)
    mat=np.diag(gaps.ravel())+kernel
    sym=float(np.max(abs(mat-mat.T)))
    physical(sym<=2e-10,"analytic VO response matrix fails hermiticity")
    scale=np.linalg.eigvalsh((mat+mat.T)*.5)
    physical(scale[0]>1e-5 and scale[-1]/scale[0]<=1e7,"ill-conditioned or unstable dense singlet VO response")
    # Check the analytic eri assembly against independent AO effective
    # potential matvecs from the pinned conventional RHF gradient backend.
    oracle=[]
    for q in (np.sin(np.arange(d)+.37),np.cos(np.arange(d)+.21)):
        Y=V@q.reshape(nvir,nocc)@O.T
        W=mf.get_veff(m,Y+Y.T)
        raw=2*(V.T@W@O).ravel()
        oracle.append(float(np.max(abs(raw-kernel@q))))
    physical(max(oracle)<1e-9,"analytic VO kernel differs from AO RHF potential")
    x=np.linalg.solve(mat,-Xvo.ravel())
    residual=float(np.max(abs(mat@x+Xvo.ravel())))
    physical(residual<1e-11,"dense MP2 response equation residual too high")
    P=V.shape[1]+O.shape[1]
    q=np.zeros((P,P));q[nocc:,:nocc]=x.reshape(nvir,nocc)
    q[:nocc,nocc:]=q[nocc:,:nocc].T
    ledger.append(dict(dimension=d,minimum_eigenvalue_hartree=float(scale[0]),condition=float(scale[-1]/scale[0]),
                       hermiticity_error=sym,matched_AO_potential_max_error=max(oracle),linear_residual=residual))
    return q

def native_component(sym,xyz,level,solver):
    from pyscf import mp,scf
    from pyscf.grad import mp2 as mpgrad,rhf as rhfgrad
    tag,basis=level
    m=mol_model(sym,xyz,basis)
    mf=scf.RHF(m);mf.chkfile=None;mf.max_cycle=solver["scf_max_cycles"]
    mf.conv_tol=1e-13;mf.conv_tol_grad=5e-9
    E=float(mf.kernel())
    res=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
    occ=np.asarray(mf.mo_occ); ep=np.asarray(mf.mo_energy)
    gap=float(ep[occ==0].min()-ep[occ==2].max())
    physical(mf.converged and math.isfinite(E) and res<=1e-7,
             f"{tag}/{basis} conventional RHF did not converge within {mf.max_cycle} SCF cycles")
    physical(set(occ.tolist())=={0.,2.} and gap>solver["minimum_rhf_gap_hartree"],
             f"{tag}/{basis} converged RHF reference gap {gap:.9g} Ha is below its required minimum")
    _,_,stable_internal,stable_external=mf.stability(internal=True,external=True,return_status=True,tol=1e-7,nroots=3)
    physical(bool(stable_internal) and bool(stable_external),"real/complex or spin/reference RHF instability")
    corr=0.;denom=None
    if tag=="RHF":
        grad=mf.nuc_grad_method()
        need(type(grad) is rhfgrad.Gradients,"unexpected low RHF analytic derivative kernel")
    else:
        o=mp.MP2(mf,frozen=None)
        need(type(o).__module__=="pyscf.mp.mp2" and o.frozen is None,
             "requires conventional unfrozen restricted MP2")
        Ec,t=o.kernel(with_t2=True)
        corr=float(Ec)
        denom=2.*gap
        physical(denom>.1 and t is not None and np.isfinite(t).all() and corr<=1e-10 and abs(corr)<5.,
             "underresolved or unexpected MP2 amplitudes")
        grad=o.nuc_grad_method()
        need(type(grad) is mpgrad.Gradients and abs(o.e_tot-(E+corr))<1e-10,
             "native correlated total-energy derivative provenance differs")
    response=[]
    if tag=="RHF":
        G=np.asarray(grad.kernel())
    else:
        # This is a single-process proof; no concurrent use of the native
        # gradient module. Restore its original solver even on failure.
        default=mpgrad._response_dm1
        try:
            mpgrad._response_dm1=lambda obj,v:dense_vo_response(obj,v,response)
            G=np.asarray(grad.kernel())
        finally:
            mpgrad._response_dm1=default
        need(len(response)==1,"expected one verified native analytic MP2 response solve")
    need(G.shape==xyz.shape and np.isfinite(G).all(),"invalid analytic component gradient")
    need(np.max(abs(G.sum(axis=0)))<2e-7 and np.max(abs(np.cross(xyz-xyz.mean(axis=0),G).sum(axis=0)))<2e-7,
         "an individual component fails raw force/torque closure")
    return dict(energy=E+corr,scf_energy=E,correlation=corr,gradient=G.tolist(),occupied_mos=np.asarray(mf.mo_coeff[:,occ==2]).tolist(),
                basis=basis,method=tag,nao=m.nao_nr(),electrons=m.nelectron,orbital_gradient_norm=res,
                rhf_gap_hartree=gap,mp2_denominator_gap_hartree=denom,internal_stability=True,external_stability=True,
                scf_cycles=int(mf.cycles),overlap_ao=np.asarray(mf.get_ovlp()).tolist(),
                dense_MP2_CPHF_response=response)

def evaluate(t,solver):
    R,sym,idx,msym,a,b,γ,hi=normalize(t)
    link=(1.-γ)*R[a]+γ*R[b]
    X=np.vstack([R[list(idx)],link])
    large=native_component(sym,R,LOW,solver)
    upper=native_component(msym,X,hi,solver)
    small=native_component(msym,X,LOW,solver)
    d=np.asarray(upper["gradient"])-np.asarray(small["gradient"])
    correction=pull(d,idx,a,b,γ,len(R))
    gradient=np.asarray(large["gradient"])+correction
    tau=np.cross(R-R.mean(axis=0),gradient).sum(axis=0)
    energy=float(large["energy"]+(upper["energy"]-small["energy"]))
    need(np.max(abs(gradient.sum(axis=0)))<4e-7 and np.max(abs(tau))<4e-7,
         "real pullback fails direct raw rigid force/torque conservation")
    return dict(schema=REQUEST,task=t,total_energy_hartree=energy,whole_real_gradient_ha_bohr=gradient.tolist(),
        whole_real_force_ha_bohr=(-gradient).tolist(),true_active_boundary_exterior_correction_ha_bohr=correction[b].tolist(),
        cap_native_high_minus_low_gradient_ha_bohr=d[-1].tolist(),real_shape=t["atoms"],model_positions_bohr=X.tolist(),
        declared_H_link_proportion=γ,model_symbols=list(msym),rank_through_link_jacobian=3,
        real_low=large,model_low=small,model_high=upper,rigid_translation_defect_ha_bohr=float(np.max(abs(gradient.sum(axis=0)))),
        rigid_torque_defect_ha=float(np.max(abs(tau))),kind="subtractive_two_layer_conventional_QM_QM_not_mechanics")
