#!/usr/bin/env python3
"""Pure four/six-electron SC-NEVPT2, explicit signed determinant Dyall classes."""
from __future__ import annotations
from contextlib import contextmanager
from itertools import product
from math import fsum
import numpy as np
from pyscf import gto,scf,mcscf,mrpt,fci,lib
from pyscf.mrpt import nevpt2
from pyscf.fci import cistring

if __package__:
    from . import spinfree_mrcisd_kernel as spin_kernel
else:
    import spinfree_mrcisd_kernel as spin_kernel

CLASS={(0,1):"Sr",(1,0):"Si",(2,2):"Sijrs",(2,1):"Sijr",
       (1,2):"Srsi",(0,2):"Srs",(2,0):"Sij",(1,1):"Sir"}
NORM_ZERO=1e-14
DENOM_FLOOR=1e-6
def need(ok,text):
    if not ok:raise ValueError(text)
def ma(x):
    return float(np.max(abs(x),initial=0.))


@contextmanager
def listen_native_class_returns():
    """Observe native production return values without changing computations."""
    saved={k:getattr(nevpt2,k) for k in CLASS.values()}
    rows={}
    def spy(k,fn):
        def call(*args,**kw):
            z=fn(*args,**kw)
            need(k not in rows and isinstance(z,tuple) and len(z)==2,"native class callback changed")
            rows[k]=dict(coupling_norm_squared_hartree2=float(z[0]),correction_hartree=float(z[1]))
            return z
        return call
    try:
        for k,f in saved.items():setattr(nevpt2,k,spy(k,f))
        yield rows
    finally:
        for k,f in saved.items():setattr(nevpt2,k,f)


def occupied_signature(d,n,c):
    w=tuple(int(bool(d&(1<<a)))+int(bool(d&(1<<(a+n)))) for a in range(n))
    return (tuple(i for i in range(c) for _ in range(2-w[i])),
            tuple(i for i in range(c+2,n) for _ in range(w[i])))


def native_fixed_frame(t,W):
    m=gto.M(atom=t["atoms"],basis=t["basis"],charge=0,spin=0,unit="Angstrom",
            cart=False,symmetry=False,verbose=0,parse_arg=False)
    mf=scf.RHF(m)
    mf.chkfile=None;mf.conv_tol=1e-13;mf.conv_tol_grad=1e-9;mf.max_cycle=100
    mf.kernel()
    need(mf.converged,"independent fixed-orbital reference uses an actual closed-shell native RHF initialization")
    c=(m.nelectron-2)//2
    mc=mcscf.CASCI(mf,2,(1,1))
    mc.fcisolver=fci.direct_spin0.FCI(m)
    mc.fcisolver.conv_tol=1e-13
    mc.kernel(W)
    need(mc.converged and mc.ncore==c,"CASCI on the already optimized fixed CASSCF orbitals did not converge")
    nat=mrpt.NEVPT(mc,root=0,density_fit=False)
    X,y,eps=nat.canonicalize(W,ci=mc.ci,cas_natorb=True,verbose=0)
    O=mf.get_ovlp()
    U=W.T@O@X
    labels=np.asarray([0 if i<c else 1 if i<c+2 else 2 for i in range(m.nao_nr())])
    bad=labels[:,None]!=labels[None,:]
    sub=U[c:c+2,c:c+2]
    overlap=abs(float(np.vdot(mc.ci,sub@np.asarray(y)@sub.T)))
    defect=max(ma(U[bad]),ma(X.T@O@X-np.eye(len(X))),abs(1-overlap))
    need(defect<2e-8,"native pseudocanonicalization changed declared orbital spaces or physical CAS reference")
    original=(X,np.asarray(y),np.asarray(eps))
    nat.mo_coeff,nat.ci,nat.mo_energy=original
    nat.canonicalized=True
    old={k:getattr(nevpt2,k) for k in CLASS.values()}
    with listen_native_class_returns() as rows:
        actual=float(nat.kernel())
    need(set(rows)==set(CLASS.values()) and all(getattr(nevpt2,k) is fn for k,fn in old.items()),
         "native class receipts incomplete or observer restoration failed")
    need(abs(actual-fsum(d["correction_hartree"] for d in rows.values()))<2e-12,
         "three-orbital-space native class sum does not match native SC-NEVPT2 total")
    report=dict(native_cas_energy_hartree=float(mc.e_tot),native_SC_NEVPT2_correction_hartree=actual,
                canonicalization_active_state_and_blocks_defect=defect,actual_native_classes=rows,
                canonicalization_overlap=overlap,orbitals=X.tolist(),orbital_energies_hartree=eps.tolist(),
                native_canonical_CI=y.tolist())
    return m,original,report


def build_state(S,ci):
    # Native CAS coefficient → explicit full determinant convention. Native
    # indexed string order, actual signed overlap and residual checked below.
    cas=tuple(int(x) for x in cistring.make_strings(range(2),1))
    c=S.core;n=S.n
    inert=(1<<c)-1
    vec=np.zeros(len(S.ds))
    for u,v in product(range(len(cas)),repeat=2):
        a=inert|(cas[u]<<c);b=inert|(cas[v]<<c)
        vec[S.idx[a|(b<<n)]]=ci[u,v]
    need(abs(np.linalg.norm(vec)-1.)<2e-10 and ma(S.raise_spin@vec)<2e-9,"canonical singlet reference fails exact-spin embedding")
    return vec


def contract_block(v,G):
    """Strongly contracted Rayleigh denominator; certify a block, not just its tested direction."""
    weight=float(v@v)
    minimum=float(np.linalg.eigvalsh(G)[0])
    if weight<=NORM_ZERO:
        return (weight,minimum,None,0.)
    d=float(v@G@v/weight)
    need(d>=minimum-1e-10 and minimum>DENOM_FLOOR and d>DENOM_FLOOR,
         "nonpositive or unresolved Dyall denominator in a nonzero explicit perturber")
    return (weight,minimum,d,-weight/d)


def brillouin_span_audit(S,rows,v,p,c,n):
    """On Sr/Si neutral-singlet subspaces check actual orbital tangent spanning."""
    Z={}
    for (holes,virt),J in rows.items():
        if (len(holes),len(virt))==(0,1):
            tags=[(virt[0],a) for a in range(c,c+2)]
            name="Sr"
        elif (len(holes),len(virt))==(1,0):
            tags=[(a,holes[0]) for a in range(c,c+2)]
            name="Si"
        else:
            continue
        X=np.column_stack([(S.ops[l]@v)[J] for l in tags])
        Q=S.s2[J,:][:,J].toarray()
        hel,Us=np.linalg.eigh(Q)
        sing=Us[:,hel<.5]
        sv=np.linalg.svd(X,compute_uv=False)
        rank=int(sum(sv>1e-8))
        weight=float(p[J]@p[J])
        grad=2.*(X.T@p[J])
        norm=float(np.linalg.norm(p[J]))
        bound=(float(np.linalg.norm(grad))/(2.*float(sv[-1])) if rank==sing.shape[1]==len(tags) else None)
        need(mae_safe(Q@X)<2e-9 and mae_safe(sing@(sing.T@p[J])-p[J])<2e-9,
             "single-like Dyall block did not close under physical singlet")
        if bound is not None:
            need(norm<=bound+2e-10,"signed orbital-stationarity span bound failed")
        Z.setdefault(name,[]).append(dict(
          holes=[i+1 for i in holes],virt=[i+1 for i in virt],rank=rank,singlet_dimension=sing.shape[1],
          min_singular_value=float(sv[-1]),actual_reference_orbital_projected_gradient_norm=float(np.linalg.norm(grad)),
          actual_coupling_amplitude_norm=norm,rigorous_in_exact_arithmetic_norm_bound_from_stationarity=bound))
    return Z


def mae_safe(G):
    return float(np.max(abs(G),initial=0.))

def independent(m,W,ci,eps,baseline,S):
    h,g=spin_kernel.integrals(m,W)
    v=build_state(S,ci)
    n=S.n;c=S.core
    D=np.asarray([[v@(S.ops[p,q]@v) for q in range(n)] for p in range(n)])
    need(abs(float(np.trace(D))-m.nelectron)<2e-9 and ma(D-D.T)<2e-9,"independent reference 1RDM trace or hermiticity failed")
    need(abs(sum(np.linalg.eigvalsh(D[c:c+2,c:c+2]))-2.0)<2e-9 and
         ma(D[:c,:c]-2*np.eye(c))<2e-9 and ma(D[c+2:,c+2:])<2e-9,"not a closed-inactive/empty-external CAS reference")
    F=h+np.einsum("pqrs,rs->pq",g,D)-.5*np.einsum("prqs,rs->pq",g,D)
    semicans=[]
    for labels in (list(range(c)),list(range(c+2,n))):
        semicans.append(ma(F[np.ix_(labels,labels)]-np.diag(eps[labels])))
    need(max(semicans)<2e-9,"explicit generalized Fock does not verify native fixed semicanonical levels")

    H=S.hamiltonian(h,g).toarray()
    h0=np.zeros_like(h);g0=np.zeros_like(g)
    active=np.asarray(list(range(c,c+2)))
    aa=np.ix_(active,active);aaaa=np.ix_(active,active,active,active)
    h0[aa]=h[aa]
    g0[aaaa]=g[aaaa]
    core=0.
    for i in range(c):
        h0[aa]+=2*g[np.ix_(active,active,[i],[i])][:,:,0,0]-g[np.ix_(active,[i],active,[i])][:,0,:,0]
        core+=2*h[i,i]
        for j in range(c):
            core+=2*g[i,i,j,j]-g[i,j,j,i]
        h0[i,i]=eps[i]
    for a in range(c+2,n):
        h0[a,a]=eps[a]
    additive=core-2*sum(eps[:c])
    dyall=S.hamiltonian(h0,g0).toarray()+additive*np.eye(len(S.ds))
    e0=float(v@H@v);nuc=float(m.energy_nuc())
    need(abs(e0+nuc-baseline)<3e-9,"fixed singlet CAS energy does not match independent parent")
    labels={}; active_i=[]
    signatures=[]
    for i,d in enumerate(S.ds):
        k=occupied_signature(d,n,c);signatures.append(k)
        if k==((),()):
            active_i.append(i)
        else:
            labels.setdefault(k,[]).append(i)
    B=H[np.ix_(active_i,active_i)]
    e=np.linalg.eigvalsh(B)
    need(abs(e[0]-e0)<2e-9 and e[1]-e[0]>1e-7 and ma(B@v[active_i]-e0*v[active_i])<2e-9,
         "fixed canonical CI is not the isolated lowest CAS root")
    identities=ma(dyall@v-e0*v)
    full_block_error=0.
    for K,J in labels.items():
        rest=[j for j in range(len(S.ds)) if signatures[j]!=K]
        full_block_error=max(full_block_error,ma(dyall[np.ix_(J,rest)]),ma(dyall[np.ix_(rest,J)]))
    need(identities<2e-9 and full_block_error<1e-10,"Dyall equality on parent or orbital-pattern invariance failed")
    need(ma(H-H.T)<2e-10 and ma(dyall-dyall.T)<2e-10 and
         ma(S.s2@dyall-dyall@S.s2)<2e-9,"explicit Dyall operator lost hermiticity or singlet invariance")
    p=H@v-e0*v
    sectors={k:[] for k in CLASS.values()}; forbidden=[]
    dropbound=0.; all_min=1e8
    for (holes,virt),J in labels.items():
        weight=float(p[J]@p[J])
        if (len(holes),len(virt)) not in CLASS:
            forbidden.append(weight)
            continue
        block=dyall[np.ix_(J,J)]-e0*np.eye(len(J))
        weight,minimum,denominator,correction=contract_block(p[J],block)
        all_min=min(all_min,minimum)
        if denominator is None:
            need(minimum>DENOM_FLOOR,"small configured numerical cutoff could mask unsupported Dyall energies")
            dropbound+=weight/minimum
        detail=dict(holes_one_based=[i+1 for i in holes],virtuals_one_based=[i+1 for i in virt],
            active_electrons_at_target=2+len(holes)-len(virt),determinants=len(J),norm_squared_hartree2=weight,
            dyall_block_min_denominator_hartree=minimum)
        detail.update(rayleigh_denominator_hartree=denominator,correction_hartree=correction,
                      centered_dyall_block=block.tolist(),signed_projected_coupling_hartree=p[J].tolist())
        sectors[CLASS[len(holes),len(virt)]].append(detail)
    need(max(forbidden,default=0.)<1e-20,"one/two-body perturbation left the eight SC classes")
    native_zeros_sum=fsum(max(0.,w) for w in forbidden)
    sector_sum={k:dict(norbital_patterns=len(rows),nonzero_perturbers=sum(d["rayleigh_denominator_hartree"] is not None for d in rows),
                      coupling_norm_squared_hartree2=fsum(d["norm_squared_hartree2"] for d in rows),
                      correction_hartree=fsum(d["correction_hartree"] for d in rows),
                      min_active_block_denominator_hartree=min((d["dyall_block_min_denominator_hartree"] for d in rows 
                      if d['rayleigh_denominator_hartree'] is not None),default=None))
                for k,rows in sectors.items()}
    W=fsum(x['coupling_norm_squared_hartree2'] for x in sector_sum.values())
    need(abs(W+native_zeros_sum-float(p@p))<3e-10 and all(x["correction_hartree"]<=0 for x in sector_sum.values()),
         "orthogonal perturber norm conservation or correction sign failed")
    tot=fsum(d['correction_hartree'] for d in sector_sum.values())
    output=dict(independent_total_hartree=tot,independent_classes=sector_sum,independent_perturbers=sectors,
          min_dyall_denominator_hartree=min((v['min_active_block_denominator_hartree'] for v in sector_sum.values() 
                                           if v['min_active_block_denominator_hartree'] is not None),default=None),
          independent_pseudocanonical_block_error=max(semicans),independent_dyall_on_cas_residual=identities,
          positive_dyall_floor_all_enumerated_perturber_patterns_hartree=all_min,
          summed_discarded_class_correction_absolute_upper_bound_hartree=dropbound,
          single_like_brillouin_span=brillouin_span_audit(S,labels,v,p,c,n),
          independent_explicit_numerical_forbidden_class_weight=native_zeros_sum,
          dyall_external_class_block_offdiagonal=full_block_error,
          determinant_FCI_sector_dimension=len(S.ds),CASSCF_fixed_electronic_energy_hartree=e0,
          isolated_reference_gap_hartree=float(e[1]-e[0]),all_contributions_nonpositive=True)
    return output



def compute(t):
    # A true stationary ground CASSCF reference, followed by fixed CASCI,
    # block-preserving semicanonicalization and second order correlation only.
    m,W,T=spin_kernel.prepare(t)
    mol,frame,native=native_fixed_frame(t,W)
    need(mol.nelectron==m.nelectron and mol.nelectron in (4,6) and mol.nao_nr()==m.nao_nr()<=8 and T["inactive_pairs"]>0,
         "unsupported strongly contracted fixed CASSCF ground-singlet model")
    need(abs(native["native_cas_energy_hartree"]-T["total_energy"])<3e-9,"fixed-frame native CASCI changed optimized CASSCF parent energy")
    S=spin_kernel.Space(mol.nao_nr(),mol.nelectron,2)
    result=independent(mol,*frame,T["total_energy"],S)
    return dict(reference=T,canonical_and_native=native,derivation=result,ao_overlap=mol.intor_symmetric("int1e_ovlp").tolist())
