#!/usr/bin/env python3
"""Pure bounded frozen-CASSCF-orbital variational uncontracted spin-free MR-CISD."""
from __future__ import annotations

from itertools import combinations,product
from fractions import Fraction
from functools import reduce
from math import gcd,lcm
import numpy as np
from scipy import sparse,linalg


class ElectronicReferenceError(ValueError):
    pass


def ref_gate(ok,message):
    if not ok:
        raise ElectronicReferenceError(message)


def gate(b,msg):
    if not b:
        raise ValueError(msg)


def mae(x):
    return float(np.max(abs(x),initial=0.))


def spinstrings(n,k):
    # Deliberately keep combinations lexicographic by occupied indices.
    return tuple(sum(1<<i for i in q) for q in combinations(range(n),k))


def determinant(n,a,b):
    return tuple(x|(y<<n) for x,y in product(spinstrings(n,a),spinstrings(n,b)))


def one_move(d,p,q):
    """Exact a†_p a_q in ordered spin orbitals α0..αn−1,β0..βn−1."""
    bitq=1<<q
    if d&bitq==0:
        return None
    w=d^bitq
    bitp=1<<p
    if w&bitp:
        return None
    exp=((d&(bitq-1)).bit_count()+(w&(bitp-1)).bit_count())&1
    return w|bitp,1-2*exp


def transition(ds,index,ops):
    I=[];J=[];V=[]
    for k,d in enumerate(ds):
        for p,q in ops:
            t=one_move(d,p,q)
            if t is not None:
                e,v=t
                I.append(index[e]);J.append(k);V.append(v)
    return sparse.csr_matrix((V,(I,J)),shape=(len(index),len(ds)),dtype=np.float64)


def primitive(v):
    g=reduce(gcd,v,0)
    if g:
        sign=1 if next(c for c in v if c)>0 else -1
        return [sign*x//g for x in v]
    return v


def exact_echelon(vectors):
    """Integer elimination; only nonzero cross multiplication and gcd scaling."""
    D={}
    for w in vectors:
        v=primitive([int(x) for x in w])
        for i,p in sorted(D.items()):
            if v[i]:
                r=p[i];q=v[i]
                v=primitive([r*x-q*y for x,y in zip(v,p)])
        if any(v):
            j=next(i for i,x in enumerate(v) if x)
            gate(j not in D,"duplicate exact pivot")
            D[j]=v
    return D


def exact_null(A):
    mat=np.asarray(A)
    E=exact_echelon(mat)
    n=A.shape[1]
    N=[]
    for j in sorted(set(range(n))-set(E)):
        v=[Fraction(int(i==j)) for i in range(n)]
        for k,row in sorted(E.items(),reverse=True):
            v[k]=-sum(row[i]*v[i] for i in range(k+1,n))/row[k]
        d=lcm(*(x.denominator for x in v))
        N.append(primitive([int(d*x) for x in v]))
    B=np.asarray(N,dtype=np.int64).reshape(len(N),n).T
    gate(not np.any(mat@B),"constructed integer null space does not solve native integer spin-raising equations")
    return B


def rank_basis(C):
    if C.size==0:
        z=np.zeros((C.shape[0],0))
        return z,z.astype(np.int64),None,None
    D=exact_echelon(C.T)
    rank=len(D)
    exact=np.asarray([c for _,c in sorted(D.items())],dtype=np.int64).reshape(rank,C.shape[0]).T
    gate(not rank or mae(exact)<10**8,"integer rank basis exceeds safe dense comparison range")
    # Original integer generator images are nonzero. Normalize columns for a
    # scale-stable floating gap, then require agreement with the exact rank.
    norms=np.linalg.norm(C,axis=0)
    gate(min(norms)>0.,"unexpected zero column in integer span")
    U,s,_=linalg.svd(C/norms,full_matrices=False,lapack_driver="gesvd")
    hi=float(s[rank-1]) if rank else None
    low=float(s[rank]) if rank<len(s) else 0.
    gate((hi is None or hi>1e-5) and low<5e-10,"exact integer rank and numerical orthogonalization disagree")
    gate(mae(exact-U[:,:rank]@(U[:,:rank].T@exact))<1e-8,"floating rank basis misses exact generated space")
    return U[:,:rank],exact,hi,low


class Space:
    def __init__(self,n,ne,na):
        self.n=n;self.ne=ne;self.na=na
        self.nocc=ne//2;self.core=(ne-na)//2;self.ca=None
        self.ds=determinant(n,self.nocc,self.nocc)
        self.idx={d:i for i,d in enumerate(self.ds)}
        plus=determinant(n,self.nocc+1,self.nocc-1)
        self.raise_spin=transition(self.ds,{d:i for i,d in enumerate(plus)},[(p,p+n) for p in range(n)])
        self.s2=(self.raise_spin.T@self.raise_spin).tocsr()
        self.ops={(p,q):transition(self.ds,self.idx,[(p,q),(p+n,q+n)]) for p,q in product(range(n),repeat=2)}
        self.groups={}
        self.occ=[]
        mask=(1<<n)-1
        for i,d in enumerate(self.ds):
            x=d&mask;y=d>>n
            k=tuple(int(bool(x&(1<<p)))+int(bool(y&(1<<p))) for p in range(n))
            self.groups.setdefault(k,[]).append(i)
            self.occ.append(k)
        self.pos={k:np.asarray(v) for k,v in self.groups.items()}
        self.rsds={}
        for p,q in self.ops:
            if p==q:continue
            for key,inds in self.pos.items():
                if key[q]==0 or key[p]==2:
                    continue
                w=list(key);w[p]+=1;w[q]-=1;nt=tuple(w)
                other=self.pos[nt]
                M=self.ops[p,q][other,:][:,inds].toarray().astype(np.int64)
                if np.any(M):
                    self.rsds.setdefault(key,[]).append((nt,M))
        self.reference={}
        self.reference_exact={}
        full={}
        for k,ids in self.pos.items():
            G=self.s2[ids,:][:,ids].toarray()
            ev,U=np.linalg.eigh(G)
            sing=ev<0.5
            gate(np.max(abs(ev[sing]),initial=0.)<3e-12 and np.min(ev[~sing],initial=2.)>1.99,
                 "unresolved exact spin eigenvalues in occupation block")
            Q=U[:,sing]
            R=self.raise_spin[:,ids]
            exact=exact_null(R[np.unique(R.nonzero()[0]),:].toarray().astype(np.int64))
            gate(exact.shape[1]==Q.shape[1],"integer spin kernel rank disagrees with numerical S²")
            if Q.shape[1]:
                full[k]=Q
                if all(v==2 for v in k[:self.core]) and all(v==0 for v in k[self.core+na:]):
                    self.reference[k]=Q
                    self.reference_exact[k]=exact
        gate(self.reference,"empty closed-core active reference singlet set")
        self.full=full

    def span(self,exact_span):
        G={k:[U] for k,U in exact_span.items()}
        for k,U in exact_span.items():
            for out,M in self.rsds.get(k,[]):
                V=M@U
                if V.size:
                    keep=np.any(V,axis=0)
                    if np.any(keep):
                        G.setdefault(out,[]).append(V[:,keep])
        result={}
        exact={}
        lower=[];upper=[]
        for k,v in G.items():
            Q,B,lo,hi=rank_basis(np.column_stack(v))
            if Q.shape[1]:
                result[k]=Q;exact[k]=B
            if lo is not None:lower.append(lo)
            if hi is not None:upper.append(hi)
        return result,exact,dict(nonzero_min_singular_value=min(lower),discarded_max_singular_value=max(upper,default=0.),
                          preorthogonalization_columns=sum(sum(y.shape[1] for y in v) for v in G.values()),
                          exact_integer_rank=sum(y.shape[1] for y in exact.values()))

    def matrix(self,space):
        V=np.zeros((len(self.ds),sum(u.shape[1] for u in space.values())))
        j=0
        for k in sorted(space):
            U=space[k];d=U.shape[1]
            V[self.pos[k],j:j+d]=U
            j+=d
        return V

    def raw_SD_selection(self):
        n=self.n
        inactive=(1<<self.core)-1
        external=((1<<n)-1)^((1<<(self.core+self.na))-1)
        keep=[]
        exact_cas=[i for k in self.reference for i in self.pos[k]]
        for j,d in enumerate(self.ds):
            a=d&((1<<n)-1);b=d>>n
            d1=max(self.core-(a&inactive).bit_count(),(a&external).bit_count())
            d2=max(self.core-(b&inactive).bit_count(),(b&external).bit_count())
            accept=d1+d2<=2
            nearest=min((d^self.ds[i]).bit_count()//2 for i in exact_cas)
            # Here every permitted even-electron CAS spatial occupation has a
            # nonempty singlet subspace. The enumeration still uses every Ms0
            # determinant of each CAS spatial occupation, not only one CI root.
            gate(accept is (nearest<=2),"raw determinant union count disagrees with exhaustive distance")
            if accept:keep.append(j)
        raw=np.asarray(keep,dtype=int)
        notraw=np.setdiff1d(np.arange(len(self.ds)),raw)
        leak=self.s2[notraw,:][:,raw]
        details=dict(raw_determinant_union_dimension=int(len(raw)),spin_squared_leakage_entries=int(leak.nnz),
                     spin_squared_leakage_max_abs=float(np.max(abs(leak.data),initial=0)),
                     raw_not_full=bool(len(notraw)))
        if leak.nnz:
            i,j=leak.nonzero();i0=int(i[0]);j0=int(j[0])
            details["exhibited_spin_leakage"]={
                "inside_bits":int(self.ds[raw[j0]]),"outside_bits":int(self.ds[notraw[i0]]),
                "inside_spatial_occupation":list(self.occ[raw[j0]]),"outside_spatial_occupation":list(self.occ[notraw[i0]]),
                "s2_integer_element":int(leak[i0,j0])}
        return raw,notraw,details

    def hamiltonian(self,h,g):
        # 1/2 Σ(pq|rs)[E_pq E_rs - δ_qr E_ps], using a very
        # different operator order from the independent native CI contraction.
        n=self.n
        H=sparse.csr_matrix((len(self.ds),len(self.ds)),dtype=float)
        htilde=h-.5*np.einsum('pqqs->ps',g)
        for p,q in self.ops:
            E=self.ops[p,q]
            H+=htilde[p,q]*E
            V=sparse.csr_matrix(H.shape,dtype=float)
            for r,s in self.ops:
                c=g[p,q,r,s]
                if c!=0.:
                    V+=c*self.ops[r,s]
            H+=.5*(E@V)
        return H


def prepare(t):
    from pyscf import gto,scf,mcscf,fci
    gate(type(t) is dict and set(t)=={"basis","atoms","cas_electrons","active_seed_one_based"},"explicit neutral frozen-orbital MRCISD task required")
    gate(t["basis"] in ("STO-3G","6-31G") and type(t["atoms"]) is list and 2<=len(t["atoms"])<=6,
         "tiny conventional spherical basis domain")
    gate(type(t["cas_electrons"]) is int and t["cas_electrons"]==2,"only CAS(2,2) seed in this proof")
    gate(all(type(q) is list and len(q)==2 and q[0] in ("H","Li","Be") and isinstance(q[1],list) and len(q[1])==3
             and all(type(x) in (float,int) and abs(x)<10 for x in q[1]) for q in t["atoms"]),"explicit small ordinary real H/Li/Be molecule required")
    R=np.asarray([x[1] for x in t["atoms"]])
    gate(min(np.linalg.norm(R[i]-R[j]) for i,j in combinations(range(len(R)),2))>.5,"colliding real geometry")
    m=gto.M(atom=t["atoms"],basis=t["basis"],unit="Angstrom",charge=0,spin=0,cart=False,verbose=0,
            symmetry=False,parse_arg=False)
    n=m.nao_nr();ne=m.nelectron
    gate(ne in (2,4,6) and 2<n<=8 and len(determinant(n,ne//2,ne//2))<=1225,"electrons, spatial orbitals or bounded determinant count exceeded")
    active=t["active_seed_one_based"]
    c=(ne-2)//2
    gate(type(active) is list and len(active)==2 and all(type(i) is int and c<i<=n for i in active) and len(set(active))==2,
         "strict explicit two active RHF-orbital seed excluding mandatory initially closed core")
    mf=scf.RHF(m)
    mf.chkfile=None;mf.conv_tol=1e-13;mf.conv_tol_grad=3e-9;mf.max_cycle=100
    mf.kernel()
    ref_gate(mf.converged and np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ))<2e-7,"initial real closed-shell RHF unconverged")
    mc=mcscf.CASSCF(mf,2,(1,1))
    mc.fcisolver=fci.direct_spin0.FCI(m)
    mc.conv_tol=1e-12;mc.conv_tol_grad=4e-8;mc.max_cycle_macro=100
    seed=mcscf.sort_mo(mc,mf.mo_coeff,active,base=1)
    mc.kernel(seed)
    O=mf.get_ovlp()
    def native_refs(driver):
        W0=driver.mo_coeff
        cas_spin0=float(driver.fcisolver.spin_square(driver.ci,2,(1,1))[0])
        dm1,dm2=driver.fcisolver.make_rdm12(driver.ci,2,(1,1))
        orbital_grad0=float(np.linalg.norm(driver.get_grad(mo_coeff=W0,casdm1_casdm2=(dm1,dm2))))
        return W0,cas_spin0,orbital_grad0
    W,cas_spin,orbital_grad=native_refs(mc)
    route="conventional-one-step"
    if not mc.converged or orbital_grad>=3e-7:
        # Same branch as the current orbitals, with native second order
        # CASSCF solve; no alternative active seed selection inside this route.
        saved=mc
        mc=mc.newton()
        mc.conv_tol=1e-12
        mc.conv_tol_grad=2e-8
        mc.max_cycle_macro=70
        mc.kernel(W,ci0=saved.ci)
        W,cas_spin,orbital_grad=native_refs(mc)
        route="conventional-one-step-then-native-newton-refinement"
    ov=np.linalg.svd(seed[:,c:c+2].T@O@W[:,c:c+2],compute_uv=False)
    ic=np.linalg.svd(seed[:,:c].T@O@W[:,:c],compute_uv=False)
    ref_gate(mc.converged and orbital_grad<3e-7 and mae(W.T@O@W-np.eye(n))<1e-9 and abs(cas_spin)<1e-9,
         f"CASSCF reference not resolved: converged={mc.converged}; orbital-gradient={orbital_grad:.9g}; S2={cas_spin:.9g}; MO metric defect={mae(W.T@O@W-np.eye(n)):.9g}")
    ref_gate(float(np.min(ov,initial=1.))>.72 and float(np.min(ic,initial=1.))>.72,f"CASSCF optimization changed declared starting orbital character (active={np.min(ov,initial=1.):.9g}; inactive={np.min(ic,initial=1.):.9g})")
    cpass=dict(orbital_solver_route=route,electrons=ne,spatial_orbitals=n,inactive_pairs=c,converged=True,total_energy=float(mc.e_tot),
               initial_RHF_energy=float(mf.e_tot),seed_active_min_overlap=float(np.min(ov,initial=1.)),
               seed_inactive_min_overlap=float(np.min(ic,initial=1.)),orbital_gradient_norm=orbital_grad,
               reference_spin_squared=cas_spin,nuclear_repulsion=float(m.energy_nuc()),CASSCF_MOs=W.tolist())
    return m,W,cpass


def integrals(m,W):
    ao=m.intor_symmetric("int1e_kin")+m.intor_symmetric("int1e_nuc")
    ec=m.intor("int2e",aosym="s1")
    return (W.T@ao@W,np.einsum("ap,bq,cr,ds,abcd->pqrs",W,W,W,W,ec,optimize="greedy"))


def run(t):
    m,W,receipt=prepare(t)
    h,g=integrals(m,W)
    n=m.nao_nr();ne=m.nelectron
    S=Space(n,ne,2)
    ref=S.matrix(S.reference)
    step1,x1,d1=S.span(S.reference_exact)
    step2,x2,d2=S.span(x1)
    U=S.matrix(step1);V=S.matrix(step2);Q=S.matrix(S.full)
    H=S.hamiltonian(h,g)
    raw,out,diag=S.raw_SD_selection()
    H0=H.toarray()
    gate(mae(H0-H0.T)<1e-10 and mae((S.s2@H-H@S.s2).toarray())<1e-10,
         "explicit spin-free Hamiltonian is non-Hermitian or fails full [H,S²] test")
    gate(all(mae(U0.T@U0-np.eye(U0.shape[1]))<1e-11 and mae(S.raise_spin@U0)<1e-11 for U0 in (ref,U,V,Q)),
         "computed spaces fail orthogonalization or explicit spin-raising check")
    gate(mae(V[out])<1e-11 and mae(ref-V@(V.T@ref))<1e-11 and mae(U-V@(V.T@U))<1e-11,
         "spin-free SD trial space is not within the determinant union or lost its predecessor")
    e={}; E=float(m.energy_nuc())
    for key,X in (("reference",ref),("singles",U),("sd",V),("full_singlet",Q)):
        F=X.T@(H@X)
        en,Y=np.linalg.eigh((F+F.T)*.5)
        e[key]=(en+E, X@Y)
    a,b,c,d=(e[k][0] for k in ("reference","singles","sd","full_singlet"))
    for high,low in ((a,b),(b,c),(c,d)):
        gate(np.min(high-low[:len(high)],initial=0.)>-5e-10,"ordered singlet variational nesting above FCI/under CAS failed")
    gate(abs(a[0]-receipt["total_energy"])<3e-9,"explicit fixed-orbital CAS cannot reconstruct converged CASSCF reference root")
    phi=e["sd"][1][:,0]; res=H@phi-(e["sd"][0][0]-E)*phi
    dims=dict(ms0_determinants=len(S.ds),singlet_CAS=ref.shape[1],singlet_MRCIS=U.shape[1],singlet_MRCISD=V.shape[1],full_singlet_FCI=Q.shape[1])
    if ne==2:
        gate(dims["singlet_MRCISD"]==dims["full_singlet_FCI"] and mae(c-d)<5e-9,"two-electron exact FCI recovery failed")
    result=dict(request=t,reference=receipt,dimensions=dims,space_construction=dict(singles=d1,doubles=d2,reference_integer_kernel=True),
                raw_determinant_union=diag,
                state_energies={k:array[0][:6].tolist() for k,array in e.items()},
                MRCISD_minus_FCI_ground_energy_hartree=float(c[0]-d[0]),
                CASSCF_minus_MRCISD_ground_energy_hartree=float(a[0]-c[0]),
                spin_raising_MRCISD_max_abs=mae(S.raise_spin@V),sd_orthonormality_max_abs=mae(V.T@V-np.eye(V.shape[1])),
                residual_full_space_ground_hartree=float(np.linalg.norm(res)),
                residual_inside_SD_space_ground_hartree=float(np.linalg.norm(V.T@res)),
                max_inherited_reference_projection_error=mae(ref-V@(V.T@ref)))
    cache=dict(determinants=np.asarray(S.ds,dtype=np.uint64),Araise=S.raise_spin.toarray(),H=H0,
       reference_cas=ref,orbital=W,h1=h,g2=g,spacesinglet_SD=V,spacesinglet_full=Q,
       ao_overlap=m.intor_symmetric("int1e_ovlp"),projected_cas_electronic=ref.T@(H@ref),
       projected_sd_electronic=V.T@(H@V),projected_singles_electronic=U.T@(H@U),
       first_order_reference_image_leakage=mae(H@ref-V@(V.T@(H@ref))))
    return result,cache

