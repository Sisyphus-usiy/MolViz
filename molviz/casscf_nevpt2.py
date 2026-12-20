"""Two-electron H2 strongly contracted NEVPT2: native and determinant checks."""
from __future__ import annotations
import math

OPTION = "casscf_sc_nevpt2"
FIELD = "sc_nevpt2"
SCHEMA = "molviz.h2-casscf-sc-nevpt2/1"
MODEL = "strongly contracted Dyall partition, state-specific ground singlet"
VERSION = "2.15.1"
MIN_DENOM_HA = 1e-6
NORM_ZERO = 1e-14
ATOL = 2e-9


def requested(opt,method,job,engine):
    x=opt.get(OPTION,False)
    if (type(x) is not bool or OPTION in opt and
            (str(method).strip().upper(),job,engine)!=("CASSCF","sp","pyscf")):
        raise ValueError(OPTION+" requires a boolean on native state-specific CASSCF single point")
    return x


def basis_size(basis):
    return {"6-31g":4,"sto-3g":2}.get(str(basis).strip().lower())


def check_scope(atoms,basis,n,ids):
    if (basis_size(basis) is None or n!=2 or ids!=[1,2] or len(atoms)!=2
            or any(len(a)!=4 or a[0]!="H" for a in atoms)):
        raise ValueError("SC-NEVPT2 only supports H2/CAS(2,2), explicit RHF orbitals [1,2], STO-3G/6-31G")
    if not .60 <= math.dist(atoms[0][1:],atoms[1][1:]) <= 1.20:
        raise ValueError("SC-NEVPT2 audited H2 bond range is [0.60,1.20] angstrom")


def _need(x,text):
    if not x:
        raise ValueError("SC-NEVPT2 "+text)


def _num(x):
    return type(x) in (float,int) and math.isfinite(x)


def _array(x,shape):
    import numpy as np
    if isinstance(x,list):
        def shape_is(q,s):
            if not s:return _num(q)
            return type(q) is list and len(q)==s[0] and all(shape_is(z,s[1:]) for z in q)
        _need(shape_is(x,shape),"witness shape or typed entries")
    a=np.asarray(x)
    _need(a.shape==shape and np.isrealobj(a) and np.isfinite(a).all(),"witness has invalid real arrays")
    return a


def determinant(h,g,ci,eps,energy):
    """Independent two-electron M_s=0 determinant blocks; all energies electronic."""
    import numpy as np
    n=len(h); identity=np.eye(n)
    # h and g are ordinary real chemists' spatial MO integrals (pq|rs).
    H=(np.einsum("pr,qs->pqrs",h,identity)+np.einsum("pr,qs->pqrs",identity,h)
       +g.transpose(0,2,1,3)).reshape(n*n,n*n)
    states=[(p,q) for p in range(n) for q in range(n)]
    I=[i for i,(p,q) in enumerate(states) if p<2 and q<2]
    use=H[np.ix_(I,I)]
    spectrum=np.linalg.eigvalsh(use)
    p=ci.ravel()
    _need(abs(float(np.linalg.norm(p))-1.)<1e-9 and np.max(abs(ci-ci.T))<1e-9 and
          np.max(abs(H-H.T))<1e-10 and np.max(abs(use@p-energy*p))<1e-8 and
          abs(spectrum[0]-energy)<1e-8 and spectrum[1]-energy>1e-7,
          "active singlet, lowest root or determinant residual changed")
    D=ci@ci.T+ci.T@ci
    Fa=h+np.einsum("pqrs,rs->pq",g[:,:,:2,:2],D)-.5*np.einsum("prqs,rs->pq",g[:,:2,:,:2],D)
    _need(eps.shape==(n-2,) and (not eps.size or
          np.max(abs(Fa[2:,2:]-np.diag(eps)))<1e-9),"external orbitals are not pseudocanonical")
    if eps.size>1:
        _need(np.min(np.diff(eps))>1e-7,"ambiguous external Fock energies")
    x=H[:,I]@p
    groups={}
    for j,pq in enumerate(states):
        K=tuple(sorted(k for k in pq if k>=2))
        if K:
            groups.setdefault(K,[]).append(j)
    rows=[]
    for K,J in sorted(groups.items()):
        base=math.fsum(float(eps[k-2]) for k in K)
        B=base*np.eye(len(J))
        if len(K)==1:
            # Dyall active one-electron Hamiltonian on the remaining electron.
            for i,p0 in enumerate(J):
                p,q=states[p0]
                for k,r0 in enumerate(J):
                    r,s=states[r0]
                    if q==s==K[0] and p<2 and r<2:
                        B[i,k]+=h[p,r]
                    elif p==r==K[0] and q<2 and s<2:
                        B[i,k]+=h[q,s]
        G=B-energy*np.eye(len(J))
        minimum=float(np.min(np.linalg.eigvalsh(G)))
        _need(minimum>=MIN_DENOM_HA,"nonpositive or unresolved Dyall denominator")
        v=x[J]; weight=float(v@v)
        if weight>NORM_ZERO:
            denominator=float(v@G@v/weight)
            _need(denominator>=minimum-1e-10,"unsafe Dyall Rayleigh quotient")
            corr=-weight/denominator
        else:
            denominator=None
            corr=0.
        rows.append(dict(external_orbitals=[k+1 for k in K],norm_squared_hartree2=weight,
                         denominator_hartree=denominator,
                         block_minimum_hartree=minimum,correction_hartree=corr))
    total=math.fsum(x["correction_hartree"] for x in rows)
    return rows,total


def solve(mc,mol,mo,ci,casscf_energy,basis):
    """Run native PySCF SC-NEVPT2 on the same optimized CAS. Do not alter its energy."""
    import numpy as np
    from pyscf import mrpt
    _need(mol.nelectron==2 and mc.ncore==0 and mc.ncas==2 and tuple(mc.nelecas)==(1,1)
          and mol.nao_nr()==basis_size(basis),"worker active space outside H2 scope")
    native=mrpt.NEVPT(mc,root=0,density_fit=False)
    # Run native canonicalization explicitly, the exact same operations as kernel(),
    # so the independent determinant check uses the exact pseudocanonical frame.
    X,y,eps=native.canonicalize(mo,ci=ci,cas_natorb=True,verbose=native.verbose)
    try:
        X,y,eps=[np.asarray(z) for z in (X,y,eps)]
        n=mol.nao_nr()
        _array(X,(n,n));_array(y,(2,2));_array(eps,(n,))
        S=mc._scf.get_ovlp()
        U=(mo.T@S@X)
        cross=float(max(np.max(abs(U[:2,2:]),initial=0),np.max(abs(U[2:,:2]),initial=0)))
        ortho=float(np.max(abs(X.T@S@X-np.eye(n))))
        same=float(abs(abs(np.vdot(ci,U[:2,:2]@y@U[:2,:2].T))-1.))
        _need(max(cross,ortho,same)<1e-8,"canonicalization changed CAS subspace or state")
        h=X.T@mc.get_hcore()@X
        ao=mol.intor("int2e",aosym="s1").reshape((n,)*4)
        g=np.einsum("ap,bq,cr,ds,abcd->pqrs",X,X,X,X,ao,optimize=True)
        eN=float(mol.energy_nuc())
        rows,ref=determinant(h,g,y,eps[2:],casscf_energy-eN)
        native.mo_coeff,native.ci,native.mo_energy=X,y,eps
        native.canonicalized=True
        val=float(native.kernel()) # do not manufacture a zero-external control
        _need(near(val,ref) and (ref < -1e-8 if n>2 else val==ref==0.),
              "native/independent mismatch or nonzero proper-space correction was not established")
        return dict(schema=SCHEMA,model=MODEL,basis=str(basis).strip().lower(),backend_version=VERSION,
                    casscf_reference_hartree=casscf_energy,correction_hartree=val,
                    corrected_total_hartree=casscf_energy+val,independent_correction_hartree=ref,
                    nuclear_repulsion_hartree=eN,external_orbital_count=n-2,
                    canonicalization_cross_block_error=cross,canonicalization_orthogonality_error=ortho,
                    canonicalization_ci_overlap_error=same,one_electron_integrals_hartree=h.tolist(),
                    two_electron_integrals_chemist_hartree=g.tolist(),singlet_ci=y.tolist(),
                    external_fock_eigenvalues_hartree=eps[2:].tolist(),groups=rows)
    except np.linalg.LinAlgError as exc:
        raise ValueError("SC-NEVPT2 invalid small determinant operator") from exc


def near(x,y):
    return _num(x) and _num(y) and abs(x-y)<=ATOL


def verify(record,enabled,base_energy,basis,nao):
    if not enabled:
        _need(FIELD not in record,"unrequested result")
        return
    import numpy as np
    try:
        p=record[FIELD]
        n=basis_size(basis)
        _need(type(p) is dict and n in (2,4) and n==nao and
              p["schema"]==SCHEMA and p["model"]==MODEL and p["backend_version"]==VERSION and
              p["basis"]==str(basis).strip().lower() and p["casscf_reference_hartree"]==base_energy
              and _num(base_energy) and p["external_orbital_count"]==n-2,
              "receipt lacks an audited CASSCF reference")
        for k in ("canonicalization_cross_block_error","canonicalization_orthogonality_error",
                  "canonicalization_ci_overlap_error"):
            _need(_num(p[k]) and 0<=p[k]<1e-8,"failed canonicalization identity")
        h=_array(p["one_electron_integrals_hartree"],(n,n))
        g=_array(p["two_electron_integrals_chemist_hartree"],(n,n,n,n))
        ci=_array(p["singlet_ci"],(2,2));eps=_array(p["external_fock_eigenvalues_hartree"],(n-2,))
        en=p["nuclear_repulsion_hartree"]
        _need(_num(en) and .4<en<1.0 and np.max(abs(h-h.T))<1e-10 and all(
            np.max(abs(g-q))<1e-10 for q in (g.swapaxes(0,1),g.swapaxes(2,3),g.transpose(2,3,0,1))),
            "inconsistent active Hamiltonian primitive")
        G,corr=determinant(h,g,ci,eps,base_energy-en)
        val=p["correction_hartree"]
        _need(near(val,corr) and near(p["independent_correction_hartree"],corr)
              and near(p["corrected_total_hartree"],base_energy+val)
              and (corr < -1e-8 if n>2 else val==corr==0.),
              "native correction or fixed nuclear-repulsion total does not match determinant replay")
        _need(type(p["groups"]) is list and len(p["groups"])==len(G),"Dyall block coverage")
        for a,b in zip(p["groups"],G):
            _need(type(a) is dict and set(a)==set(b) and
                  a["external_orbitals"]==b["external_orbitals"] and
                  all(type(k) is int for k in a["external_orbitals"]) and
                  all((a[z] is None if b[z] is None else near(a[z],b[z]))
                    for z in b if z!="external_orbitals"),"Dyall block evidence")
        return p
    except (TypeError,IndexError,KeyError,OverflowError,np.linalg.LinAlgError) as exc:
        raise ValueError("SC-NEVPT2 malformed determinant proof") from exc
