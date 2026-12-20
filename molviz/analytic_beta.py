"""Fixed-nuclei RHF static beta through the variational 2n+1 identity."""
import math
from itertools import combinations_with_replacement, permutations
PIN="2.15.1"
SOLVER="analytic-rhf-2n1-v1"
OPTION="hyperpolarizability_tensor_solver"
SCHEMA="molviz.rhf-static-first-hyperpolarizability-2n1/1"
AXES=((1,0,0),(0,1,0),(0,0,1))
PLANES=((1,1,0),(1,-1,0),(1,0,1),(1,0,-1),(0,1,1),(0,1,-1))
WORDS=AXES+PLANES+((1,1,1),)
KEYS=("fock_third_density","response_second_density","electric_second_density")
HMIN=1e-4
COND=1e5
MAX_RES=5e-11
MAX_AO=48
ZERO_FOCK_CAP=2e-8
NUM_FLOOR=1e-5

def required(options):
    v=options.get(OPTION)
    if OPTION in options and (v!=SOLVER or options.get("hyperpolarizability_tensor") is not True
                              or options.get("polarizability") is not True
                              or "polarizability_solver" in options):
        raise ValueError("analytic beta selector requires full beta, ordinary polarizability and exact solver label")
    return v

def num(x):
    return type(x) in (float,int) and math.isfinite(x)

def components(seq):
    """Cubic polarization, exact here since these are analytic third derivatives."""
    c=dict(zip(WORDS,seq))
    T={(i,i,i):c[AXES[i]] for i in range(3)}
    for k,(i,j) in enumerate(((0,1),(0,2),(1,2))):
        p,m=(c[v] for v in PLANES[2*k:2*k+2])
        T[i,i,j]=math.fsum((p,-m,-2*T[j,j,j]))/6
        T[i,j,j]=math.fsum((p,m,-2*T[i,i,i]))/6
    T[0,1,2]=math.fsum((c[(1,1,1)],-math.fsum((1 if i==j==k else 3)*v
                         for (i,j,k),v in T.items())))/6
    return T

def verify(data,origin,energy,nao,nelec):
    if not isinstance(data,dict) or not num(energy):
        raise ValueError("missing analytic beta evidence")
    expect=dict(schema=SCHEMA,solver=SOLVER,pyscf_version=PIN,units="au",
        sign="beta=-third-field-derivative-of-total-energy",scf_reference="RHF",
        model="conventional-closed-shell-fixed-nuclei",zero_energy_hartree=energy,
        no_displaced_scf_for_beta=True,finite_field_polarizability_separate=True,
        occupied_space_dimension=nelec//2,ao_dimension=nao)
    if (type(nao) is not int or not 2<=nao<=MAX_AO or type(nelec) is not int or nelec<2 or
        nelec%2 or nelec//2>=nao or
        any(type(data.get(k)) is not type(v) or data[k]!=v for k,v in expect.items())):
        raise ValueError("analytic beta model, zero energy or dimensions changed")
    got_origin=data.get("coordinate_origin_bohr")
    if (not isinstance(got_origin,list) or len(got_origin)!=3 or not all(map(num,got_origin))
            or math.dist(origin,got_origin)>1e-8):
        raise ValueError("analytic beta coordinate origin changed")
    r=data.get("stationarity")
    if not isinstance(r,dict) or r.get("native_internal_stable") is not True or r.get("native_external_stable") is not True:
        raise ValueError("unsupported RHF stability report")
    caps=dict(orthogonality_error=1e-8,zero_field_fock_offdiagonal=ZERO_FOCK_CAP,
             zero_field_canonical_eigen_residual=ZERO_FOCK_CAP,
             hessian_antisymmetric_max=1e-9,linear_solve_max_residual=MAX_RES,ao_scf_linearization_max_residual=MAX_RES,
             tensor_symmetry_reconstruction_max=1e-7)
    if any(not num(r.get(k)) or not 0<=r[k]<=lim for k,lim in caps.items()):
        raise ValueError("orbital, CPHF or tensor consistency requirement failed")
    mn,mx=r.get("hessian_min_hartree"),r.get("hessian_max_hartree")
    if not num(mn) or not num(mx) or not HMIN<=mn<=mx or mx/mn>COND or r.get("condition_number")!=mx/mn:
        raise ValueError("analytic beta response Hessian is not numerically positive and well conditioned")
    dirs=data.get("directional_contractions")
    if not isinstance(dirs,list) or len(dirs)!=len(WORDS):
        raise ValueError("analytic beta direction list missing or duplicated")
    vals=[]
    for word,row in zip(WORDS,dirs):
        if (not isinstance(row,dict) or row.get("field_direction")!=list(word)
                or any(not num(row.get(k)) for k in (*KEYS,"beta_contraction_au"))
                or abs(row["fock_third_density"])>1e-5):
            raise ValueError("analytic beta direction or trace receipt invalid")
        exp=-math.fsum((row[KEYS[0]],3*row[KEYS[1]],3*row[KEYS[2]]))
        if row["beta_contraction_au"]!=exp:
            raise ValueError("analytic beta energy trace closure failed")
        vals.append(exp)
    expected={}
    for t,v in components(vals).items():
        tag="".join("xyz"[i] for i in t)
        expected[tag]=dict(value_au=v if abs(v)>NUM_FLOOR else None,diagnostic_estimate_au=v,
            status="resolved" if abs(v)>NUM_FLOOR else "below-diagnostic-floor")
    if data.get("components")!=expected:
        raise ValueError("analytic beta tensor does not agree with signed cubic projections")
    return data

def solve(mf,mol):
    import numpy as np
    import scipy.linalg as la
    from pyscf import ao2mo,scf
    import pyscf
    if (pyscf.__version__!=PIN or mol.spin!=0 or mol.charge!=0 or mol.has_ecp()
            or not mf.converged or getattr(mf,"with_df",None) is not None):
        raise ValueError("analytic beta requires pinned, neutral conventional RHF")
    C=np.asarray(mf.mo_coeff)
    n=mol.nao_nr()
    no=mol.nelectron//2
    nv=n-no
    if (not 2<=n<=MAX_AO or nv<=0 or no<=0 or np.iscomplexobj(C) or C.shape!=(n,n)
            or sorted(mf.mo_occ.tolist())!=[0.]*(nv)+[2.]*no
            or np.flatnonzero(mf.mo_occ==2).tolist()!=list(range(no))):
        raise ValueError("analytic beta orbital model exceeds qualified resource/shape")
    S=mf.get_ovlp()
    if float(np.linalg.eigvalsh(S).min())<1e-7:
        raise ArithmeticError("analytic beta AO overlap is ill conditioned")
    _,_,native_i,native_e=mf.stability(internal=True,external=True,return_status=True,tol=1e-8)
    if not (isinstance(native_i,(bool,np.bool_)) and isinstance(native_e,(bool,np.bool_))
            and native_i and native_e):
        raise ArithmeticError("analytic beta RHF reference failed native internal or external stability")
    origin=mol.atom_coords().mean(axis=0)
    with mol.with_common_orig(origin):
        r=mol.intor_symmetric("int1e_r",comp=3)
    eps=np.asarray(mf.mo_energy)
    if (eps.shape!=(n,) or not np.isfinite(eps).all() or np.iscomplexobj(eps)
            or eps[no:].min()-eps[:no].max()<.02):
        raise ArithmeticError("analytic beta requires finite canonical orbitals and a gap ≥0.02 Ha")
    cv,co=C[:,no:],C[:,:no]
    eri=mf._eri if mf._eri is not None else mol.intor("int2e",aosym="s8")
    def block(*orb):
        return ao2mo.incore.general(eri,orb,compact=False)
    shape=(nv,no,nv,no)
    ai_bj=block(cv,co,cv,co).reshape(shape)
    ab_ij=block(cv,cv,co,co).reshape(nv,nv,no,no).transpose(0,2,1,3)
    aj_bi=ai_bj.transpose(0,3,2,1)
    d=eps[no:,None]-eps[None,:no]
    H=(4*ai_bj-ab_ij-aj_bi).reshape(nv*no,nv*no)
    H=H.copy()
    H.flat[::H.shape[0]+1]+=d.ravel()
    lasym=float(np.max(abs(H-H.T)))
    H=(H+H.T)*.5
    eigen=la.eigvalsh(H)
    mn,mx=map(float,(eigen[0],eigen[-1]))
    if (not HMIN<=mn<=mx or mx/mn>COND or lasym>1e-9):
        raise ArithmeticError("analytic beta response Hessian is not positive and well conditioned")
    fock=C.T@mf.get_fock(dm=mf.make_rdm1())@C
    cm=np.einsum("pa,ipq,qb->iab",C,r,C,optimize=True)
    rhs=-cm[:,no:,:no].reshape(3,nv*no).T
    k=la.cho_solve(la.cho_factor(H),rhs)
    response=k.T.reshape(3,nv,no)
    residual=float(np.max(abs(H@k-rhs)))
    X=np.zeros((3,n,n))
    X[:,no:,:no]=response
    X[:,:no,no:]=-response.transpose(0,2,1)
    D0=np.diag(np.asarray(mf.mo_occ))
    def comm(a,b):
        return a@b-b@a
    D1=comm(X,D0)
    physical_D1=np.einsum("pa,iab,qb->ipq",C,D1,C,optimize=True)
    # Independent AO response of the three first-order density matrices.
    J,K=scf.hf.dot_eri_dm(eri,physical_D1,hermi=1)
    G=np.einsum("pa,ipq,qb->iab",C,J-.5*K,C,optimize=True)
    aoerr=float(np.max(abs(d*response+G[:,no:,:no]+cm[:,no:,:no])))
    records=[]
    for word in WORDS:
        x=np.einsum("i,ijk->jk",word,X)
        d1=comm(x,D0)
        d2=comm(x,d1)
        d3=comm(x,d2)
        f=float(np.einsum("ij,ji",fock,d3))
        g=float(np.einsum("ij,ji",np.einsum("i,ijk->jk",word,G),d2))
        a=float(np.einsum("ij,ji",np.einsum("i,ijk->jk",word,cm),d2))
        records.append(dict(field_direction=list(word),fock_third_density=f,response_second_density=g,
                            electric_second_density=a,beta_contraction_au=-math.fsum((f,3*g,3*a))))
    t=components(r["beta_contraction_au"] for r in records)
    # Independent multilinear trace formula; compare the full symmetric map.
    # Includes residual off-diagonal Fock contribution, although canonical
    # F0 commutes with D0 and each off-diagonal D3 term has zero trace.
    recon=0.
    for ids,value in t.items():
        ff=[]; gg=[]
        for i,j,kq in set(permutations(ids)):
            p2=comm(X[j],D1[kq])
            ff.append(float(np.einsum("ij,ji",fock,comm(X[i],p2))))
            gg.append(float(np.einsum("ij,ji",G[i]+cm[i],p2)))
        projected=-math.fsum((math.fsum(ff)/len(ff),3*math.fsum(gg)/len(gg)))
        recon=max(recon,abs(value-projected))
    payload=dict(schema=SCHEMA,solver=SOLVER,pyscf_version=PIN,units="au",
        sign="beta=-third-field-derivative-of-total-energy",scf_reference="RHF",
        model="conventional-closed-shell-fixed-nuclei",zero_energy_hartree=float(mf.e_tot),
        no_displaced_scf_for_beta=True,finite_field_polarizability_separate=True,
        occupied_space_dimension=no,ao_dimension=n,
        coordinate_origin_bohr=origin.tolist(),directional_contractions=records,
        stationarity=dict(orthogonality_error=float(np.max(abs(C.T@S@C-np.eye(n)))),
            zero_field_fock_offdiagonal=float(np.max(abs(fock-np.diag(fock.diagonal())))),
            zero_field_canonical_eigen_residual=float(np.max(abs(fock-np.diag(eps)))),
            hessian_antisymmetric_max=lasym,linear_solve_max_residual=residual,
            ao_scf_linearization_max_residual=aoerr,tensor_symmetry_reconstruction_max=recon,
            hessian_min_hartree=mn,hessian_max_hartree=mx,condition_number=mx/mn,
            native_internal_stable=True,native_external_stable=True),
        components={"".join("xyz"[i] for i in key):dict(value_au=v if abs(v)>NUM_FLOOR else None,
            diagnostic_estimate_au=v,status="resolved" if abs(v)>NUM_FLOOR else "below-diagnostic-floor")
            for key,v in t.items()})
    return verify(payload,origin.tolist(),float(mf.e_tot),n,mol.nelectron)

