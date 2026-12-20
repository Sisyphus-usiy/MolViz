"""Explicit internal Ward reconstruction of numerical UCCSD(T) Cartesian curvature."""
from hashlib import sha256
import sys

SOLVER="internal-ward-v1"
GENERAL="internal-ward-general-v1"
GENERAL_SCHEMA="molviz.uccsdt-internal-ward-general-result/1"
LIGHT_Z={s:z for z,s in enumerate("H He Li Be B C N O F Ne".split(),1)}
FROZEN={"c077778899befb4a3c7dc58122d81915cbc2ffe5e1636728c02789a43bb941a3",
        "0e7e9e508d4611a129b3593a9ea8e1ee011b5723c810dddd8e5c568a53672b71"}
SCHEMA="molviz.uccsdt-internal-ward-curvature-result/1"
RANK_ROT_MIN_BOHR=.25
RANK_ROT_MAX_COND=10.
RANK_BOND_GRAM_MIN=.02
RANK_BOND_MAX_COND=100.
GEOM_ORTHO=1e-10
CENTER_WARD_LIMIT=3e-6
PAIR=((0,1),(0,2),(1,2))

def need(ok,why):
    if not ok:raise ValueError(why)

def _counts(spec):
    # Contracted spherical AO counts for the pinned s/p-only bases. Actual
    # native counts and both spin populations are rechecked at each geometry.
    z=[LIGHT_Z[a["symbol"]] for a in spec["atoms"]]
    small,large={"sto-3g":(1,5),"6-31g":(2,9)}[spec["basis"]]
    return sum(z),sum(small if k<=2 else large for k in z)


def _general(m,task):
    """Guard a physical/dimension domain, not identities of benchmark cases."""
    import math
    import numpy as np
    if (type(task) is not dict or set(task)!={"schema","basis","atoms"}
            or task["schema"]!=m.INPUT or type(task["basis"]) is not str
            or type(task["atoms"]) is not list or len(task["atoms"])!=3):
        m._fail("general Ward needs a basis and three nonlinear atoms")
    basis=task["basis"].strip().lower()
    if basis not in {"sto-3g","6-31g"}:
        m._fail("general Ward supports STO-3G/6-31G only")
    atoms=[]
    for a in task["atoms"]:
        if (type(a) is not dict or set(a)!={"symbol","position_angstrom"}
                or type(a["symbol"]) is not str or a["symbol"] not in LIGHT_Z
                or type(a["position_angstrom"]) is not list or len(a["position_angstrom"])!=3
                or not all(m._num(v,25.) for v in a["position_angstrom"])):
            m._fail("general Ward needs H through Ne and three finite Angstrom coordinates per atom")
        atoms.append(dict(symbol=a["symbol"],position_angstrom=list(map(float,a["position_angstrom"]))))
    spec=dict(schema=m.INPUT,basis=basis,atoms=atoms)
    ne,n=_counts(spec)
    na,nb=(ne+1)//2,ne//2
    if not ne%2 or na<2 or n-na<2:
        m._fail("need a neutral doublet and nonempty spin-allowed triples excitation sector")
    try:
        m.ug.dims(n,na,nb)
    except ValueError as exc:
        m._fail(str(exc))
    # Both full spin-packed right and Lambda states plus orbital, AO and
    # cross-AO data. The strict serialized byte cap is still checked separately.
    u,v=na*(n-na),nb*(n-nb)
    if 2*(u+v+u*u+u*v+v*v)+4*n*n>5000:
        m._fail("general Ward amplitude receipt exceeds per-point work budget")
    x=_x(m,spec)
    if not all(.60<=math.dist(x[i],x[j])*m.BOHR_A<=5. for i,j in PAIR):
        m._fail("general Ward requires center pair distances in 0.60..5.00 Angstrom")
    try:
        bases(x)
    except (ValueError,np.linalg.LinAlgError) as exc:
        m._fail("general Ward center rank test failed: "+str(exc))
    return spec


def request(m,raw,solver):
    if solver==GENERAL:
        return _general(m,raw)
    if solver!=SOLVER:
        m._fail("unknown internal Ward solver")
    return scope(m,m.normalize(raw))


def scope(m,spec):
    if sha256(m._json(spec)).hexdigest() not in FROZEN:
        m._fail("internal-ward-v1 supports only the exact two independently qualified frozen NH2/H3 inputs")
    return spec

def mx(a):
    import numpy as np
    need(np.isfinite(a).all(),"nonfinite directional curvature diagnostic")
    return float(np.max(np.abs(a)))

def _inverse(g,lo,maxcond):
    import numpy as np
    l,U=np.linalg.eigh(.5*(g+g.T))
    need(l[0]>=lo and l[-1]/l[0]<=maxcond,"ill-conditioned rigid/internal rank refused")
    return (U*l**(-.5))@U.T,l

def bases(x):
    """Return unweighted Cartesian translations T, rotations R,Q and internal B."""
    import numpy as np
    x=np.asarray(x,dtype=float)
    need(x.shape==(3,3) and np.isfinite(x).all(),"need exactly three finite Cartesian atoms")
    T=np.tile(np.eye(3),(3,1))/np.sqrt(3.)
    X=x-x.mean(axis=0)
    R=np.column_stack([np.cross(a,X).ravel() for a in np.eye(3)])
    A,lr=_inverse(R.T@R,RANK_ROT_MIN_BOHR**2,RANK_ROT_MAX_COND**2)
    Q=R@A
    D=np.zeros((9,3))
    for j,(a,b) in enumerate(PAIR):
        d=x[a]-x[b]
        norm=float(np.linalg.norm(d))
        need(norm>.25,"collision in internal bond gradient")
        D[3*a:3*a+3,j]=d/norm
        D[3*b:3*b+3,j]=-d/norm
    H,ld=_inverse(D.T@D,RANK_BOND_GRAM_MIN,RANK_BOND_MAX_COND)
    B=D@H
    U=np.column_stack((T,Q,B))
    need(mx(U.T@U-np.eye(9))<=GEOM_ORTHO,"rigid/internal frame is not a complete orthogonal decomposition")
    return T,R,A,Q,B,lr,ld

def rigid(x,g,frame):
    import numpy as np
    T,R,A,Q,B,lr,ld=frame
    O=np.column_stack([np.cross(a,g).ravel() for a in np.eye(3)])
    Z=O@A
    TT=mx(T.T@g.ravel())
    RT=mx(R.T@g.ravel())
    TZ=mx(T.T@Z)
    D=Q.T@Z
    RR=mx(D-D.T)
    need(max(TT,RT,TZ,RR)<=CENTER_WARD_LIMIT,"center gradient fails rigid Ward reciprocity")
    return O,Z,B.T@Z,.5*(D+D.T),dict(central_net_gradient=TT,central_torque=RT,
                                    ward_translation_rotation_coupling=TZ,ward_rotation_asymmetry=RR)

def curvature(m,x,g,E,F,raw,center_E):
    import numpy as np
    T,R,A,Q,B,lr,ld=frame=bases(x)
    O,Z,C,D,ci=rigid(x,g,frame)
    need(raw.shape==(2,9,3) and np.isfinite(raw).all(),"missing full directional nuclear derivatives")
    J=(4*raw[1]-raw[0])/3
    raw_int=np.asarray([B.T@u for u in raw])
    internal=B.T@J
    def diagnostics(u):
        # Rotational derivative information enters this cross-check before using
        # the exact Ward block in the reconstructed matrix.
        block=B.T@u
        return [mx(block-block.T),mx(T.T@u),mx(Q.T@u-C.T)]
    coarse,fine=map(diagnostics,raw)
    rich=diagnostics(J)
    drift=mx(raw[1]-raw[0])
    need(max([drift]+coarse+fine)<=m.RAW_LIMIT and max(rich)<=m.RIGID_LIMIT,
         "two-step projected curvature drift, internal symmetry or raw rigid reciprocity rejected")
    ec=m._energy_gradient_consistency(E,F,float(center_E),B.T@g.ravel(),raw_int)
    A2=.5*(internal+internal.T)
    mix=B@C@Q.T
    H=B@A2@B.T+mix+mix.T+Q@D@Q.T
    H=.5*(H+H.T)
    final=[mx(H@T),mx(H@R-O),mx(H@B-J)]
    need(max(final)<=m.RIGID_LIMIT,"reconstructed Cartesian H does not reproduce Ward and measured directional columns")
    return dict(matrix_hartree_per_bohr2=H.tolist(),
                fixed_center_internal_basis_columns=B.tolist(),
                rigid_rotation_gram_eigenvalues_bohr2=lr.tolist(),
                internal_bond_gram_eigenvalues=ld.tolist(),rigid_center_diagnostics=ci,
                raw_directional_gradient_derivatives=raw.tolist(),
                richardson_directional_gradient_derivatives=J.tolist(),
                raw_directional_pair_drift_max=drift,
                coarse_internal_asymmetry_translation_rotation_reciprocity=coarse,
                fine_internal_asymmetry_translation_rotation_reciprocity=fine,
                richardson_internal_asymmetry_translation_rotation_reciprocity=rich,
                final_translation_rotation_directional_closure=final,
                energy_gradient_directional_consistency=ec)

def _x(m,spec):
    import numpy as np
    return np.array([a["position_angstrom"] for a in spec["atoms"]])/m.BOHR_A

def plan(m,x,B):
    for h in m.STEPS:
        for i in range(3):
            for s in (-1,1):
                y=x+(s*h)*B[:,i].reshape(3,3)
                yield h,i,s,y

def _header(m,spec,solver=SOLVER):
    h=m._header(spec)
    h.update(schema=SCHEMA,solver=SOLVER,derivative_method="two-step fixed internal directions with nonstationary rigid Ward reconstruction",
             displacement_count=12,physical_gradient_point_count=13,
             frame_recipe="polar factor of three ordered bond-length gradients, unweighted coordinates")
    if solver==GENERAL:
        ne,nao=_counts(spec)
        h.update(schema=GENERAL_SCHEMA,solver=GENERAL,expected_electrons=ne,expected_nao=nao,
                 scope="experimental nonlinear neutral doublet; bounded dimensions and checked local branch",
                 global_minimum_certified=False,stencil_error_bound_certified=False)
    return h

def assemble(m,spec,center,rows):
    import numpy as np
    x=_x(m,spec)
    T,R,A,Q,B,lr,ld=bases(x)
    need(type(rows) is list and len(rows)==12,"all twelve internal signed displacements are required")
    base=m._data(spec,x,center,counts=_counts(spec))
    nao=base[-1]["nao"]
    raw=np.zeros((2,9,3))
    E=np.zeros((2,3,2)); F=np.zeros_like(E)
    gradients=np.zeros((2,3,2,9))
    for k,(p,(h,i,s,y)) in enumerate(zip(rows,plan(m,x,B))):
        t=k//6; sign=k%2
        need(type(p) is dict and type(p.get("internal_coordinate")) is int and p["internal_coordinate"]==i
             and p.get("step_bohr")==h and type(p.get("sign")) is int and p["sign"]==s,
             "wrong fixed-internal displacement order or step")
        a=m._data(spec,y,p,counts=_counts(spec))
        cross=m._matrix(p.get("center_to_displaced_ao_overlap"),(nao,nao),"cross-geometry AO overlap")
        need(m._same(p.get("branch_evidence"),m._match(base,a,cross)),"internal spin/right/Lambda point does not reproduce")
        ev=a[-1]; gr=np.asarray(ev["gradient"]).ravel()
        gradients[t,i,sign]=gr
        E[t,i,sign]=ev["total_hartree"]
        F[t,i,sign]=B[:,i]@gr
    for t,h in enumerate(m.STEPS):
        raw[t]=(gradients[t,:,1]-gradients[t,:,0]).T/(2*h)
    return curvature(m,x,np.asarray(base[-1]["gradient"]),E,F,raw,base[-1]["total_hartree"])

POINT_KEYS=frozenset(("actual_geometry_bohr","gradient_evidence","orbital_coefficients",
                      "ao_overlap","right_amplitudes","triples_lambda_amplitudes"))
DISPLACED_KEYS=frozenset(("internal_coordinate","sign","step_bohr","center_to_displaced_ao_overlap","branch_evidence"))
BRANCH_VECTORS=frozenset(("occupied_alpha_beta_min_singular_values","virtual_alpha_beta_min_singular_values"))
BRANCH_SCALARS=frozenset(("right_amplitudes_max_block_frobenius_difference",
                          "triples_lambda_max_block_frobenius_difference"))
GRAD_STRINGS=frozenset(("schema","pyscf_version","model","native_gradient","lambda_solver","units","response_solver"))
GRAD_INTS=frozenset(("charge","multiplicity","nao","scf_cycles","ccsd_cycles","response_dimension"))
GRAD_ARRAYS=frozenset(("population","reference_orbital_gap","gradient"))


def _finite_real(x):
    # Both binary64 JSON numbers and exact integer JSON numbers are valid;
    # booleans are never scientific numbers, regardless of Python equality.
    import math
    if type(x) not in (int,float):return False
    try:return math.isfinite(x)
    except OverflowError:return False


def finite_json(x,depth=0):
    """One bounded well-typed finite check, including unrecognized subtrees."""
    need(depth<=24,"over-nested selected UCCSD(T) JSON")
    kind=type(x)
    if kind is dict:
        for k,v in x.items():
            need(type(k) is str,"non-string selected UCCSD(T) object key")
            finite_json(v,depth+1)
    elif kind is list:
        for v in x:finite_json(v,depth+1)
    elif kind in (int,float):
        need(_finite_real(x),"nonfinite selected UCCSD(T) JSON number")
    else:
        need(x is None or kind in (bool,str),"non-JSON selected UCCSD(T) type")


def _scientific_tree(x,*,mappings=False):
    kind=type(x)
    if kind is list:
        for v in x:_scientific_tree(v,mappings=mappings)
    elif mappings and kind is dict:
        for v in x.values():_scientific_tree(v,mappings=True)
    else:
        need(_finite_real(x),"selected UCCSD(T) scientific arrays require finite real numbers, not booleans")


def _typed_point(m,p,displaced):
    keys=POINT_KEYS | (DISPLACED_KEYS if displaced else frozenset())
    need(type(p) is dict and set(p)==keys,"selected UCCSD(T) point evidence key set differs")
    for k in POINT_KEYS-{"gradient_evidence"}:
        need(type(p[k]) is list,"selected UCCSD(T) scientific field requires an array: "+k)
        _scientific_tree(p[k])
    g=p["gradient_evidence"]
    need(type(g) is dict and set(g)==m.ug.RECEIPT_KEYS,"selected analytic-gradient evidence key set differs")
    for k,v in g.items():
        if k in GRAD_STRINGS:need(type(v) is str,"selected gradient string field type differs: "+k)
        elif k in GRAD_INTS:need(type(v) is int,"selected gradient integer field type differs: "+k)
        elif k=="triples_lambda_converged":need(v is True,"selected gradient solve flag must be true")
        elif k in GRAD_ARRAYS:
            need(type(v) is list and (k!="population" or all(type(x) is int for x in v)),
                 "selected gradient array field type differs: "+k)
            _scientific_tree(v)
        else:need(_finite_real(v),"selected gradient numerical field type differs: "+k)
    if displaced:
        need(type(p["internal_coordinate"]) is type(p["sign"]) is int and _finite_real(p["step_bohr"]),
            "selected UCCSD(T) displacement scalar type differs")
        a=p["center_to_displaced_ao_overlap"]
        need(type(a) is list,"selected UCCSD(T) cross overlap requires an array")
        _scientific_tree(a)
        r=p["branch_evidence"]
        need(type(r) is dict and set(r)==BRANCH_VECTORS|BRANCH_SCALARS,"selected branch evidence key set differs")
        for k in BRANCH_VECTORS:
            need(type(r[k]) is list,"selected branch overlap requires an array")
            _scientific_tree(r[k])
        for k in BRANCH_SCALARS:
            need(_finite_real(r[k]),"selected branch diagnostic requires a finite real number")


def verify(m,spec,receipt,*,solver=SOLVER):
    if solver==SOLVER:
        scope(m,spec)
    else:
        need(solver==GENERAL and m._json(_general(m,spec))==m._json(spec),
             "general Ward needs a canonical physical request")
    finite_json(receipt)
    tag=_header(m,spec,solver)
    need(type(receipt) is dict and set(receipt)==set(tag)|{"central_point","displaced_points","curvature"}
         and m._json({k:receipt[k] for k in tag})==m._json(tag),
         "selected UCCSD(T) receipt does not canonically echo the normalized request and header")
    _typed_point(m,receipt["central_point"],False)
    rows=receipt["displaced_points"]
    need(type(rows) is list and len(rows)==12,"selected UCCSD(T) requires the twelve displacement records")
    for p in rows:_typed_point(m,p,True)
    need(type(receipt["curvature"]) is dict,"selected curvature requires a numerical object")
    _scientific_tree(receipt["curvature"],mappings=True)
    need(m._same(receipt["curvature"],assemble(m,spec,receipt["central_point"],rows)),
         "selected curvature does not reproduce actual 13-point receipt")
    return receipt

def actual(m,spec,*,solver=SOLVER):
    import pyscf
    from pyscf import gto
    need(sys.platform.startswith(("linux", "win")) and pyscf.__version__==m.ug.VERSION,
         "private internal curvature needs exact qualified backend version")
    pyscf.lib.num_threads(1)
    x=_x(m,spec)
    T,R,A,Q,B,lr,ld=bases(x)
    mol,center=m._point(spec,x)
    base=m._data(spec,x,center,counts=_counts(spec))
    import numpy as np
    rigid(x,np.asarray(base[-1]["gradient"]), (T,R,A,Q,B,lr,ld))
    rows=[]
    for h,i,s,y in plan(m,x,B):
        native,p=m._point(spec,y)
        cross=gto.intor_cross("int1e_ovlp",mol,native)
        b=m._match(base,m._data(spec,y,p,counts=_counts(spec)),cross)
        p.update(internal_coordinate=i,sign=s,step_bohr=h,center_to_displaced_ao_overlap=cross.tolist(),
                 branch_evidence=b)
        rows.append(p)
    result=dict(_header(m,spec,solver),central_point=center,displaced_points=rows,curvature=assemble(m,spec,center,rows))
    return verify(m,spec,result,solver=solver)

