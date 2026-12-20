"""Static fixed-nuclei electric first hyperpolarizability by finite fields."""
from itertools import combinations, combinations_with_replacement, permutations, product
import math
if __package__:
    from . import static_alpha as alpha
else:
    import static_alpha as alpha

KEY="hyperpolarizability_tensor"
LEGACY_SCHEMA="molviz.rhf-static-first-hyperpolarizability-tensor/1"
SCHEMA="molviz.rhf-static-first-hyperpolarizability-tensor/2"
PIN="2.15.1"
MAX_ATOMS=6
MAX_AO=48
SCF_TOL=1e-13
SCF_TARGET=1e-10
GRAD_CAP=1e-8
PAIRS=tuple(combinations(range(3),2))
AXES=tuple(tuple(int(j==i) for j in range(3)) for i in range(3))
PLANES=tuple(tuple(int(k==i)+s*int(k==j) for k in range(3))
            for i,j in PAIRS for s in (1,-1))
# Every octant; four antipodal pairs represented by first coordinate +1.
CORNERS=((1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1))
EXTRA=PLANES+CORNERS
DIRECTIONS=AXES+EXTRA
NPAIR=len(EXTRA)*2
NSAMPLES=2*NPAIR
STEPS=(alpha.FIELD_AU,alpha.FIELD_AU/2)
SIGN="beta_ijk=d2(mu_i)/dF_jdF_k=-d3(E)/dF_idF_jdF_k"

def requested(options,engine,job,method):
    value=options.get(KEY,False)
    if type(value) is not bool:
        raise ValueError("hyperpolarizability_tensor must be a boolean")
    if value and (engine!="pyscf" or job!="sp" or str(method).strip().upper() not in {"HF","RHF"}
                  or options.get("polarizability") is not True or "polarizability_solver" in options):
        raise ValueError("hyperpolarizability_tensor requires conventional RHF sp, polarizability=true and no alternate polarizability solver")
    return value

def scope(coords,symbols,has_custom,origin):
    allowed="H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split()
    if (has_custom or not 1<=len(symbols)<=MAX_ATOMS or any(s not in allowed for s in symbols)
            or not all(len(r)==3 and all(alpha._number(x) and abs(x)<=100 for x in r) for r in coords)
            or any(math.dist(coords[i],coords[j])<.4 for i,j in combinations(range(len(symbols)),2))):
        raise ValueError("full static beta requires 1–6 H–Ar centres with a built-in basis, finite coordinates and separations ≥0.4 Å")
    if not alpha._vec3(origin):
        raise ValueError("invalid beta origin")

def scope_native(version,nao):
    if version!=PIN or type(nao) is not int or not 2<=nao<=MAX_AO:
        raise ValueError("full static beta requires PySCF 2.15.1 and 2–48 AO functions")

def fields():
    for h in STEPS:
        for v in EXTRA:
            for s in (-1,1):
                yield [s*h*t for t in v]

def _energy_components(c):
    out={}
    for i in range(3):out[(i,i,i)]=c[AXES[i]]
    for k,(i,j) in enumerate(PAIRS):
        p,m=(c[v] for v in EXTRA[2*k:2*k+2])
        out[i,i,j]=math.fsum((p,-m,-2*out[j,j,j]))/6
        out[i,j,j]=math.fsum((p,m,-2*out[i,i,i]))/6
    return out

def _xyz_energy(points,h):
    """Parity projection kills any term even in any field component."""
    total=math.fsum(
        sign*math.prod(v)*point["energy_hartree"]
        for v in CORNERS for sign,point in zip((-1,1),points[v]))
    return -total/(8*h**3)

def summarize(alpha_result,extra_samples,stable):
    source=alpha.verify(alpha_result,alpha_result["zero_field"]["energy_hartree"])
    if stable is not True or source["scf_conv_tol_hartree"]>SCF_TOL:
        raise ValueError("full static beta requires a passing zero-field RHF internal/external stability screening and tight SCF")
    if not isinstance(extra_samples,list) or len(extra_samples)!=NSAMPLES:
        raise ValueError("full static beta requires all %d nonaxial fields"%NSAMPLES)
    zero=source["zero_field"]
    center=zero["dipole_e_bohr"]
    if any(alpha._point(p) is None or p["orbital_grad_norm"]>GRAD_CAP
           for p in [zero,*source["field_samples"],*extra_samples]):
        raise ValueError("RHF field orbital residual exceeds beta requirement")
    if any(not alpha._vec3(p.get("field_au")) or p["field_au"]!=f for p,f in zip(extra_samples,fields())):
        raise ValueError("mixed-field points missing or not in canonical order")
    maps=[]
    raw=[]
    for level,h in enumerate(STEPS):
        rows=source["field_samples"][level*6:(level+1)*6]+extra_samples[level*NPAIR:(level+1)*NPAIR]
        points={v:(rows[2*k],rows[2*k+1]) for k,v in enumerate(DIRECTIONS)}
        maps.append(points)
        d={}
        for i,j in product(range(3),repeat=2):
            minus,plus=points[AXES[j]]
            d[i,j,j]=math.fsum((minus["dipole_e_bohr"][i],plus["dipole_e_bohr"][i],-2*center[i]))/h**2
        for p,(j,k) in enumerate(PAIRS):
            plus=points[EXTRA[2*p]]
            minus=points[EXTRA[2*p+1]]
            for i in range(3):
                x=math.fsum((a["dipole_e_bohr"][i] for a in plus))+math.fsum((-a["dipole_e_bohr"][i] for a in minus))
                d[i,j,k]=d[i,k,j]=x/(4*h*h)
        raw.append(d)
    # Centered energy slopes at both field sizes cancel unknown linear terms.
    h=STEPS[0]
    directional={}
    resolution={}
    for v in AXES+PLANES:
        a,b=maps[0][v]
        c,d=maps[1][v]
        aa,bb,cc,dd=(p["energy_hartree"] for p in (a,b,c,d))
        directional[v]=-4*math.fsum((bb,-aa,-2*dd,2*cc))/h**3
        resolution[v]=4*(math.ulp(aa)+math.ulp(bb)+2*math.ulp(cc)+2*math.ulp(dd))/h**3
    ec=_energy_components(directional)
    parity=[_xyz_energy(row,s) for row,s in zip(maps,STEPS)]
    ec[0,1,2]=math.fsum((4*parity[1],-parity[0]))/3
    # Existing conservative factor; also bound all ulps in the new corner stencil.
    xyz_ulp=[math.fsum(math.ulp(p["energy_hartree"]) for v in CORNERS for p in row[v])/(8*s**3)
             for row,s in zip(maps,STEPS)]
    w=max(max(resolution.values())*12,12*math.fsum((4*xyz_ulp[1],xyz_ulp[0]))/3)
    if w>.08:
        raise ValueError("energy-only validation arithmetic would be unresolved")
    components={}
    for t in combinations_with_replacement(range(3),3):
        ids=tuple(sorted(set(permutations(t))))
        coarse=[raw[0][s] for s in ids]
        fine=[raw[1][s] for s in ids]
        rich=[(4*b-a)/3 for a,b in zip(coarse,fine)]
        scale=max(abs(a) for a in coarse+fine)
        step=max(abs(a-b) for a,b in zip(coarse,fine))
        asym=max(max(x)-min(x) for x in (coarse,fine,rich))
        value=math.fsum(rich)/len(ids)
        e=ec[t]
        diff=abs(value-e)
        name="".join("xyz"[i] for i in t)
        if (any(not alpha._number(c) for c in (*rich,e,step,asym,diff,w))
                or max(step,asym)>.013+.02*scale
                or diff>.03+w+.025*max(abs(e),abs(value))):
            raise ValueError("static beta step, permutation symmetry or energy consistency failed for "+name)
        indicator=max(.012,w,max(abs(v-f) for v,f in zip(rich,fine)),2*diff,asym)
        components[name]=dict(value_au=value if abs(value)>indicator else None,
            status="resolved" if abs(value)>indicator else "below-resolution",
            diagnostic_estimate_au=value,energy_only_estimate_au=e,
            raw_dipole_orderings=["".join("xyz"[i] for i in s) for s in ids],
            dipole_coarse_au=coarse,dipole_fine_au=fine,max_step_discrepancy_au=step,
            max_permutation_discrepancy_au=asym,max_energy_discrepancy_au=diff,
            empirical_resolution_indicator_au=indicator)
    return dict(schema=SCHEMA,units="au",scope="fully-symmetric-static-cartesian-first-hyperpolarizability",
        sign=SIGN,scf_reference="RHF",pyscf_version=PIN,finite_field_steps_au=list(STEPS),
        coordinate_origin_bohr=source["coordinate_origin_bohr"],zero_field_rhf_stability_pass=True,
        empirical_roundoff_indicator_au=w,components=components,mixed_field_samples=extra_samples,
        xyz_energy_check=dict(method="cartesian-odd-in-all-three-corners-richardson",
                              direct_coarse_au=parity[0],direct_fine_au=parity[1]))

def verify(value,src,origin):
    if not isinstance(value,dict):
        raise ValueError("missing full static beta")
    if (not alpha._vec3(origin) or not alpha._vec3(src.get("coordinate_origin_bohr"))
            or math.dist(origin,src["coordinate_origin_bohr"])>1e-8):
        raise ValueError("full static beta coordinate origin differs from requested geometry")
    expected=summarize(src,value.get("mixed_field_samples"),value.get("zero_field_rhf_stability_pass"))
    if value!=expected:
        raise ValueError("full static beta result does not match raw stationary field points")
    return expected

def solve(mf,mol,source):
    from pyscf import scf
    import numpy as np
    _,_,stable,external=mf.stability(internal=True,external=True,return_status=True,tol=1e-8)
    if not all(isinstance(q,(bool,np.bool_)) and bool(q) for q in (stable,external)):
        raise ArithmeticError("zero-field RHF failed internal or external stability screening")
    if np.linalg.eigvalsh(mf.get_ovlp()).min()<1e-7:
        raise ArithmeticError("ill-conditioned AO overlap for stable beta response")
    origin=np.asarray(source["coordinate_origin_bohr"])
    with mol.with_common_orig(origin):
        r=mol.intor_symmetric("int1e_r",comp=3)
    nuc=np.asarray(mol.atom_charges())@(mol.atom_coords()-origin)
    h0=mf.get_hcore()
    ov=mf.get_ovlp()
    d0=mf.make_rdm1()
    c0=mf.mo_coeff[:,mf.mo_occ==2]
    points=[]
    for f0 in fields():
        f=np.array(f0)
        h=h0+np.einsum("i,iab->ab",f,r)
        obj=scf.RHF(mol)
        obj.chkfile=None
        obj.conv_tol=mf.conv_tol
        obj.conv_tol_grad=mf.conv_tol_grad
        obj.max_cycle=mf.max_cycle
        obj.get_hcore=lambda *args,**kwargs: h
        E=obj.kernel(dm0=d0.copy())
        if not obj.converged:
            raise ArithmeticError("mixed static field failed RHF convergence")
        occ=obj.mo_occ==2
        if sorted(obj.mo_occ.tolist())!=[0.]*(mol.nao_nr()-c0.shape[1])+[2.]*c0.shape[1]:
            raise ArithmeticError("occupied rank changed in mixed static field")
        C=obj.mo_coeff[:,occ]
        points.append(dict(field_au=f0,scf_converged=True,
            orbital_grad_norm=float(np.linalg.norm(obj.get_grad(obj.mo_coeff,obj.mo_occ))),
            homo_lumo_gap_hartree=float(obj.mo_energy[~occ].min()-obj.mo_energy[occ].max()),
            occupied_overlap_min=float(np.linalg.svd(c0.T@ov@C,compute_uv=False).min()),
            energy_hartree=float(E-f@nuc),
            dipole_e_bohr=(nuc-np.einsum("xij,ji->x",r,obj.make_rdm1())).tolist()))
    return summarize(source,points,True)

