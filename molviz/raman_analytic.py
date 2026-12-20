"""Opt-in analytic fixed-nuclei CPHF response at the four Raman Q nodes."""
import math
if __package__:
    from . import analytic_alpha,static_alpha,static_raman
else:
    import analytic_alpha
    import static_alpha
    import static_raman

OPTION="raman_alpha_solver"
SOLVER=analytic_alpha.SOLVER
SCHEMA="molviz.rhf-static-nonresonant-raman-cphf/1"
WIDE_SOLVER=analytic_alpha.WIDE_SOLVER
WIDE_SCHEMA="molviz.rhf-static-nonresonant-raman-cphf-packed-wide/1"
SOLVERS=(SOLVER,WIDE_SOLVER)
SCHEMAS=(SCHEMA,WIDE_SCHEMA)

def schema_for(solver):
    if solver==SOLVER: return SCHEMA
    if solver==WIDE_SOLVER: return WIDE_SCHEMA
    raise ValueError("unknown Raman alpha solver")

def requested(options,engine,job_type):
    if OPTION not in options:
        return None
    if type(options[OPTION]) is not str or options[OPTION] not in SOLVERS:
        raise ValueError("options.raman_alpha_solver must select a supported explicit analytic route")
    if static_raman.requested(options,engine,job_type) is None:
        raise ValueError("options.raman_alpha_solver requires raman_mode and PySCF FREQ")
    depolarization=options.get("raman_depolarization",False)
    if type(depolarization) is not bool:
        raise ValueError("options.raman_depolarization must be true or false")
    if depolarization:
        raise ValueError("Raman depolarization currently requires the finite-field alpha route; omit options.raman_alpha_solver")
    return options[OPTION]

def request_settings(raw,solver):
    # Preserve the finite-field contract, filtering only the independently validated selector.
    if solver is None:
        static_raman.request_settings(raw)
    else:
        static_raman.request_settings({k:v for k,v in raw.items() if k!=OPTION})

def backend_scope(version,nao,nelec,cache_env,*,solver=SOLVER):
    max_ao,max_dim=analytic_alpha.limits(solver)
    if (version!=analytic_alpha.PIN or type(nao) is not int or not 2<=nao<=max_ao
            or type(nelec) is not int or nelec<=0 or nelec%2 or cache_env):
        raise ValueError("Raman CPHF requires verified PySCF 2.15.1, 2–%d AO, even electrons, and no Hessian cache" % max_ao)
    o=nelec//2
    if not (0<o<nao and o*(nao-o)<=max_dim):
        raise ValueError("unsupported occupied-virtual dimension for Raman CPHF")

def point(mf,mol,solver,finite_field):
    # Never invoke finite field on an explicitly requested route.
    if solver is None:
        return finite_field(mf,mol)
    if solver==SOLVER:
        return analytic_alpha.compute(mf,mol)
    if solver==WIDE_SOLVER:
        return analytic_alpha.compute(mf,mol,solver=solver)
    raise ValueError("unknown Raman alpha solver")

def _derivative(minus,plus,h):
    a=minus["tensor_au"];b=plus["tensor_au"]
    return [[static_raman.BOHR_ANGSTROM**3*(b[i][j]-a[i][j])/(2*h)
             for j in range(3)] for i in range(3)]

def summarize(raw,mode,frequencies,symbols,request_coords,expected_scf_tol,*,solver,nao,nelec):
    if not (solver in SOLVERS and isinstance(raw,dict) and raw.get("alpha_solver")==solver
            and raw.get("alpha_evidence_schema")==analytic_alpha.schema_for(solver)):
        raise ValueError("missing requested analytic Raman evidence")
    gmax=static_raman.center_check(raw,mode,frequencies,symbols,request_coords)
    pos,vec=raw["coordinates_angstrom"],raw["mode_vector_amu_inv_sqrt"]
    samples=raw.get("samples")
    if not isinstance(samples,list) or len(samples)!=4:
        raise ValueError("Raman CPHF requires exactly four displacement samples")
    a=[];checked=[]
    h=static_raman.STEP
    for item,q in zip(samples,(-h,h,-h/2,h/2)):
        if not (isinstance(item,dict) and static_raman._num(item.get("q_angstrom_sqrt_amu"))
                and item["q_angstrom_sqrt_amu"]==q
                and static_raman._num(item.get("center_occupied_overlap_min"))
                and static_alpha.OVERLAP_MIN<=item["center_occupied_overlap_min"]<=1+1e-10
                and static_raman._rows(item.get("coordinates_angstrom"),len(symbols),1e4)):
            raise ValueError("invalid Raman displacement or changed RHF occupied space")
        coords=item["coordinates_angstrom"]
        expected=[[x+q*u for x,u in zip(row,dr)] for row,dr in zip(pos,vec)]
        if not static_raman._same_coords(coords,expected):
            raise ValueError("Raman CPHF geometry does not match the requested weighted-mode node")
        data=analytic_alpha.verify(item.get("polarizability"),item.get("zero_field_energy_hartree"),
                                 scf_tol=expected_scf_tol,natoms=len(symbols),nao=nao,nelec=nelec,solver=solver)
        origin=[math.fsum(row[j] for row in coords)/len(coords)/static_raman.BOHR_ANGSTROM for j in range(3)]
        if not all(abs(u-v)<1e-7 for u,v in zip(origin,data["coordinate_origin_bohr"])):
            raise ValueError("Raman CPHF origin does not match its displaced geometry")
        a.append(data)
        checked.append(dict(q_angstrom_sqrt_amu=q,coordinates_angstrom=coords,
            zero_field_energy_hartree=item["zero_field_energy_hartree"],
            center_occupied_overlap_min=item["center_occupied_overlap_min"],polarizability=data))
    coarse=_derivative(a[0],a[1],h)
    fine=_derivative(a[2],a[3],h/2)
    if any(abs(u-v)>5e-3+.01*max(abs(u),abs(v)) for ar,br in zip(fine,coarse) for u,v in zip(ar,br)):
        raise ValueError("Raman CPHF tensor derivative is not stable under Q step halving")
    mean,gamma2,activity=static_raman.invariants(fine)
    return dict(schema=schema_for(solver),mode=mode,frequency_cm1=raw["frequency_cm1"],alpha_solver=solver,
        experimental=True,electric_field_step_check="not-applicable-analytic-response",
        response_geometry_points=4,displaced_electric_field_scf_points=0,
        derivative_tensor_a2_sqrtamu_inv=fine,mean_derivative_a2_sqrtamu_inv=mean,
        anisotropic_derivative_squared_a4_amu_inv=gamma2,activity_a4_amu_inv=activity,
        diagnostic_max_atom_gradient_ha_bohr=gmax,step_angstrom_sqrt_amu=h,
        derivative_coarse_q_a2_sqrtamu_inv=coarse,
        mass_model=static_raman.MASS_MODEL,masses_amu=raw["masses_amu"],
        mode_vector_amu_inv_sqrt=vec,geometry_angstrom=pos,symbols=symbols,
        analytic_gradient_ha_bohr=raw["analytic_gradient_ha_bohr"],displacement_samples=checked)
