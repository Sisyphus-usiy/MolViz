"""Standalone medium-size packed RHF alpha opt-in; independent of Raman and beta."""
if __package__:
    from . import analytic_alpha,static_alpha
else:
    import analytic_alpha
    import static_alpha

OPTION="polarizability_solver"
SOLVER=analytic_alpha.WIDE_SOLVER
MIN_AO=25
FIELD_CHECK="not-applicable-analytic-response"

def requested(options,engine,job_type,method):
    if OPTION not in options:
        return None
    if type(options[OPTION]) is not str or options[OPTION]!=SOLVER:
        raise ValueError("options.polarizability_solver must be '"+SOLVER+"' or omitted")
    if (options.get("polarizability") is not True or engine!="pyscf" or job_type!="sp"
            or not isinstance(method,str) or method.strip().upper() not in ("HF","RHF")):
        raise ValueError("packed alpha requires polarizability=true, engine=pyscf, and an HF/RHF SP job")
    beta=options.get("hyperpolarizability",False)
    if type(beta) is not bool:
        raise ValueError("options.hyperpolarizability must be true or false")
    if beta:
        raise ValueError("RHF beta requires the finite electric-field samples; omit options.polarizability_solver")
    return SOLVER

def request_settings(raw):
    static_alpha.request_settings({k:v for k,v in raw.items() if k!=OPTION})

def backend_scope(version,nao,nelec):
    cap,dmax=analytic_alpha.limits(SOLVER)
    if (version!=analytic_alpha.PIN or type(nao) is not int or not MIN_AO<=nao<=cap
            or type(nelec) is not int or nelec<=0 or nelec%2):
        raise ValueError("standalone packed alpha requires verified PySCF 2.15.1, 25–50 AO, and even electrons")
    o=nelec//2
    if not 0<o<nao or o*(nao-o)>dmax:
        raise ValueError("standalone packed alpha requires 1–400 occupied–virtual directions")

def compute(mf,mol):
    backend_scope(analytic_alpha.PIN,int(mol.nao_nr()),int(mol.nelectron))
    result=analytic_alpha.compute(mf,mol,solver=SOLVER)
    return {**result,"field_slope_check":FIELD_CHECK}

def verify(result,energy,*,scf_tol,natoms,nao,nelec,origin):
    backend_scope(analytic_alpha.PIN,nao,nelec)
    if (not isinstance(result,dict) or result.get("field_slope_check")!=FIELD_CHECK
            or not static_alpha._vec3(origin)):
        raise ValueError("missing analytic field-slope status or reference origin")
    verified=analytic_alpha.verify(result,energy,scf_tol=scf_tol,natoms=natoms,nao=nao,
                                    nelec=nelec,solver=SOLVER)
    if not all(abs(x-y)<1e-7 for x,y in zip(verified["coordinate_origin_bohr"],origin)):
        raise ValueError("analytic alpha origin does not match the prepared input")
    return {**verified,"field_slope_check":FIELD_CHECK}
