"""Explicit model-specific alpha solver dispatch. Absent is exactly legacy."""
if __package__:
    from . import packed_static_alpha,rks_analytic_alpha
else:
    import packed_static_alpha
    import rks_analytic_alpha
OPTION="polarizability_solver"
SOLVERS=(packed_static_alpha.SOLVER,rks_analytic_alpha.SOLVER)

def requested(options,engine,job_type,method):
    if OPTION not in options:
        return None,None
    x=options[OPTION]
    if type(x) is not str or x not in SOLVERS:
        raise ValueError("options.polarizability_solver must select one of "+", ".join(SOLVERS)+" or be omitted")
    if x==packed_static_alpha.SOLVER:
        return packed_static_alpha.requested(options,engine,job_type,method),None
    return None,rks_analytic_alpha.requested(options,engine,job_type,method)
