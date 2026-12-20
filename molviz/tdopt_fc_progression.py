"""Opt-in, two-minimum diatomic harmonic Franck–Condon stick progression."""
from __future__ import annotations

import math

if __package__:
    from . import td_emission as TE, tdopt_harmonic_00 as O
    from .tdopt_curvature import finite, need, signature
else:
    import td_emission as TE
    import tdopt_harmonic_00 as O
    from tdopt_curvature import finite, need, signature

OPTION = "tdopt_fc_progression"
FIELD = "tdopt_harmonic_fc_progression"
CHECK = "tdopt_harmonic_fc_progression_verified"
SCHEMA = "molviz.diatomic-harmonic-condon-progression/1"
MAX_FINAL_V = 192
DIAGNOSTIC_FLOOR = 1e-12
TAIL_TARGET = 1e-9
NEGATIVE_RADIAL_LIMIT = 1e-3
GAP_FLOOR_HARTREE = 1e-10
HBAR = 6.62607015e-34/(2*math.pi)
ATOMIC_MASS_KG = 1.66053906660e-27
BOHR_M = 5.29177210903e-11
LIGHT_M_PER_S = 299792458.
PLANCK = 6.62607015e-34
HARTREE_J = 4.3597447222071e-18


def requested(options,engine,job_type,method):
    request=options.get(OPTION,False)
    need(type(request) is bool, OPTION+" must be true or false")
    if request:
        need(O.requested(options,engine,job_type,method),
             OPTION+" requires independently verified diatomic harmonic 0-0 endpoints")
    return request


def overlaps(a,b,delta,max_v=MAX_FINAL_V):
    """Ground v versus excited v'=0 on the full harmonic coordinate line.

    a,b: oscillator exponents in inverse bohr^2, delta: R_e-R_g in bohr.
    Return signed amplitudes plus a positive-coefficient Chernoff tail bound.
    """
    need(finite(a,1e-3,1e5) and finite(b,1e-3,1e5) and finite(delta,-20,20)
         and type(max_v) is int and 1<=max_v<=MAX_FINAL_V,
         "harmonic FC oscillator parameters out of the numerical domain")
    s=a+b
    c=(a-b)/s
    m=math.sqrt(a)*(b/s)*delta
    lambda_=2*m*m
    need(abs(c)<=.85 and lambda_<=120, "harmonic FC width/displacement outside the resolved finite progression")
    log0=.5*math.log1p(-c*c) - lambda_/(1-c)
    A0=math.exp(.5*log0)
    need(A0>0 and math.isfinite(A0),"harmonic FC origin is unresolved")
    v=[A0]
    for n in range(max_v):
        v.append(math.sqrt(2/(n+1))*m*v[-1]+(c*math.sqrt(n/(n+1))*v[-2] if n else 0.))
    # Mehler integral, analytically continued over z>1 within |c| z <1.
    # For P_n=A_n^2: log sum P_n z^n =
    # (log(1-c²)-log(1-c²z²))/2 + lambda_*(z/(1-cz)-1/(1-c)).
    logs=[]
    for j in range(1,351):
        z=1+j/50
        if abs(c)*z>=1-1e-12:
            break
        logF=.5*(math.log1p(-c*c)-math.log1p(-(c*z)**2))
        logF+=lambda_*((z-1)/((1-c*z)*(1-c)))
        logs.append((logF-(max_v+1)*math.log(z),z))
    need(logs and all(math.isfinite(vv) for vv in v),"harmonic FC annihilated by numerical bounds")
    L,z=min(logs)
    tail=math.exp(max(-745.,min(0.,L)))+2e-14
    need(tail<=TAIL_TARGET,"finite harmonic FC basis does not resolve the omitted probability")
    q=math.fsum(x*x for x in v)
    need(1-tail-3e-13<=q<=1+3e-13,"harmonic FC overlap normalization disagrees with the analytic tail bound")
    return v,tail,z


def _radial_leakages(a,r,max_v):
    """Formal oscillator norm below zero bond distance, a model diagnostic."""
    x=-math.sqrt(a)*r
    hn=math.pi**(-.25)*math.exp(-.5*x*x)
    prev=0.
    p=.5*math.erfc(-x)
    result=[p]
    for n in range(1,max_v+1):
        step=math.sqrt(2/n)*x*hn-math.sqrt((n-1)/n)*prev
        p-=step*hn/math.sqrt(2*n)
        prev,hn=hn,step
        need(-2e-12<=p<=1+2e-12,"harmonic oscillator radial-domain diagnostic unresolved")
        result.append(max(0.,min(1.,p)))
    return result


def _distance(rows):
    need(type(rows) is list and len(rows)==2 and all(type(r) is list and len(r)==4 and
         isinstance(r[0],str) and all(finite(v,-100,100) for v in r[1:]) for r in rows),
         "harmonic FC requires a native ordered diatomic geometry")
    r=math.dist(rows[0][1:],rows[1][1:])/O.C.BOHR_ANG
    need(.75<=r<=20,"diatomic equilibrium distance is outside the harmonic progression scope")
    return r


def summarize(h00,line,curvature):
    """Pure postprocessing; input must have passed the source's native checks."""
    need(type(h00) is dict and h00.get("schema")==O.SCHEMA and h00.get("electronic_model")==O.MODEL
           and h00.get("endpoint_scope")=="two-checked-local-numerical-minima"
           and h00.get("ground_rigid_rank")==h00.get("excited_rigid_rank")==5
           and h00.get("ground_state_index")==0 and type(h00.get("excited_state_index")) is int
           and h00["excited_state_index"]>0,
           "harmonic FC requires two verified linear diatomic minima")
    ug,ue=h00["ground_frequencies_cm1"],h00["excited_frequencies_cm1"]
    mg=h00.get("masses_amu")
    need(type(ug) is list and type(ue) is list and len(ug)==len(ue)==1
           and finite(ug[0],100,10000) and finite(ue[0],100,10000)
           and type(mg) is list and len(mg)==2 and all(finite(x,.9,100) for x in mg)
           and h00.get("mass_model")=="conventional-average-neutral-atomic-mass",
           "harmonic FC requires a single resolved stretch on each surface with common masses")
    kg,ke=h00["ground_geometry_angstrom"],h00["excited_geometry_angstrom"]
    rg,re_short=_distance(kg),_distance(ke)
    need(type(curvature) is dict and curvature.get("schema")==O.C.SCHEMA
         and type(curvature.get("geometry_bohr")) is list and len(curvature["geometry_bohr"])==2
         and all(type(r) is list and len(r)==3 and all(finite(q,-100,100) for q in r)
                 for r in curvature["geometry_bohr"]),
         "harmonic FC requires the full-precision recertified excited geometry")
    G=curvature["geometry_bohr"]
    need(all(abs(q*O.C.BOHR_ANG-s)<=8e-8 for qr,sr in zip(G,ke) for q,s in zip(qr,sr[1:])),
         "full-precision excited geometry does not match the checked 0-0 endpoint")
    re=math.dist(*G)
    need(abs(re-re_short)<3e-7,"truncated excited endpoint no longer reproduces its bond length")
    need([r[0] for r in kg]==[r[0] for r in ke]
           and type(line) is dict and line.get("schema")==TE.SCHEMA and line.get("gauge")=="length"
           and line.get("line_kind")=="vertical-emission-electric-dipole"
           and line.get("geometry_angstrom")==ke and line.get("initial_electronic_state_index")==h00["excited_state_index"]
           and line.get("final_electronic_state_index")==0
           and finite(line.get("electric_dipole_strength_au"),1e-12,1e6),
           "harmonic FC emission needs an allowed, native length-gauge dipole on the tracked endpoint")
    mass=mg[0]*mg[1]/sum(mg)
    scale=mass*ATOMIC_MASS_KG*(2*math.pi*LIGHT_M_PER_S*100)*BOHR_M**2/HBAR
    ag,ae=scale*ug[0],scale*ue[0]
    nu_g=PLANCK*LIGHT_M_PER_S*100*ug[0]/HARTREE_J
    nu_e=PLANCK*LIGHT_M_PER_S*100*ue[0]/HARTREE_J
    origin=h00["harmonic_00_hartree"]
    zg,ze=h00["ground_harmonic_zpe_hartree"],h00["excited_harmonic_zpe_hartree"]
    gap_elec=h00["adiabatic_electronic_gap_hartree"]
    Ee,Eg=h00["excited_electronic_energy_hartree"],h00["ground_electronic_energy_hartree"]
    need(finite(Ee) and finite(Eg) and finite(gap_elec,1e-4,100)
         and abs(gap_elec-(Ee-Eg))<2e-10 and finite(origin,1e-4,100)
         and finite(zg,0,1) and finite(ze,0,1)
         and abs(zg-.5*nu_g)<1e-9 and abs(ze-.5*nu_e)<1e-9
         and abs(origin-(gap_elec+ze-zg))<2e-10
         and finite(h00["harmonic_00_ev"],0,3000) and abs(h00["harmonic_00_ev"]-origin*TE.HARTREE_TO_EV)<1e-8,
         "harmonic FC energies do not reproduce the signed 0-0 and two stretch zero-point energies")
    A,tail,z=overlaps(ag,ae,re-rg)
    Pg=_radial_leakages(ag,rg,MAX_FINAL_V)
    Pe=_radial_leakages(ae,re,0)[0]
    if Pe>NEGATIVE_RADIAL_LIMIT:
        raise ValueError("excited harmonic wavefunction too close to the zero-bond boundary")
    provisional=[]
    omitted=[]
    closed=[]
    nonlocal_amplitude=[]
    open_rates=[]
    for n,x in enumerate(A):
        # Preserve mathematical selection rule; no arbitrary absolute value of a gap.
        q=x*x
        E=origin-n*nu_g
        if E<=GAP_FLOOR_HARTREE:
            closed.append(q)
            continue
        ev=E*TE.HARTREE_TO_EV
        open_rates.append(ev**3*q)
        if q<DIAGNOSTIC_FLOOR:
            omitted.append(q)
        elif Pg[n]>NEGATIVE_RADIAL_LIMIT:
            nonlocal_amplitude.append(q)
        else:
            provisional.append(dict(final_v=n,photon_energy_ev=ev,photon_wavelength_nm=TE.HC_EV_NM/ev,
                                    franck_condon_factor=q,ground_negative_bond_probability=Pg[n]))
    covered=math.fsum(row["franck_condon_factor"] for row in provisional)
    need(provisional and covered>1e-10,"no numerically resolved positive-energy harmonic FC line")
    rates=[row["photon_energy_ev"]**3*row["franck_condon_factor"] for row in provisional]
    sumrate=math.fsum(rates)
    need(sumrate>1e-16 and math.isfinite(sumrate),"no resolved relative emission rate")
    for row,w in zip(provisional,rates):
        row["relative_photon_rate"]=w/sumrate
    max_radial=max(row["ground_negative_bond_probability"] for row in provisional)
    return dict(
        schema=SCHEMA,model="1d-full-line-harmonic-condon-excited-v0",
        chemical_species=[r[0] for r in kg],masses_amu=mg,reduced_mass_amu=mass,
        final_mass_model=h00["mass_model"],initial_electronic_state_index=h00["excited_state_index"],
        final_electronic_state_index=0,initial_v=0,harmonic_origin_ev=h00["harmonic_00_ev"],
        ground_bond_bohr=rg,excited_bond_bohr=re,ground_stretch_cm1=ug[0],excited_stretch_cm1=ue[0],
        ground_oscillator_exponent_per_bohr2=ag,excited_oscillator_exponent_per_bohr2=ae,
        source_00_sha256=signature(h00),source_dipole_sha256=signature(line),
        source_excited_curvature_sha256=signature(curvature),
        relative_rate_convention="E^3*FC normalized over displayed positive-energy lines only",
        zero_bond_excited_tail=Pe,max_displayed_ground_negative_bond_probability=max_radial,
        negative_bond_warning_threshold=NEGATIVE_RADIAL_LIMIT,
        positive_energy_reported_fc_mass=covered,tiny_positive_energy_fc_mass=math.fsum(omitted),
        large_amplitude_omitted_fc_mass=math.fsum(nonlocal_amplitude),
        displayed_fraction_of_sampled_model_photon_rate=sumrate/math.fsum(open_rates),
        closed_sampled_fc_mass=math.fsum(closed),numerical_unsampled_mass_upper=tail,
        tail_generating_function_probe=z,largest_sampled_final_v=MAX_FINAL_V,
        no_rotation_broadening_anharmonicity_or_absolute_rate=True,
        lines=provisional,
    )

