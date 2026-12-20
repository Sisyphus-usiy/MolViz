"""Strictly linked RHF/CIS two-local-minimum common-chart Condon sticks, Linux."""
import math
import numpy as np

from . import polyatomic_harmonic_fc as FC
from . import tdopt_curvature as C
from . import tdopt_harmonic as H
from . import tdopt_harmonic_00 as O
from . import td_emission as TE

OPTION = "tdopt_polyatomic_fc"
FIELD = "tdopt_linked_polyatomic_condon"
CHECK = "tdopt_linked_polyatomic_condon_verified"
SCHEMA = "molviz.rhf-cis-linked-polyatomic-condon/1"
MAX_STATES = 160000
TAIL_TARGET = 1e-8
PRINT_FLOOR = 1e-12
RATE_MERGE_CM1 = .1
DIPOLE_STRENGTH_FLOOR = 1e-12
HPLANCK = 6.62607015e-34
C_M_S = 299792458.
EH_J = 4.3597447222060e-18
BOHR_M = 5.29177210544e-11
E_C = 1.602176634e-19
EPS0 = 8.8541878188e-12


def requested(options, engine, job_type, method):
    v = options.get(OPTION, False)
    C.need(type(v) is bool, OPTION+" must be a boolean")
    if v:
        C.need(O.requested(options, engine, job_type, method)
               and options.get("tdopt_fc_progression", False) is False,
               OPTION+" requires the native harmonic 0-0 route, not the diatomic FC selector")
    return v


def _indices(d, n):
    # Stable graded occupation order, no duplicate tuple.
    if d == 1:
        yield (n,)
    else:
        for a in range(n+1):
            for t in _indices(d-1, n-a):
                yield (a, *t)


def _gaussian(w, w_final_other, J, d):
    # In final-mode coordinates the prepared ket is centered at d.
    # D indexes the opposite frequency basis *in* final mode coordinates.
    p = np.diag(w)
    q = (J*w_final_other[None, :]) @ J.T
    s = p+q
    G = np.linalg.solve(s, np.eye(len(w)))
    G = (G+G.T)*.5
    mu = G@(q@d)
    D = np.sqrt(w)
    mean = math.sqrt(2.)*D*mu
    B = 2.*(D[:,None]*G*D[None,:])-np.eye(len(w))
    eig, W = np.linalg.eigh(B)
    c = W.T@mean
    l0 = FC._overlaps(w,w_final_other,J,d,0)[0][0][1]
    test = .5*math.fsum(math.log1p(-u*u) for u in eig)-math.fsum(c*c/(1.-eig))
    C.need(np.max(abs(eig))<.90 and abs(test-math.log(l0))<1e-10,
           "Condon Gaussian normalization or width is unresolved")
    return mean,B,eig,c,l0


def _tail(z, eig, c, n):
    if max(abs(eig))*z>=1.-1e-12:
        return math.inf
    logF = .5*math.fsum(np.log1p(-eig**2)-np.log1p(-(eig*z)**2))
    logF += math.fsum(c*c*((z-1.)/((1.-eig*z)*(1.-eig))))
    return logF-(n+1)*math.log(z)


def amplitudes(w,other,J,d):
    mean,B,eig,c,p0 = _gaussian(w,other,J,d)
    d0 = len(w)
    z_grid=1.+np.geomspace(1.e-4,6.,181)
    n=0
    while math.comb(n+d0,d0)<=MAX_STATES:
        logtail,z = min((_tail(z,eig,c,n),float(z)) for z in z_grid)
        if logtail <= math.log(TAIL_TARGET/2):
            break
        n+=1
    C.need(math.comb(n+d0,d0)<=MAX_STATES,
           "Polyatomic harmonic vibrational tail exceeds the one-run state budget (no partial normalized spectrum)")
    tail=math.exp(max(-745.,logtail))
    zero=(0,)*d0
    A={zero:math.sqrt(p0)}
    compare=0.
    for total in range(1,n+1):
        for v in _indices(d0,total):
            occ=[j for j,x in enumerate(v) if x]
            out=[]
            for k in (occ if len(occ)<=2 else (occ[0],occ[-1])):
                u=v[:k]+(v[k]-1,)+v[k+1:]
                terms=[mean[k]*A[u]]
                for j in occ:
                    if u[j]:
                        lo=u[:j]+(u[j]-1,)+u[j+1:]
                        terms.append(B[k,j]*math.sqrt(u[j])*A[lo])
                out.append(math.fsum(terms)/math.sqrt(v[k]))
            compare=max(compare,max(out)-min(out))
            A[v]=math.fsum(out)/len(out)
    known = math.fsum(a*a for a in A.values())
    C.need(np.isfinite(compare) and compare<=5e-10 and (1-tail-2e-12<=known<=1+2e-12),
           "Harmonic recurrence or analytic normalization did not reproduce")
    # Exact inherited overlap algebra is also checked, on every run, at q <= 2.
    baseline,_=FC._overlaps(w,other,J,d,min(2,n))
    err=0.
    for q,p in baseline:
        u=tuple(q.count(i) for i in range(d0))
        err=max(err,abs(p-A[u]**2))
    C.need(err<1e-11,"Multiquantum recurrence disagrees with inherited low-order FC model")
    return A,dict(maximum_total_quanta=n,state_count=len(A),
                  enumerated_probability=known,
                  harmonic_omitted_probability_chernoff_bound=tail+2e-12,
                  chernoff_z=z,largest_lowering_axis_amplitude_disagreement=compare,
                  low_order_inherited_probability_max_difference=err)


def _sticks(A,w,e00,dip2,emission,ledger):
    vel = []
    unreported = []
    closed = []
    for q,a in A.items():
        p = a*a
        energy = e00+(-1. if emission else 1.)*math.fsum(qj*wj for qj,wj in zip(q,w))
        if energy<=FC.THRESHOLD:
            closed.append(p)
        elif p<PRINT_FLOOR:
            unreported.append(p)
        else:
            vel.append((energy,q,p))
    vel.sort(key=lambda a:(a[0],a[1]))
    rows=[]
    for e,q,p in vel:
        if not rows or e-rows[-1][0][0]>RATE_MERGE_CM1/FC.CM_PER_HA:
            rows.append([])
        rows[-1].append((e,q,p))
    output=[]
    rate_factor=(EH_J/(HPLANCK/(2*math.pi)))**3*(E_C*BOHR_M)**2 / (
                      3*math.pi*EPS0*(HPLANCK/(2*math.pi))*C_M_S**3)
    for group in rows:
        p=math.fsum(z[2] for z in group)
        e=math.fsum(z[0]*z[2] for z in group)/p
        row={"photon_energy_ev":e*FC.EV_PER_HA,"photon_wavenumber_cm1":e*FC.CM_PER_HA,
             "vacuum_wavelength_nm":1.e7/(e*FC.CM_PER_HA),"franck_condon_factor":p,
             "member_occupations_in_final_normal_modes":[list(g[1]) for g in group],
             "unaveraged_group_span_hartree":[group[0][0],group[-1][0]]}
        if emission:
            row["vacuum_condon_einstein_A_s_inverse"]=rate_factor*dip2*math.fsum(g[0]**3*g[2] for g in group)
        else:
            row["condon_absorption_oscillator_strength"]=2./3.*dip2*math.fsum(g[0]*g[2] for g in group)
        output.append(row)
    C.need(bool(output) and sum(len(g) for g in rows)<=MAX_STATES,
           "No positive nonzero-weight Condon lines in the resolved harmonic progression")
    return {"direction":"emission" if emission else "absorption",
            "prepared_surface":"excited" if emission else "ground",
            "prepared_vibrational_total_quanta":0,
            "final_surface":"ground" if emission else "excited",
            "positive_photon_formula":"E00 minus sum(v_i omega_ground_i)" if emission else "E00 plus sum(v_i omega_excited_i)",
            "probability_ledger":dict(ledger,reported_open_probability=math.fsum(e[2] for e in vel),
                 positive_unprinted_probability=math.fsum(unreported),closed_or_unresolved_probability=math.fsum(closed)),
            "sticks":output}


def summarize(verified00,raw00,curv,line,frames):
    """Only called inside the native receiver after its original evidence rechecks."""
    C.need(verified00.get("schema")==O.SCHEMA and verified00.get("electronic_model")==O.MODEL
           and verified00.get("ground_rigid_rank")==verified00.get("excited_rigid_rank")==6
           and C.finite(frames[-1].get("gmax"),0,3e-6),
           "Linked Condon requires two separately qualified nonlinear minima")
    C.need(C.signature(raw00)==verified00.get("native_ground_evidence_sha256")
           and C.signature(curv)==raw00.get("source_excited_curvature_sha256")
           and C.signature(frames[-1])==raw00.get("source_excited_frame_sha256")
           and line.get("schema")==TE.SCHEMA and line.get("response_solver")=="TDA"
           and line.get("initial_electronic_state_index")==verified00.get("excited_state_index"),
           "Linked Condon endpoints and electronic dipole do not bind to the same state and run")
    dip2=line["electric_dipole_strength_au"]
    C.need(C.finite(dip2,DIPOLE_STRENGTH_FLOOR,1e6),
           "Tracked upper endpoint is electric-dipole dark or its length-gauge moment is unresolved")
    g=raw00["ground"]
    x=np.array(curv["geometry_bohr"])
    B,T,R,_=C.frame(x,curv["internal_basis"])
    grad=np.array(curv["center_native"]["gradient"])
    ward=np.column_stack([np.cross(a,grad).ravel() for a in np.eye(3)])
    K=np.array(curv["verification"]["native_projected_hessian"])
    he=H._ward_matrix(K,B,R,ward)
    z=verified00["ground_geometry_angstrom"]
    m=verified00["masses_amu"]
    def s(x,h):
        return {"atoms":[dict(id=f"atom{i+1}", element=row[0], mass_u=u, xyz_bohr=list(pos))
                         for i,(row,u,pos) in enumerate(zip(z,m,x))],
                "hessian_hartree_per_bohr2":np.asarray(h).tolist()}
    model=dict(schema=FC.REQUEST, ground=s(g["geometry_bohr"],g["hessian_hartree_per_bohr2"]),
               excited=s(curv["geometry_bohr"],he),
               electronic_minimum_gap_hartree=verified00["adiabatic_electronic_gap_hartree"])
    gap,wg,we,U,d,diag=FC._model(model)
    e00=gap+.5*math.fsum(we)-.5*math.fsum(wg)
    C.need(e00>FC.THRESHOLD and np.max(abs(U.T@U-np.eye(len(wg))))<1e-10,
           "Common-chart Duschinsky normal basis or signed 0-0 is unresolved")
    Ae,LE=amplitudes(wg,we,U,d)
    Aa,LA=amplitudes(we,wg,U.T,-U.T@d)
    C.need(abs(next(iter(Ae.values()))**2-next(iter(Aa.values()))**2)<2e-12,
           "Emission and absorption 0-0 Franck-Condon overlap reciprocity failed")
    return dict(ok=True,schema=SCHEMA,model=O.MODEL,basis=verified00["basis"],
                scope="3 to 4 nonlinear atoms; within inherited neutral conventional CPU RHF/TDA guard",
                two_local_numerical_minima_verified=True,
                source_raw_00_sha256=C.signature(raw00), source_vertical_dipole_receipt_sha256=C.signature(line),
                source_curvature_sha256=C.signature(curv), source_fc_cartesian_model_sha256=C.signature(model),
                lower_electronic_state_index=0,upper_electronic_state_index=verified00["excited_state_index"],
                length_gauge_electronic_dipole_strength_at_upper_minimum_e2_bohr2=dip2,
                adiabatic_electronic_gap_hartree=gap,
                local_tangent_harmonic_0_0_hartree=verified00["harmonic_00_hartree"],
                common_chart_harmonic_0_0_hartree=e00,common_chart_harmonic_0_0_eV=e00*FC.EV_PER_HA,
                vertical_emission_energy_eV=line["transition_energy_ev"],
                mass_model=verified00["mass_model"], alignment=diag,
                shared_chart_duschinsky_J=U.T.tolist(),shared_chart_duschinsky_K=(-U.T@d).tolist(),
                duschinsky_equation="Q_excited = J Q_ground + K in mass_e^1/2 bohr; mode phases/degenerate bases arbitrary",
                ground_frequencies_cm1=(wg*FC.CM_PER_HA).tolist(),excited_common_frequencies_cm1=(we*FC.CM_PER_HA).tolist(),
                emission=_sticks(Ae,wg,e00,dip2,True,LE),absorption=_sticks(Aa,we,e00,dip2,False,LA),
                printed_probability_floor=PRINT_FLOOR,line_group_anchor_resolution_cm1=RATE_MERGE_CM1,
                root_tracking="dense gap and many-electron overlap verified at geometrically tracked points and derivative stencils; no continuum branch/crossing certificate",
                interpretation="Frozen electronic length-gauge dipole in both directions. Exact overlaps only for the common-tangent quadratic nuclear model, not a full vibronic spectrum, experimental prediction, or radiative lifetime. Degenerate mode labels are basis-dependent; sum grouped strengths.")
