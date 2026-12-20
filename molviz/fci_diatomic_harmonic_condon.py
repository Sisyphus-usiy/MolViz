"""Excited v=0 to lower stretch progression: a guarded harmonic Condon model."""
from pathlib import Path
import math
import json
import numpy as np
from . import fci_relaxed_diatomic_emission as base
from .fci_singlet_plane import Error,bad,stop,matrix
from .fci_singlet_vertical_emission import canonical,sha

SCHEMA='molviz.fci-diatomic-harmonic-condon/1'
TAIL=1.e-11
LEDGER_NUM=2.e-12
LEAK_LIMIT=1.e-3
MIN_BRIGHT=1.e-8
MAX_N=192
ISO={'1H':('H','proton-electron mass ratio'),
     '2H':('H','deuteron-electron mass ratio'),
     '3He':('He','helion-electron mass ratio'),
     '4He':('He','alpha particle-electron mass ratio')}


def read(t):
    if isinstance(t,(str,Path)):
        try:
            p=Path(t)
            if p.stat().st_size>65536:bad('Harmonic Condon task exceeds input limit')
            t=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,ValueError,UnicodeError,RecursionError) as exc:
            bad('Cannot read finite harmonic Condon task: '+str(exc))
    try:
        if len(canonical(t))>65536:bad('Harmonic Condon task exceeds input limit')
    except (ValueError,TypeError,RecursionError) as exc:
        bad('Cannot canonicalize finite harmonic Condon task: '+str(exc))
    if type(t) is not dict or set(t)!={'schema','upper_relaxation_task','lower_relaxation','isotopes'} or t['schema']!=SCHEMA:
        bad('Both upper and lower relaxation tasks and explicit nuclear isotopes are required')
    upper=t['upper_relaxation_task'];low=t['lower_relaxation']
    if type(upper) is not dict or upper.get('schema')!=base.SCHEMA:
        bad('Requires the original exact relaxed-diatomic-emission upper task')
    if type(low) is not dict or set(low)!={'singlet_ordinal','seed_bond_bohr','bond_bracket_bohr'}:
        bad('Missing complete lower same-method relaxed bond input; arbitrary final coordinates are not accepted')
    if type(low['singlet_ordinal']) is not int or type(upper.get('upper_singlet_ordinal')) is not int or not 1<=low['singlet_ordinal']<upper['upper_singlet_ordinal']:
        bad('Specify a lower ascending spin-singlet ordinal distinct from the prepared upper')
    m=t['isotopes']
    if (type(m) is not list or len(m)!=2 or any(type(x) is not str or x not in ISO for x in m)
        or [ISO[x][0] for x in m]!=upper.get('symbols')):
        bad('Use correctly ordered nuclear isotope labels 1H, 2H, 3He, or 4He for the electronic task')
    if type(low['seed_bond_bohr']) not in (int,float):
        bad('Lower seed bond must be a finite number in Bohr')
    a,b=map(float,matrix(low['bond_bracket_bohr'],(2,)))
    seed=float(low['seed_bond_bohr'])
    if not .75<=a<seed<b<=10. or not .015<=b-a<=2.:
        bad('Lower seed bond must lie inside a valid bounded interval, all in Bohr')
    return t,(a,b,seed)


def tighter(curve,r,proved):
    a,b=proved['root_inclusion_bracket_bohr']
    for h in (3.e-7,1.e-7,3.e-8,1.e-8):
        lo,hi=r-h,r+h
        if not a<lo<hi<b:continue
        RC,g,err,M=curve.cell(lo,hi)
        xl,xr=curve.point(lo)[4],curve.point(hi)[4]
        if g<=base.GAP or not xl<-base.SLOPE_MARGIN or not xr>base.SLOPE_MARGIN:continue
        T3=M[3]+6*M[1]*M[2]/g+12*M[1]**3/g**2+6*curve.Cu/lo**4
        rr=max(hi-RC,RC-lo)
        HH=curve.point(RC)[5]
        hlo=HH-T3*rr-base.SLOPE_MARGIN
        hhi=HH+T3*rr+base.SLOPE_MARGIN
        if hlo<=0:continue
        K,D,e,V,g0,H0=curve.point(r)
        E0=float(e[curve.n]+curve.Cu/r)
        Ee=abs(g0)*h+.5*hhi*h*h+base.EVAL_MARGIN*(1.+abs(E0))
        return dict(bond_bohr=r,stationary_bracket_bohr=[lo,hi],signed_bracket_slopes_Ha_per_Bohr=[xl,xr],
            same_state_gap_lower_Ha=g,potential_at_model_center_Ha=E0,local_minimum_energy_enclosure_Ha=[E0-Ee,E0+Ee],
            curvature_center_Ha_per_Bohr2=H0,curvature_enclosure_Ha_per_Bohr2=[hlo,hhi],
            total_third_derivative_abs_bound_Ha_per_Bohr3=T3)
    stop('Both active levels need tighter signed curvature and minimum-energy brackets')


def tail_proof(a,b,lc,n):
    # This is a Chernoff bound of the positive number distribution, evaluated at
    # several legal s>1. No reliance on 1-sum cancellation to bound the tail.
    smax=min(64.,.98/abs(a)) if a else 64.
    if smax<=1.:
        stop('Harmonic distortion leaves no safely evaluable tail moment')
    v=[]
    for s in 1.+(smax-1.)*np.geomspace(.002,1.,47):
        if abs(a)*s>=1.:continue
        x=1.-a*s; y=1.+a*s; z=(n+1)*math.log(s)
        logM=2*lc-.5*(math.log(x)+math.log(y))+b*b*s/x
        mean=a*a*s*s/(x*y)+b*b*s/(x*x)
        v.append((logM-z,logM-z+math.log(max(mean,1.e-250)),float(s)))
    x,y,s=min(v,key=lambda p:p[0])
    return math.exp(min(0.,x)+LEDGER_NUM),math.exp(y+LEDGER_NUM) if y<700. else math.inf,s


def full_line(au,ag,ru,rg):
    from scipy.special import erfc
    a=(ag-au)/(ag+au)
    b=math.sqrt(2*ag)*au*(ru-rg)/(au+ag)
    lc=.5*math.log(2*math.sqrt(au*ag)/(au+ag))-.5*au*ag/(au+ag)*(ru-rg)**2
    if abs(a)>.91 or not -220.<lc<=1.e-10:stop('Oscillator displacement/frequency ratio exceeds the resolvable model domain')
    c=[math.exp(lc)];p=[]
    # Independent one-sided norm of the nth final eigenfunction: derivative of
    # phi_n*phi_(n-1) integrates to this boundary recurrence.
    t=math.sqrt(ag)*rg
    p.append(.5*float(erfc(t)))
    prev=0.;cur=math.pi**-.25*math.exp(-t*t/2.)
    for n in range(1,MAX_N+1):
        c.append((b*c[-1]+(a*math.sqrt(n-1)*c[-2] if n>1 else 0.))/math.sqrt(n))
        nxt=math.sqrt(2./n)*t*cur-math.sqrt((n-1.)/n)*prev
        p.append(p[-1]+nxt*cur/math.sqrt(2*n))
        prev,cur=cur,nxt
        if n>=12 and n%4==0:
            bound,meanbound,s=tail_proof(a,b,lc,n)
            if bound<TAIL and math.isfinite(meanbound):break
    else:stop('Could not certify harmonic overlap tail inside the given work cap')
    C=np.array(c);P=C*C
    if np.min(p)<-LEDGER_NUM or np.max(p)>1.+LEDGER_NUM or not np.isfinite(P).all():
        stop('Finite harmonic partition quantum weights are numerically unresolved')
    p=np.clip(p,0.,1.)
    mean=a*a/(1-a*a)+b*b/(1-a)**2
    finite=math.fsum(float(x) for x in P)
    weighted=math.fsum(float(k*x) for k,x in enumerate(P))
    if not -LEDGER_NUM<=1.-finite<=bound+LEDGER_NUM or not -LEDGER_NUM<=mean-weighted<=meanbound+LEDGER_NUM:
        stop('Harmonic completeness and number moment checks do not close')
    negupper=.5*float(erfc(math.sqrt(au)*ru))
    neglower=float(P@p)
    # Reject an actually unphysical overlap projection in the 1-D internuclear
    # model, not merely a large displacement by itself.
    if negupper>LEAK_LIMIT or neglower+bound+LEDGER_NUM>LEAK_LIMIT:
        stop(f'Whole-line radial model has excessive negative-bond leakage: prepared {negupper:.6g}, FC-weighted final {neglower:.6g}; no progression returned')
    return C,P,p,dict(squeeze_parameter=a,displacement_parameter=b,log_ground_overlap=lc,max_computed_final_v=n,
        number_generating_evaluation_s=s,analytic_omitted_final_rank_probability_upper=bound,
        analytic_omitted_number_moment_upper=meanbound,retained_probability_mass=finite,full_number_moment=mean,
        retained_number_moment=weighted,completeness_gap_numerical=1.-finite,negative_bond_probability_prepared=negupper,
        FC_weighted_final_negative_bond_mass_computed=neglower,
        FC_weighted_final_negative_bond_mass_upper=neglower+bound+LEDGER_NUM,
        acceptable_negative_bond_mass_upper=LEAK_LIMIT)


def bridge(curve,r1,r2):
    if abs(r2-r1)<=1.e-8:
        r=(r1+r2)*.5
        p=curve.point(r)[2];g=float(min(abs(p[curve.n]-np.delete(p,curve.n))))
        return dict(limits_bohr=[r1,r2],min_gap_lower_Ha=g-base.EVAL_MARGIN,whole_path_cells=[],common_centers=True)
    curve.cover=[]
    g=curve.isolated(r1,r2)
    return dict(limits_bohr=[r1,r2],min_gap_lower_Ha=g,whole_path_cells=curve.cover,common_centers=False)


def dipole(curve,upper,lower,r,axis):
    e,V=curve.point(r)[2:4]
    d=np.einsum('i,aij,j->a',V[:,lower],curve.mu(r,axis,np.zeros(3)),V[:,upper])
    u=np.array([.34,-.26,.57])
    q=np.einsum('i,aij,j->a',V[:,lower],curve.mu(r,axis,u),V[:,upper])
    if np.max(abs(d-q))>7.e-10:stop('Origin change altered a Condon diagnostic off-diagonal transition')
    return float(d@d)


def run(task):
    try:from scipy import constants as const
    except ImportError:raise Error('E_ENGINE_MISSING','Harmonic Condon workflow needs optional SciPy') from None
    t,bl=read(task);uu=t['upper_relaxation_task'];ll=t['lower_relaxation']
    up=base.run(uu)
    i=up['upper_singlet_ordinal']-1;j=ll['singlet_ordinal']-1
    bright=up['lines'][j];strength=bright['electronic_dipole_strength_e2_Bohr2']
    if bright['electric_dipole_dark_at_model_tolerance'] or not strength>MIN_BRIGHT**2:
        stop('The exact upper-geometry selected electronic transition is dark at model tolerance; no Condon progression')
    z=[1+(a=='He') for a in up['symbols']]
    lo=base.Curve(z,j);hi=base.Curve(z,i)
    rg,raw_g=lo.local_min(bl[2],bl[0],bl[1]);ru=up['relaxed_bond_bohr']
    U=tighter(hi,ru,up['qualification']);L=tighter(lo,rg,raw_g)
    X=np.array(up['relaxed_coordinates_bohr']);axis=(X[1]-X[0])/ru
    l,h=sorted((rg,ru))
    ub=bridge(hi,l,h);lb=bridge(lo,l,h)
    if min(ub['min_gap_lower_Ha'],lb['min_gap_lower_Ha'])<=base.GAP:
        stop('Cannot resolve both electronic branches across the paired minima')
    ms=[const.physical_constants[ISO[k][1]][0] for k in t['isotopes']]
    mu=ms[0]*ms[1]/sum(ms)
    def freq(m):
        c=m['curvature_center_Ha_per_Bohr2']; k=m['curvature_enclosure_Ha_per_Bohr2']
        return math.sqrt(c/mu),[math.sqrt(v/mu) for v in k]
    wu,Wu=freq(U);wg,Wg=freq(L)
    u0=U['potential_at_model_center_Ha'];g0=L['potential_at_model_center_Ha']
    eu=U['local_minimum_energy_enclosure_Ha'];eg=L['local_minimum_energy_enclosure_Ha']
    E00=u0-g0+.5*(wu-wg)
    bounds=[eu[0]-eg[1]+.5*(Wu[0]-Wg[1]),eu[1]-eg[0]+.5*(Wu[1]-Wg[0])]
    if not bounds[0]>0:stop('No positive-resolved harmonic 0–0 gap within the paired model')
    coeff,P,npbond,ledger=full_line(mu*wu,mu*wg,ru,rg)
    lines=[];openw=[];closed=[];ambig=[]
    eh=const.physical_constants['Hartree energy'][0]
    for v,(cv,p,negative) in enumerate(zip(coeff,P,npbond)):
        de=E00-v*wg
        a,b=bounds[0]-v*Wg[1],bounds[1]-v*Wg[0]
        if a>0.:
            lines.append(dict(final_v=v,prepared_v=0,photon_Ha=de,photon_model_interval_Ha=[a,b],
                photon_eV=de*eh/const.elementary_charge,vacuum_wavelength_nm=1.e9*const.h*const.c/(de*eh),
                harmonic_FC_factor=float(p),phase_convention_harmonic_overlap=float(cv),
                full_line_final_negative_bond_probability=float(negative),
                Condon_dipole_factor_e2_Bohr2=float(strength*p)))
            openw.append(float(p))
        elif b<0.:
            closed.append(float(p))
        else:
            if p>LEDGER_NUM:stop('A meaningful Franck–Condon line straddles the zero-photon threshold')
            ambig.append(float(p))
    ledger.update(open_photon_overlap_mass_computed_no_renormalization=math.fsum(openw),
        closed_photon_overlap_mass_computed=math.fsum(closed),
        ambiguous_photon_overlap_mass_computed=math.fsum(ambig),
        all_computed_basis_overlaps=coeff.tolist(),
        all_computed_final_negative_bond_probabilities=npbond.tolist(),
        analytic_and_numerical_ledger_arithmetic='analytic identities and tail bounds evaluated in binary64; not formal outward rounded')
    vgap=bright['photon_gap_Ha']
    paired=hi.point(ru)[2]; lower_lift=float(paired[j]+hi.Cu/ru-g0)
    harm_lift=.5*L['curvature_center_Ha_per_Bohr2']*(ru-rg)**2
    if abs(u0-g0-lower_lift-vgap)>7.e-10:
        stop('Paired minima and older exact vertical gap do not match')
    diagnostic=[]
    for r in (rg,(rg+ru)*.5,ru):
        diagnostic.append(dict(bond_bohr=r,fixed_nuclei_electronic_strength_diagnostic_e2_Bohr2=dipole(hi,i,j,r,axis)))
    if abs(diagnostic[-1]['fixed_nuclei_electronic_strength_diagnostic_e2_Bohr2']-strength)>7.e-10:
        stop('Condon fixed dipole does not match the authenticated upper-geometry transition')
    dg=max(abs(v['fixed_nuclei_electronic_strength_diagnostic_e2_Bohr2']/strength-1.) for v in diagnostic)
    return dict(ok=True,schema=SCHEMA,method='two-electron H/He diatomic singlet FCI/STO-3G, one harmonic stretch per surface, Condon v=0 emission',
        canonical_task_sha256=sha(t),upper_predecessor_exact_receipt_sha256=sha(up),symbols=up['symbols'],charge=up['charge'],
        upper_singlet_ordinal=i+1,lower_singlet_ordinal=j+1,mass_convention='bare nuclear masses in electron-mass units',isotopes=t['isotopes'],
        nuclear_masses_in_me=ms,reduced_mass_in_me=mu,one_harmonic_internal_dof=1,
        same_electronic_branch_between_minima={'upper':ub,'lower':lb},
        upper_relaxed={**U,'parent_whole_bond_gap_lower_Ha':up['qualification']['upper_path_gap_lower_Ha'],
            'omega_Ha':wu,'omega_enclosure_Ha':Wu},
        lower_relaxed={**L,'parent_whole_bond_gap_lower_Ha':raw_g['upper_path_gap_lower_Ha'],
            'omega_Ha':wg,'omega_enclosure_Ha':Wg},
        electronic_gap_at_separate_local_minima_Ha=u0-g0,emitting_geometry_electronic_vertical_gap_Ha=vgap,
        harmonic_0_0_Ha=E00,harmonic_0_0_eV=E00*eh/const.elementary_charge,harmonic_0_0_model_bounds_Ha=bounds,
        fixed_electronic_Condon_dipole_strength_e2_Bohr2=strength,
        diagnostics={'actual_lower_potential_rise_at_upper_geometry_Ha':lower_lift,'harmonic_lower_potential_rise_at_upper_geometry_Ha':harm_lift,
          'signed_harmonic_rise_error_Ha':harm_lift-lower_lift,
          'sampled_electronic_dipole_geometry_dependence_NOT_used_as_Cmatrix':diagnostic,
          'max_observed_relative_electronic_dipole_strength_change':dg,
          'caution':'Deliberately harmonic and fixed dipole; these diagnostics can show substantial anharmonicity and non-Condon behavior. No quantitative physical progression is inferred.'},
        weight_ledger=ledger,lines=lines,
        actual_scope='Model harmonic ZPE difference and normalized full-basis Franck-Condon overlaps. Photon-open sticks are not renormalized. No true anharmonic/vibronic spectrum or rates, rotational/density/environment effects, lifetime or measured intensities.',
        arithmetic='Analytic radial and Gaussian inequalities evaluated with conservative binary64 margins; no formal directed-rounding proof.')
