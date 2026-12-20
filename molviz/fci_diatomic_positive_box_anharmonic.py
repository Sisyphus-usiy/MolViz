"""Positive-R diatomic BO radial box eigenstates with coherent optical moments."""
from pathlib import Path
import math,json
import numpy as np
from . import fci_diatomic_harmonic_condon as harmonic
from . import fci_diatomic_harmonic_noncondon as optical
from . import fci_relaxed_diatomic_emission as di
from .fci_singlet_plane import matrix,Error,bad,stop
from .fci_singlet_vertical_emission import canonical,sha

SCHEMA='molviz.fci-diatomic-positive-box-anharmonic/1'
MESH=(95,191,383)
WALL_TRIMS=((.060,.140),(.100,.220))
MESH_E=2.e-8
WALL_E=2.e-6
EDGE_WIDTH=.150
MAX_EDGE_P=5.e-6
MESH_AMPLITUDE=1.2e-5
WALL_AMPLITUDE=5.e-4
MAX_OPTICAL=8.e-4
NUM_AMPLITUDE=2.e-9


def load(t):
    if isinstance(t,(str,Path)):
        try:
            p=Path(t)
            if p.stat().st_size>65536:bad('Paired positive radial task exceeds input limit')
            t=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,ValueError,UnicodeError,RecursionError) as exc:
            bad('Cannot read paired positive radial task: '+str(exc))
    try:
        if len(canonical(t))>65536:bad('Paired positive radial task exceeds input limit')
    except (ValueError,TypeError,RecursionError) as exc:
        bad('Cannot canonicalize paired positive radial task: '+str(exc))
    if type(t) is not dict or set(t)!={'schema','paired_electronic_relaxation_task','positive_box_bohr','max_final_v'} or t['schema']!=SCHEMA:
        bad('Specify paired electronic relaxation input, positive radial domain, and the final-v cap')
    x=tuple(map(float,matrix(t['positive_box_bohr'],(2,))))
    if not .75<=x[0]<x[1]<=8. or not .80<=x[1]-x[0]<=6.:
        bad('Require a bounded positive radial box in Bohr, not an extrapolated or whole-line interval')
    n=t['max_final_v']
    if type(n) is not int or not 0<=n<=4:
        bad('This finite-model workflow reports v=0 to a caller-selected final cap from 0 through 4')
    prior,lb=harmonic.read(t['paired_electronic_relaxation_task'])
    return t,prior,lb,x,n


class BondDVR:
    def __init__(self,c,j,mu):
        try:
            from scipy.fft import dst
            from scipy.linalg import eigh
            from scipy.special import roots_legendre
        except ImportError:
            raise Error('E_ENGINE_MISSING','Positive-box radial eigenproblem needs optional SciPy') from None
        self.dst=dst;self.eigh=eigh;self.legendre=roots_legendre
        self.c=c;self.j=j;self.mu=mu
        self.T={}

    def two(self,a,b,n,L):
        tic=np.linspace(a,b,n+2)[1:-1]
        el=np.array([self.c.point(float(r))[2]+self.c.Cu/r for r in tic])
        if n not in self.T:
            Q=self.dst(np.eye(n),type=1,norm='ortho')
            self.T[n]=(Q,(Q*(np.arange(1,n+1)*math.pi)**2)@Q)
        B,K=self.T[n]
        T=K/(2*self.mu*(b-a)**2)
        def run(i,lev):
            H=T.copy();H[np.diag_indices(n)]+=el[:,i]
            E,X=self.eigh(H,subset_by_index=(0,lev-1))
            rem=float(np.max(abs(H@X-X*E)))
            if rem>1.e-8 or np.max(abs(X.T@X-np.eye(lev)))>1.e-9:stop('Finite-box radial eigensolver residual fails')
            for k in range(lev):
                signal=X[:,k][abs(X[:,k])>1.e-4*np.max(abs(X[:,k]))]
                if len(signal)<2 or np.sum(np.sign(signal[1:])!=np.sign(signal[:-1]))!=k:
                    stop('Bounded radial basis does not resolve the requested vibrational nodal order')
                X[:,k]*=math.copysign(1.,signal[0])
            return np.asarray(E),B@X,rem
        return run(self.c.n,1),run(self.j,L)

    @staticmethod
    def coeff(x,y):
        assert len(x)==len(y)
        n=len(x)
        r=np.correlate(x,y,mode='full')
        p=np.zeros(2*n+1)
        p[0]=r[n-1]
        p[1:n]=r[n:]+r[n-2::-1]
        p[2:]-=np.convolve(x,y)
        return p

    @staticmethod
    def measure(C,box,a,b):
        L=box[1]-box[0]
        l=a-box[0];h=b-box[0]
        m=np.arange(1,len(C))*math.pi/L
        return float((C[0]*(h-l)+np.dot(C[1:],(np.sin(m*h)-np.sin(m*l))/m))/L)

    @staticmethod
    def wave(c,box,pts):
        L=box[1]-box[0]
        u=(np.asarray(pts)-box[0])*math.pi/L
        return math.sqrt(2/L)*np.sin(u[:,None]*np.arange(1,len(c)+1))@c

    def compare(self,a,b,boxA,boxB):
        L=max(boxA[0],boxB[0]);R=min(boxA[1],boxB[1])
        x,w=self.legendre(400);p=(L+R)/2+x*(R-L)/2
        out=[]
        for A,B in zip(a,b):
            vv=[]
            for i in range(len(A[0])):
                u=self.wave(A[1][:,i],boxA,p);v=self.wave(B[1][:,i],boxB,p)
                vv.append(float((R-L)/2*(w@(u*v))))
            out+=vv
        return min(out),max(out)

    def amplitudes(self,u,v,box,cells):
        L=box[1]-box[0];m=np.arange(1,2*len(u)+1)*math.pi/L
        cs=[self.coeff(u,v[:,k]) for k in range(v.shape[1])]
        density=self.coeff(u,u)
        values=[[] for _ in cs];bvars=[]
        for z in cells:
            a=max(box[0],z['a_bohr']);b=min(box[1],z['b_bohr'])
            if b<=a:continue
            s=(z['b_mu_e_Bohr']-z['a_mu_e_Bohr'])/(z['b_bohr']-z['a_bohr'])
            p=z['a_mu_e_Bohr']+s*(a-z['a_bohr']);q=z['a_mu_e_Bohr']+s*(b-z['a_bohr'])
            l=a-box[0];h=b-box[0]
            d=(q*np.sin(m*h)-p*np.sin(m*l))/m+s*(np.cos(m*h)-np.cos(m*l))/m**2
            k=(p+q)/2*(b-a)
            for J,C in zip(values,cs):
                J.append(float((C[0]*k+C[1:]@d)/L))
            m_u=max(0.,self.measure(density,box,a,b))+2.e-12
            bvars.append(z['linear_dipole_interp_abs_bound_e_Bohr']**2*m_u)
        v=np.array([math.fsum(p) for p in values])
        if not np.isfinite(v).all() or not bvars:stop('Could not evaluate the exact finite sine-product integrations')
        return v,math.sqrt(math.fsum(bvars))+NUM_AMPLITUDE


class BoxOptical(optical.Optical):
    """Reuse exact signed chart guards; adaptive cells are then reweighted by actual radial states."""
    def __init__(self,z,i,j,domain,ru,rg,ku,mu,n,c):
        from scipy.special import erfc
        self.erfc=erfc
        self.z=z;self.i=i;self.j=j
        self.curve=c
        self.domain=domain
        self.Ru=ru;self.Rl=rg
        # This positive weight is ONLY a stable mesh importance rule; it is
        # not an initial wavefunction or a criterion on the new physical spectrum.
        self.au=math.sqrt(ku*mu)
        self.n=n
        self.axis=np.array([0.,0.,1.])
        self.ph=np.array([1.,-1.,1.])
        self.hom=z[0]==z[1]
        self.cells=[]
        self.total_boxes=0
        self.veil={}
        self.dip_cache={}
        self.max_origin_law=self.max_origin_offdiagonal=self.max_nuclear_offdiagonal=0.


def run(t):
    try:from scipy import constants
    except ImportError:raise Error('E_ENGINE_MISSING','Positive-R radial support needs optional SciPy') from None
    task,paired,lg,box,N=load(t)
    upper=di.run(paired['upper_relaxation_task'])
    i=upper['upper_singlet_ordinal']-1;j=paired['lower_relaxation']['singlet_ordinal']-1
    U=upper['relaxed_bond_bohr']
    signal=upper['lines'][j]
    if signal['electric_dipole_dark_at_model_tolerance']:
        stop('Selected authenticated electronic line is dark at the upper geometry')
    z=[1+(v=='He') for v in upper['symbols']]
    c=di.Curve(z,i);d=di.Curve(z,j)
    L,lq=d.local_min(lg[2],lg[0],lg[1])
    a,b=box
    if not a+.10<min(U,L)<=max(U,L)<b-.22:
        stop('Positive box and both inward wall tests must contain both authentic electronic minima')
    # The new nuclear Hamiltonian has a genuinely positive R-domain; it does
    # not compute or alter the earlier whole-line harmonic leakage criterion.
    ug=c.isolated(a,b);lowg=d.isolated(a,b)
    ms=[constants.physical_constants[harmonic.ISO[k][1]][0] for k in paired['isotopes']]
    mu=ms[0]*ms[1]/sum(ms)
    calc=BondDVR(c,j,mu)
    runs=[calc.two(a,b,n,N+1) for n in MESH]
    final=runs[-1];E0=float(final[0][0][0]);Els=final[1][0];details=[]
    for k,rr in zip(MESH,runs):
        errs=np.concatenate([rr[m][0]-final[m][0] for m in (0,1)])
        if max(abs(errs))>MESH_E:stop('Independent bond meshes do not converge the finite-box radial levels')
        cs=calc.compare(final,rr,box,box)
        if not cs[0]>.999995:stop('Finite-box vibrational state identities do not match across mesh refinement')
        details.append(dict(interior_points=k,steps_Bohr=(b-a)/(k+1),energies_Ha=[rr[0][0].tolist(),rr[1][0].tolist()],
                            max_spectral_matrix_numeric_residual=max(rr[0][2],rr[1][2]),minimum_signed_radial_state_overlap=cs[0],
                            eigenvalues_max_abs_delta_Ha=float(max(abs(errs)))))
    br=[]
    for x,y in WALL_TRIMS:
        z1=(a+x,b-y)
        p=calc.two(*z1,MESH[-1],N+1)
        delta=[p[n][0]-final[n][0] for n in (0,1)]
        max_err=float(max(np.max(abs(v)) for v in delta))
        if max_err>WALL_E:
            stop(f'Positive-R finite-box wall sensitivity {max_err:.7g} Ha exceeds {WALL_E:g} Ha for inner box [{z1[0]:.6g},{z1[1]:.6g}] Bohr; no stable transition claimed')
        if min(min(v) for v in delta)<-MESH_E:
            stop('Inward wall move violates the finite-domain variational energy ordering numerically')
        ov=calc.compare(final,p,box,z1)
        if ov[0]<=.99995:stop('Radial vibrational states change across the two finite box walls')
        q=dict(inner_box_Bohr=list(z1),energies_Ha=[p[0][0].tolist(),p[1][0].tolist()],
               signed_native_energy_changes_Ha=[v.tolist() for v in delta],
               max_abs_energy_change_Ha=max_err,minimum_same_v_signed_overlap_between_boxes=ov[0])
        br.append((z1,p,q))
    side0=a+EDGE_WIDTH;side1=b-EDGE_WIDTH
    pu=[calc.coeff(final[0][1][:,0],final[0][1][:,0])]
    pl=[calc.coeff(x,x) for x in final[1][1].T]
    strips=[[float(max(0.,calc.measure(q,box,a,side0))),float(max(0.,calc.measure(q,box,side1,b)))] for q in pu+pl]
    if max(sum(x) for x in strips)>MAX_EDGE_P:
        stop('Finite-box wavefunctions put excessive computed probability near the positive-R walls')
    blade=BoxOptical([1+(v=='He') for v in upper['symbols']],i,j,box,U,L,
                     upper['upper_internal_stretch_Hessian_Ha_per_Bohr2'],mu,N,c)
    anchor,curve=blade.stitch()
    if abs(anchor*anchor-signal['electronic_dipole_strength_e2_Bohr2'])>9.e-10:
        stop('Phase-coherent dipole does not match authenticated upper relaxed optical anchor')
    # Dedicated edge proof on the same authenticated domain. Dipole mesh
    # cells can be broad where the prepared amplitude is small; retaining a
    # fixed energy threshold requires a finer potential enclosure there.
    edge_record=[]
    energy_floors=[E0+MESH_E+.001,float(max(Els))+MESH_E+.001]
    def strip(l,r,state,depth=0):
        m,_,err,_=c.cell(l,r)
        ev=float(c.point(m)[2][(i,j)[state]])
        if ev+c.Cu/m<=energy_floors[state]:
            stop('Requested finite-box radial energy reaches the electronic edge-strip barrier')
        bound=ev-err+c.Cu/r
        if bound>energy_floors[state]:
            edge_record.append(dict(level=('upper' if state==0 else 'lower'),radial_box_bohr=[l,r],
                 potential_lower_bound_Ha=bound,midpoint_native_potential_Ha=ev+c.Cu/m,
                 barrier_floor_including_numerical_mesh_budget_Ha=energy_floors[state]))
            return bound
        if depth>10:stop('Cannot enclose the positive-R electronic edge-strip barrier at fixed threshold')
        x=(l+r)*.5
        return min(strip(l,x,state,depth+1),strip(x,r,state,depth+1))
    edges=[[strip(a,side0,k),strip(side1,b,k)] for k in (0,1)]
    native,il=calc.amplitudes(final[0][1][:,0],final[1][1],box,blade.cells)
    if il>MAX_OPTICAL:
        stop('Optical interpolation on the actual finite-box upper state exceeds the error budget')
    for e,rr in zip(details,runs):
        av,iv=calc.amplitudes(rr[0][1][:,0],rr[1][1],box,blade.cells)
        k=float(max(abs(av-native)))
        if k>MESH_AMPLITUDE:
            stop('Optical amplitude does not converge on the radial eigenfunction mesh')
        e.update(max_observed_amplitude_refinement_e_Bohr=k,measured_finite_state_interpolation_bound_e_Bohr=iv,signed_mesh_trial_amplitudes_e_Bohr=av.tolist())
    for box1,rr,e in br:
        av,iv=calc.amplitudes(rr[0][1][:,0],rr[1][1],box1,blade.cells)
        k=float(max(abs(av-native)))
        if k>WALL_AMPLITUDE:
            stop('Transition amplitudes are not stable to moving the two positive box walls')
        e.update(max_observed_amplitude_wall_change_e_Bohr=k,measured_finite_state_interpolation_bound_e_Bohr=iv,signed_inner_box_trial_amplitudes_e_Bohr=av.tolist())
    lines=[]
    eh=constants.physical_constants['Hartree energy'][0]
    for k,El in enumerate(Els):
        gap=E0-El
        if gap<=2*WALL_E+2*MESH_E:
            stop('Requested finite-box vibrational lines lack a robustly positive model photon gap')
        A=float(native[k])
        lines.append(dict(prepared_v=0,final_v=k,positive_finite_box_photon_energy_Ha=float(gap),
                          positive_finite_box_photon_energy_eV=float(gap*eh/constants.elementary_charge),
                          vacuum_wavelength_nm=float(1.e9*constants.h*constants.c/(gap*eh)),
                          signed_finite_box_model_amplitude_e_Bohr=A,
                          squared_finite_box_model_strength_e2_Bohr2=A*A,
                          fixed_discrete_state_dipole_only_strength_interval_e2_Bohr2=[max(0.,abs(A)-il)**2,(abs(A)+il)**2]))
    return dict(ok=True,schema=SCHEMA,method='Finite positive-R 1D Born-Oppenheimer radial sine-DVR on two authenticated singlet FCI/STO-3G diatomic curves, J=0',
        canonical_original_task_sha256=sha(task),canonical_reexecuted_upper_stage41_sha256=sha(upper),symbols=upper['symbols'],charge=upper['charge'],
        upper_singlet_ordinal=i+1,lower_singlet_ordinal=j+1,isotopes=paired['isotopes'],reduced_nuclear_mass_me=mu,
        positive_finite_box_bohr=list(box),upper_and_lower_reauthenticated_minimum_Bohr=[U,L],
        upper_and_lower_minimum_internal_curvature_Ha_per_Bohr2=[upper['upper_internal_stretch_Hessian_Ha_per_Bohr2'],d.point(L)[5]],
        upper_and_lower_native_electronic_gap_lower_Ha=[ug,lowg],phase_coherent_joint_optical_cells=len(blade.cells),
        minimum_physical_moving_AO_signed_branch_overlap=min(v['physical_same_state_overlap_min'] for v in blade.cells),
        all_electronic_curve_nodes_with_signed_dipole=[[float(r),v] for r,v in ((x,float(A[:,0]@blade.mu(x)@A[:,1])) for x,A in curve)],
        optical_origin_law_max_e_Bohr=blade.max_origin_law,off_diagonal_nuclear_shift_max_e_Bohr=blade.max_nuclear_offdiagonal,
        prepared_finite_box_upper_v0_energy_Ha=E0,final_finite_box_lower_energies_Ha=Els.tolist(),
        vibrational_trial_basis={'sine_interior_n':MESH[-1],'prepared_trial_sine_coefficients':final[0][1][:,0].tolist(),
             'lower_trial_sine_coefficients':final[1][1].T.tolist(),
             'normalization':'orthonormal sine coefficients, L2 measure dR, no radial J>0 centrifugal term'},
        finite_native_mesh_comparison=details,inward_finite_wall_comparison=[x[2] for x in br],
        two_edge_width_Bohr=EDGE_WIDTH,computed_wall_strip_masses_prepared_then_lower= strips,
        bounded_electronic_edge_potential_Ha_upper_and_lower=edges,dedicated_edge_potential_analytic_cell_cover=edge_record,
        fixed_discrete_state_dipole_only_amplitude_bound_e_Bohr=il,
        negative_R_domain='exactly excluded by definition of this different positive Dirichlet radial model; no legacy harmonic negative-R gate is changed or reported as passed',
        truncation='Selected low final v only; incomplete line list, no tail strengths, closure or renormalization',
        boundary_scope='Two finite inward wall sensitivity tests and computed edge mass. No certified full-half-line leakage, dissociation threshold, globally bound state or asymptotic spectrum.',
        arithmetic_scope='Electronic and dipole mathematical inequalities with binary64 slack, numerical native mesh and independent discretization evidence; no formal directed-interval radial eigenspectrum or global model-error enclosure.',
        interpretation='Finite-box anharmonic radial model with signed variable dipole only; no nuclear angular motion, nonadiabatic derivative coupling, rates, observed intensities or predictive spectrum.',
        lines=lines)
