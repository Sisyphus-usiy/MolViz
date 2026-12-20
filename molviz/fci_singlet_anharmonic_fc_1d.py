"""Paired two-electron FCI minima -> one affine anharmonic nuclear coordinate."""
from pathlib import Path
import json,math,sys
import numpy as np
from . import fci_singlet_harmonic_00 as O
from . import fci_singlet_triatomic as T
from . import fci_singlet_vertical_emission as V
from . import polyatomic_harmonic_fc as FC
from . import fci_affine_gap_1d as AG

SCHEMA="molviz.fci-singlet-anharmonic-fc-1d/1"
Error=T.Error
ME_U=O.ME_U
WINDOW_TAIL=2.e-5
ENERGY_TOL=1.2e-6
SIGNAL=1.e-6
BASIS_N=(88,128)
GRID_N=(193,385)
SNAP_TOL=2.e-6


def invalid(m):raise Error("E_USAGE",m)


def data(task):
    try:task=FC._load(task)
    except FC.Error as e:raise Error(e.code,str(e)) from None
    if not sys.platform.startswith("linux"):
        invalid("Paired one-dimensional anharmonic FCI needs Linux CPU")
    if (type(task) is not dict or set(task)!={"schema","two_minimum_task","left_right_padding_sqrt_u_bohr","requested_final_levels"}
            or task["schema"]!=SCHEMA):
        invalid("Specify original paired FCI task, left/right window padding and requested number of final levels")
    p=task["left_right_padding_sqrt_u_bohr"]
    n=task["requested_final_levels"]
    if (type(p) is not list or len(p)!=2 or any(type(x) not in (float,int) or not .30<=x<=2.8 for x in p)
            or type(n) is not int or not 1<=n<=14):
        invalid("Window padding in each direction must be 0.30–2.80 sqrt(u) bohr, 1–14 requested levels")
    try:V.sha(task)
    except (TypeError,ValueError,RecursionError):invalid("Noncanonical nested source input")
    return task,tuple(map(float,p)),n


def shape(R,m):return R-np.average(R,axis=0,weights=m)


def chart(h):
    low,up=h["lower"],h["upper"]
    mass=np.array(h["bare_nuclear_masses_u"])
    G,E=[shape(np.array(u["coordinates_bohr"]),mass) for u in (low,up)]
    A,s,B=np.linalg.svd((E*mass[:,None]).T@G)
    sgn=np.linalg.det(A@B)
    if s[1]<.02*s[0] or (sgn<0 and s[1]-s[2]<1.e-7*s[0]):
        T.stop("The proper atom-labeled mass alignment is not uniquely resolved")
    R=A@np.diag([1.,1.,1. if sgn>0 else -1.])@B
    E=E@R
    # Round-off/optimizer symmetry audit: if both actual homonuclear minima
    # are already equilateral within the fixed budget, evaluate the exact
    # idealized equilateral chart at their mean sides, not noisy spurious dipoles.
    dev=[]
    for u in (G,E):
        l=np.linalg.norm(u[T.SIDES[:,0]]-u[T.SIDES[:,1]],axis=1)
        dev.append((float(np.mean(l)),float(np.max(abs(l-np.mean(l))))))
    sym=False
    if len(set(h["symbols"]))==1 and max(d[1] for d in dev)<SNAP_TOL:
        cg=[shape(T.Optimize.cart([x]*3),mass) for x,_ in dev]
        U,_,W=np.linalg.svd((cg[0]*mass[:,None]).T@G)
        Q=U@np.diag([1,1,np.linalg.det(U@W)])@W
        g,e=[x@Q for x in cg]
        snap=float(max(np.max(abs(g-G)),np.max(abs(e-E))))
        if snap>3.e-6:T.stop("Homonuclear equilateral optimizer displacement does not resolve a symmetry chart")
        G,E=g,e;sym=True
    else:snap=0.
    d=E-G
    S=np.sqrt(mass)[:,None]
    dmag=np.linalg.norm(S*d)
    if not .07<=dmag<=4.:
        T.stop("Aligned mass displacement has no well-resolved active direction within scope")
    x=(S*d/dmag).ravel()
    cart=(d/dmag)
    assert abs(np.linalg.norm(x)-1)<1.e-12
    # This is a common straight Cartesian chart, not a curvilinear Eckart Hamiltonian.
    Gbasis=O.rigid_basis(G,mass/ME_U)[0]
    Ebasis=O.rigid_basis(E,mass/ME_U)[0]
    rg,re=[float(np.linalg.norm(t.T@x)) for t in (Gbasis,Ebasis)]
    if max(rg,re)>3.e-8:T.stop("The aligned displacement is not an internal mass direction of both endpoints")
    return G,E,R,mass,cart,float(dmag),sym,snap,(rg,re)


def interval_geometry(f,a,b):
    p=f(a);q=f(b)
    ri=p[T.SIDES[:,0]]-p[T.SIDES[:,1]]
    dr=(q-p)[T.SIDES[:,0]]-(q-p)[T.SIDES[:,1]]
    z=np.clip(-np.sum(ri*dr,axis=1)/np.maximum(np.sum(dr*dr,axis=1),1.e-30),0.,1.)
    md=float(np.linalg.norm(ri+z[:,None]*dr,axis=1).min())
    MD=float(max(np.linalg.norm(ri,axis=1).max(),np.linalg.norm(ri+dr,axis=1).max()))
    if not .7<md<=MD<12.:T.stop("A closed coordinate box leaves the .7–12 Bohr pair-distance support")
    worst=1.;cells=0
    st=[(a,b,0)]
    while st:
        x,y,dep=st.pop()
        l,r=f(x),f(y)
        c=(l+r)*.5;k=(r-l)*.5
        C,D=c[1:]-c[0],k[1:]-k[0]
        lb=(np.linalg.norm(np.cross(*C))-np.linalg.norm(np.cross(C[0],D[1])+np.cross(D[0],C[1]))
             -np.linalg.norm(np.cross(*D))-1.e-11)
        ub=np.prod(np.maximum(np.linalg.norm(l[1:]-l[0],axis=1),np.linalg.norm(r[1:]-r[0],axis=1)))
        if lb>.08*ub:
            cells+=1;worst=min(worst,float(lb/ub));continue
        if dep>=12:T.stop("Cannot enclose noncollinearity over whole affine coordinate box")
        z=(x+y)*.5
        st.extend([(x,z,dep+1),(z,y,dep+1)])
    return {"pair_distance_min_bohr":md,"pair_distance_max_bohr":MD,
            "sine_angle_lower_bound":worst,"noncollinear_interval_cells":cells}


def cross_metric(engine,R,S):
    r=np.sum((R[:,None,:]-S[None,:,:])**2,axis=-1)
    t=engine.qid
    s=np.sum(engine.ws[t]*np.exp(-engine.mu[t]*r[:,:,None]),axis=-1)
    return engine.T@np.kron(s,s)@engine.T.T


def sample(chart, jobs,h,a,b):
    from scipy.interpolate import CubicSpline
    X,Y,A,m,d,delta,sym,snap,_=chart
    f=lambda q:X+q*d
    geo=interval_geometry(f,a,b)
    V=[T.Optimize(j,allow_ground=True) for j in jobs]
    # Guard the real electronic interval using a signed affine generalized
    # min-max certificate with an analytic second remainder, not just nodes.
    o=V[0];i,j=(x.i for x in V);eng=o.eng
    gaps,boxes,leaves=AG.AffineJets(eng,X,d).verify_1d(a,b,(i,j))
    sample=np.unique(np.r_[np.linspace(a,b,GRID_N[1]),0.,delta])
    prior=None;es=[];ds=[];os=[];pointg=[];c=[]
    for q in sample:
        R=f(q)
        H,S=eng.ints(R,None);E,C=o.eigen(H,S);Z=np.column_stack((C[:,i],C[:,j]))
        if prior is not None:
            rr,co=prior;mt=co.T@cross_metric(eng,rr,R)@C
            signed=np.array([mt[0,i],mt[1,j]])
            rival=np.array([np.linalg.norm(np.delete(mt[0],i)),np.linalg.norm(np.delete(mt[1],j))])
            if min(abs(signed))<.985 or max(rival)>.17:
                T.stop("Moving-AO electronic eigenvector sampling lost the continued ordered branch")
            os.append(abs(signed).tolist());c.append(rival.tolist())
            Z*=np.sign(signed)[None,:]
        prior=(R,Z)
        d0=[float(Z[:,0]@M@Z[:,1]) for M in VERT_DIPOLES(eng,R)]
        ds.append(d0);es.append((E[[i,j]]+eng.enuc(R)).tolist())
        pointg.append([float(np.min(abs(E[k]-np.delete(E,k)))) for k in (i,j)])
    pot=np.array(es);dp=np.array(ds)
    a0=np.where(sample==0.)[0][0];b0=np.where(sample==delta)[0][0]
    if (abs(pot[a0,0]-h["lower"]["minimum_total_energy_hartree"])>2.e-10 or
            abs(pot[b0,1]-h["upper"]["minimum_total_energy_hartree"])>2.e-10 or
            np.any(pot[:,1]-pot[:,0]<=.001)):
        T.stop("Sampled electronic energies do not reproduce both same-model positive-ordered minima")
    fine=CubicSpline(sample,np.column_stack((pot,dp)))
    coarseidx=np.searchsorted(sample,np.linspace(a,b,GRID_N[0]))
    if not np.array_equal(sample[coarseidx],np.linspace(a,b,GRID_N[0])):
        T.stop("Electronic sampling meshes are not exactly nested")
    cr=CubicSpline(sample[coarseidx],np.column_stack((pot,dp))[coarseidx])
    mid=np.sort(np.r_[sample[1::2],0.,delta])
    serr=np.max(abs(fine(mid)-cr(mid)),axis=0)
    if max(serr[:2])>2.e-6 or max(serr[2:])>2.e-5:
        T.stop("Direct finer electronic sampling failed the potential/dipole spline check")
    if sym and np.max(np.linalg.norm(dp,axis=1))>1.e-10:
        T.stop("Exact-equilateral finite-basis dipole symmetry passes no numerical check")
    minima=[[float(fine(x,1)[k]),float(fine(x,2)[k])] for k,x in enumerate((0.,delta))]
    if max(abs(x[0]) for x in minima)>2.e-6 or min(x[1] for x in minima)<.001:
        T.stop("Declared affine coordinate did not retain the two true locally stationary wells")
    return fine,cr,dict(geometry_continuum=geo,whole_coordinate_gap_lower_hartree=gaps,
         gap_interval_boxes=boxes,gap_interval_accepted=leaves,
         verified_analytic_interval_precision="real-arithmetic formulas evaluated with binary64 residual/margins, not formal outward rounding",
         sampled_min_same_state_overlap=np.min(os,axis=0).tolist(),sampled_max_competing_norm=np.max(c,axis=0).tolist(),
         fine_coarse_max_potential_dipole_errors=serr.tolist(),endpoints_spline_gradient_and_curvature=minima,
         active_electronic_samples={"coordinate_sqrt_u_bohr":sample.tolist(),"energies_hartree":pot.tolist(),
                                   "signed_dipole_e_bohr":dp.tolist(),"point_isolation_gaps_hartree":pointg})


# Assign a separate name from the two optimization objects in sample().
VERT_DIPOLES=V.dipole_operators


def well(f,a,b,n,levels,quad):
    from scipy.linalg import eigh
    q=np.linspace(a,b,quad)
    h=(b-a)/(quad-1)
    r=np.arange(1,n+1)
    s=np.sin((np.pi/(b-a))*(q[:,None]-a)*r[None,:])*math.sqrt(2/(b-a))
    kin=np.diag(.5*ME_U*(r*np.pi/(b-a))**2)
    f0=f(q)
    psi=[];en=[];tail=[];defect=[]
    # 4% of this box at each wall. A sampled containment diagnostic,
    # paired with full movement of both walls, not an infinite-well proof.
    outer=((q<a+.04*(b-a))|(q>b-.04*(b-a)))
    weights=np.ones_like(q)*h;weights[[0,-1]]*=.5
    for Pe in f0[:,:2].T:
        shift=float(Pe.min())
        H=kin+s.T@((weights*(Pe-shift))[:,None]*s)
        e,W=eigh(H,subset_by_index=[0,levels-1],check_finite=True)
        defect.append(float(np.max(abs(H@W-W*e))))
        w=s@W
        if np.max(abs(w.T@(weights[:,None]*w)-np.eye(levels)))>2.e-11:
            T.stop("Nuclear quadrature lost orthonormality")
        en.append(e+shift);psi.append(w)
        tail.append(np.sum(weights[outer,None]*w[outer]**2,axis=0))
    x,y=psi
    F=x.T@(weights[:,None]*y)
    dip=np.stack([x.T@((weights*t)[:,None]*y) for t in f0[:,2:].T])
    return np.array(en),np.array(tail),F,dip,defect


def harmonic_model(h,chart):
    X,Y,rot,m,cart,d,sym,snap,rigid=chart
    D=np.repeat(np.sqrt(m/ME_U),3)
    u=(cart*np.sqrt(m)[:,None]).ravel()
    result=[]
    from scipy.linalg import null_space
    for k,(R,row) in enumerate(((X,h["lower"]),(Y,h["upper"]))):
        A=np.array(row["cartesian_hessian_hartree_per_bohr2"])
        if k:
            Q=np.kron(np.eye(3),rot.T)
            A=Q@A@Q.T
        A=A/D[:,None]/D[None,:]
        Br,Vi=O.rigid_basis(R,m/ME_U)
        U=null_space(np.r_[Br.T,u[None,:]])
        w=float(np.sqrt(u@A@u));st=np.linalg.eigvalsh(U.T@A@U)
        if U.shape!=(9,2) or min(st)<=0 or not np.isfinite(w) or w<=0:
            T.stop("Transverse frozen-coordinate diagnostic lacks two positive directions")
        result.append(dict(active_harmonic_wavenumber_cm1=w*O.EH_CM,active_omega_hartree=w,
                           frozen_local_wavenumbers_cm1=(np.sqrt(st)*O.EH_CM).tolist(),
                           frozen_local_ZPE_hartree=float(.5*np.sqrt(st).sum()),
                           active_to_frozen_cross_hessian_atomic_norm=float(np.linalg.norm(u@A@U))))
    e00=h["adiabatic_electronic_difference_hartree"]+.5*(result[1]["active_omega_hartree"]-result[0]["active_omega_hartree"])
    return dict(per_surface=result,active_only_harmonic_e00_hartree=e00,
      local_full_harmonic_00_not_same_model_hartree=h["harmonic_0_0_energy_hartree"],
      frozen_zpe_not_added=True,
      unadded_frozen_local_zpe_difference_hartree=result[1]["frozen_local_ZPE_hartree"]-result[0]["frozen_local_ZPE_hartree"],
      comparison_note="Only the active-only harmonic 0-0 has the same affine coordinate and zero frozen-mode contribution.")


def run(task):
    t,pads,n=data(task)
    original=t["two_minimum_task"]
    jobs,m=O.validate(original)
    h=O.run(original)
    ch=chart(h)
    a,b=-pads[0],ch[5]+pads[1]
    f,c,checks=sample(ch,jobs,h,a,b)
    aa,bb=a+.06*pads[0],b-.06*pads[1]
    # Both box boundaries move; refinement and sample changes are also separate.
    fine=well(f,a,b,BASIS_N[1],n+1,913)
    coarse=well(c,a,b,BASIS_N[0],n+1,461)
    inner=well(f,aa,bb,BASIS_N[1],n+1,913)
    h0=harmonic_model(h,ch)
    ee,tail,ff,dd,res=fine
    if max(res)>1.e-10:T.stop("Sine-eigenproblem numerical residual too large")
    errs=np.maximum(abs(ee-coarse[0]),abs(ee-inner[0]))
    maxwall=np.maximum(tail,inner[1])
    pos=[]
    for j in range(2):
        good=[]
        for k in range(n):
            if (maxwall[j,k]>WINDOW_TAIL or errs[j,k]>ENERGY_TOL or
                 ee[j,k+1]-ee[j,k]<10*max(ENERGY_TOL,errs[j,k]+errs[j,k+1])):
                break
            good.append(k)
        if not good:T.stop("At least one vibrational vacuum is not resolved and box-contained inside the certified electronic domain")
        pos.append(good)
    ow=[x["active_omega_hartree"] for x in h0["per_surface"]]
    # Low-order same-slice harmonic reference only. It is not necessary
    # to resolve the whole harmonic occupation tail to compare these sticks.
    def harmonic_amplitudes(A,B,delta):
        p0=2*math.sqrt(A*B)/(A+B)*math.exp(-A*B*delta*delta/(A+B))
        c=math.sqrt(2*A)*B*delta/(A+B)
        g=(A-B)/(A+B)
        w=[math.sqrt(p0)]
        for k in range(n-1):
            w.append((c*w[-1]+g*math.sqrt(k)*(w[-2] if k else 0.))/math.sqrt(k+1))
        direct,_=FC._overlaps(np.array([A]),np.array([B]),np.eye(1),np.array([delta]),min(n-1,2))
        if max(abs(j-w[len(i)]**2) for i,j in direct)>3.e-12:
            T.stop("Independent same-slice harmonic baseline evaluation disagreed")
        return w
    harmonic_ref=(harmonic_amplitudes(ow[0]/ME_U,ow[1]/ME_U,ch[5]),
                  harmonic_amplitudes(ow[1]/ME_U,ow[0]/ME_U,-ch[5]))
    if abs(harmonic_ref[0][0]**2-harmonic_ref[1][0]**2)>2.e-13:
        T.stop("Independent same-slice harmonic reciprocity failed")
    grouped={}
    for s,key in enumerate(("emission","absorption")):
        lines=[]
        for k in pos[s]:
            i,j=(k,0) if s==0 else (0,k)
            p0=ff[i,j]**2;da=abs(ff[i,j])
            osc=np.array([abs(coarse[2][i,j]),abs(inner[2][i,j])])
            err=float(max(abs(da-osc)))
            d2=float(np.sum(dd[:,i,j]**2))
            dabs=math.sqrt(d2)
            dcmp=[np.linalg.norm(z[3][:,i,j]) for z in (coarse,inner)]
            rawerr_d=float(max(abs(dabs-cc) for cc in dcmp))
            eph=float(ee[1,j]-ee[0,i])
            if eph<=1.e-8:continue
            row={"lower_v":i,"upper_v":j,"photon_energy_hartree":eph,"photon_energy_eV":eph*O.EH_EV,
                 "photon_wavenumber_cm_inverse":eph*O.EH_CM,"vacuum_wavelength_nm":1.e7/(eph*O.EH_CM),
                 "sine_dvr_overlap_magnitude_absolute_numerical_spread":err,
                 "FC_probability":float(p0) if err<=max(3.e-14,.025*da) and da>=3.e-14 else None,
                 "computed_overlap_probability_for_convergence_only":float(p0),
                 "vibronic_dipole_strength_e2_bohr2":None}
            if harmonic_ref:
                model_e=h0["active_only_harmonic_e00_hartree"]+(-1. if s==0 else 1.)*k*ow[s]
                if model_e>FC.THRESHOLD:
                    row["same_slice_harmonic_photon_energy_eV"]=model_e*O.EH_EV
                    row["same_slice_harmonic_FC_probability"]=harmonic_ref[s][k]**2
                    row["anharmonic_minus_same_slice_harmonic_wavenumber_cm_inverse"]=(eph-model_e)*O.EH_CM
            if ch[6]:
                row["vibronic_dipole_strength_e2_bohr2"]=0.
                row["optical_status"]="symmetry-dark on exactly equilateral homonuclear s-basis slice"
            elif dabs>=SIGNAL and rawerr_d<=max(2.e-8,.02*dabs):
                row["vibronic_dipole_strength_e2_bohr2"]=d2
                row["optical_status"]="coordinate-dependent pure-electric dipole, frozen orthogonal modes"
                if key=="emission":
                    row["vacuum_Einstein_A_s_inverse"]=V.units(eph,d2)["vacuum_spontaneous_einstein_A_s_inverse"]
                else:row["absorption_oscillator_strength_length"]=2./3.*eph*d2
            else:row["optical_status"]="unresolved weak dipole, no intensity reported"
            lines.append(row)
        if not lines:T.stop("No positive, qualified one-coordinate transition in this direction")
        total=math.fsum(z["FC_probability"] for z in lines if z["FC_probability"] is not None)
        grouped[key]=dict(sticks=lines,qualified_final_levels=pos[s],requested_final_levels=n,
              summed_reported_open_FC_probability=total,
              unresolved_level_count=n-len(pos[s]),note="Only a confined low-level subset; missing FC mass is not inferred to be closed or a continuum spectrum.")
    e00=float(ee[1,0]-ee[0,0])
    if e00<=0:T.stop("No positive paired anharmonic active-only origin")
    return dict(ok=True,schema=SCHEMA,source_harmonic_00_task_sha256=V.sha(original),
            source_recomputed_harmonic_00_result_sha256=V.sha(h),basis_model=h["method"],symbols=h["symbols"],
            charge=h["charge"],isotope_mass_numbers=h["isotope_mass_numbers"],both_three_coordinate_minima_recomputed=True,
            lower_ordinal=jobs[0]["singlet_ordinal"],upper_ordinal=jobs[1]["singlet_ordinal"],
            q_unit="sqrt(u) bohr",active_direction_cartesian_per_q=ch[4].tolist(),active_zero_coordinates_bohr=ch[0].tolist(),
            upper_minimum_coordinate_sqrt_u_bohr=ch[5],basis_analytic_equilateral_homonuclear_snap=ch[6],
            symmetry_snap_max_cartesian_component_bohr=ch[7],mass_weighted_rigid_projection_norms=list(ch[8]),
            whole_coordinate_box=[a,b],paired_containment_box=[aa,bb],sine_basis_sizes=list(BASIS_N),
            solved_vibrational_energies_hartree=ee.tolist(),conditioned_boundary_shell_probabilities=tail.tolist(),
            paired_box_boundary_shell_probabilities=inner[1].tolist(),boundary_and_refinement_energy_error_hartree=errs.tolist(),
            quantum_numerical_residual_hartree=res,coverage_classification="separately stationarity-checked affine finite-displacement model; no full vibrational manifold",
            active_only_anharmonic_00_hartree=e00,active_only_anharmonic_00_eV=e00*O.EH_EV,
            same_slice_harmonic_baseline=h0,same_slice_harmonic_stick_comparison_resolved=True,anharmonic_minus_same_slice_harmonic_00_hartree=e00-h0["active_only_harmonic_e00_hartree"],
            electronic_coordinate_evidence=checks,**grouped,
            interpretation="Frozen orthogonal shape coordinates with no frozen ZPE in the active transition. Dirichlet wall diagnostics and actual electronic interpolation are numerical, not experimental line assignments, continuum completeness, global molecular stability, or a full rovibronic spectrum.")
