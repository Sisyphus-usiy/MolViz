#!/usr/bin/env python3
"""No-stock certificate reconstruction of a physical conjugate phase-pair receipt."""
import argparse,math,sys,json
from pathlib import Path
import numpy as np
from . import phase as Q
def validate(r,t,x,rep,native):
    a,_,ax,_,sp,ne=Q.model(t)
    ne*=rep;A=a.copy();A[ax]*=rep
    g=np.array(t["mesh"]);g[ax]*=rep
    kN=3//rep;k=np.zeros((kN,3))
    if rep==1:k[:,ax]=[0,1/3,-1/3]
    d=r["nao"];b=Q.arr(r["orbital_eigenvalues_Ha"]);o=Q.arr(r["occupation"]);f=Q.arr(r["followed_occupancy"])
    Q.ck(r["engine"]==("stock-KRKS-analytic" if native else "stock-RKS-scalar") and r["basis"]==t["basis"]
       and r["pseudopotential"]==t["pseudopotentials"] and r["actual_mesh"]==g.tolist() and r["ne"]==ne and ne//2<d<=36
       and Q.close(r["actual_cell_bohr"],A,8e-11) and Q.close(x,r["unwrapped_X_bohr"],1e-10)
       and Q.close(((x@np.linalg.inv(A))%1)@A,r["wrapped_X_bohr"],1e-10)
       and Q.close(k,r["actual_scaled_k"],1e-12) and Q.close(np.full(kN,1/kN),r["uniform_weights"],1e-13)
       and b.shape==o.shape==(kN,d) and np.isfinite(b).all() and np.isin(o,[0,2]).all()
       and (o.sum(axis=1)==ne).all(),"geometry, electronic sample, true AO model or occupation receipt inconsistent","E_CERTIFICATE")
    gap=float(b[o==0].min()-b[o==2].max())
    Q.ck(gap>=.025 and abs(gap-r["gap_Ha"])<=1e-12 and 0<=r["residual"]<=1.2e-7
       and f.shape==(kN,) and np.isfinite(f).all() and f.min()>=.995 and f.max()<=1+1e-8
       and Q.close(r["charges"],np.full(kN,ne),4e-7) and abs(r["grid_charge"]-ne)<=.002*ne
       and math.isfinite(Q.ener(r)) and 0<r["wall_seconds"]<=1200,
         "branch, signed overlap, orthonormal occupied count, gap or residual failed","E_CERTIFICATE")
    if native:
        n=Q.arr(r["gradient_Ha_per_bohr"])
        Q.ck(n.shape==(rep*2,3) and np.isfinite(n).all(),"raw force shape/finiteness failed","E_CERTIFICATE")
    else:Q.ck(r["gradient_Ha_per_bohr"] is None,"independent oracle returned gradient, not standalone scalar reference","E_CERTIFICATE")
    if rep==3:Q.ck(math.isfinite(r["max_density_copy_change"]) and r["max_density_copy_change"]>=0,
                     "missing earned electronic symmetry-break diagnostic","E_CERTIFICATE")
def errors(r,t,x):
    p,g,s=(r(n) for n in ("primitive0","native0","scalar0"))
    a,_,ax,_,sym,ne=Q.model(t);X=Q.superpos(x,a,ax)
    validate(p,t,x,1,True);validate(g,t,X,3,True);validate(s,t,X,3,False)
    l=Q.arr(p["orbital_eigenvalues_Ha"])
    bd=max(Q.mx(np.sort(Q.arr(q["undistorted_sector_bands"]),axis=1)-np.sort(l,axis=1)) for q in (g,s))
    occ=max(Q.mx(Q.arr(q["undistorted_sector_charge"])-p["ne"]) for q in (g,s))
    eg=max(abs(Q.ener(g)-3*Q.ener(p)),abs(Q.ener(s)-3*Q.ener(p)))
    gg=Q.mx(Q.gradient(g).reshape(3,6)-Q.gradient(p))
    xc=Q.mx(Q.gradient(g));st=np.max(Q.arr([q["undistorted_folded_fock_and_overlap_copy_delta"] for q in (g,s)]),axis=0)
    mdiff=abs(Q.ener(s)-Q.ener(g));bad=abs(Q.ener(s)/3-Q.ener(g))
    Q.ck(bd<=8e-7 and occ<=3e-7 and eg<=7e-8 and gg<=5e-7 and xc<=2e-5 and st[0]<=3e-7 and st[1]<=1e-8
       and bad>.1 and max(g["max_density_copy_change"],s["max_density_copy_change"])<=3e-7,
       "baseline same-sampling folding, raw stationarity or total-tripled normalization failed","E_CERTIFICATE")
    return dict(primitive_to_tripled_total_E_Ha=eg,analytic_force_copy_Ha_per_bohr=gg,matched_per_sector_Bloch_bands_Ha=bd,
          primitive_to_tripled_sector_charge=occ,raw_reference_gradient_max_Ha_per_bohr=xc,undistorted_copy_AO_Fock_overlap=st.tolist(),
          native_scalar_same_model_E_Ha=mdiff,wrong_divide_by_three_mismatch_Ha=bad)
def reconstruct(task,d,screen=False,opposite=False):
    t=Q.read(task) if isinstance(task,(str,Path)) else task
    a,x,ax,sg,_,__=Q.model(t);d=Path(d)
    loaded={}
    def r(n):
        if n not in loaded:loaded[n]=Q.read(d/(n+".json"))
        return loaded[n]
    pre=r("preflight")
    Q.ck(pre["original_task_sha256"]==Q.dig(Q.norm(t)) and pre["scope"]==("screen" if screen else "full"),
       "raw data do not correspond to exactly the requested molecule geometry, phase convention and analysis scope","E_CERTIFICATE")
    centre=errors(r,t,x);e=r("scalar0");g=r("native0")
    X=Q.superpos(x,a,ax);C,S,N,T=Q.pairbases(sg)
    def pair(n,v,h,native):
        p=r(n+"p");m=r(n+"m")
        f=v.reshape(6,3)
        validate(p,t,X+h*f,3,native);validate(m,t,X-h*f,3,native)
        Q.ck(p["undistorted_sector_bands"] is None and m["undistorted_sector_bands"] is None,
             "distorted sampling cannot use a forced undistorted electronic sector","E_CERTIFICATE")
        if native:return (Q.gradient(p)-Q.gradient(m))/(2*h)
        return (Q.ener(p)+Q.ener(m)-2*Q.ener(e))/h**2,(Q.ener(p)-Q.ener(m))/(2*h)
    if screen:
        Q.ck(not opposite and r("screen_result")["status"]=="SCREEN_ONLY_NO_SPECTRUM","cannot infer complete/numerically resolved q modes from partial screen","E_CERTIFICATE")
        FC=pair("screen_c0",C[:,0],Q.H,True);FS=pair("screen_s0",S[:,0],Q.H,True)
        a1=float(C[:,0]@FC)
        cr,sl=pair("screen_ec0",C[:,0],Q.SE,False)
        cov=Q.mx(FC[T]-np.cos(sg*2*np.pi/3)*FC-np.sin(sg*2*np.pi/3)*FS)
        err=abs(cr-a1)
        Q.ck(cov<=4e-4 and err<=4e-4 and max(Q.mx(N.T@FC),Q.mx(N.T@FS))<=2e-4 and cr*a1>0,
             "held-out overlapping actual sine/cosine/independent scalar probe failed","E_CERTIFICATE")
        return dict(ok=True,status="SCREEN_ONLY_NO_SPECTRUM",task=t,nuclear_q_fractional=(np.eye(3)[ax]*sg/3).tolist(),
               signed_cyclic_translation_covariance_Ha_per_bohr2=cov,scalar_signed_probe_discrepancy_Ha_per_bohr2=err,
               tested_imag_column_max_Ha_per_bohr2=Q.mx(S.T@FC),analytic_curvature_selected_probe_Ha_per_bohr2=a1,
               independent_scalar_probe_Ha_per_bohr2=cr,coarse_signed_slope_probe_Ha_per_bohr=sl,
               matched_base=centre,evidence_stock_points=len([v for v in loaded.values() if "total_cell_energy_Ha" in v]))
    reality=r("worker_completed")
    Q.ck(reality["ok"] and reality["mode"]=="full" and reality["native_signed_columns"]==6 and reality["independent_sine_columns"]==3
         and reality["independent_scalar_directions"]==9,"not a completed full signed provenance file","E_CERTIFICATE")
    F=np.column_stack([pair(f"c{i}",C[:,i],Q.H,True) for i in range(6)])
    A=C.T@F;B=S.T@F
    ar=Q.mx(A-A.T);br=Q.mx(B+B.T);uni=Q.mx(N.T@F)
    Q.ck(max(ar,br,uni)<=2e-4,"raw adjoint/cyclic-uniform coupling cert failed","E_CERTIFICATE")
    z=Q.phase_algebra(A,B,t["mass_amu"],C,S)
    phi=sg*2*np.pi/3;sd={};hr={}
    for i in (0,2,5):
        dS=pair(f"s{i}",S[:,i],Q.H,True)
        xerr=Q.mx(dS-(-C@B[:,i]+S@A[:,i]))
        xcov=Q.mx(F[:,i][T]-np.cos(phi)*F[:,i]-np.sin(phi)*dS)
        Q.ck(max(xerr,xcov,Q.mx(N.T@dS))<=4e-4,"independent signed sine-column covariance not earned","E_CERTIFICATE")
        sd[str(i)]=dict(prediction_error_Ha_per_bohr2=xerr,raw_cyclic_shift_residual_Ha_per_bohr2=xcov,
                        raw_uniform_leakage_Ha_per_bohr2=Q.mx(N.T@dS))
    for i in (0,5):
        err=Q.mx(pair(f"r{i}",C[:,i],Q.H/2,True)-F[:,i])
        Q.ck(err<=4e-4,"native cosine step halving drift","E_CERTIFICATE");hr[str(i)]=err
    deg={f"x{i}":z["c0"][:,i] for i in range(6)}
    deg.update({f"y{i}":z["c1"][:,i] for i in (0,5)})
    mix=z["c0"][:,0]+z["c1"][:,3];deg["v03"]=mix/np.linalg.norm(mix)
    vraw=r("dirs")
    Q.ck(set(vraw)==set(deg) and all(Q.close(vraw[k],v,3e-8) for k,v in deg.items()),"independent probe orientations not reconstructed","E_CERTIFICATE")
    er={};errc=[];errf=[]
    for k,v in deg.items():
        fn,fs=pair("e"+k,v,Q.SE,False)
        xx=C.T@v;yy=S.T@v
        pred=float(xx@z["A"]@xx+yy@z["A"]@yy+2*yy@z["B"]@xx)
        aa=float(v@Q.gradient(g));fine=fs;steps=[Q.SE];vals=[fs]
        if abs(aa-fs)>2e-6:
            _,h=pair("j"+k,v,.005,False);_,fine=pair("l"+k,v,.0025,False)
            steps.extend([.005,.0025]);vals.extend([h,fine])
            pr=r("signed_refinement_"+k)
            Q.ck(abs(pr["analytic_Ha_per_bohr"]-aa)<1e-12 and abs(pr["fine_0p0025_Ha_per_bohr"]-fine)<1e-12,
                 "tampered independent signed slope refinement","E_CERTIFICATE")
        C0=abs(pred-fn);F0=abs(aa-fine)
        Q.ck(C0<=4e-4 and F0<=2e-6 and (k.startswith("v") or pred*fn>0),
             "independent signed curvature/first derivative unverified","E_CERTIFICATE")
        errc.append(C0);errf.append(F0)
        er[k]=dict(total_tripled_scalar_curvature_Ha_per_bohr2=fn,native_projection_Ha_per_bohr2=pred,
            signed_slope_steps_bohr=steps,scalar_signed_slopes_Ha_per_bohr=vals,analytic_signed_slope_Ha_per_bohr=aa)
    l=z["l"];mmin=min(t["mass_amu"])*Q.AMU
    margin=2*max(2e-4,6*max([ar,br,uni,max(errc),*hr.values()]+[max(v.values()) for v in sd.values()]))/mmin
    Q.ck(min(abs(l))>margin,"one or more signed finite-q modes unresolved relative to numerical diagnostics","E_CERTIFICATE")
    max_sym_break=max(v["max_density_copy_change"] for k,v in loaded.items() if
                      k.startswith(("c","s","e")) and type(v) is dict and "max_density_copy_change" in v)
    Q.ck(max_sym_break>1e-5,"cannot observe actual electronic primitive translation breaking in any nonzero nuclear displacement","E_CERTIFICATE")
    zz=Q.phase_algebra(A,-B,t["mass_amu"],C,-S)
    conjugate_H_diag=Q.mx(z["K"].conj()-zz["K"]);pair_err=Q.mx(zz["l"]-z["l"])
    Q.ck(conjugate_H_diag<1e-12 and pair_err<1e-12,"±q conjugate modes inconsistent","E_CERTIFICATE")
    o=zz if opposite else z
    sign=-sg if opposite else sg
    vec=[]
    for i,w in enumerate(o["l"]):
        f=float(np.sqrt(abs(w))*Q.AU_TO_CM);is_im=bool(w<0)
        vec.append(dict(eigenvalue_au=float(w),imaginary=is_im,real_frequency_cm_inverse=None if is_im else f,
            imaginary_frequency_magnitude_cm_inverse=f if is_im else None,
            complex_mass_weighted_primitive_vector_real=o["U"][:,i].real.tolist(),complex_mass_weighted_primitive_vector_imag=o["U"][:,i].imag.tolist(),
            real_tripled_standing_wave_1_per_mass_coordinate=o["first"][:,i].reshape(6,3).tolist(),
            real_tripled_standing_wave_2_per_mass_coordinate=o["second"][:,i].reshape(6,3).tolist()))
    V=np.eye(3)[ax]*sign/3;BRec=2*math.pi*np.linalg.inv(a).T
    return dict(ok=True,status="QUALIFIED_ONE_NONSELFINVERSE_COMMENSURATE_PHASE_PAIR",source_task=t,
         nuclear_q_fractional=V.tolist(),opposite_nuclear_q_fractional=(-V).tolist(),computed_via_conjugate_partner=opposite,
         nuclear_q_cartesian_inverse_bohr=(V@BRec).tolist(),mode_count_each_complex_sector=6,physical_combined_real_phase_dimension=12,
         real_and_imaginary_dynamical_matrix_au=[o["D"].real.tolist(),o["D"].imag.tolist()],
         raw_cosine_projected_Ha_per_bohr2=A.tolist(),raw_sine_to_cosine_cross_Ha_per_bohr2=(B if not opposite else -B).tolist(),
         raw_analytic_forces_to_cosine_columns_Ha_per_bohr2=F.tolist(),raw_uniform_from_cosine_Ha_per_bohr2=(N.T@F).tolist(),
         signed_modes=vec,matched_base=centre,scalar_direction_results=er,independent_sine_controls=sd,step_halving_controls=hr,
         max_actual_electron_density_copy_change=max_sym_break,raw_reciprocity_real=ar,raw_reciprocity_imag=br,raw_uniform_leakage=uni,
         imaginary_force_matrix_norm_Ha_per_bohr2=float(np.linalg.norm(z["B"],2)),
         drop_imaginary_term_eigenvalue_difference_au=float(o["dropped_phase_eigenvalue_delta"]),
         real_phase_pair_double_root_residual_au=float(o["real_pair_eigenvalue_residual"]),
         complex_eigen_residual_au=float(o["complex_eigen_residual"]), opposite_phase_spectrum_residual_au=pair_err,
         enum_finite_numerical_sign_margin_au=margin,derivative_scalar_max_error_Ha_per_bohr2=max(errc),
         derivative_scalar_first_max_error_Ha_per_bohr=max(errf),
         evidence_stock_points=len([v for v in loaded.values() if "total_cell_energy_Ha" in v]),
         claim="fixed point finite sampled model, not dispersion, real material stability, experimental frequency or independent full-36 scalar matrix")
def main(argv=None):
    p=argparse.ArgumentParser(description="Analyze a qualified actual ±b_j/3 phase-pair receipt, no PySCF import.")
    p.add_argument("task");p.add_argument("raw_directory");p.add_argument("--screen",action="store_true");p.add_argument("--conjugate",action="store_true")
    a=p.parse_args(argv)
    try:o=reconstruct(a.task,a.raw_directory,a.screen,a.conjugate)
    except (Q.Refusal,ValueError,KeyError,AttributeError,TypeError,OSError,ArithmeticError,IndexError) as e:
        print(json.dumps(dict(ok=False,error=dict(code=getattr(e,"code","E_CERTIFICATE"),message=str(e)))))
        return 2
    print(json.dumps(o,indent=2,sort_keys=True,allow_nan=False));return 0
if __name__=="__main__":sys.exit(main())
