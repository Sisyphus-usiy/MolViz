#!/usr/bin/env python3
"""Conservative real localized force response on a complete finite phonon torus."""
import argparse,math,sys
import numpy as np
from . import localized as L
T=L.T
INPUT_SCHEMA="molviz.real-localized-force/1"
CM1_AU=219474.63136320
EPS=float(np.finfo(float).eps)
KEYS={"schema","force_tensor_sha256","units","layout","atom_labels","translations"}
def ck(ok,code,reason):
    if not ok:raise L.Refusal(code,reason)
def xyz(a):
    return L.nums(a,3)
def parse_force(doc,M):
    ck(type(doc) is dict and doc.get("schema")==INPUT_SCHEMA,"E_FORCE","need exact real localized-force schema")
    ck(doc.get("force_tensor_sha256")==M.sha_t,"E_SOURCE","force references a different exact tensor identity")
    ck(doc.get("units")=="Ha/bohr","E_UNITS","force units must explicitly be Ha/bohr")
    ck(doc.get("atom_labels")==M.labels and doc.get("translations")==M.L,"E_ORDER","force labels/order do not match full torus")
    f=np.zeros((M.n,M.a,3))
    if doc.get("layout")=="explicit-sparse":
        ck(set(doc)==KEYS|{"records"} and type(doc["records"]) is list and len(doc["records"])<=M.n*M.a,
           "E_FORCE","unsupported sparse force records")
        Lk={tuple(u):i for i,u in enumerate(M.L)};Ak={u:i for i,u in enumerate(M.labels)}
        used=set()
        for r in doc["records"]:
            ck(type(r) is dict and set(r)=={"translation","atom_label","peak_force"} and L.ints(r["translation"],3)
                and tuple(r["translation"]) in Lk and type(r["atom_label"]) is str and r["atom_label"] in Ak and xyz(r["peak_force"]),
               "E_FORCE","not a finite real 3-vector on an explicitly labeled canonical atom")
            i,j=Lk[tuple(r["translation"])],Ak[r["atom_label"]]
            ck((i,j) not in used,"E_FORCE","duplicate atom/cell force")
            used.add((i,j));f[i,j]=r["peak_force"]
    elif doc.get("layout")=="explicit-dense":
        ck(set(doc)==KEYS|{"peak_forces"} and type(doc["peak_forces"]) is list and len(doc["peak_forces"])==M.n and
           all(type(x) is list and len(x)==M.a and all(xyz(y) for y in x) for x in doc["peak_forces"]),
           "E_FORCE","expected real dense force [repeat cell][ordered atom][Cartesian direction]")
        f=L.arr(doc["peak_forces"])
    else:raise L.Refusal("E_FORCE","unknown exact force layout")
    max_f=float(np.max(np.linalg.norm(f,axis=2)))
    ck(max_f<=.05 and (max_f==0. or max_f>=1e-14),"E_FORCE","supported amplitude: exactly zero, or bounded 1e-14 to 0.05 Ha/bohr")
    return f
def nm(a):return float(np.linalg.norm(a))
def assoc(z):return [z.real.tolist(),z.imag.tolist()]
def cart(x,M):return np.asarray(x).reshape(M.n,M.a,3).tolist()
def operate(t,ts,src,freqs,project=False):
    ck(type(freqs) is list and 1<=len(freqs)<=48 and all(type(x) in (float,int) and math.isfinite(x) and 0<=x<=5000 for x in freqs)
       and all(x<y for x,y in zip(freqs,freqs[1:])),
       "E_FREQUENCY","supply 1–48 increasing explicit nonnegative real wavenumbers from 0 to 5000 cm^-1")
    M=L.Model(t,ts)
    raw_f=parse_force(src,M).reshape(M.n,M.d);g=raw_f/M.w
    A=M.coefficients(g)
    full_again,im=M.reconstruct(A)
    parseval=abs(nm(A)**2-nm(g)**2)
    phase_error=M.opposed(A)
    size=nm(g);num_noise=256*EPS*size
    ck(parseval<=3e-12*max(size**2,1e-30) and nm(full_again-g)<=3e-12*max(size,1e-30)
       and phase_error<=3e-12*max(size,1e-30),"E_PHASE","real force conjugacy, unitary projection, or exact re-synthesis check failed")
    ns=~M.pos
    Ak=np.where(M.pos,A,0.);An=np.where(M.neg,A,0.);Au=np.where(M.unr,A,0.)
    g0,_=M.reconstruct(Ak);gn,_=M.reconstruct(An);gu,_=M.reconstruct(Au)
    f0=g0*M.w;fn=gn*M.w;fu=gu*M.w
    omitted=nm(A[ns])
    over=omitted>num_noise
    excluded=dict(explicit_projection_opt_in=bool(project),strict_would_refuse=bool(over),
      roundoff_force_norm_floor_mass_weighted_au=num_noise,stable_force_norm_mass_weighted_au=nm(Ak),
      omitted_force_norm_mass_weighted_au=omitted,negative_force_norm_mass_weighted_au=nm(A[M.neg]),
      unresolved_force_norm_mass_weighted_au=nm(A[M.unr]),
      negative_fraction_of_original_mass_weighted_force_squared=(nm(A[M.neg])**2/size**2) if size else None,
      unresolved_fraction_of_original_mass_weighted_force_squared=(nm(A[M.unr])**2/size**2) if size else None,
      scale_guard="Projection changes the spatial force. No acoustic/imaginary mode frequencies are reset or stabilized.",
      negative_force_peak_Ha_per_bohr=cart(fn,M),unresolved_force_peak_Ha_per_bohr=cart(fu,M))
    if over and not project:
        raise L.Refusal("E_EXCLUDED_FORCE","non-roundoff initial force in negative/unresolved modes; explicit --project-stable required",excluded)
    Ue=M.evec[:,~M.posd]
    gg=g.ravel()
    omitted_g=(gn+gu).ravel()
    orthproj=nm(Ue@(Ue.T@gg)-omitted_g)
    closure=nm((g0+gn+gu)-g)
    ck(max(orthproj,closure)<=1e-10*max(size,1e-30),"E_DENSE","dense excluded force projector disagrees with real q projection")
    rows=[]
    for w in freqs:
        omega=w/CM1_AU;w2=omega**2
        pole_width=max(4*M.margin,128*EPS*max(abs(w2),L.mx(M.l),1e-20))
        gap=np.abs(M.l-w2); touched=np.argwhere(M.pos & (gap<=pole_width))
        if len(touched)>0:
            diag=dict(wavenumber_cm_inverse=w,omega_au=omega,squared_frequency_window_au=pole_width,
                retained_poles=[dict(q=list(M.qs[int(i)]),mode_1based=int(j)+1,squared_frequency_au=float(M.l[i,j]),
                    pole_wavenumber_cm_inverse=float(math.sqrt(M.l[i,j])*CM1_AU),
                    detuning_squared_frequency_au=float(gap[i,j]),loaded_modal_force_au=float(abs(Ak[i,j]))) for i,j in touched],
                policy="Refuse near any retained pole even if this force appears orthogonal. No damping, pole clipping, or exception by projection.")
            raise L.Refusal("E_RESONANCE","requested frequency is in the finite diagnostic band of a retained stable pole",diag)
        Q=np.zeros_like(A)
        Q[M.pos]=Ak[M.pos]/(M.l[M.pos]-w2)
        x,imag=M.reconstruct(Q)
        # Independent real constrained solve: use the dense excluded eigenspace ONLY as constraints;
        # no stable eigenvalue denominators used on the independent side.
        H=M.dense-w2*np.eye(M.n*M.d); n_extra=Ue.shape[1]
        if n_extra:
            K=np.block([[H,Ue],[Ue.T,np.zeros((n_extra,n_extra))]])
            rhs=np.concatenate((gg,np.zeros(n_extra)))
            y=np.linalg.solve(K,rhs)
            dense=y[:M.n*M.d];multipliers=y[M.n*M.d:]
        else:
            dense=np.linalg.solve(H,gg)
            multipliers=np.zeros(0)
        u=x.ravel()
        dense_delta=nm(u-dense)
        con=nm(Ue.T@u)
        Hx=H@u
        dst=Hx-g0.ravel()
        full=Hx-gg
        lm=nm(Ue@multipliers-omitted_g)
        f_eq=full*M.ws
        # Spectral separation of actual equation residual is independent of reporting the projected input components.
        proj_res=M.coefficients(full.reshape(M.n,M.d))
        sres=nm(proj_res[M.pos]);nres=nm(proj_res[M.neg]+An[M.neg]);ures=nm(proj_res[M.unr]+Au[M.unr])
        rneg,_=M.reconstruct(np.where(M.neg,proj_res,0.))
        runr,_=M.reconstruct(np.where(M.unr,proj_res,0.))
        raw_u=(x/M.w).ravel()
        hraw=M.raw@raw_u-w2*M.ws**2*raw_u-raw_f.ravel()
        raw_delta=nm(hraw-f_eq)
        raw_cap=M.raw_operator_difference*nm(raw_u)
        eu=max(nm(u),nm(dense),1e-30)
        scale=max(size,nm(Hx),nm(H)*nm(u),1e-30)
        ck(dense_delta<5e-9*eu and con<5e-10*eu and max(nm(dst),nm(full+omitted_g),lm,sres,nres,ures)<5e-11*scale
           and raw_delta<=raw_cap+2e-11*max(nm(raw_f),1e-30),
           "E_DENSE","dense constrained solve or retained/excluded residual disagrees with actual Fourier response")
        work=float(g0.ravel()@u);modal=float(np.sum((Ak.conj()*Q).real));elastic=float(.5*(u@M.dense@u))
        inertial=float(.5*w2*(u@u))
        balance=abs(work-2*(elastic-inertial))
        ck(abs(work-modal)<=1e-9*max(abs(work),abs(modal),eu*size,1e-30) and balance<=1e-9*max(abs(work),eu*size,1e-30),
           "E_DENSE","signed real force-displacement amplitude and modal/dense balance disagree")
        rows.append(dict(wavenumber_cm_inverse=w,angular_frequency_au=omega,squared_frequency_au=w2,
          response_kind="constrained_static_displacement" if w==0 else "real_undamped_particular_cosine_amplitude",
          retained_pole_exclusion_window_au=pole_width,
          closest_retained_pole_squared_frequency_detuning_au=float(gap[M.pos].min()) if M.pos.any() else None,
          real_peak_displacement_angstrom=cart(raw_u*L.A0,M),
          largest_atomic_displacement_angstrom=float(np.linalg.norm(raw_u.reshape(-1,3)*L.A0,axis=1).max()),
          projected_force_equation_residual_Ha_per_bohr=cart(dst*M.ws,M),
          original_force_equation_residual_Ha_per_bohr=cart(f_eq,M),
          actual_negative_component_of_original_force_residual_Ha_per_bohr=cart(rneg*M.w,M),
          actual_unresolved_component_of_original_force_residual_Ha_per_bohr=cart(runr*M.w,M),
          expected_negative_component_Ha_per_bohr=cart(-fn,M),
          expected_unresolved_component_Ha_per_bohr=cart(-fu,M),
          raw_force_equation_residual_Ha_per_bohr=cart(hraw,M),
          diagnostics=dict(dense_KKT_mass_weighted_displacement_delta_au=dense_delta,dense_constraint_norm_au=con,
             original_residual_plus_excluded_force_norm_mass_weighted_au=nm(full+omitted_g),
             retained_equation_residual_norm_mass_weighted_au=nm(dst),excluded_KKT_multiplier_force_error_norm_mass_weighted_au=lm,
             negative_residual_mode_comparison_error_norm_mass_weighted_au=nres,unresolved_residual_mode_comparison_error_norm_mass_weighted_au=ures,
             stable_residual_mode_norm_mass_weighted_au=sres,
             raw_equation_residual_minus_model_residual_norm_Ha_per_bohr=raw_delta,raw_difference_operator_bound_Ha_per_bohr=raw_cap,
             displacement_imaginary_reconstruction_remainder_au=imag,
             signed_force_dot_displacement_vs_spectral_sum_difference_Ha=abs(work-modal),signed_balance_error_Ha=balance),
          signed_force_dot_displacement_Ha=work,quadratic_elastic_peak_energy_Ha=elastic,frequency_squared_weighted_inertial_scale_Ha=inertial,
          modal_q_displacement_coefficients=[dict(q_index=list(q),mass_weighted_real_and_imag=assoc(Q[i])) for i,q in enumerate(M.qs)],
          warning="Real harmonic particular display amplitude only; no damping, absorption, linewidth, intensity, transient, physical stability or validity at large displacement."))
    return dict(ok=True,tensor_sha256=ts,scope="constrained finite harmonic sampled model; static or undamped real sinusoid, no MD",
         physical_atom_labels=M.labels,translations=M.L,repeats=M.N.tolist(),
         mode_count=dict(stable=int(M.pos.sum()),negative=int(M.neg.sum()),numerically_unresolved=int(M.unr.sum())),
         finite_numerical_mode_sign_margin_au=M.margin,acoustic_diagnostics_no_ASR=M.acoustic,
         forcing=dict(input_peak_force_Ha_per_bohr=cart(raw_f,M),retained_peak_force_Ha_per_bohr=cart(f0,M),
                      omitted_peak_force_Ha_per_bohr=cart(fn+fu,M),excluded_by_class=excluded,
                      parseval_force_squared_difference_au=parseval,conjugate_force_coefficient_error_au=phase_error,
                      real_force_reconstruction_imaginary_remainder_au=im,independent_dense_excluded_projector_difference_au=orthproj,
                      modal_coefficients=[dict(q_index=list(q),W_mass_weighted_amplitude_real_and_imag=assoc(A[i])) for i,q in enumerate(M.qs)]),
         responses=rows)
def main(argv=None):
    p=argparse.ArgumentParser(description="Conservative real localized force response for one full finite phonon torus")
    p.add_argument("force_tensor");p.add_argument("localized_force")
    p.add_argument("--tensor-sha256",required=True);p.add_argument("--force-sha256",required=True)
    p.add_argument("--wavenumber-cm",nargs="+",required=True,type=float);p.add_argument("--project-stable",action="store_true")
    a=p.parse_args(argv)
    try:
        t=L.load(a.force_tensor,a.tensor_sha256,12_000_000);f=L.load(a.localized_force,a.force_sha256,2_000_000)
        o=operate(t,a.tensor_sha256,f,a.wavenumber_cm,a.project_stable);o["localized_force_sha256"]=a.force_sha256
        sys.stdout.buffer.write(L.json_bytes(o));return 0
    except (ValueError,TypeError,KeyError,IndexError,OSError,ArithmeticError,np.linalg.LinAlgError,RecursionError) as e:
        o=dict(ok=False,error=dict(code=getattr(e,"code","E_INPUT"),reason=str(e)))
        if getattr(e,"diagnostic",None) is not None:o["diagnostics"]=e.diagnostic
        sys.stdout.buffer.write(L.json_bytes(o));return 2
if __name__=="__main__":sys.exit(main())
