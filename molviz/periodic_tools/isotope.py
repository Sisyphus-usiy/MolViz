#!/usr/bin/env python3
"""Standalone audited isotope-aware offline analysis; no PySCF import or SCF."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
from . import isotope_common as C
def close(x,y,atol=8e-11):
    a=C.arr(x);b=C.arr(y)
    return a.shape==b.shape and np.isfinite(a).all() and C.mx(a-b)<=atol
def check_record(r,x,reps,native):
    n=4//reps;cells=C.A.copy();cells[0]*=reps
    xx=(x@np.linalg.inv(cells)%1)@cells
    m=np.array(C.T["mesh"]);m[0]*=reps
    ek=np.zeros((n,3));ek[:,0]=[0.,-.5] if n==2 else [0.]
    ent=8*reps
    o=C.arr(r["occupation"]);be=C.arr(r["orbital_eigenvalues_Ha"]);ov=C.arr(r["branch_overlaps"])
    # Check coordinates as well as model identity, not merely a success flag.
    C.ck(r["engine"]==("KRKS-analytic" if native else "RKS-scalar-independent-initial-density") and r["basis"]==C.T["basis"]
       and r["pseudo"]==C.T["pseudopotentials"] and r["mesh"]==m.tolist() and r["nao"]==ent and r["actual_electrons_per_k"]==ent
       and close(r["cell_bohr"],cells) and close(r["unwrapped_xyz_bohr"],x) and close(r["xyz_bohr"],xx)
       and close(r["actual_k_scaled"],ek) and close(r["actual_k_weights"],np.full(n,1./n))
       and np.isfinite(o).all() and np.isfinite(be).all() and o.shape==be.shape==(n,ent)
       and np.isin(o,[0,2]).all() and (o.sum(axis=1)==ent).all(),"rendered receipt geometry/basis/mesh/k/electronic occupancy mismatch")
    gap=float(be[o==0].min()-be[o==2].max())
    C.ck(ov.shape==(n,) and np.isfinite(ov).all() and ov.min()>=.995 and ov.max()<=1+1e-8
       and close(r["density_charge_per_k"],np.full(n,ent),4e-7) and abs(r["xc_grid_charge"]-ent)<=.002*ent
       and np.isfinite(gap) and gap>=.025 and abs(gap-r["gap_Ha"])<1e-12 and 0<=r["orbital_residual"]<=1.2e-7
       and math.isfinite(C.en(r)) and 0<r["elapsed_seconds"]<1200,"finite branch, gap, residual, charge or time diagnostic failed")
    if native:
        gg=C.arr(r["gradient_Ha_per_bohr"])
        C.ck(gg.shape==(4,3) and np.isfinite(gg).all() and math.isfinite(r["gamma_density_copy_change"])
            and r["gamma_density_copy_change"]>=0,"invalid raw analytic signed gradient/copy contrast")
    else:C.ck(r["gradient_Ha_per_bohr"] is None,"independent oracle must have no analytic gradient receipt")

def verify_stock():
    x=C.repeat(C.R,2); xs=C.repeat(C.R,4)
    ref=C.raw("full_native0"); prior=C.prev("native_relaxed0"); half=C.raw("full_half0")
    scalar=C.raw("full_scalar0"); ps=C.prev("scalar_relaxed0")
    for rr in (ref,prior,half):check_record(rr,x,2,True)
    for rr in (scalar,ps):check_record(rr,xs,4,False)
    ep=max(abs(C.en(rr)-C.en(prior)) for rr in (ref,half))
    fp=max(C.mx(C.gradient(rr)-C.gradient(prior)) for rr in (ref,half))
    bb=max(C.mx(C.arr(rr["orbital_eigenvalues_Ha"])-C.arr(prior["orbital_eigenvalues_Ha"])) for rr in (ref,half))
    sq=abs(C.en(scalar)-C.en(ps))
    norm=abs(C.en(scalar)/2-C.en(ref))
    wrong=abs(C.en(scalar)/4-C.en(ref))
    fc=C.mx(C.gradient(ref));oc=C.mx(C.V.T@C.gradient(ref))
    bs=C.mx(np.sort(C.arr(scalar["orbital_eigenvalues_Ha"]).ravel())-np.sort(C.arr(ref["orbital_eigenvalues_Ha"]).ravel()))
    C.ck(ep<=1e-8 and fp<=1e-8 and bb<=1e-8 and sq<=7e-8 and norm<=7e-8 and bs<=5e-7 and fc<=2e-5 and oc<=2e-7
       and wrong>1e-2,"failed new signed control centre exact provenance, folding or stationarity")
    exchange=[];etwin=[];asym=[];gs=[];rec=0
    d0=C.raw("directions_new")
    C.ck(set(d0)=={f"complement_h{i}" for i in range(2,6)} and all(close(d0[f"complement_h{i}"],C.E[:,i]) for i in range(2,6)),
        "new complement directions fail exact provenance")
    for k in range(6):
        p,m=C.pair(k)
        v=C.E[:,k].reshape(4,3)
        check_record(p,x+C.H*v,2,True);check_record(m,x-C.H*v,2,True)
        exchange.append(C.mx(C.gradient(p)-C.gradient(m)[C.P]))
        etwin.append(abs(C.en(p)-C.en(m)))
        asym.extend([p["gamma_density_copy_change"],m["gamma_density_copy_change"]])
        gs.extend([p["gap_Ha"],m["gap_Ha"]])
    F,HQ,K,Hs=C.operator()
    rec=C.mx(HQ-HQ.T);cross=C.mx(C.U.T@F)
    C.ck(max(exchange)<=2e-6 and max(etwin)<=3e-8 and rec<=2e-4 and cross<=2e-4 and max(asym)>1e-5,
         "raw analytic exchange, reciprocity, electronic symmetry or odd/even mixing gate failed")
    l,_,__,Nd=C.modes(Hs,C.M)
    indexes=C.selected(l);d1=C.raw("directions_half")
    C.ck(set(d1)=={f"control_half{i}" for i in indexes}
        and all(close(d1[f"control_half{i}"],C.V@Nd[:,i],3e-9) for i in indexes),"half-step eigenvector/direction identity mismatch")
    hd=[]; oldhd=[]
    for i in range(2):
        v=C.E[:,i].reshape(4,3)
        pp=C.prev(f"native_relaxed_r{i}p");pm=C.prev(f"native_relaxed_r{i}m")
        check_record(pp,x+(C.H/2)*v,2,True);check_record(pm,x-(C.H/2)*v,2,True)
        oldhd.append(C.mx((C.gradient(pp)-C.gradient(pm))/C.H - F[:,i]))
    for i in indexes:
        f=C.V@Nd[:,i]
        pp=C.raw(f"control_half{i}p");pm=C.raw(f"control_half{i}m")
        check_record(pp,x+(C.H/2)*f.reshape(4,3),2,True);check_record(pm,x-(C.H/2)*f.reshape(4,3),2,True)
        hd.append(C.mx((C.gradient(pp)-C.gradient(pm))/C.H - F@(C.Q.T@Nd[:,i])))
        gs.extend([pp["gap_Ha"],pm["gap_Ha"]])
    DC=C.scalar_directions(Nd);d2=C.raw("directions_scalar")
    C.ck(set(d2)==set(DC) and all(close(d2[k],v,3e-9) for k,v in DC.items()),"independent scalar Ritz/mixed displacement directions mismatch")
    A=ref;controls={};ds=[];fs=[]
    for k,v in DC.items():
        y=(C.V@v).reshape(4,3); pat=np.vstack((y,y))
        p=C.raw("full_scalar_"+k+"p");m=C.raw("full_scalar_"+k+"m")
        check_record(p,xs+C.SE*pat,4,False);check_record(m,xs-C.SE*pat,4,False)
        cen=C.en(scalar)/2.;epv=C.en(p)/2;emv=C.en(m)/2
        slope=(epv-emv)/(2*C.SE)
        fd=(epv+emv-2.*cen)/(C.SE**2)
        kv=float(v@Hs@v);f0=float(y.ravel()@C.gradient(A))
        ds.append(abs(fd-kv));fs.append(abs(slope-f0))
        if k.startswith("u"):C.ck(fd*kv>0,"opposite signed independent scalar vs native Ritz curvature")
        controls[k]=dict(scalar_Ha_per_bohr2=fd,native_Ha_per_bohr2=kv,odd_signal_slope_Ha_per_bohr=slope,
                         native_odd_slope_Ha_per_bohr=f0,unit_primitive_cartesian_direction=v.tolist())
        gs.extend([p["gap_Ha"],m["gap_Ha"]])
    C.ck(max(hd+oldhd)<=3e-4 and max(ds)<=4e-4 and max(fs)<=2e-6,"independent scalar/analytic force/half-step sign-resolution check failed")
    qc=dict(recomputed_analytic_center_energy_difference_Ha=ep,recomputed_center_bands_Ha=bb,recomputed_center_force_difference_Ha_per_bohr=fp,
       independently_refolded_quartet_energy_per_double_mismatch_Ha=norm,independent_folded_center_bands_Ha=bs,
       wrong_division_by_four_energy_mismatch_Ha=wrong,raw_max_reference_cartesian_gradient_Ha_per_bohr=fc,
       raw_reference_odd_gradient_Ha_per_bohr=oc,raw_exchange_force_residual_Ha_per_bohr=max(exchange),raw_exchange_energy_residual_Ha=max(etwin),
       raw_reciprocity_Ha_per_bohr2=rec,raw_odd_even_leakage_Ha_per_bohr2=cross,max_odd_gamma_density_copy_difference=max(asym),
       minimum_sampled_gap_Ha=min(gs),halfstep_mode_indices=indexes,max_halfstep_column_drift_Ha_per_bohr2=max(hd),pinned_old_subspace_halfstep_max_drift_Ha_per_bohr2=max(oldhd),
       independently_measured_scalar_curvature_error_Ha_per_bohr2=max(ds),independently_measured_odd_first_derivative_error_Ha_per_bohr=max(fs),
       slice_of_numerical_not_proved_error_Ha_per_bohr2=max(6*max(rec,cross,max(ds),max(hd+oldhd)),2e-4))
    return Hs,dict(prior_exact_archive_sha256=C.PRIOR_HASH,method="fixed finite periodic PBE/GTH-SZV / FFT19 primitive, [4,1,1] primitive electronic mesh, real doubled [2,1,1]",
        nuclear_q_fractional=C.T["nuclear_q"], cartesian_odd_force_Ha_per_bohr2=K.tolist(),
        cartesian_symmetrized_odd_force_Ha_per_bohr2=Hs.tolist(),raw_odd_force_Ha_per_bohr2_in_completed_basis=HQ.tolist(),
        completed_cartesian_directions= C.Q.tolist(),force_even_from_odd_columns_Ha_per_bohr2=(C.U.T@F).tolist(),
        physical_supercell_cartesian_odd_force_columns_Ha_per_bohr2=F.tolist(),force_controls=qc, independent_scalar_along_Ritz_or_mixed=controls,
        primitive_mass_amu_qualification=C.M.tolist(), old_signed_analytic_points_reused=8,
        actual_new_stock_points=sum("total_cell_energy_Ha" in json.loads(p.read_text()) for p in C.RAW.glob("*.json")))

def render(m):
    C.ck(C.arr(m).shape==(2,) and np.isfinite(m).all() and all(.5<=u<=300 for u in m),
         "require two explicit isotope masses in [0.5,300] amu, no other input changes")
    H,proof=verify_stock()
    l,u,x,n=C.modes(H,m)
    l0,*_=C.modes(H,C.M)
    mass_mass=np.repeat(C.arr(m)*C.MASS_U,3)
    margin=2*proof["force_controls"]["slice_of_numerical_not_proved_error_Ha_per_bohr2"]/float(mass_mass.min())
    C.ck(min(abs(l))>margin and int(np.sum(l<0))==int(np.sum(l0<0)),
         "the selected masses yield a numerically unresolved sign or incompatible inertia")
    C.ck(C.mx((C.V@x).T@((np.tile(mass_mass,2)[:,None])*(C.V@x))-np.eye(6))<=1e-10,
         "doubled mode mass normalization failed")
    modes=[]
    for i,z in enumerate(l):
        sig=bool(z<0);v=float(np.sqrt(abs(z))*C.CONV)
        modes.append(dict(index=i,lambda_au=float(z),imaginary=sig,
                          real_frequency_cm_inverse=None if sig else v,imaginary_frequency_magnitude_cm_inverse=v if sig else None,
                          primitive_mode_mass_weighted=u[:,i].tolist(),
                          normalized_supercell_cartesian_per_mass_coordinate=(C.V@x[:,i]).reshape(4,3).tolist()))
    proof.update(status="QUALIFIED_SIX_FINITE_COMMENSURATE_HALFQ_MODES",requested_mass_amu=[float(v) for v in m],
                 resolved_finite_numerical_sign_margin_au=margin,imaginary_count=int(np.sum(l<0)),signed_modes=modes,
                 scope="one finite matched k/FFT/basis model at one commensurate q; not dispersion or experimental material stability",
                 reweighting="fixed Born–Oppenheimer Cartesian force matrix; no recalculation of geometry/forces with isotopes")
    return proof

def main(argv=None):
    p=argparse.ArgumentParser(description="Reconstruct the qualified six pointwise half-q modes; offline, no stock backend imported.")
    p.add_argument("--masses",nargs=2,type=float,metavar=("A","B"))
    p.add_argument("--json",action="store_true")
    args=p.parse_args(argv)
    try:
        r=render(C.M if args.masses is None else np.asarray(args.masses))
    except (C.Refusal,ValueError,KeyError,TypeError,IndexError,ArithmeticError,OSError) as e:
        print(json.dumps(dict(ok=False,error={"code":"E_CERTIFICATE","message":str(e)}),allow_nan=False))
        return 2
    if args.json:print(json.dumps(dict(ok=True,**r),sort_keys=True,indent=2,allow_nan=False))
    else:
        print("One nuclear q=-b0/2, finite four-k sampling; fixed masses",r["requested_mass_amu"])
        for m in r["signed_modes"]:
            f=m["imaginary_frequency_magnitude_cm_inverse"] if m["imaginary"] else m["real_frequency_cm_inverse"]
            print(f"{m['index']+1}: {f:.8f}{' i' if m['imaginary'] else ''} cm^-1")
    return 0
if __name__=="__main__":sys.exit(main())
