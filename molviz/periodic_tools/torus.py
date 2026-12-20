#!/usr/bin/env python3
"""Complete translation-labeled finite diagonal-supercell force tensor analyzer (NumPy only)."""
import argparse,hashlib,itertools,json,math,re,sys
from pathlib import Path
import numpy as np
AMU=1822.888486209; AU_CM=219474.63136320
SCHEMA="molviz.periodic-full-torus-force-constants/1"
UNIT="Ha/bohr^2"
EUNIT="total_supercell_energy_derivative"
KINDS={"complete-direct-supercell-tensor","complete-Fourier-sector-reconstruction","algebra-only-test"}
KEYS={"schema","units","energy_normalization","repeats","atom_labels","primitive_cell_rows_angstrom","supercell_rows_angstrom",
      "masses_amu","translations","full_force_tensor","provenance"}
HEX=re.compile(r"[a-f0-9]{64}\Z")
class Refusal(ValueError):
    def __init__(self,code,reason):
        self.code=code;super().__init__(reason)
def ck(ok,code,reason):
    if not ok:raise Refusal(code,reason)
def arr(x):return np.asarray(x,dtype=float)
def mx(x):return float(np.max(np.abs(x)))
def sha(x):return hashlib.sha256(x).hexdigest()
def can(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def numeric(x):
    return type(x) in (int,float) and math.isfinite(x)
def nums(x,n):
    return type(x) in (list,tuple) and len(x)==n and all(numeric(y) for y in x)
def ints(x,n):
    return type(x) in (list,tuple) and len(x)==n and all(type(y) is int for y in x)
def load(file,expected):
    b=Path(file)
    ck(type(expected) is str and HEX.fullmatch(expected),"E_PROVENANCE","require explicit expected SHA256 of the input receipt")
    ck(b.stat().st_size<=12_000_000,"E_RESOURCE","input exceeds operator byte limit")
    u=b.read_bytes()
    ck(sha(u)==expected,"E_PROVENANCE","input bytes do not match the required SHA256")
    def unique(kv):
        z={}
        for k,v in kv:
            ck(k not in z,"E_SCHEMA","duplicate JSON key")
            z[k]=v
        return z
    return json.loads(u,object_pairs_hook=unique,parse_constant=lambda x:(_ for _ in ()).throw(Refusal("E_SCHEMA","nonfinite JSON number")))
def phase(q,labels,N):
    return np.exp(2j*np.pi*(np.asarray(labels,dtype=float)@ (np.asarray(q)/N)))
def neg(q,N):
    return tuple(int((x+n//2)%n-n//2) for x,n in zip(-np.asarray(q),N))
def analyze(t,qs=None,raw_tol=2e-4,force_diagnostic=2e-4):
    ck(type(t) is dict and set(t)==KEYS and t["schema"]==SCHEMA,"E_SCHEMA","supply a complete full-torus tensor receipt; incomplete Fourier-only inputs are not accepted")
    ck(t["units"]==UNIT and t["energy_normalization"]==EUNIT,"E_PROVENANCE","explicit total-supercell energy Hessian normalization and Ha/bohr^2 required")
    p=t["provenance"]
    ck(type(p) is dict and set(p)=={"kind","model_description","common_model_sha256","source_sha256s","data_domain"}
       and isinstance(p["kind"],str) and p["kind"] in KINDS and
       p["data_domain"]=="complete-finite-diagonal-supercell" and isinstance(p["model_description"],str) and
       0<len(p["model_description"])<=500 and isinstance(p["common_model_sha256"],str) and HEX.fullmatch(p["common_model_sha256"]) and
       type(p["source_sha256s"]) is list and 1<=len(p["source_sha256s"])<=16 and
       all(isinstance(s,str) and HEX.fullmatch(s) for s in p["source_sha256s"]) and len(set(p["source_sha256s"]))==len(p["source_sha256s"]),
       "E_PROVENANCE","complete model/source receipt identities required; this is integrity metadata, not external certification")
    R=t["repeats"]; n=math.prod(R) if ints(R,3) else 0
    ck(ints(R,3) and 1<=n<=16 and all(1<=r<=8 for r in R),"E_RESOURCE","require diagonal integer repeats; at most 16 torus cells and each axis repeat <=8")
    N=np.asarray(R)
    lab=t["translations"]
    ck(type(lab) is list and len(lab)==n and all(ints(x,3) and all(0<=j<int(l) for j,l in zip(x,N)) for x in lab),
       "E_ALIAS","translation labels must be all canonical residues; shifted aliases are not input equivalents")
    expected=set(itertools.product(*(range(i) for i in R)));L=[tuple(x) for x in lab]
    ck(set(L)==expected and len(set(L))==n,"E_ALIAS","duplicate/missing translation residue; cannot infer force blocks")
    lookup={x:i for i,x in enumerate(L)}
    a=t["primitive_cell_rows_angstrom"];b=t["supercell_rows_angstrom"]
    ck(type(a) is list and type(b) is list and len(a)==len(b)==3 and all(nums(x,3) for x in a+b),
       "E_SCHEMA","exact 3×3 real primitive and supercell row frames required")
    a,b=arr(a),arr(b)
    ck(np.linalg.det(a)>1e-6 and np.linalg.cond(a)<100 and mx(b-N[:,None]*a)<=1e-9,
       "E_ALIAS","supercell rows must be exact diagonal repeats of one right-handed primitive frame")
    names=t["atom_labels"];ms=t["masses_amu"];nA=len(names) if isinstance(names,list) else 0
    ck(1<=nA<=8 and nA*3*n<=288 and all(isinstance(j,str) and 1<=len(j)<=64 for j in names) and len(set(names))==nA
       and nums(ms,nA) and all(.1<=v<=500 for v in ms),"E_SCHEMA","give unique in-repeat atom labels and finite physical masses, a bounded matrix")
    d=3*nA
    X=t["full_force_tensor"]
    ck(type(X) is list and len(X)==n and all(type(a0) is list and len(a0)==n and
       all(type(a1) is list and len(a1)==d and all(nums(row,d) for row in a1) for a1 in a0) for a0 in X),
       "E_SCHEMA","complete real H[cell_out][cell_in][atom_xyz_out][atom_xyz_in] required, not a sparse spectrum or chosen columns")
    A=arr(X);ck(mx(A)<=1e6,"E_SCHEMA","force coefficient out of supported finite range")
    ck(numeric(raw_tol) and 1e-10<=raw_tol<=2e-4 and numeric(force_diagnostic) and 1e-9<=force_diagnostic<=.02,
       "E_USAGE","raw surface gate must never exceed 2e-4 Ha/bohr^2, diagnostic must be finite and bounded")
    range_q=set(itertools.product(*(range(-(p//2),p-p//2) for p in R)))
    if qs is None:chosen=sorted(range_q,key=lambda x:(x!=(0,0,0),x))
    else:
        ck(type(qs) is list and len(qs)>0 and all(ints(q,3) and tuple(q) in range_q for q in qs),
           "E_ALIAS","q must use a canonical integer character index on this torus, not interpolation or an off-grid alias")
        chosen=[tuple(q) for q in qs]
        ck(len(chosen)==len(set(chosen)),"E_ALIAS","duplicate requested q character")
    mass=np.repeat(arr(ms)*AMU,3)
    w=1/np.sqrt(mass);ws=np.tile(w,n)
    h_raw=A.transpose(0,2,1,3).reshape(n*d,n*d)
    mass_raw=ws[:,None]*h_raw*ws[None,:]
    raw_recip=mx(h_raw-h_raw.T)
    ck(raw_recip<=raw_tol,"E_RECIPROCITY",f"raw reciprocity {raw_recip:.8g} exceeds {raw_tol:.8g}")
    AA={}
    for R0 in L:
        terms=np.asarray([A[i,lookup[tuple((np.asarray(a0)+R0)%N)]] for i,a0 in enumerate(L)])
        AA[R0]=terms.mean(axis=0)
    raw_covar=max(mx(A[i,j]-AA[tuple((np.asarray(lj)-li)%N)]) for i,li in enumerate(L) for j,lj in enumerate(L))
    ck(raw_covar<=raw_tol,"E_TRANSLATION",f"raw translation covariance {raw_covar:.8g} exceeds {raw_tol:.8g}")
    AA2={r:(v+AA[tuple((-np.asarray(r))%N)].T)/2 for r,v in AA.items()}
    H=np.block([[AA2[tuple((np.asarray(lj)-li)%N)] for lj in L] for li in L])
    mH=ws[:,None]*H*ws[None,:]
    change=mx(h_raw-H);mchange=float(np.linalg.norm(mH-mass_raw,2))
    ck(change<=raw_tol*1.5,"E_TRANSLATION","combined measured projection correction exceeds diagnostic gate")
    def four(q,phi):
        weights=phase(q,L,N)
        return np.einsum("r,rij->ij",weights,np.asarray([phi[u] for u in L]))
    T0=np.tile(np.tile(np.eye(3),(nA,1)),(n,1))
    U0=np.tile((np.sqrt(mass)[:,None]*np.tile(np.eye(3),(nA,1)))/np.sqrt(n*sum(np.asarray(ms)*AMU)),(n,1))
    Sraw=h_raw@T0; Scr=H@T0
    Araw=mass_raw@U0; Aproj=mH@U0
    acoustic={
        "tested_uniform_translation_raw_cartesian_residual_Ha_per_bohr2":mx(Sraw),
        "tested_uniform_translation_projected_circulant_cartesian_residual_Ha_per_bohr2":mx(Scr),
        "tested_raw_mass_weighted_uniform_translation_residual_au":mx(Araw),
        "tested_circulant_mass_weighted_uniform_translation_residual_au":mx(Aproj),
        "raw_per_cell_CART_translation_columns_Ha_per_bohr2":Sraw.reshape(n,d,3).tolist(),
        "uniform_translation_basis_orthogonality":mx(U0.T@U0-np.eye(3)),
        "ASR_correction_applied":False}
    all_modes=[];ev=[]
    margin=2*(max(force_diagnostic,raw_recip,raw_covar)/mass.min()+mchange)
    for q in chosen:
        phase_q=phase(q,L,N)/math.sqrt(n)
        lift=np.vstack([x*np.eye(d,dtype=complex) for x in phase_q])
        K=four(q,AA2);vK=four(q,AA)
        D=w[:,None]*K*w[None,:]
        herm=mx(D-D.T.conj())
        ck(herm<=2e-12,"E_RECIPROCITY","reconstructed complex block non-Hermitian beyond numerical roundaway")
        li,Z=np.linalg.eigh((D+D.T.conj())/2)
        for j in range(d):
            o=Z[int(np.argmax(np.abs(Z[:,j]))),j]
            Z[:,j]*=np.conj(o)/abs(o)
        V=lift@Z
        # Independent of the FFT summation: contract actual original dense input directly.
        direct=lift.T.conj()@mH@lift
        direct_raw=lift.T.conj()@mass_raw@lift
        p0=mx(mH@V-V*li)
        p1=mx(mass_raw@V-V*li)
        lift_orth=mx(V.T.conj()@V-np.eye(d))
        block_diff=mx(direct-D)
        raw_block_diff=mx(direct_raw-w[:,None]*vK*w[None,:])
        other=neg(q,N)
        opposite=w[:,None]*four(other,AA2)*w[None,:]
        conjugacy=mx(opposite-D.conj())
        self_conjugate=(other==q)
        ck(max(p0,block_diff,raw_block_diff,conjugacy)<3e-12 and lift_orth<3e-13 and p1<=mchange+3e-12,
           "E_CONVOLUTION","real-tensor lift, direct dense congruence or conjugate partner consistency failed")
        ck(not self_conjugate or mx(D.imag)<3e-12,"E_CONVOLUTION","self-conjugate character had a nonreal dynamical matrix")
        eigen=[]
        for j,l in enumerate(li):
            resolved=abs(l)>margin
            eigen.append(dict(mode_index=j,lambda_au=float(l),sign_numerical_status=("negative" if l<0 else "positive") if resolved else "unresolved",
               real_frequency_cm_inverse=float(AU_CM*np.sqrt(l)) if l>0 and resolved else None,
               imaginary_magnitude_cm_inverse=float(AU_CM*np.sqrt(-l)) if l<0 and resolved else None,
               mass_weighted_primitive_mode_real=Z[:,j].real.tolist(),mass_weighted_primitive_mode_imag=Z[:,j].imag.tolist()))
        qf=np.asarray(q)/N
        rec=2*math.pi*np.linalg.inv(a).T
        all_modes.append(dict(q_index=list(q),q_fractional=qf.tolist(),conjugate_q_index=list(other),
          q_inverse_angstrom=(qf@rec).tolist(),self_conjugate=self_conjugate,phonon_modes=eigen,
          raw_averaged_force_matrix_Ha_per_bohr2=[vK.real.tolist(),vK.imag.tolist()], complex_dynamical_matrix_au=[D.real.tolist(),D.imag.tolist()],
          dense_projection_dynamical_delta_au=block_diff,raw_dense_projection_delta_au=raw_block_diff,
          corrected_force_convolution_mode_residual_au=p0,actual_raw_tensor_mode_residual_au=p1,
          conjugate_dynamical_matrix_delta_au=conjugacy,mode_lift_orthogonality=lift_orth))
        ev.extend(li)
    eall=None
    if len(chosen)==n:
        eall=mx(np.sort(np.asarray(ev))-np.linalg.eigvalsh(mH))
        ck(eall<=5e-12,"E_CONVOLUTION","union of discrete phonon blocks does not reconstruct full real-space spectrum")
    return dict(ok=True,scope="complete matched finite diagonal torus only; no dispersion interpolation, no true material stability claim",
       user_defined_input_provenance=p, data_integrity_is_not_material_validation=True, phase_exponent="positive exp(+2*pi*i*n dot j/repeats) with rows H[out,in]=Phi(in-out)",
       q_character_residue_convention="each q integer index in [-floor(N/2), ceil(N/2)-1]; q and q+G are aliases",
       atom_labels=names,masses_amu=ms,repeats=R,raw_reciprocity_Ha_per_bohr2=raw_recip,raw_translation_covariance_Ha_per_bohr2=raw_covar,
       explicit_circulant_reciprocal_adjustment_max_Ha_per_bohr2=change,adjustment_weighted_operator_norm_au=mchange,
       finite_sign_diagnostic_margin_au=margin,acoustic=acoustic,finite_torus_dense_full_spectrum_difference_au=eall,blocks=all_modes,
       explicit_reciprocal_circulant_blocks=[dict(translation=list(r),tensor_Ha_per_bohr2=AA2[r].tolist()) for r in L])
def main(argv=None):
    p=argparse.ArgumentParser(description="Reconstruct exact discrete phonon blocks from one complete real finite force tensor")
    p.add_argument("input");p.add_argument("--sha256",required=True)
    p.add_argument("--q",nargs=3,type=int,action="append",metavar=("J0","J1","J2"))
    a=p.parse_args(argv)
    try:
        t=load(a.input,a.sha256);r=analyze(t,a.q);r["input_sha256"]=a.sha256
    except (OSError,ValueError,TypeError,KeyError,ArithmeticError,IndexError,np.linalg.LinAlgError) as e:
        print(json.dumps(dict(ok=False,error=dict(code=getattr(e,"code","E_INPUT"),reason=str(e)))))
        return 2
    print(json.dumps(r,sort_keys=True,indent=2,allow_nan=False));return 0
if __name__=="__main__":sys.exit(main())
