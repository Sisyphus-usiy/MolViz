#!/usr/bin/env python3
"""Finite compatible real localized states: normal-mode coefficients, forces, and qualified stable harmonic display."""
import argparse,hashlib,itertools,json,math,re,sys
from pathlib import Path
import numpy as np
from . import torus as T
A0=.52917721092
ATIME_FS=.024188843265857
INPUT_SCHEMA="molviz.real-localized-initial-state/1"
EPS=float(np.finfo(float).eps)
HEX=re.compile("[0-9a-f]{64}\\Z")
UNITS=dict(displacement="angstrom",velocity="angstrom/fs")
LAYOUT_KEYS={"schema","force_tensor_sha256","units","layout","atom_labels","translations"}
class Refusal(ValueError):
    def __init__(self,code,msg,diagnostic=None):
        self.code=code;self.diagnostic=diagnostic;super().__init__(msg)
def ck(x,c,msg):
    if not x:raise Refusal(c,msg)
def mx(z):return float(np.max(np.abs(z)))
def arr(x):return np.asarray(x,dtype=float)
def sha(x):return hashlib.sha256(x).hexdigest()
def json_bytes(o):return (json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
def nums(x,n):
    return type(x) in (tuple,list) and len(x)==n and all(type(v) in (float,int) and math.isfinite(v) for v in x)
def ints(x,n):
    return type(x) in (tuple,list) and len(x)==n and all(type(v) is int for v in x)
def load(path,s,cap):
    ck(type(s) is str and HEX.fullmatch(s),"E_SOURCE","An explicit verified input SHA256 is required")
    p=Path(path)
    ck(p.is_file() and p.stat().st_size<=cap,"E_RESOURCE","Not a bounded regular input file")
    b=p.read_bytes()
    ck(len(b)<=cap and sha(b)==s,"E_SOURCE","Input bytes do not match pinned SHA256")
    def duo(x):
        d={}
        for k,v in x:
            ck(k not in d,"E_SOURCE","Duplicate input JSON key")
            d[k]=v
        return d
    return json.loads(b,object_pairs_hook=duo,
        parse_constant=lambda x:(_ for _ in ()).throw(Refusal("E_SOURCE","Nonfinite input JSON")))
def initial(s,labels,L,tensor_sha):
    n=len(L);a=len(labels)
    ck(type(s) is dict and s.get("schema")==INPUT_SCHEMA,"E_INITIAL","Need a precise real localized initial-state schema")
    ck(s.get("force_tensor_sha256")==tensor_sha,"E_SOURCE","Initial-state bound tensor SHA does not match")
    ck(s.get("units")==UNITS,"E_UNITS","Initial displacement must be angstrom and velocity angstrom/fs")
    ck(s.get("atom_labels")==labels and s.get("translations")==L,"E_ORDER","Initial-state atom/cell label list must exactly match matched full tensor ordering")
    u=np.zeros((n,a,3));v=np.zeros_like(u);layout=s.get("layout")
    n_lookup={tuple(k):i for i,k in enumerate(L)};a_lookup={x:i for i,x in enumerate(labels)}
    if layout=="explicit-sparse":
        ck(set(s)==LAYOUT_KEYS|{"records"} and type(s["records"]) is list and len(s["records"])<=n*a,
           "E_INITIAL","Sparse layout must provide only a bounded explicit records list")
        seen=set()
        for r in s["records"]:
            ck(type(r) is dict and set(r)=={"translation","atom_label","displacement","velocity"} and ints(r["translation"],3) and
               tuple(r["translation"]) in n_lookup and type(r["atom_label"]) is str and r["atom_label"] in a_lookup and
               nums(r["displacement"],3) and nums(r["velocity"],3),"E_INITIAL","Invalid or aliased real sparse position/velocity record")
            key=(n_lookup[tuple(r["translation"])],a_lookup[r["atom_label"]])
            ck(key not in seen,"E_INITIAL","Duplicate localized atom/cell sparse entry")
            seen.add(key);u[key]=r["displacement"];v[key]=r["velocity"]
    elif layout=="explicit-dense":
        ck(set(s)==LAYOUT_KEYS|{"displacements","velocities"} and
           all(type(q) is list and len(q)==n and all(type(row) is list and len(row)==a
               and all(nums(x,3) for x in row) for row in q) for q in (s["displacements"],s["velocities"])),
           "E_INITIAL","Dense state must match [cells][atoms][Cartesian x,y,z] with real finite numbers")
        u=arr(s["displacements"]);v=arr(s["velocities"])
    else:raise Refusal("E_INITIAL","Unsupported initial layout")
    ck(np.max(np.linalg.norm(u,axis=2))<=.2 and np.max(np.linalg.norm(v,axis=2))<=.05,
       "E_INITIAL","Input fields exceed displacement 0.2 angstrom or velocity 0.05 angstrom/fs bounds")
    src_count=int(np.count_nonzero(np.any(u!=0.,axis=2)|np.any(v!=0.,axis=2)))
    return u,v,src_count
def fixed_phase(Z):
    Z=Z.copy()
    for j,z in enumerate(Z.T):
        a=np.abs(z);k=int(np.flatnonzero(a>=max(a)*(1-1e-10))[0])
        p=z[k];Z[:,j]*=np.conj(p)/abs(p)
    return Z
class Model:
    def __init__(self,t,sha_t):
        ck(type(t) is dict and t.get("schema")==T.SCHEMA,"E_INCOMPLETE",
           "An independently complete real labeled torus tensor is required; an isolated ±q pair with missing Γ cannot convert arbitrary localized data")
        ck(type(sha_t) is str and HEX.fullmatch(sha_t),"E_SOURCE","verified tensor SHA256 required")
        p=T.analyze(t)
        self.tensor=t;self.sha_t=sha_t
        self.L=t["translations"];self.labels=t["atom_labels"];self.N=np.asarray(t["repeats"],dtype=int);self.Li=np.asarray(self.L,dtype=int)
        self.n=len(self.L);self.a=len(self.labels);self.d=3*self.a
        self.amt=arr(t["masses_amu"]);self.mp=np.repeat(self.amt*T.AMU,3)
        self.w=np.sqrt(self.mp);self.ws=np.tile(self.w,self.n)
        self.margin=p["finite_sign_diagnostic_margin_au"];self.acoustic=p["acoustic"]
        self.raw=arr(t["full_force_tensor"]).transpose(0,2,1,3).reshape(self.d*self.n,self.d*self.n)
        # Independently reorder the operator's final reciprocal translation blocks as one real dense matrix.
        phi={tuple(q["translation"]):arr(q["tensor_Ha_per_bohr2"]) for q in p["explicit_reciprocal_circulant_blocks"]}
        self.H=np.block([[phi[tuple((np.asarray(k)-j)%self.N)] for k in self.L] for j in self.L])
        self.dense=self.H/self.ws[:,None]/self.ws[None,:]
        ov=np.linalg.norm(self.raw-self.H,2)
        self.raw_operator_difference=float(ov)
        self.qs=[tuple(x["q_index"]) for x in p["blocks"]]
        self.block={tuple(x["q_index"]):arr(x["complex_dynamical_matrix_au"])[0]+1j*arr(x["complex_dynamical_matrix_au"])[1] for x in p["blocks"]}
        self.Z={};self.ls={};self.partner_delta=0.;self.eigen_residual=0.
        for q in self.qs:
            if q in self.Z:continue
            D=self.block[q];qn=T.neg(q,self.N)
            delta=mx(D.conj()-self.block[qn]);self.partner_delta=max(self.partner_delta,delta)
            ck(delta<3e-12,"E_PHASE","Actual opposite q block is not a conjugate partner")
            if qn==q:
                ck(mx(D.imag)<3e-12,"E_PHASE","Self-conjugate q restoring matrix is nonreal")
                l,z=np.linalg.eigh(D.real)
            else:l,z=np.linalg.eigh(D)
            z=fixed_phase(z)
            self.Z[q]=z;self.Z[qn]=z.conj()
            self.ls[q]=l;self.ls[qn]=l.copy()
            self.eigen_residual=max(self.eigen_residual,mx(D@z-z*l),mx(self.block[qn]@z.conj()-z.conj()*l))
        self.q_lookup={k:j for j,k in enumerate(self.qs)}
        self.DFT=[]
        for q in self.qs:
            if tuple(T.neg(q,self.N))==q:
                # Exact real characters on allowed even boundary residues; no floating sin(pi).
                ex=sum((self.Li[:,i] for i,n in enumerate(self.N) if n%2==0 and q[i]==-n//2),np.zeros(self.n,dtype=int))
                self.DFT.append((-1.)**ex/np.sqrt(self.n))
            else:self.DFT.append(np.exp(-2j*np.pi*(self.Li@(np.asarray(q)/self.N)))/np.sqrt(self.n))
        self.F=np.asarray(self.DFT,dtype=complex)
        ck(mx(self.F.conj().T@self.F-np.eye(self.n))<4e-13,"E_PHASE","Discrete transforms not unitary on actual translation labels")
        self.l=np.asarray([self.ls[q] for q in self.qs])
        self.pos=self.l>self.margin;self.neg=self.l< -self.margin;self.unr=~(self.pos|self.neg)
        l0,self.evec=np.linalg.eigh(self.dense)
        self.ld=l0;self.posd=l0>self.margin
        self.dense_spectrum_error=mx(np.sort(self.l.ravel())-l0)
        ck(self.dense_spectrum_error<5e-12 and self.pos.sum()==self.posd.sum(),
           "E_DENSE","Fourier union/stable degree count does not match full independent real eigensolver")
    def coefficients(self,z):
        X=self.F@z
        return np.vstack([self.Z[q].T.conj()@w for q,w in zip(self.qs,X)])
    def reconstruct(self,A):
        w=np.vstack([self.Z[q]@u for q,u in zip(self.qs,A)])
        z=self.F.T.conj()@w
        imag=mx(z.imag)
        ck(imag<=3e-11*max(1.,float(np.linalg.norm(z))),"E_PHASE","Re-synthesis is not physical real-valued")
        return z.real,imag
    def opposed(self,A):
        return max(mx(A[self.q_lookup[T.neg(q,self.N)]]-A[k].conj()) for k,q in enumerate(self.qs))
    def energies(self,C,V):
        rows={}
        for k,m in (("stable_positive",self.pos),("negative",self.neg),("numerically_unresolved",self.unr)):
            a=float(np.sum(np.abs(C[m])**2));b=float(np.sum(np.abs(V[m])**2));pot=float(.5*np.sum(self.l[m]*np.abs(C[m])**2))
            rows[k]=dict(real_dimension_counting_both_characters_once=int(m.sum()),mass_weighted_displacement_squared_au=a,
               mass_weighted_velocity_squared_au=b,kinetic_Ha=.5*b,signed_potential_Ha=pot,signed_total_Ha=.5*b+pot)
        return rows
    def physical_fields(self,u,v):
        au=u/self.w;vel=v/self.w
        return dict(displacement_angstrom=(au.reshape(self.n,self.a,3)*A0).tolist(),
                    velocity_angstrom_per_fs=(vel.reshape(self.n,self.a,3)*A0/ATIME_FS).tolist())
    def physical_diagnostics(self,u,v):
        M=(self.mp.reshape(self.a,3)[:,0])[None,:,None]
        uau=(u/self.w).reshape(self.n,self.a,3)
        vau=(v/self.w).reshape(self.n,self.a,3)
        mass=float(M.sum()*self.n)
        return dict(all_atomic_mass_electron_units=mass,center_of_mass_displacement_angstrom=(np.sum(M*uau,axis=(0,1))*A0/mass).tolist(),
          total_center_of_mass_momentum_atomic_units=np.sum(M*vau,axis=(0,1)).tolist(),
          uniform_mass_weighted_translation_for_diagnostics_only=True)
    def force(self,U,C):
        du,imag=self.reconstruct(self.l*C)
        physical=-self.w[None,:]*du
        direct=(-self.H@(U/self.w).ravel()).reshape(self.n,self.d)
        raw=(-self.raw@(U/self.w).ravel()).reshape(self.n,self.d)
        err=mx(physical-direct);errraw=mx(physical-raw)
        ub=np.linalg.norm(U/self.w)*self.raw_operator_difference
        ck(err<1e-9 and errraw<=ub+1e-9,"E_DENSE","Fourier restoring force disagrees with dense matched model")
        return dict(sign="force is negative gradient",Fourier_force_Ha_per_bohr=physical.reshape(self.n,self.a,3).tolist(),
             dense_matched_force_Ha_per_bohr=direct.reshape(self.n,self.a,3).tolist(),raw_input_force_Ha_per_bohr=raw.reshape(self.n,self.a,3).tolist(),
             Fourier_to_dense_projected_force_error_Ha_per_bohr=err,Fourier_to_raw_force_error_Ha_per_bohr=errraw,
             raw_force_difference_operator_bound_Ha_per_bohr=float(ub),Fourier_imaginary_remainder=imag)
    def report(self,U,V,nonzero):
        C=self.coefficients(U);P=self.coefficients(V)
        u,im1=self.reconstruct(C);v,im2=self.reconstruct(P)
        em=abs(np.linalg.norm(U)**2-np.linalg.norm(C)**2);vm=abs(np.linalg.norm(V)**2-np.linalg.norm(P)**2)
        ap=self.opposed(C);bp=self.opposed(P)
        n1=max(1.,np.linalg.norm(U)**2);n2=max(1.,np.linalg.norm(V)**2)
        ck(mx(u-U)<=1e-10 and mx(v-V)<=1e-10 and em<=3e-12*n1 and vm<=3e-12*n2 and
            max(ap,bp)<1e-10,"E_PHASE","real inverse, conjugate phases or Parseval reconstruction failed")
        qpart=self.energies(C,P)
        qk=.5*float(np.linalg.norm(P)**2);qv=.5*float(np.sum(self.l*np.abs(C)**2))
        rk=.5*float(np.linalg.norm(V)**2)
        rpot=.5*float(U.ravel()@self.dense@U.ravel())
        ck(abs(qk-rk)<1e-9 and abs(qv-rpot)<1e-9,"E_DENSE","full real energy disagrees with orthonormal q count; check double-counting")
        raw=.5*float((U/self.w).ravel()@self.raw@(U/self.w).ravel())
        blocks=[]
        for i,q in enumerate(self.qs):
            qn=T.neg(q,self.N)
            vals=self.l[i].tolist()
            states=["stable_positive" if p else "negative" if n else "numerically_unresolved" for p,n in zip(self.pos[i],self.neg[i])]
            Z=self.Z[q]
            blocks.append(dict(q_index=list(q),opposite_canonical_q_index=list(qn),q_fractional=(np.asarray(q)/self.N).tolist(),
                 self_inverse=q==qn,eigenvalues_au=vals,mode_labels=states,mode_eigenvectors_real=Z.real.tolist(),mode_eigenvectors_imag=Z.imag.tolist(),
                 coefficient_displacement=[C[i].real.tolist(),C[i].imag.tolist()],
                 coefficient_velocity=[P[i].real.tolist(),P[i].imag.tolist()]))
        report=dict(ok=True,result_scope="matched finite diagonal supercell only, no MD or real material stability",
            solver="unitary discrete wavevector diagonalization with explicit conjugate basis and independent full dense real comparison",
            tensor_sha256=self.sha_t,translations=self.L,atom_labels=self.labels,masses_amu=self.amt.tolist(),repeats=self.N.tolist(),
            exact_physical_branch_dimension=self.n*self.d,nonzero_real_local_atoms_count=nonzero,
            finite_numerical_sign_margin_au=self.margin,acoustic_diagnostics_no_ASR=self.acoustic,
            per_sign_class=qpart,complete_q_decomposition=blocks,initial_reconstructed_fields=self.physical_fields(u,v),
            center_of_mass_diagnostic_only=self.physical_diagnostics(U,V),force_action=self.force(U,C),
            numerical=dict(inverse_displacement_max_au=mx(u-U),inverse_velocity_max_au=mx(v-V),imaginary_restore_remainders=[im1,im2],
                 unitary_DFT_residual=mx(self.F.T.conj()@self.F-np.eye(self.n)),paired_coeff_residuals=[ap,bp],D_opposite_phase_residual=self.partner_delta,
                 eigensolver_residual=self.eigen_residual,independent_full_dense_spectrum_delta_au=self.dense_spectrum_error,
                 parseval_displacement_squared_residual_au=em,parseval_velocity_squared_residual_au=vm),
            energy=dict(q_sum_kinetic_Ha=qk,q_sum_signed_potential_Ha=qv,dense_real_kinetic_Ha=rk,dense_real_signed_potential_Ha=rpot,
                 raw_input_quadratic_energy_diagnostic_Ha=raw,projected_covariant_operator_total_Ha=rk+rpot,
                 reserve="raw numerical sign retained in energy; no acoustic reset, no implicit equipartition or conjugate double counting"))
        return report,C,P
def decomposition(t,ts,initial_s):
    M=Model(t,ts)
    u,v,nonzero=initial(initial_s,M.labels,M.L,ts)
    U=u.reshape(M.n,M.d)*(M.w/A0)
    V=v.reshape(M.n,M.d)*(M.w*ATIME_FS/A0)
    r,C,P=M.report(U,V,nonzero)
    return M,U,V,r,C,P
def propagation(M,U,V,rep,C,P,times,opt):
    ck(type(times) is list and 1<=len(times)<=64 and all(type(x) in (float,int) and math.isfinite(x) and 0<=x<=1000. for x in times)
       and all(x<y for x,y in zip(times,times[1:])),"E_TIME","Request strictly rising explicit times from 0 to 1000 fs (up to 64)")
    mask=~M.pos
    leakU=float(np.linalg.norm(C[mask]));leakV=float(np.linalg.norm(P[mask]))
    tolU=256*EPS*max(1.,float(np.linalg.norm(U)));tolV=256*EPS*max(1.,float(np.linalg.norm(V)))
    over=bool(leakU>tolU or leakV>tolV)
    q=rep["per_sign_class"]
    diag=dict(requires_explicit_stable_projection_for_this_state=over,displacement_leakage_norm_au=leakU,velocity_leakage_norm_au=leakV,
        numerical_roundoff_floor_displacement_au=tolU,numerical_roundoff_floor_velocity_au=tolV,
        negative=q["negative"],unresolved=q["numerically_unresolved"],
        note="Negative and numerically unresolved branches are not assigned harmonic oscillations. No ASR or constraints are assumed.")
    if over and not opt:
        raise Refusal("E_UNSTABLE_LEAKAGE","Initial state contains negative or unresolved mode content; request --project-stable explicitly to remove that content",diag)
    Cs=np.where(M.pos,C,0.);Ps=np.where(M.pos,P,0.)
    U0,_=M.reconstruct(Cs);V0,_=M.reconstruct(Ps)
    Ucut=U-U0;Vcut=V-V0
    E0=.5*float(np.sum(np.abs(Ps)**2)+np.sum(M.l*np.abs(Cs)**2))
    D=M.evec;ld=M.ld
    d0=D.T@U.ravel();dp=D.T@V.ravel()
    d0[~M.posd]=0.;dp[~M.posd]=0.
    mu=np.zeros_like(M.l);mu[M.pos]=np.sqrt(M.l[M.pos])
    dm=np.zeros_like(ld);dm[M.posd]=np.sqrt(ld[M.posd])
    base_u_error=mx(U0.ravel()-D@d0);base_v_error=mx(V0.ravel()-D@dp)
    ck(max(base_u_error,base_v_error)<2e-8,"E_DENSE","Independent dense stable projector does not match discrete q projector")
    all_times=[];max_energy=0.;max_u=0.;max_v=0.
    for t in times:
        au=t/ATIME_FS
        phase=mu*au;co=np.cos(phase);si=np.sin(phase);inv=np.zeros_like(mu)
        inv[M.pos]=si[M.pos]/mu[M.pos]
        c=co*Cs+inv*Ps;v=co*Ps-mu*si*Cs
        u,iu=M.reconstruct(c);p,iv=M.reconstruct(v)
        q=dm*au;dg=np.zeros_like(dm);dg[M.posd]=np.sin(q[M.posd])/dm[M.posd]
        u2=D@(np.cos(q)*d0+dg*dp);v2=D@(np.cos(q)*dp-dm*np.sin(q)*d0)
        du=mx(u.ravel()-u2);dv=mx(p.ravel()-v2)
        eq=.5*float(np.sum(np.abs(v)**2)+np.sum(M.l*np.abs(c)**2))
        er=.5*float(np.linalg.norm(p)**2+u.ravel()@M.dense@u.ravel())
        e=max(abs(eq-E0),abs(er-E0),abs(eq-er))
        ck(max(du,dv)<2e-8 and e<1e-8 and M.opposed(c)<1e-9 and M.opposed(v)<1e-9,
           "E_DENSE","Analytic stable q evolution failed independent dense, realness, or energy conservation")
        max_u=max(max_u,du);max_v=max(max_v,dv);max_energy=max(max_energy,e)
        all_times.append(dict(time_fs=float(t),**M.physical_fields(u,p),
            signed_harmonic_total_Ha=eq,independent_dense_real_energy_Ha=er,
            dense_mass_weighted_displacement_diff_au=du,dense_mass_weighted_velocity_diff_au=dv,
            reality_remainders_au=[iu,iv]))
    rep["propagation"]=dict(explicitly_projected_stable=bool(opt),strict_accepted_roundoff_only=not(opt or over),
        performed_real_analytic_oscillation_only_for_positive_resolved_modes=True,disallowed_content=diag,
        dropped_fields=M.physical_fields(Ucut,Vcut),propagated_initial_fields=M.physical_fields(U0,V0),
        dropped_COM_diagnostics=M.physical_diagnostics(Ucut,Vcut),projected_COM_diagnostics=M.physical_diagnostics(U0,V0),
        original_signed_total_Ha=rep["energy"]["projected_covariant_operator_total_Ha"],retained_initial_stable_energy_Ha=E0,
        removed_signed_total_energy_Ha=rep["energy"]["projected_covariant_operator_total_Ha"]-E0,
        independent_dense_initial_stable_projector_error_au=[base_u_error,base_v_error],
        max_independent_dense_displacement_error_au=max_u,max_independent_dense_velocity_error_au=max_v,
        max_energy_conservation_or_dense_energy_error_Ha=max_energy,
        frames=all_times,label="analytic stable-mode propagation of disclosed projected or numerically equivalent input; not MD, acoustic stabilization or a material stability statement")
    return rep
def run(t,ts,s,times=None,projection=False):
    M,U,V,r,C,P=decomposition(t,ts,s)
    if times is not None:return propagation(M,U,V,r,C,P,times,projection)
    ck(not projection,"E_USAGE","Stable projection is explicit only when propagation times are requested")
    return r
def main(argv=None):
    p=argparse.ArgumentParser(description="Decompose or optionally evolve real localized harmonic initial states on a full finite torus")
    p.add_argument("force_tensor");p.add_argument("initial");p.add_argument("--tensor-sha256",required=True);p.add_argument("--initial-sha256",required=True)
    p.add_argument("--time-fs",action="append",type=float)
    p.add_argument("--project-stable",action="store_true")
    a=p.parse_args(argv)
    try:
        t=load(a.force_tensor,a.tensor_sha256,12_000_000);s=load(a.initial,a.initial_sha256,2_000_000)
        ans=run(t,a.tensor_sha256,s,a.time_fs,a.project_stable)
        ans["initial_sha256"]=a.initial_sha256
        sys.stdout.buffer.write(json_bytes(ans));return 0
    except (ValueError,TypeError,KeyError,OSError,ArithmeticError,IndexError,np.linalg.LinAlgError,RecursionError) as e:
        out=dict(ok=False,error=dict(code=getattr(e,"code","E_INPUT"),reason=str(e)))
        if getattr(e,"diagnostic",None) is not None:out["leakage"]=e.diagnostic
        sys.stdout.buffer.write(json_bytes(out));return 2
if __name__=="__main__":sys.exit(main())
