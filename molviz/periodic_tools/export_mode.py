#!/usr/bin/env python3
"""Offline physical real standing/traveling display coordinates from finite-mode certificates."""
import argparse, hashlib,itertools,json,math,re,sys
from pathlib import Path
import numpy as np
SCHEMA="molviz.phonon-real-displacement-source/1"
OUT_SCHEMA="molviz.real-harmonic-displacement-export/1"
BOHR=.52917721092; AMU=1822.888486209
CM1_AU=219474.63136320; C_CM_S=29979245800.
HEX=re.compile("[a-f0-9]{64}\\Z")
class Refusal(ValueError):
    def __init__(self,code,reason):
        self.code=code;super().__init__(reason)
def ck(ok,code,why):
    if not ok:raise Refusal(code,why)
def arr(x):return np.asarray(x,dtype=float)
def mx(x):return float(np.max(np.abs(x)))
def enc(o):return (json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def num(x):return type(x) in (float,int) and math.isfinite(x)
def ints(x,d):return type(x) in (list,tuple) and len(x)==d and all(type(a) is int for a in x)
def nums(x,d):return type(x) in (list,tuple) and len(x)==d and all(num(a) for a in x)
def complexpair(x):return arr(x[0])+1j*arr(x[1])
def neg(q,N):return tuple(int((-i+n//2)%n-n//2) for i,n in zip(q,N))
def verify_q(q,N):return ints(q,3) and all(-(n//2)<=i<n-n//2 for i,n in zip(q,N))
def parse_native_or_caller(path,expected):
    p=Path(path)
    ck(type(expected) is str and HEX.fullmatch(expected),"E_SOURCE","Supply the verified source JSON SHA256")
    ck(p.stat().st_size<=1_200_000,"E_RESOURCE","Source exceeds bounded small export-loader size")
    b=p.read_bytes()
    ck(sha(b)==expected,"E_SOURCE","Source bytes do not match expected SHA256")
    def unique(q):
        v={}
        for k,h in q:
            ck(k not in v,"E_SOURCE","Duplicate source object key")
            v[k]=h
        return v
    return json.loads(b,object_pairs_hook=unique,
        parse_constant=lambda u:(_ for _ in ()).throw(Refusal("E_SOURCE","Nonfinite source number")))
def prepare(s):
    ck(type(s) is dict and set(s)=={"schema","source_name","primitive_lattice_rows_angstrom","supercell_lattice_rows_angstrom",
         "repeats","translations","primitive_atoms","source_provenance","restoring_force_scope","q_blocks"}
       and s["schema"]==SCHEMA,"E_SOURCE","Expected a complete supported mode-export source")
    r=s["repeats"];tr=s["translations"]
    ck(ints(r,3) and all(1<=n<=8 for n in r) and math.prod(r)<=16,"E_SOURCE",
       "Require a bounded diagonal commensurate repeat")
    R=tuple(r)
    cand=set(itertools.product(*(range(i) for i in R)))
    ck(type(tr) is list and len(tr)==len(cand) and all(ints(v,3) for v in tr) and {tuple(v) for v in tr}==cand,
       "E_ALIAS","Missing or repeated translation residue, possibly an alias")
    A=arr(s["primitive_lattice_rows_angstrom"]);B=arr(s["supercell_lattice_rows_angstrom"])
    ck(A.shape==B.shape==(3,3) and np.isfinite(A).all() and np.isfinite(B).all() and np.linalg.det(A)>1e-6
       and np.linalg.cond(A)<100. and mx(B-np.asarray(R)[:,None]*A)<1e-10,
       "E_SOURCE","Primitive and supercell frame do not match the declared diagonal repeat")
    ats=s["primitive_atoms"];meta=s["source_provenance"]
    ck(type(ats) is list and 1<=len(ats)<=8 and all(type(a) is dict and set(a)=={"symbol","label","fractional","mass_amu"} and
       isinstance(a["symbol"],str) and re.fullmatch("[A-Z][a-z]?",a["symbol"]) and isinstance(a["label"],str) and a["label"] and
       len(a["label"])<=64 and nums(a["fractional"],3) and all(0<=u<1 for u in a["fractional"]) and
       num(a["mass_amu"]) and .1<=a["mass_amu"]<=500 for a in ats) and len({a["label"] for a in ats})==len(ats),
       "E_SOURCE","Malformed actual atom labels, ordered fractions or masses")
    ck(type(meta) is dict and set(meta)=={"exact_native_archive_sha256","selected_member_hashes"} and
       type(meta["exact_native_archive_sha256"]) is str and HEX.fullmatch(meta["exact_native_archive_sha256"]) and
       type(meta["selected_member_hashes"]) is dict and 1<=len(meta["selected_member_hashes"])<=64 and
       all(type(v) is str and HEX.fullmatch(v) for v in meta["selected_member_hashes"].values()),
       "E_SOURCE","Need exact source-member provenance; a generic caller's source is a declaration, not experimental certification")
    nA=len(ats);d=3*nA;n=len(cand)
    base=np.vstack([(arr([a["fractional"] for a in ats])+l)@A for l in tr])
    masses=arr([a["mass_amu"] for a in ats]);m_primitive=np.repeat(masses,3);m_full=np.tile(m_primitive,n)
    ck(np.isfinite(base).all() and len(base)<=128,"E_RESOURCE","Export atom count exceeded")
    groups=s["q_blocks"];info={}
    ck(type(groups) is list and 1<=len(groups)<=n,"E_SOURCE","Need numerically validated actual q eigenpairs")
    for b in groups:
        ck(type(b) is dict and set(b)=={"index","margin_au","phase_conjugate_index","Hmw","eigenvalues_au","statuses",
                                       "vectors_real","vectors_imag"} and verify_q(b["index"],R),"E_SOURCE","Expected canonical q index and eigenbasis")
        q=tuple(b["index"]); oq=neg(q,R)
        ck(q not in info and tuple(b["phase_conjugate_index"])==oq,"E_ALIAS","Duplicate/incorrect canonical conjugate q")
        vl=arr(b["eigenvalues_au"]);Z=(arr(b["vectors_real"])+1j*arr(b["vectors_imag"])).T
        D=complexpair(b["Hmw"])
        tol=b["margin_au"]
        ck(vl.shape==(d,) and Z.shape==D.shape==(d,d) and np.isfinite(Z).all() and np.isfinite(D).all()
           and np.isfinite(vl).all() and np.all(np.diff(vl)>=0) and num(tol) and 1e-12<=tol<=1e-4,
           "E_EIGEN","Invalid eigenbasis/order/force matrix/numeric sign margin")
        expected=["unresolved" if abs(w)<=tol else "negative" if w<0 else "positive" for w in vl]
        ck(expected==b["statuses"] and mx(D-D.T.conj())<2e-11 and mx(D@Z-Z*vl)<2e-11 and mx(Z.T.conj()@Z-np.eye(d))<3e-10,
           "E_EIGEN","Mode signs, Hermiticity, eigensystem residual or orthonormality does not match supplied reference")
        if q==oq:ck(mx(D.imag)<2e-11,"E_PHASE","Self-inverse q has nonreal restoring matrix")
        info[q]=(vl,Z,D,tol,expected)
    for q,(vl,Z,D,t,st) in info.items():
        other=neg(q,R)
        ck(other in info,"E_PHASE","Need the verified canonical q/−q partner (self entries only once)")
        v2,U,O,t2,s2=info[other]
        ck(mx(vl-v2)<2e-11 and mx(D.conj()-O)<2e-11 and t==t2 and st==s2,
           "E_PHASE","Conjugate signed spectrum, matrix or tolerance did not match")
    return R,tr,ats,A,B,base,nA,d,n,m_primitive,m_full,info
def get_cluster(l,i,margin):
    a=i;b=i+1
    while a>0 and abs(l[a]-l[a-1])<=margin:a-=1
    while b<len(l) and abs(l[b]-l[b-1])<=margin:b+=1
    return list(range(a,b))
def select(l,Z,i,m,axis,self_inverse):
    cl=get_cluster(l,i,m); d=len(l)
    if len(cl)>1:
        ck(type(axis) is int and 1<=axis<=d,"E_DEGENERATE","Clustered eigenvalues require a 1-based primitive atom/Cartesian axis selector")
        Qb=Z[:,cl];a=Qb.conj().T[:,axis-1]
        coeff=np.linalg.norm(a)
        ck(coeff>1e-8,"E_DEGENERATE","Selected primitive axis has no measurable projection into the clustered subspace")
        a=a/coeff
        z=Qb@a;y=Qb@(l[cl]*a)
    else:
        ck(axis is None,"E_SELECTOR","Axis selector applies only to a grouped subspace, not a unique mode")
        z=Z[:,i].copy();y=l[i]*z
    av=np.abs(z);k=int(np.flatnonzero(av>=max(av)*(1-1e-10))[0])
    p=z[k];fix=np.conj(p)/abs(p);z=z*fix;y=y*fix
    if self_inverse:
        ck(max(mx(z.imag),mx(y.imag))<2e-9,"E_PHASE","Chosen self-inverse mode/subspace cannot be represented as one real vector")
        z=z.real+0j;y=y.real+0j
    return z,y,cl,k+1
def tripled_basis(tr,axis,d):
    phase=np.asarray(tr)[:,axis]*2*np.pi/3
    I=np.eye(d); C=np.vstack([math.sqrt(2/3)*v*I for v in np.cos(phase)])
    S=np.vstack([math.sqrt(2/3)*v*I for v in np.sin(phase)])
    N=np.vstack([I/math.sqrt(3)]*3)
    a={tuple(r):i for i,r in enumerate(tr)}
    P=np.concatenate([np.arange(d)+d*a[tuple((i-1)%3 if m==axis else i for m,i in enumerate(r))] for r in tr])
    return C,S,N,P
def force_action(scope,data,q,pairs,expected_pairs):
    R,tr,ats,A,B,base,nA,d,n,mp,mf,info=data
    z=scope["kind"]
    limit=2e-4
    if z=="full-measured-sectors-assembled-certified-raw-H":
        H=arr(scope["matrix_Ha_bohr2"])
        ck(H.shape==(n*d,n*d) and np.isfinite(H).all() and mx(H-H.T)<2e-4,
           "E_FORCE","Missing or nonreciprocal full raw force matrix")
        residual=[mx(H@v-y) for v,y in zip(pairs,expected_pairs)]
        ck(max(residual)<=limit,"E_FORCE","Full raw restoring-force action inconsistent with exported mode")
        return dict(scope=z,measured_full_raw_matrix_available=True,
               raw_force_action_error_per_amu_normalized_displacement_Ha_bohr2=residual,note=scope["note"])
    ck(z=="measured-cosine-three-sine-columns-only","E_FORCE","Unsupported restoring-evidence provenance")
    ax=scope["signed_axis"]
    ck(type(ax) is int and 0<=ax<3 and R[ax]==3 and math.prod(R)==3 and q[ax] in (1,-1) and
       all(q[i]==0 for i in range(3) if i!=ax) and scope["source_positive_q_index"]==[1 if i==ax else 0 for i in range(3)],
       "E_FORCE","No actual matched partial restoring evidence at requested q")
    F=arr(scope["measured_cosine_columns_Ha_bohr2"]);Fs_actual=arr(scope["measured_sine_columns_Ha_bohr2"])
    idx=scope["sine_indices"]
    ck(F.shape==(3*d,d) and Fs_actual.shape==(3*d,3) and np.isfinite(F).all() and np.isfinite(Fs_actual).all()
       and ints(idx,3) and len(set(idx))==3 and min(idx)>=0 and max(idx)<d,
       "E_FORCE","Malformed authenticated cosine/signed-sine scope")
    C,S,N,P=tripled_basis(tr,ax,d)
    th=2*np.pi/3
    FS=(F[P,:]-np.cos(th)*F)/np.sin(th)
    sine=mx(FS[:,idx]-Fs_actual)
    U=C.T@F;V=S.T@F;U=(U+U.T)/2;V=(V-V.T)/2
    ck(sine<4e-4 and mx(N.T@F)<2e-4,"E_FORCE","Available independently measured sine directions failed cyclic covariance")
    e=[];c0=[];e2=[]
    for x,y in zip(pairs,expected_pairs):
        a=C.T@x;b=S.T@x
        ck(mx(N.T@x)<2e-11,"E_FORCE","Displacement escaped the actual measured q phase pair")
        raw=F@a+FS@b
        e.append(mx(raw-y));c0.append(mx(F@a-(C@U+S@V)@a))
        e2.append(mx((C@(U@a-V@b)+S@(V@a+U@b))-y))
    ck(max(e+c0+e2)<=limit,"E_FORCE","Projected mode action exceeds verified restoring consistency limit")
    return dict(scope=z,measured_full_raw_matrix_available=False,independent_measured_sine_column_indices=idx,
       independent_signed_sine_cyclic_error_Ha_bohr2=sine,
       actual_cosine_part_vs_reciprocal_pair_Ha_bohr2=c0,
       measured_cosine_and_covariant_sine_action_error_Ha_bohr2=e,
       restricted_phase_pair_reciprocal_error_Ha_bohr2=e2,note=scope["note"])
def xyz(fr,B,syms,times,status,q,plain=False):
    out=[];mat=" ".join(f"{x:.12g}" for x in B.ravel())
    qtxt=" ".join(map(str,q))
    for i,(xyz,t) in enumerate(zip(fr,times)):
        out.append(str(len(syms)))
        time="" if t is None else f" time_fs={t:.12g}"
        if plain:out.append(f"{status}; q_index=[{qtxt}]; frame={i}; Cartesian angstrom")
        else:out.append(f'Lattice="{mat}" Properties=species:S:1:pos:R:3 pbc="T T T" status="{status}" q_index="{qtxt}" frame={i}'+time)
        out.extend(f"{a} {x:.10f} {y:.10f} {z:.10f}" for a,(x,y,z) in zip(syms,xyz))
    return ("\n".join(out)+"\n").encode()
def render(src,q,mode,kind,amplitude,frames=None,phase_degrees=0.,axis=None,input_sha256=None):
    data=prepare(src);R,tr,ats,A,B,base,nA,d,n,mp,mf,info=data
    ck(verify_q(q,R),"E_ALIAS","q must be an available canonical integer character, not an unfolded real wavevector")
    q=tuple(q)
    ck(q in info,"E_UNMEASURED","This q block is absent in the supported actual source")
    ck(type(mode) is int and 1<=mode<=d,"E_SELECTOR","Mode index is 1-based in the source eigenvalue order")
    ck(kind in ("static","standing","travel"),"E_USAGE","Choose static, standing, or travel")
    ck(num(amplitude) and 1e-4<=amplitude<=.2,"E_AMPLITUDE","Maximum absolute per-atom displacement must be in [0.0001,0.2] angstrom")
    ck(num(phase_degrees) and -360<=phase_degrees<=360,"E_PHASE","Spatial phase must lie between -360 and 360 degrees")
    inv=(neg(q,R)==q)
    ck(not inv or phase_degrees==0.,"E_PHASE","Self-inverse q has only one real spatial quadrature; nonzero spatial phase is not accepted")
    vl,Z,D,m,sg=info[q];i=mode-1
    z,y,group,anchor=select(vl,Z,i,m,axis,inv)
    if kind!="static":
        ck(sg[i]=="positive","E_NOT_OSCILLATORY","Imaginary or numerically unresolved mode supports only a tagged static displacement")
        ck(len(group)==1,"E_DEGENERATE","Clustered or unresolved splitting supports only a static selected-subspace diagnostic")
        ck(kind!="travel" or not inv,"E_PHASE","A self-inverse character has no distinct traveling wave")
        nframes=24 if frames is None else frames
        ck(type(nframes) is int and 8<=nframes<=240,"E_TIME","Choose 8 to 240 distinct phases (terminal duplicate frame added)")
    else:
        ck(frames is None,"E_TIME","Static output has a single frame and no time-phase count")
        nframes=1
    # Under conjugate reconstruction the spatial phase changes sign to represent the same real displacement.
    other=neg(q,R);vl2,Z2,D2,m2,sg2=info[other]
    zz,yy,gr,an=select(vl2,Z2,i,m2,axis,inv)
    ck(gr==group and an==anchor and mx(zz-z.conj())<5e-7 and mx(yy-y.conj())<5e-11,
       "E_PHASE","Deterministic canonical real mode or selected subspace is not reproduced by q/−q")
    frac=np.asarray(q,dtype=float)/np.asarray(R)
    theta=np.array(tr)@frac
    c=np.exp(2j*np.pi*theta)*np.exp(1j*math.radians(phase_degrees))
    # n copies and real phase-pair degeneracy, with mass measured in amu for the display vector.
    norm=(1. if inv else math.sqrt(2.))/math.sqrt(n)
    cat=(c[:,None]*(z/np.sqrt(mp))).ravel()*norm
    eig=(c[:,None]*(y/np.sqrt(mp))).ravel()*norm
    self_rx=cat.real.copy();pair=[self_rx] if inv else [self_rx,cat.imag.copy()]
    expect=[eig.real.copy()] if inv else [eig.real.copy(),eig.imag.copy()]
    expect=[x*mf*AMU for x in expect]
    ortho=np.stack(pair)@(mf[:,None]*np.stack(pair).T)
    ck(mx(ortho-np.eye(len(pair)))<2e-9,"E_MASS","Actual real quadratures not mass-orthonormal")
    periodic=mx(np.exp(2j*np.pi*(frac*np.asarray(R)))-1)
    ck(periodic<4e-14,"E_ALIAS","Real displacement does not close on the declared supercell")
    checkf=force_action(src["restoring_force_scope"],data,q,pair,expect)
    pp=[x.reshape(n*nA,3) for x in pair];M1=pp[0]
    if kind=="travel":
        M2=pp[1]
        envelope=float(max(np.linalg.svd(np.column_stack((a,b)),compute_uv=False)[0] for a,b in zip(M1,M2)))
    else: envelope=float(np.linalg.norm(M1,axis=1).max())
    ck(math.isfinite(envelope) and envelope>1e-8,"E_AMPLITUDE","Real phase displacement has no valid amplitude envelope")
    factor=amplitude/envelope
    status="stable_harmonic_display"
    if kind=="static":
        status="imaginary_static_only" if sg[i]=="negative" else "unresolved_static_only" if sg[i]=="unresolved" else "positive_static"
        if len(group)>1:status="selected_cluster_"+status
        f=np.asarray([factor*M1]);times=[None];cm=None;period=None;closure=None
    else:
        cm=float(CM1_AU*math.sqrt(vl[i]));period=1e15/(C_CM_S*cm)
        phases=np.arange(nframes)*(2*np.pi/nframes)
        f=factor*np.stack([np.cos(t)*M1+(np.sin(t)*M2 if kind=="travel" else 0.) for t in phases])
        f=np.concatenate((f,f[:1].copy()),axis=0)
        times=(np.arange(nframes+1)*period/nframes).tolist()
        times[-1]=period;closure=mx(f[-1]-f[0]);ck(closure==0.,"E_TIME","Terminal frame failed exact harmonic return")
    actual=float(np.linalg.norm(f,axis=2).max())
    ck(actual<=amplitude+2e-12,"E_AMPLITUDE","Instantaneous per-atom displacement exceeds the declared envelope")
    X=f+base[None,:,:]
    syms=[a["symbol"] for a in ats]*n
    doc=dict(schema=OUT_SCHEMA,status=status,source_name=src["source_name"],provenance=src["source_provenance"],source_sha256=input_sha256,
        original_mode_index_1based=mode,grouped_mode_indices_1based=[j+1 for j in group],grouped_eigenvalues_au=vl[group].tolist(),
        grouped_numerical_signs=[sg[j] for j in group],cluster_eigenvalue_threshold_au=m,
        unique_frequency_claim=(kind!="static" and len(group)==1),explicit_selector_axis_1based=axis,
        canonical_phase_anchor_axis_1based=anchor,basis="fixed ordered primitive atom Cartesian xyz; input masses in amu",
        display_kind=kind,q_index=list(q),conjugate_q_index=list(other),q_fractional=frac.tolist(),
        canonical_spatial_phase_degrees=phase_degrees,self_conjugate=inv,
        spatial_phase_convention="exp(+2pi i n dot q), Real(characters z exp(+i spatial_phase) exp(-i temporal_angle)); partner initial static display requires opposite spatial phase",
        phase_partner_rule="Standing equal at reversed spatial phase. Travel of −q equals q at reversed time when spatial phase also negated.",
        supercell_closure_complex_phase_residual=periodic,mass_orthogonality_residual=mx(ortho-np.eye(len(pair))),
        phase_conjugate_primitive_vector_residual=mx(zz-z.conj()),periodic_cell_A=B.tolist(),
        translations=tr,primitive_atom_labels=[a["label"] for a in ats],primitive_mass_amu=[a["mass_amu"] for a in ats],
        real_cosine_cartesian_vector_normalized=M1.tolist(),real_sine_cartesian_vector_normalized=None if inv else pp[1].tolist(),
        phase_pair_restoring_checks=checkf,
        amplitude_envelope_A=amplitude,actual_frame_max_atomic_displacement_A=actual,display_scale_A_sqrt_amu=factor,
        display_frequency_cm_inverse=cm,analytic_display_period_fs=period,frame_times_fs=times,terminal_repeats_initial_exactly=(closure==0 if closure is not None else None),
        warning="Analytic visualization coordinates around one finite model reference only; no MD integration, no explicit dynamics for imaginary/clustered states, and no GUI/import compatibility claim.")
    return doc,xyz(X,B,syms,times,status,q),xyz(X[:1],B,syms,[times[0]],status,q,True)
def publish(out,r,ext,b):
    p=Path(out)
    ck(not p.exists() and not p.is_symlink(),"E_OUTPUT","Use a fresh output directory; no existing path may be changed")
    p.mkdir(mode=0o700,parents=False,exist_ok=False)
    # Public use never stages outside the newly claimed directory.
    for n,v in (("coordinates.extxyz",ext),("snapshot.xyz",b),("displacement.json",enc(r))):
        with (p/n).open("xb") as f:f.write(v)
def main(argv=None):
    p=argparse.ArgumentParser(description="Source-certified real phonon visualization coordinates")
    p.add_argument("source");p.add_argument("output_directory");p.add_argument("--sha256",required=True)
    p.add_argument("--q",nargs=3,type=int,required=True,metavar=("J0","J1","J2"))
    p.add_argument("--mode",type=int,required=True)
    p.add_argument("--kind",required=True,choices=("static","standing","travel"))
    p.add_argument("--amplitude",type=float,default=.05);p.add_argument("--frames",type=int)
    p.add_argument("--phase-deg",type=float,default=0.);p.add_argument("--axis",type=int)
    a=p.parse_args(argv)
    try:
        s=parse_native_or_caller(a.source,a.sha256)
        meta,x,y=render(s,a.q,a.mode,a.kind,a.amplitude,a.frames,a.phase_deg,a.axis,a.sha256)
        publish(a.output_directory,meta,x,y)
    except (OSError,TypeError,ValueError,KeyError,IndexError,ArithmeticError,np.linalg.LinAlgError) as e:
        print(json.dumps(dict(ok=False,error=dict(code=getattr(e,"code","E_INPUT"),reason=str(e)))))
        return 2
    print(json.dumps(dict(ok=True,status=meta["status"],coordinates="coordinates.extxyz",snapshot="snapshot.xyz",metadata="displacement.json")))
    return 0
if __name__=="__main__":sys.exit(main())
