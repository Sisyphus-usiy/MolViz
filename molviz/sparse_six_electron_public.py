"""Installed fixed-geometry sparse RHF/CCSD/EOM and amplitude-adjoint interface."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,os,subprocess,sys
import numpy as np
from . import eom_cartesian as old
from .cartesian_sp_integrals import SPGaussian,NAMES,SPError
from .sparse_four_electron_cc import SparseCCError as Error,need,sparse_absmax,supabs
from .sparse_six_electron_cc import ClosedShellGraph,exp_action,solve

INPUT='molviz.sparse-six-electron-ccsd-eom/1'
RESULT='molviz.sparse-six-electron-ccsd-eom-result/1'
KEYS={'schema','method','basis','charge','multiplicity','atoms','singlet_rank','fixed_mo_one_body_probe'}
Z={'H':1,'He':2}

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode finite sparse CCSD request') from None
    need(sys.platform.startswith('linux') and type(t) is dict and set(t)==KEYS and t['schema']==INPUT and
         t['method']==old.METHOD and t['basis']=='STO-3G' and type(t['charge']) is int and
         type(t['multiplicity']) is int and t['multiplicity']==1 and type(t['singlet_rank']) is int,
         'Linux fixed-geometry all-electron closed-shell EOM-EE-CCSD/STO-3G request required')
    a=t['atoms']
    need(type(a) is list and len(a)==6,'Supply exactly six H/He Cartesian nuclei')
    o=[]
    for u in a:
        need(type(u) is dict and set(u)=={'symbol','xyz_bohr'} and type(u['symbol']) is str and u['symbol'] in Z
             and old._list(u['xyz_bohr'],3) and max(abs(v) for v in u['xyz_bohr'])<50.,'Supported H/He nuclei require three explicit coordinates in Bohr')
        o.append(dict(symbol=u['symbol'],xyz_bohr=list(map(float,u['xyz_bohr']))))
    n=len(o)
    need(sum(Z[u['symbol']] for u in o)-t['charge']==6 and n==6,
         'Six total electrons and six real Cartesian s-only H/He STO-3G orbitals; no frozen core')
    X=np.array([u['xyz_bohr'] for u in o])
    need(min(np.linalg.norm(X[i]-X[j]) for i in range(len(X)) for j in range(i))>.75,'Nuclear centers are too close')
    p=3*(n-3)
    need(1<=t['singlet_rank']<=p+p*(p+1)//2,'Requested ordinal outside declared singlet SD EOM space')
    P=t['fixed_mo_one_body_probe']
    if P is not None:
        need(type(P) is list and len(P)==n and all(old._list(row,n) and max(abs(x) for x in row)<=2. for row in P),
             'Optional fixed MO one-body probe must be a bounded square matrix matching the actual AO dimension')
        B=np.array(P,dtype=float)
        need(supabs(B-B.T)<1.e-13,'Optional fixed MO one-body probe must be real symmetric')
        P=B.tolist()
    return dict(t,atoms=o,fixed_mo_one_body_probe=P)

class SixS(SPGaussian):
    """Fixed six-site s-only adapter; earlier generic 2–4 site API is unchanged."""
    def __init__(self,Z,ao):
        self.Z=np.asarray(Z,dtype=float);self.ao=tuple(ao)
        if self.Z.shape!=(6,) or not np.isin(self.Z,(1.,2.)).all() or len(self.ao)!=6:
            raise SPError('E_USAGE','Exact six-site all-electron H/He STO-3G s adapter required')
        for i,q in enumerate(self.ao):
            if (q.site!=i or q.ang!=(0,0,0) or q.exp.shape!=(3,) or q.coef.shape!=(3,) or
                not np.isfinite(q.exp).all() or not np.isfinite(q.coef).all() or
                min(q.exp)<.008 or max(q.exp)>200. or max(abs(q.coef))>150.):
                raise SPError('E_USAGE','Expected one certified real contracted STO-3G s shell per site')

def calculate(t):
    import pyscf
    from pyscf import gto,scf,ao2mo
    need(pyscf.__version__==old.PYSCF_VERSION,'Pinned PySCF 2.15.1 basis/RHF backend is required','E_ENGINE_MISSING')
    L=[(u['symbol'],u['xyz_bohr']) for u in t['atoms']]
    m=gto.M(atom=L,cart=True,unit='Bohr',basis='STO-3G',charge=t['charge'],spin=0,symmetry=False,max_memory=256,verbose=0)
    need(m.nelectron==6 and m.nao_nr()==6,'Native six-electron/six-AO count did not match fixed scope')
    n=m.nao_nr()
    SP=SixS.from_mol(m)
    values=SP.evaluate(m.atom_coords())
    S,K,V,E=[values[key][0] for key in NAMES]
    f=scf.RHF(m);f.conv_tol=2.e-13;f.conv_tol_grad=1.e-8;f.max_cycle=150;f.diis_space=6
    f.get_ovlp=lambda *args:S.copy()
    f.get_hcore=lambda *args:K+V
    f._eri=ao2mo.restore(8,E,n)
    f.kernel()
    need(f.converged and m.nao_nr()==n and min(np.linalg.eigvalsh(S))>1.e-7 and f.mo_energy[3]-f.mo_energy[2]>.015,
         'Point RHF failed convergence, AO rank, or occupied–virtual gap guard','E_NOCONV')
    _,_,si,se=f.stability(internal=True,external=True,return_status=True)
    need(si and se,'Actual point RHF fails stock internal/external stability on native integrals','E_NOCONV')
    C=f.mo_coeff
    rhf_err=supabs(f.get_grad(C,f.mo_occ))
    need(rhf_err<2.e-7,'Native RHF orbital stationarity failed final residual check','E_NOCONV')
    h=C.T@(K+V)@C
    g=np.einsum('pqrs,pa,qb,rc,sd->abcd',E,C,C,C,C,optimize=True)
    G=ClosedShellGraph(n,3);H=G.hamiltonian(h,g)
    D,num=solve(G,H)
    J=D.jac()
    sigma=float(np.linalg.svd(J,compute_uv=False)[-1])
    need(sigma>1.e-3,'Local true CCSD amplitude derivative is ill conditioned','E_NOCONV')
    M,w,l,r,den,q=D.pair(t['singlet_rank']-1)
    adj,part=D.eom_adjoint(l,r,den)
    SRH=sparse_absmax(H@G.S2-G.S2@H);SRT=sparse_absmax(D.T@G.S2-G.S2@D.T)
    v=np.sin(np.arange(G.size)+.32);u=np.cos(np.arange(G.size)*.7);u/=np.linalg.norm(u);v/=np.linalg.norm(v)
    signed_jvp=supabs(D.jvp(v)-J@v);signed_vjp=supabs(D.vjp(u)-J.T@u)
    curvature=supabs(D.residual_bilinear(v,u)-D.residual_bilinear(u,v))
    ad=supabs(D.vjp(adj)-part)
    cc_eom=supabs(J-M)
    need(max(SRH,SRT,signed_jvp,signed_vjp,curvature,ad,cc_eom)<2.e-8,
         'Sparse spin-sector or exact residual/adjoint consistency failed','E_NOCONV')
    need(supabs(G.S2@G.lift(r))<2.e-9 and abs(den)>=.12,'Target EOM vector not well conditioned within the declared singlet channel','E_NOCONV')
    dressed=exp_action(D.T,G.lift(r),1.,G.degree)
    dressed_spin=supabs(G.S2@dressed)/float(np.linalg.norm(dressed))
    need(dressed_spin<2.e-9,'Dressed EOM excitation lost the physical singlet sector','E_NOCONV')
    rank_residual={str(k):supabs(D.ref[G.rank==k]) for k in range(3,G.degree+1)}
    opmem=lambda p:p.data.nbytes+p.indices.nbytes+p.indptr.nbytes
    out=dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),native_AO_integrals=True,
        RHF_stationary_point_stock_stability_pass=True,six_electron_true_truncated_CCSD=True,
        electron_count=6,closed_shell_pairs=3,maximum_excitation_rank=G.degree,exp_polynomial_degree=G.degree,
        peak_residual_by_omitted_rank_hartree=rank_residual,dressed_EOM_singlet_spin_residual=dressed_spin,
        native_rhf_final_orbital_gradient_max=rhf_err,amplitude_J_smallest_singular_value=sigma,spatial_cartesian_AOs=n,determinant_dimension_ms0=G.nd,spin_singlet_SD_dimension=G.size,
        raw_ms0_sd_dimension=len(G.sd),sparse_H_structural_entries=H.nnz,sparse_T_structural_entries=D.T.nnz,
        static_sparse_graph_numpy_bytes=G.store_bytes(),actual_H_and_T_CSR_bytes=opmem(H)+opmem(D.T),
        hypothetical_prior_dense_H_linear_map_bytes=G.nd**2*(n*n+n**4)*8,
        public_dense_amplitude_J_shape=list(J.shape),maximum_streamed_columns=6,ccsd_iterations_noninitial=num,
        cc_amplitude_residual_infinity=supabs(D.residual),omitted_high_excitation_residual_infinity=supabs(D.ref[G.rank>2]),
        orbital_gap_hartree=float(f.mo_energy[3]-f.mo_energy[2]),
        rhf_total_hartree=float(f.e_tot),ccsd_total_hartree=D.energy+m.energy_nuc(),
        singlet_root_hartree=w,excited_total_hartree=D.energy+m.energy_nuc()+w,nearest_other_singlet_root_gap_hartree=q,
        normalized_eom_left_right_overlap=float(abs(den)),rhf_mo_frame_coefficients=C.tolist(),
        spin_violation_H_commutator=SRH,spin_violation_T_commutator=SRT,spin_violation_right_root=supabs(G.S2@G.lift(r)),
        direct_stream_residual_JVP_vs_matrix_error=signed_jvp,direct_stream_residual_VJP_vs_matrix_error=signed_vjp,
        fixed_integral_residual_curvature_reversal_error=curvature,amplitude_transpose_residual_error=ad,ccsdeom_at_root_jacobian_error=cc_eom,
        amplitudes_singlet_SD=D.t.tolist(),eom_left=l.tolist(),eom_right=r.tolist(),amplitude_adjoint=adj.tolist(),
        dense_small_residual_J=J.tolist(),dense_small_projected_EOM_J=M.tolist(),
        limits='One fixed nuclear geometry, six H/He STO-3G s AOs, six electrons. Optional derivative is local with frozen admitted RHF MOs and fixed ERIs, scalar one-body probe only; neighboring samples are not a whole-interval certificate. No relaxed field response, nuclear force, dynamics, general basis, observation or optimizer.')
    if t['fixed_mo_one_body_probe'] is not None:
        P=np.array(t['fixed_mo_one_body_probe'])
        H1=G.hamiltonian(P,np.zeros_like(g))
        a=D.fixed_orbital_derivative(H1,l,r,den,adj)
        slopes=[]
        for step in (.0015,.00075):
            e=[]
            for s in (-1.,1.):
                X,i=solve(G,H+s*step*H1,D.t)
                _,z,l1,r1,den1,q1=X.pair(t['singlet_rank']-1)
                need(abs(r1@r)>.85 and abs(l1@l)>.85,'Fixed-orbital probe loses local EOM root identity','E_NOCONV')
                e.append(X.energy+z)
            slopes.append(float((e[1]-e[0])/(2*step)))
        err=float(abs((4*slopes[1]-slopes[0])/3-a))
        need(err<8.e-7,'Fixed-frame amplitude-response derivative failed the signed resolved probe','E_NOCONV')
        out['fixed_mo_probe']=dict(analytic_excited_total_derivative_hartree_per_strength=a,signed_checked_steps=[.0015,.00075],
            two_signed_difference_values_hartree=slopes,signed_reference_disagreement=err,
            no_reoptimization_of_RHF_mos_and_no_nuclear_motion=True)
    return out

def verify(t,r):
    need(type(r) is dict and r.get('ok') is True and r.get('schema')==RESULT and r.get('request')==t
         and r.get('request_sha256')==old._digest(t),'Sparse six-electron worker record does not bind to the task','E_COMPUTE')
    n=r['spatial_cartesian_AOs'];m=r['spin_singlet_SD_dimension']
    need(n==6 and len(t['atoms'])==6 and m==54 and r['determinant_dimension_ms0']==400 and r['raw_ms0_sd_dimension']==117
         and r['electron_count']==6 and r['closed_shell_pairs']==3 and r['maximum_excitation_rank']==r['exp_polynomial_degree']==6
         and r['six_electron_true_truncated_CCSD'] is True and r['native_AO_integrals'] is True
         and r['dressed_EOM_singlet_spin_residual']<2.e-9 and r['native_rhf_final_orbital_gradient_max']<2.e-7
         and r['amplitude_J_smallest_singular_value']>1.e-3 and r['public_dense_amplitude_J_shape']==[m,m] and r['maximum_streamed_columns']==6
         and r['nearest_other_singlet_root_gap_hartree']>.0005 and r['normalized_eom_left_right_overlap']>.12
         and r['cc_amplitude_residual_infinity']<3.e-12 and r['orbital_gap_hartree']>.015 and r['RHF_stationary_point_stock_stability_pass'] is True,
         'Invalid sparse dimension, original stationary point, or EOM receipt','E_COMPUTE')
    need(all(old._list(r[x],m) for x in ('amplitudes_singlet_SD','eom_left','eom_right','amplitude_adjoint')),
         'Incomplete signed sparse amplitude/left-right vectors','E_COMPUTE')
    J,M=[np.array(r[x]) for x in ('dense_small_residual_J','dense_small_projected_EOM_J')]
    l,v=[np.array(r[x]) for x in ('eom_left','eom_right')]
    w=r['singlet_root_hartree']
    need(J.shape==M.shape==(m,m) and np.isfinite(J).all() and np.isfinite(M).all() and
         supabs(J-M)<2.e-8 and max(supabs(M@v-w*v),supabs(M.T@l-w*l))<8.e-8 and
         abs(abs(l@v)-r['normalized_eom_left_right_overlap'])<1.e-13 and abs(r['excited_total_hartree']-r['ccsd_total_hartree']-w)<1.e-12,
         'Malformed sparse amplitude and EOM projection consistency record','E_COMPUTE')
    Q=r['peak_residual_by_omitted_rank_hartree']
    need(set(Q)=={'3','4','5','6'} and all(old._number(a) and a>=0. for a in Q.values())
         and r['omitted_high_excitation_residual_infinity']==max(Q.values())
         and abs(np.linalg.svd(J,compute_uv=False)[-1]-r['amplitude_J_smallest_singular_value'])<2.e-12
         and abs(np.linalg.norm(l)-1.)<1.e-10 and abs(np.linalg.norm(v)-1.)<1.e-10,
         'Invalid six-electron omitted-rank or amplitude/eigenvector record','E_COMPUTE')
    roots=np.linalg.eigvals(M)
    idx=np.lexsort((roots.imag,roots.real))[t['singlet_rank']-1]
    need(abs(roots[idx]-w)<1.e-8 and abs(min(abs(np.delete(roots,idx)-roots[idx]))-
         r['nearest_other_singlet_root_gap_hartree'])<1.e-8,'Returned root does not bind to declared local rank/separation','E_COMPUTE')
    p=r.get('fixed_mo_probe')
    if t['fixed_mo_one_body_probe'] is None:
        need(p is None,'Unexpected fixed-orbital probe','E_COMPUTE')
    else:
        need(type(p) is dict and p['no_reoptimization_of_RHF_mos_and_no_nuclear_motion'] is True and
             old._list(p['two_signed_difference_values_hartree'],2) and
             p['signed_reference_disagreement']<8.e-7 and p['signed_checked_steps']==[.0015,.00075] and
             abs(p['signed_reference_disagreement']-abs((4*p['two_signed_difference_values_hartree'][1]-
                 p['two_signed_difference_values_hartree'][0])/3-p['analytic_excited_total_derivative_hartree_per_strength']))<1.e-14,
             'Malformed fixed-orbital sparse adjoint derivative record','E_COMPUTE')
    return r

def worker(inp,out):
    try:r=calculate(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned backend needs PySCF 2.15.1, NumPy, SciPy')
    except (Error,SPError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Sparse exact local CCSD/EOM numerical guard: '+str(e))
    Path(out).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf-8')

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_six_electron_public import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=180):
    t=task(t)
    need(type(timeout) is int and 5<=timeout<=300,'Worker timeout must be 5–300 seconds')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(backend) and Path(backend).is_file(),'Use the absolute pinned backend Python executable','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-sparse-cc-6e-') as tmp:
        inp,out=[Path(tmp)/v for v in ('input.json','result.json')]
        inp.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:R=subprocess.run([backend,'-I','-c',BOOT,str(base),str(inp),str(out)],cwd=tmp,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Sparse CCSD response did not complete within the timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend unavailable') from None
        need(R.returncode==0 and out.is_file() and out.stat().st_size<=2**21,'Sparse CCSD/EOM record missing or unbounded','E_COMPUTE')
        try:r=json.loads(out.read_text(encoding='utf-8'))
        except (ValueError,UnicodeError):raise Error('E_COMPUTE','Malformed sparse CCSD/EOM worker JSON') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    return verify(t,r)
