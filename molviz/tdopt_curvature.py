"""Guarded numerical endpoint-curvature qualification of a single RHF/TDA line.

This is a finite-difference sign check with an empirical margin, not a
mathematical minimum certificate. Native gradients and separately iterated
AO-RHF/CIS scalar energies are both required; no molecules are whitelisted.
"""
from hashlib import sha256
from itertools import product
import json
import math
import sys

if __package__:
    from . import tdopt_anchor as anchor
else:
    import tdopt_anchor as anchor

OPTION = 'vertical_emission_require_positive_curvature'
FIELD = 'tdopt_endpoint_curvature'
CHECK = 'tdopt_endpoint_positive_curvature_verified'
STATUS = 'positive_projected_curvature_checked'
SCHEMA = 'molviz.rhf-tda-endpoint-positive-curvature/1'
VERSION = '2.15.1'
BOHR_ANG = .52917721092
BASIS = frozenset(('sto-3g','6-31g','cc-pvdz','def2-svp'))
SYMBOLS = frozenset('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar'.split())
MAX_N = 4
NATIVE_STEPS = (.0032,.0016,.0008)
SCALAR_STEPS = (.0024,.0012)
GMAX, GP_NORM = 5e-5, 8e-5
MIN_TARGET, MAX_RIVALS = .98, .15
OP_ERROR = 2e-5

class CurvatureError(ValueError):
    pass

def need(ok,msg):
    if not ok:
        raise CurvatureError(msg)

def requested(options, engine, kind, method):
    b=options.get(OPTION,False)
    need(type(b) is bool, OPTION+' requires a JSON boolean')
    if b:
        need(anchor.requested(options,engine,kind,method)
             and options.get('vertical_emission') is True
             and options.get('df',False) is False
             and options.get('device','cpu')=='cpu'
             and not options.get('allow_cpu_fallback',False),
             OPTION+' requires explicit dense-anchor conventional CPU RHF/TDA and vertical_emission')
    return b

def scope(basis, symbols, charge):
    need(type(basis) is str and basis.strip().lower() in BASIS
         and type(charge) is int and charge==0
         and isinstance(symbols,(list,tuple)) and 2<=len(symbols)<=MAX_N
         and all(type(s) is str and s in SYMBOLS for s in symbols),
         'curvature scope: neutral built-in RHF/TDA, 2..4 actual H-Ar atoms, STO-3G/6-31G/cc-pVDZ/def2-SVP')

def signature(obj):
    try:
        return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    except (ValueError,TypeError,OverflowError) as e:
        raise CurvatureError('non-canonical endpoint curvature request') from e

def finite(value, lo=-1e7, hi=1e7):
    return type(value) in (int,float) and lo<=value<=hi

def arr(x, shape):
    import numpy as np
    def typed(q, s):
        return finite(q) if not s else isinstance(q,(list,tuple)) and len(q)==s[0] and all(typed(v,s[1:]) for v in q)
    need(typed(x,shape),'invalid numerical curvature array, shape or finite type')
    return np.asarray(x,dtype=float)

def mx(x):
    import numpy as np
    return float(np.max(np.abs(x)))

def near(a,b,limit):
    return mx(a-b)<=limit

def required_keys(x,keys):
    need(type(x) is dict and x.keys()==set(keys),'malformed endpoint curvature receipt')

def frame(x, q=None):
    import numpy as np
    n=len(x)
    need(2<=n<=MAX_N and x.shape==(n,3) and mx(x)<=100
         and min(np.linalg.norm(x[i]-x[j]) for i in range(n) for j in range(i))>=.75,
         'coordinates outside curvature scope')
    T=np.tile(np.eye(3),(n,1))/math.sqrt(n)
    R=np.column_stack([np.cross(a,x-x.mean(axis=0)).ravel() for a in np.eye(3)])
    u,s,_=np.linalg.svd(R,full_matrices=True)
    need(s[0]>0 and s[1]/s[0]>1e-4,'collapsed nuclear rotational rank')
    r=s[2]/s[0]
    need(r<=1e-10 or r>=1e-4,'near-linear endpoint has ambiguous rigid-mode rank')
    rigid=5 if r<=1e-10 else 6
    U=np.column_stack((T,u[:,:rigid-3]))
    d=x.size-rigid
    need(d>=1,'no internal directions')
    if q is None:
        B=np.linalg.svd(U,full_matrices=True)[0][:,rigid:]
    else:
        B=arr(q,(x.size,d))
    need(near(B.T@B,np.eye(d),5e-12) and mx(U.T@B)<=5e-12,'invalid curvature tangent basis')
    return B,T,R,rigid

def isolated(m,r):
    return finite(m,MIN_TARGET,1+1e-9) and finite(r,0,MAX_RIVALS) and m-r>=.75 and m*m+r*r<=1+2e-8

def check_optimizer_match(z):
    required_keys(z,('match','competitors'))
    need(finite(z['match'],.999999,1+1e-9) and finite(z['competitors'],0,1e-5)
         and z['match']**2+z['competitors']**2<=1+2e-8,
         'optimizer endpoint and curvature center electronic states disagree')

def check_z(z):
    required_keys(z,('native_operator_difference','asymmetry','response_min','response_max','ao_residual','independent_residual'))
    need(finite(z['response_min'],1e-5) and z['response_min']>1e-5
         and finite(z['response_max'],z['response_min']) and z['response_max']/z['response_min']<=1e6
         and all(finite(z[k],0,lim) for k,lim in (('native_operator_difference',3e-8),('asymmetry',3e-8),
                                ('ao_residual',3e-9),('independent_residual',3e-9))),
         'singlet nuclear response was not qualified')

def _verify_native(row,x,state,nao,nocc,first):
    import numpy as np
    required_keys(row,('geometry_bohr','energy','scf_energy','gradient','scf_orbital_gradient_norm',
                      'tdopt_anchor','z_response'))
    need(near(arr(row['geometry_bohr'],x.shape),x,2e-11)
         and finite(row['energy']) and finite(row['scf_energy']) and finite(row['scf_orbital_gradient_norm'],0,1e-8),
         'native point not bound to signed stencil or SCF stationarity')
    anchor.verify(row,state,nao,first)
    ev=row[anchor.KEY]
    need(ev['nocc']==nocc and (first or isolated(ev['previous_overlap'],ev['competing_subspace_norm'])),
         'native displaced state does not match endpoint')
    check_z(row['z_response'])
    g=arr(row['gradient'],x.shape)
    need(mx(g.sum(axis=0))<=2e-7 and mx(np.cross(x-x.mean(axis=0),g).sum(axis=0))<=2e-7,
         'native point breaks rigid covariance')
    return g

def scalar_plan(d):
    """Exact deterministic index recipe; 4*d² signed off-centre energies."""
    for h in SCALAR_STEPS:
        for i in range(d):
            for s in (-1,1):
                v=[0.]*d
                v[i]=s*h
                yield v
            for j in range(i):
                for si,sj in product((-1,1),repeat=2):
                    v=[0.]*d
                    v[i],v[j]=si*h,sj*h
                    yield v

def reconstruct(e,B,T,R,x,end,state,nao,nocc):
    """Rebuild both Hessians from retained points; never trust a status flag."""
    import numpy as np
    d=B.shape[1]
    g=_verify_native(e['center_native'],x,state,nao,nocc,True)
    require0=e['center_native']
    need(finite(end.get('gmax'),0,1e-3) and abs(mx(g)-end['gmax'])<=5e-7
         and abs(require0['energy']-end['energy'])<=2e-7
         and abs(require0['scf_energy']-end['scf_energy'])<=2e-7
         and mx(g)<=GMAX and np.linalg.norm(B.T@g.ravel())<=GP_NORM,
         'endpoint is not bound to the optimizer and numerically stationary')
    need(type(e['native_points']) is list and len(e['native_points'])==3*d*2,'incomplete native derivative stencil')
    projected=[];ward=[]
    O=np.column_stack([np.cross(a,g).ravel() for a in np.eye(3)])
    j=0
    for h in NATIVE_STEPS:
        J=np.zeros((x.size,d))
        for i in range(d):
            delta=h*B[:,i].reshape(x.shape)
            dm=_verify_native(e['native_points'][j],x-delta,state,nao,nocc,False)
            dp=_verify_native(e['native_points'][j+1],x+delta,state,nao,nocc,False)
            J[:,i]=(dp-dm).ravel()/(2*h); j+=2
        P=B.T@J
        projected.append(P)
        ward.append(max(mx(T.T@J),mx(R.T@J-O.T@B)))
    drift=[float(np.linalg.norm(b-a,2)) for a,b in zip(projected,projected[1:])]
    need(max(drift)<=3e-4 and max(mx(P-P.T) for P in projected)<=3e-4 and max(ward)<=8e-5,
         'native internal stencil drift/asymmetry/rigid Ward')
    if min(drift)>1e-6:
        need(.10 <= drift[1]/drift[0] <= .40,'native stencil Richardson-contraction check')
    P,Q=[(4*b-a)/3 for a,b in zip(projected,projected[1:])]
    asym=max(mx(P-P.T),mx(Q-Q.T))
    need(asym<=8e-5,'extrapolated native curvature is asymmetric')
    H=(Q+Q.T)/2
    margin=max(.002,8*drift[-1],8*float(np.linalg.norm(Q-P,2)),4*max(ward),4*asym)
    r0=e['scalar_center']
    required_keys(r0,('energy','commutator','match','competitors'))
    need(finite(r0['energy']) and abs(r0['energy']-require0['energy'])<=2e-9
         and finite(r0['commutator'],0,1e-12) and finite(r0['match'],.999999,1+1e-9)
         and finite(r0['competitors'],0,1e-5)
         and r0['match']**2+r0['competitors']**2<=1+2e-8,
         'independent AO-CIS center is a different electronic state')
    plan=list(scalar_plan(d))
    need(type(e['scalar_points']) is list and len(e['scalar_points'])==len(plan),'incomplete separate scalar energy stencil')
    results={}
    for row,delta in zip(e['scalar_points'],plan):
        required_keys(row,('shift_bohr','energy','commutator','match','competitors'))
        need(np.array_equal(arr(row['shift_bohr'],(d,)),delta)
             and finite(row['energy']) and finite(row['commutator'],0,1e-12)
             and isolated(row['match'],row['competitors']), 'independent AO-CIS displaced state or sample failed')
        results[tuple(delta)]=row['energy']
    raw=[]
    def val(x):
        return results[tuple(x)]
    for h in SCALAR_STEPS:
        u=np.eye(d)*h; Hs=np.zeros((d,d))
        for i in range(d):
            Hs[i,i]=math.fsum((val(u[i]),val(-u[i]),-2*r0['energy']))/(h*h)
            for j in range(i):
                Hs[i,j]=Hs[j,i]=math.fsum((val(u[i]+u[j]),val(-u[i]-u[j]),-val(u[i]-u[j]),-val(-u[i]+u[j])))/(4*h*h)
        raw.append(Hs)
    ref=(4*raw[1]-raw[0])/3
    error=float(np.linalg.norm(H-ref,2))
    need(float(np.linalg.norm(raw[1]-raw[0],2))<=3e-4 and error<=OP_ERROR,
         'independent AO-CIS scalar and gradient curvatures disagree')
    native_e=np.linalg.eigvalsh(H);scalar_e=np.linalg.eigvalsh(ref)
    need(native_e[0]>margin and scalar_e[0]>margin,
         'projected internal curvature not resolved positive (native min %.8g, scalar min %.8g, margin %.8g Ha/bohr^2)'
         %(native_e[0],scalar_e[0],margin))
    return dict(native_eigenvalues_hartree_per_bohr2=native_e.tolist(),scalar_eigenvalues_hartree_per_bohr2=scalar_e.tolist(),
                native_projected_hessian=H.tolist(),scalar_projected_hessian=ref.tolist(),
                signed_margin_hartree_per_bohr2=margin,cross_check_error_hartree_per_bohr2=error,
                max_center_gradient_hartree_per_bohr=mx(g),max_rigid_residual=max(ward))

def _view(a,b):
    import numpy as np
    need(type(a) is dict and a.keys()==b.keys(),'missing reconstructed endpoint curvature summary')
    for name,v in b.items():
        if isinstance(v,list):
            need(near(arr(a[name],np.shape(v)),np.asarray(v),1e-10),'curvature summary changed '+name)
        else:
            need(finite(a[name]) and abs(a[name]-v)<=1e-10,'curvature summary changed '+name)

def header(end,state,basis,cart):
    return dict(schema=SCHEMA,pyscf_version=VERSION,endpoint_sha256=signature(end),selected_state=state,
                orbital_basis=basis.lower(),cartesian_ao=cart,status=STATUS,minimum_certified=False,
                no_spectrum_or_fluorescence_claim=True)

def verify(e,end,state,basis,cart,nao,nocc):
    """Validate only native producer receipts; not a numerical oracle by itself."""
    import numpy as np
    fields=('geometry_bohr','internal_basis','rigid_rank','center_native','optimizer_center_overlap','native_points','scalar_center','scalar_points','verification')
    h=header(end,state,basis,cart)
    required_keys(e,(*h,*fields))
    need(signature({k:e[k] for k in h})==signature(h) and type(cart) is bool
         and type(nao) is int and type(nocc) is int and 1<=nocc<nao<=anchor.MAX_AO
         and type(state) is int and 1<=state<=nocc*(nao-nocc)<=anchor.MAX_OV,
         'curvature metadata not bound to the selected TDOPT state')
    n=len(end['xyz']);scope(basis,[a[0] for a in end['xyz']],0)
    x=arr(e['geometry_bohr'],(n,3))
    align=arr([a[1:] for a in end['xyz']],(n,3))
    need(near(x*BOHR_ANG,align,8e-8),'curvature geometry differs from the reported endpoint')
    B,T,R,r=frame(x,e['internal_basis'])
    need(type(e['rigid_rank']) is int and e['rigid_rank']==r,'rigid rank mismatch')
    check_optimizer_match(e['optimizer_center_overlap'])
    ans=reconstruct(e,B,T,R,x,end,state,nao,nocc)
    _view(e['verification'],ans)
    return e
