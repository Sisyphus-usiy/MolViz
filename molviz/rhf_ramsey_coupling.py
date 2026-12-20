"""Closed-shell nonrelativistic Ramsey indirect nuclear J, not shielding."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TASK = "molviz.rhf-ramsey-coupling-task/1"
RESULT = "molviz.rhf-ramsey-coupling-result/1"
CONVENTION = "Ramsey indirect fixed-geometry nonrelativistic RHF; point nuclei and electron spin g=2"
UNIT = "Hz in H_spin/h = sum I_A^T J_AB I_B, spin operators in hbar units"
TERMS = ("FC", "SD", "FC_SD_CROSS", "PSO", "DSO")
# Mass number: (nuclear spin, signed dimensionless nuclear g).
# H/D: CODATA 2022. Other entries use the pinned PySCF isotope reference table.
ISO = {"H":{1:(.5,5.5856946893),2:(1.,.8574382335)}, "C":{13:(.5,1.4048236)},
       "O":{17:(2.5,-.757516)}}
_SPEC=importlib.util.spec_from_file_location("_ramsey_common_parser",Path(__file__).with_name("rhf_giao_shielding.py"))
_SHARED=importlib.util.module_from_spec(_SPEC);_SPEC.loader.exec_module(_SHARED)
RamseyError=_SHARED.ShieldingError
fail=_SHARED.fail
sha=_SHARED._fingerprint

def _normalize(task):
    if isinstance(task,(str,Path)):
        try:
            with Path(task).open("rb") as f:s=f.read(32769)
            if len(s)>32768:fail("Ramsey task exceeds 32 KiB","E_INPUT")
            task=json.loads(s)
        except (ValueError,OSError,RecursionError) as e:
            raise RamseyError("E_INPUT",f"cannot read Ramsey task: {e}") from None
    if not isinstance(task,dict) or task.get("schema")!=TASK:
        fail("wrong RHF Ramsey task schema","E_INPUT")
    if set(task)-{"schema","method","units","basis","atoms","charge","multiplicity","pairs","isotopes"}:
        fail("unknown task field for nonrelativistic Ramsey coupling","E_INPUT")
    if task.get("method","RHF")!="RHF":fail("only nonrelativistic closed-shell RHF is supported","E_USAGE")
    try:q=_SHARED._task({**{a:b for a,b in task.items() if a not in ("pairs","isotopes")},"schema":_SHARED.TASK})
    except RamseyError as exc:
        raise RamseyError(exc.code,str(exc).replace("RHF shielding","RHF Ramsey coupling").replace("shielding task","Ramsey task")) from None
    q.pop("gauge");q.pop("nuclei");q["schema"]=TASK
    p=task.get("pairs");N=len(q["atoms"]);src=task.get("isotopes")
    if (type(p) is not list or not 1<=len(p)<=10 or
        any(type(x) is not list or len(x)!=2 or any(type(i) is not int or not 1<=i<=N for i in x) or x[0]==x[1] for x in p)):
        fail("provide 1–10 ordered distinct-nucleus pairs of 1-based indexes","E_INPUT")
    if len({tuple(x) for x in p})!=len(p):fail("duplicate ordered pair","E_INPUT")
    q["pairs"]=[list(x) for x in p]
    ix=sorted({i for x in p for i in x})
    if not isinstance(src,dict) or set(src)!={str(i) for i in ix} or any(type(v) is not int for v in src.values()):
        fail("explicit isotope mass for exactly each paired index required","E_INPUT")
    for i in ix:
        if src[str(i)] not in ISO.get(q["atoms"][i-1][0],{}):
            fail("isotope is spinless or not in supported fixed isotope table","E_USAGE")
    q["isotopes"]={str(i):src[str(i)] for i in ix}
    return q

def _max(np,z):return float(np.max(np.abs(z)))

def _ground(t,np,gto,scf):
    X=np.asarray([x[1:] for x in t["atoms"]])
    if t["units"]=="angstrom":X=X/_SHARED.BOHR_TO_ANG
    d=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2);n=len(X)
    if n<2 or d[np.triu_indices(n,1)].min()<.65 or d.max()>45.:
        fail("coincident centers, near singular geometry, or separated cluster","E_INPUT")
    if any(d[i-1,j-1]<.85 for i,j in t["pairs"]):fail("paired points closer than the certified DSO distance floor","E_USAGE")
    try:
        m=gto.M(atom=list(zip([x[0] for x in t["atoms"]],X)),basis=t["basis"],unit="bohr",charge=0,spin=0,
              cart=False,symmetry=False,verbose=0,max_memory=270)
    except (RuntimeError,ValueError,TypeError) as e:
        raise RamseyError("E_INPUT",f"cannot build all-electron spherical basis: {e}") from None
    na=m.nao_nr();ns=m.nelectron//2
    if m.cart or m.has_ecp() or na>44 or ns*(na-ns)>440 or ns>=na:
        fail("all-electron response requires ≤44 AOs, ≤440 occupied-virtual variables, and virtual space","E_USAGE")
    ev=np.linalg.eigvalsh(m.intor("int1e_ovlp"))
    if ev[0]<1.e-7 or ev[-1]/ev[0]>1.e7:fail("ill-conditioned overlap for Ramsey response")
    k=scf.RHF(m);k.chkfile=None;k.max_cycle=120;k.conv_tol=4.e-14;k.conv_tol_grad=1.e-9
    e=float(k.kernel());C=k.mo_coeff
    if not k.converged or not np.isfinite(e) or np.iscomplexobj(C) or not np.isfinite(C).all():
        fail("real RHF reference did not converge")
    if not np.all(k.mo_occ[:ns]==2) or not np.all(k.mo_occ[ns:]==0):fail("not a paired Aufbau RHF reference")
    g=float(np.linalg.norm(k.get_grad(C,k.mo_occ)))
    if not math.isfinite(g) or g>7.e-8:fail("RHF orbital-gradient tolerance failed")
    _,_,s,a=k.stability(internal=True,external=True,tol=1.e-8,return_status=True)
    if not s or not a:fail("RHF triplet/real or imaginary orbital instability")
    return m,k,e,g,float(ev[0])

def _source(np,m,k,ix):
    O=k.mo_coeff[:,k.mo_occ==2];V=k.mo_coeff[:,k.mo_occ==0]
    r=m.atom_coords()[ix];n=m.nao_nr();I=np.eye(3);ra=m.eval_gto("GTOval_sph",r)
    sources={};poisson=sym=0.
    for i,x in zip(ix,ra):
        P=np.outer(x,x)
        with m.with_rinv_origin(m.atom_coord(i)):
            U=m.intor("int1e_ipiprinv",comp=9).reshape(3,3,n,n)
            W=m.intor("int1e_iprinvip",comp=9).reshape(3,3,n,n)
            A=-m.intor("int1e_prinvxp",comp=3)
        H=U+U.transpose(0,1,3,2)+W+W.transpose(1,0,2,3)
        # ∇∇(1/r) as a distribution contains -4π/3 * δ_ij δ(r).
        F=(4*np.pi/3)*P
        S=.5*(H+np.einsum("xy,pq->xypq",I,F))
        sym=max(sym,_max(np,H-H.transpose(1,0,2,3)),_max(np,S-S.transpose(0,1,3,2)),_max(np,A+A.transpose(0,2,1)))
        poisson=max(poisson,_max(np,np.einsum("xxpq->pq",H)+4*np.pi*P),_max(np,np.einsum("xxpq->pq",S)))
        F=np.einsum("pq,pa,qi->ai",F,V,O,optimize=True)
        F=np.einsum("xs,ai->xsai",I,F)
        S=np.einsum("xspq,pa,qi->xsai",S,V,O,optimize=True)
        A=np.einsum("xpq,pa,qi->xai",A,V,O,optimize=True)
        sources[i]=(F,S,A)
    if not all(map(math.isfinite,(poisson,sym))) or poisson>3.e-8 or sym>3.e-8:
        fail("contact and spin-dipole Poisson/trace or source symmetry audit did not close")
    return sources,poisson,sym

def _response(np,k,sources):
    from pyscf import ao2mo
    from scipy.linalg import cho_factor,cho_solve
    o=k.mo_occ==2;O=k.mo_coeff[:,o];V=k.mo_coeff[:,~o];no=O.shape[1];nv=V.shape[1]
    e=k.mo_energy;G=e[~o,None]-e[None,o];size=G.size
    if not np.isfinite(G).all() or G.min()<1.e-4:fail("zero or small RHF canonical orbital gap")
    XX=ao2mo.general(k.mol,(V,V,O,O),compact=False).reshape(nv,nv,no,no).transpose(0,2,1,3)
    XY=ao2mo.general(k.mol,(V,O,V,O),compact=False).reshape(nv,no,nv,no).transpose(0,3,2,1)
    R=[];cert={}
    for sign,label in ((1,"spin_real_triplet"),(-1,"orbital_imaginary_singlet")):
        L=np.diag(G.ravel())-(XX+sign*XY).reshape(size,size)
        if _max(np,L-L.T)>2.e-9:fail("RHF coupled channel is not self adjoint")
        L=(L+L.T)*.5
        E=np.linalg.eigvalsh(L)
        if not np.isfinite(E).all() or E[0]<1.e-4 or E[-1]/E[0]>1.e7:
            fail(f"unstable or ill-conditioned {label} response")
        s0={i:(np.stack(v[:2]) if sign==1 else v[2]) for i,v in sources.items()}
        K=cho_factor(L,lower=True);sol={};re=0.;un=0.;consistent=0.
        for i,r in s0.items():
            A=r.reshape(-1,size);x=cho_solve(K,-A.T).T.reshape(r.shape)
            U=np.einsum("pa,zai,qi->zpq",V,x.reshape(-1,nv,no),O,optimize=True)
            P=U+sign*U.transpose(0,2,1)
            b=-np.asarray(k.get_k(dm=P,hermi=1 if sign==1 else 2))
            e0=np.einsum("zpq,pa,qi->zai",b,V,O,optimize=True).reshape(r.shape)
            re=max(re,_max(np,e0+x*G+r))
            consistent=max(consistent,_max(np,(L@x.reshape(-1,size).T).T.reshape(r.shape)-(e0+x*G)))
            un=max(un,_max(np,x+r/G));sol[i]=x
        if not all(map(math.isfinite,(re,consistent,un))) or max(re,consistent)>2.e-8:fail("AO-recontracted coupled Ramsey residual too large")
        cert[label]=dict(min_eig_Ha=float(E[0]),condition=float(E[-1]/E[0]),AO_residual_max=re,
               independent_matrix_action_max=consistent,coupled_minus_uncoupled_amplitude_max=un)
        R.append(sol)
    return *R,cert

def _p_wave(np,gto,b,order,scale,style):
    # The Laplace transform of B-centred r/r^3. Independent tan and
    # composite logarithmic radial rules share only the primitive Gaussian
    # integral, not nodes nor summation. Panels are separate small p shells.
    t,w=np.polynomial.legendre.leggauss(order)
    if style=="tan":
        u=(t+1)*np.pi/4
        nodes=[(scale*np.tan(u),w*scale*np.pi/4/np.cos(u)**2)]
    else:
        edges=(-15.,-8.,-4.,-2.,0.,1.,2.2,3.5,5.,7.5,11.,15.)
        nodes=[]
        for l,r in zip(edges,edges[1:]):
            a=np.exp((l+r)/2+(r-l)*t/2)
            nodes.append((a,(r-l)*w*a/2))
    fake=gto.Mole()
    fake._atm=np.array([[0,0,0,0,0,0]],dtype=np.int32)
    env=list(b);bas=[]
    for a,w in nodes:
        u=len(env)
        env.extend(a*a);env.extend(4/np.sqrt(np.pi)*(a*a*w)/np.sqrt(3/(4*np.pi)))
        bas.append([0,1,order,1,0,u,u+order,0])
    fake._bas=np.asarray(bas,dtype=np.int32)
    fake._env=np.asarray(env,dtype=float)
    fake._built=True
    return fake

def _dso_order(np,gto,m,D,A,B,order,scale,style="tan"):
    a=m.atom_coord(A);b=m.atom_coord(B)
    p=m+_p_wave(np,gto,b,order,scale,style);n=m.nbas
    # Differentiate the *Coulomb centre* A on an otherwise unmodified real
    # density and the B-centred p-vector integral, independently of stock
    # spatial-gradient/auxiliary-centre integration-by-parts implementations.
    def val(origin):
        with p.with_rinv_origin(origin):
            y=p.intor("int3c1e_rinv_sph",comp=1,shls_slice=(0,n,0,n,n,p.nbas))
        return np.einsum("pq,pqzy->y",D,y.reshape(m.nao_nr(),m.nao_nr(),-1,3),optimize=True)
    def fd(h):
        return np.asarray([(val(a+h*v)-val(a-h*v))/(2*h) for v in np.eye(3)])
    alpha=max(float(np.max(m.bas_exp(k))) for k in range(m.nbas) if m.bas_atom(k)==A)
    # Resolve the shortest Gaussian length on the differentiated centre;
    # heavy core basis exponents invalidate H-only distances as step scales.
    h=min(.003,.0015*np.linalg.norm(a-b),.04/np.sqrt(alpha))
    a0=fd(h);a1=fd(h/2);a2=fd(h/4)
    q=(4*a2-a1)/3.;p=(4*a1-a0)/3.
    return np.eye(3)*np.trace(q)-q.T,_max(np,q-p)

def _dso(np,gto,m,D,a,b):
    q,e=_dso_order(np,gto,m,D,a,b,14,1.,"log")
    r,f=_dso_order(np,gto,m,D,a,b,62,1.30,"tan")
    diff=_max(np,q-r)
    if not all(map(math.isfinite,(e,f,diff))) or max(e,f)>4.e-8 or diff>2.e-7:
        fail("DSO signed Coulomb derivative or independent radial quadrature did not converge")
    return q,max(e,f),diff

def _metadata(e,j,nist):
    spin,g=ISO[e][j]
    return dict(element=e,mass_number=j,nuclear_spin=spin,nuclear_g=g,gamma_rad_s_T=g*nist.NUC_MAGNETON/nist.HBAR)

def solve(task):
    t=_normalize(task)
    np,gto,scf,_,nist=_SHARED._backend()
    m,k,E,G,ov=_ground(t,np,gto,scf)
    ix=[int(i)-1 for i in t["isotopes"]]
    sources,poisson,sym=_source(np,m,k,ix)
    spin,orb,resp=_response(np,k,sources)
    D=k.make_rdm1()
    factor=nist.HARTREE2J/nist.PLANCK*(nist.ALPHA**2/(2*nist.MP_ME))**2
    ans=[];rec=rad=cen=cx=0.
    cache={}
    def pieces(a,b):
        if (a,b) not in cache:
            F,S,P=sources[a];U,W=spin[b];O=orb[b]
            def ss(x,y):return 4*np.einsum("xsai,ysai->xy",x,y,optimize=True)
            vd,e,f=_dso(np,gto,m,D,a,b)
            cache[a,b]=(dict(FC=ss(F,U),SD=ss(S,W),FC_SD_CROSS=ss(F,W)+ss(S,U),PSO=4*np.einsum("xai,yai->xy",P,O,optimize=True),
                              DSO=vd),e,f)
        return cache[a,b]
    for i,j in t["pairs"]:
        a=i-1;b=j-1
        p,e,f=pieces(a,b);v,d,g=pieces(b,a)
        rec=max(rec,max(_max(np,p[x]-v[x].T) for x in TERMS));rad=max(rad,f,g);cen=max(cen,e,d)
        cx=max(cx,abs(float(np.trace(p["FC_SD_CROSS"]))))
        if rec>2.e-7 or cx>2.e-8:fail("reciprocal Ramsey axes/FC-SD cross trace audit did not close")
        z1=_metadata(t["atoms"][a][0],t["isotopes"][str(i)],nist);z2=_metadata(t["atoms"][b][0],t["isotopes"][str(j)],nist)
        sg=z1["nuclear_g"]*z2["nuclear_g"]
        s={x:p[x]*factor for x in TERMS};total=sum(s.values())
        ans.append(dict(pair=[i,j],isotopes=[z1,z2],signed_nuclear_g_product=sg,
                        component_per_g_product_Hz={x:v.tolist() for x,v in s.items()},
                        component_Hz={x:(v*sg).tolist() for x,v in s.items()},
                        tensor_per_g_product_Hz=total.tolist(),tensor_Hz=(total*sg).tolist(),
                        isotropic_J_Hz=float(np.trace(total)*sg/3)))
    return dict(schema=RESULT,ok=True,method=CONVENTION,units=UNIT,basis=t["basis"],source_task_sha256=sha(t),
                tensor_axes=["first_nuclear_spin","second_nuclear_spin"],reference=dict(engine="PySCF 2.15.1 CPU",nao=m.nao_nr(),
                nocc=m.nelectron//2,E_Ha=E,RHF_gradient_L2=G,AO_min_overlap_eig=ov,RHF_internal_and_external_stable=True),
                conversion_raw_coupling_to_Hz_per_g_product=factor,components=list(TERMS),couplings=ans,
                certificate=dict(**resp,poisson_contact_spin_trace_max=poisson,source_operator_symmetry_max=sym,
                       DSO_signed_centre_Richardson_max=cen,DSO_radial_rule_disagreement_max=rad,
                       reverse_pair_transpose_raw_max=rec,FC_SD_cross_trace_raw_max=cx))

def verify(t,r):
    def chk(q,s):
        if not q:fail(s,"E_COMPUTE")
    def finite(x):return type(x) in (float,int) and math.isfinite(x)
    def tensor(x):
        return type(x) is list and len(x)==3 and all(type(u) is list and len(u)==3 and all(finite(v) and abs(v)<1.e6 for v in u) for u in x)
    try:
        chk(type(r) is dict and r["ok"] is True and r["schema"]==RESULT and r["method"]==CONVENTION and r["units"]==UNIT
            and r["basis"]==t["basis"] and r["source_task_sha256"]==sha(t) and r["components"]==list(TERMS)
            and r["tensor_axes"]==["first_nuclear_spin","second_nuclear_spin"],"wrong inferred Ramsey model or tensor axes")
        f=r["conversion_raw_coupling_to_Hz_per_g_product"]
        chk(finite(f) and abs(f-1.383530628955198)<1.e-12,"invalid Ramsey atomic/Hz conversion")
        v=r["reference"];n=sum(_SHARED.ELEMENTS[z[0]] for z in t["atoms"])//2
        chk(v["engine"]=="PySCF 2.15.1 CPU" and v["RHF_internal_and_external_stable"] is True and v["nocc"]==n
            and type(v["nao"]) is int and n<v["nao"]<=44 and finite(v["E_Ha"]) and v["E_Ha"]<0
            and finite(v["RHF_gradient_L2"]) and 0<=v["RHF_gradient_L2"]<=7.e-8
            and finite(v["AO_min_overlap_eig"]) and v["AO_min_overlap_eig"]>=1.e-7,"unqualified RHF ground receipt")
        c=r["certificate"]
        for x,y in dict(poisson_contact_spin_trace_max=3.e-8,source_operator_symmetry_max=3.e-8,DSO_signed_centre_Richardson_max=4.e-8,
                   DSO_radial_rule_disagreement_max=2.e-7,reverse_pair_transpose_raw_max=2.e-7,FC_SD_cross_trace_raw_max=2.e-8).items():
            chk(finite(c[x]) and 0<=c[x]<=y,"invalid nuclear integral or pair reciprocity certificate")
        for n in ("spin_real_triplet","orbital_imaginary_singlet"):
            q=c[n]
            for a,b,w in (("min_eig_Ha",1.e-4,1.e8),("condition",1.,1.e7),("AO_residual_max",0.,2.e-8),
                 ("independent_matrix_action_max",0.,2.e-8),("coupled_minus_uncoupled_amplitude_max",0.,1.e8)):
                chk(finite(q[a]) and b<=q[a]<=w,"unverified stable coupled spin/orbital response")
        C=r["couplings"]
        chk(type(C) is list and len(C)==len(t["pairs"]),"missing ordered coupling")
        for q,(a,b) in zip(C,t["pairs"]):
            chk(q["pair"]==[a,b] and type(q["isotopes"]) is list and len(q["isotopes"])==2,"invalid ordered nucleus pair")
            gs=1.
            for u,k in zip(q["isotopes"],(a,b)):
                e=t["atoms"][k-1][0];i=t["isotopes"][str(k)];spin,g=ISO[e][i];gs*=g
                chk(u["element"]==e and u["mass_number"]==i and u["nuclear_spin"]==spin and u["nuclear_g"]==g and finite(u["gamma_rad_s_T"])
                    and abs(u["gamma_rad_s_T"]/g-47894166.13078992)<1.e-3,"wrong isotope or signed gyromagnetic ratio")
            chk(q["signed_nuclear_g_product"]==gs,"incorrect signed isotope product")
            k=q["component_per_g_product_Hz"];w=q["component_Hz"];u=q["tensor_per_g_product_Hz"];v=q["tensor_Hz"]
            chk(set(k)==set(w)==set(TERMS) and tensor(u) and tensor(v) and all(tensor(k[x]) and tensor(w[x]) for x in TERMS),
                "missing finite FC/SD/FC–SD/PSO/DSO tensor")
            for i in range(3):
                for j in range(3):
                    chk(math.isclose(u[i][j],sum(k[x][i][j] for x in TERMS),rel_tol=2.e-13,abs_tol=1.e-9)
                        and abs(v[i][j]-gs*u[i][j])<1.e-7
                        and all(abs(w[x][i][j]-gs*k[x][i][j])<1.e-7 for x in TERMS),"unverified per-term isotope scaling or total")
                    chk(abs(k["FC"][i][j]-(k["FC"][0][0] if i==j else 0.))<1.e-8,"not an isotropic Fermi contact tensor")
            chk(abs(sum(k["FC_SD_CROSS"][i][i] for i in range(3)))<5.e-8 and finite(q["isotropic_J_Hz"])
                and abs(q["isotropic_J_Hz"]-sum(v[i][i] for i in range(3))/3)<1.e-8,
                "wrong Ramsey cross trace or scalar J")
    except (TypeError,ValueError,ArithmeticError,IndexError,KeyError):
        raise RamseyError("E_COMPUTE","malformed nuclear spin coupling receipt") from None
    return r

def _worker(inp,out):
    try:r=dict(ok=True,data=solve(inp))
    except RamseyError as e:r=dict(ok=False,error=dict(code=e.code,message=str(e)[:400]))
    except (ValueError,RuntimeError,OSError,ArithmeticError,MemoryError,TypeError,IndexError):
        r=dict(ok=False,error=dict(code="E_COMPUTE",message="closed-shell Ramsey worker exception"))
    with Path(out).open("xb") as f:f.write(_SHARED._encode(r))
    return 0 if r["ok"] else 1

def run(task,*,pyscf_python=None,timeout=120):
    from .standalone_backend import pyscf_executable
    if not sys.platform.startswith("linux") or type(timeout) not in (int,float) or not math.isfinite(timeout) or not 1<=timeout<=300:
        fail("RHF Ramsey is bounded to Linux CPU, timeout 1–300 seconds","E_USAGE")
    t=_normalize(task)
    try:py=pyscf_executable(pyscf_python)
    except (ValueError,OSError,TypeError):
        raise RamseyError("E_ENGINE_MISSING","cannot use selected numerical CPU backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-rhf-ramsey-") as d:
        P=Path(d);f=P/"request.json";r=P/"returned.json";conf=P/"pyscf_config.py"
        f.write_bytes(_SHARED._encode(t));conf.write_text("# stock pinned PySCF\n",encoding="ascii")
        ev=dict(PATH=os.environ.get("PATH",os.defpath),HOME=d,TMPDIR=d,PYSCF_TMPDIR=d,PYSCF_CONFIG_FILE=str(conf),
                OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:z=subprocess.run([py,"-I","-B",str(Path(__file__).resolve()),"_worker",str(f),str(r)],cwd=d,env=ev,capture_output=True,timeout=timeout)
        except (OSError,ValueError):raise RamseyError("E_ENGINE_MISSING","cannot start selected CPU backend") from None
        except subprocess.TimeoutExpired:raise RamseyError("E_TIMEOUT","closed-shell Ramsey backend timed out") from None
        if not r.exists() or r.stat().st_size>600000:fail("Ramsey worker did not return an exact bounded receipt","E_COMPUTE")
        try:b=json.loads(r.read_bytes())
        except (ValueError,OSError):raise RamseyError("E_COMPUTE","invalid Ramsey worker envelope") from None
        if not isinstance(b,dict):fail("invalid Ramsey worker packet","E_COMPUTE")
        if b.get("ok") is True and z.returncode==0:return verify(t,b.get("data"))
        q=b.get("error")
        if b.get("ok") is not False or z.returncode==0 or not isinstance(q,dict) or q.get("code") not in (
            "E_ENGINE_MISSING","E_NOCONV","E_USAGE","E_INPUT","E_COMPUTE") or not isinstance(q.get("message"),str):
            fail("invalid Ramsey failure packet","E_COMPUTE")
        fail(q["message"],q["code"])

if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="_worker":sys.exit(2)
    sys.exit(_worker(sys.argv[2],sys.argv[3]))
