"""General bounded Linux conventional RHF Boys–Bernardi interaction gradient."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    # -I worker; only the selected installed adjacent package can provide model code.
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from molviz import counterpoise_gradient as old
    from molviz import counterpoise_general_basis as registry
else:
    from . import counterpoise_gradient as old, counterpoise_general_basis as registry

INPUT="molviz.rhf-counterpoise-gradient-general-task/1"
OUTPUT="molviz.rhf-counterpoise-gradient-general-result/1"
ENERGY_SCHEMA="molviz.rhf-counterpoise-gradient-general-energy-audit/1"
VERSION="2.15.1"
BOHR_A=.529177210903
Z={s:i for i,s in enumerate("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split(),1)}
ROLES=("dimer_AB","monomer_A_own","monomer_B_own","monomer_A_dimer_basis","monomer_B_dimer_basis")
BASIS_SHA="249163a0489c52ac85c7df92af56130f58e11e01d906868a1e6ba777d905e130"
MAX_ATOMS=8
MAX_AO=30
MAX_ROTATIONS=225
MAX_RECEIPT=512*1024
require=old.require
_error=old.CounterpoiseGradientError

def _json(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def _sha(obj):
    return hashlib.sha256(_json(obj)).hexdigest()

def _pin():
    require(old.sha_source(registry)==BASIS_SHA,"unexpected spherical basis fingerprint source version","E_ENGINE_MISSING")

def _plans(spec):
    ids=list(range(len(spec["atoms"])))
    a,b=spec["fragments"]["A"],spec["fragments"]["B"]
    return dict(zip(ROLES,((ids,ids),(a,a),(b,b),(ids,a),(ids,b))))

def _pa(spec):
    return [[x/BOHR_A for x in row["position_angstrom"]] for row in spec["atoms"]]

def _charges(spec):
    return [Z[r["symbol"]] for r in spec["atoms"]]

def _count(spec):
    return [registry.BASIS[spec["basis"]][r["symbol"]]["nao"] for r in spec["atoms"]]

def normalize(obj):
    _pin()
    require(type(obj) is dict and set(obj)=={"schema","basis","atoms","fragments"}
       and obj["schema"]==INPUT and type(obj["basis"]) is str
       and obj["basis"].strip().lower() in registry.BASIS,
       "choose general CP gradient input schema and a built-in STO-3G/6-31G/cc-pVDZ basis","E_USAGE")
    a,f=obj["atoms"],obj["fragments"]
    require(type(a) is list and 2<=len(a)<=MAX_ATOMS and type(f) is dict and set(f)=={"A","B"},
            "supply 2–8 explicitly partitioned neutral singlet centres","E_USAGE")
    data=[]
    for r in a:
        require(type(r) is dict and set(r)=={"symbol","position_angstrom"} and
                type(r["symbol"]) is str and r["symbol"] in Z and type(r["position_angstrom"]) is list
                and len(r["position_angstrom"])==3 and
                all(type(x) in (int,float) and abs(x)<=25 and math.isfinite(x) for x in r["position_angstrom"]),
                "supply genuine H–Ar elemental centres and finite coordinates in Å","E_USAGE")
        data.append(dict(symbol=r["symbol"],position_angstrom=list(map(float,r["position_angstrom"]))))
    require(all(type(v) is list and len(v)>0 and all(type(i) is int for i in v) for v in f.values())
            and sorted(f["A"]+f["B"])==list(range(len(a))),
            "fragments A and B must be nonempty and exactly disjoint, covering all atoms","E_USAGE")
    spec=dict(schema=INPUT,basis=obj["basis"].strip().lower(),atoms=data,fragments={k:sorted(v) for k,v in f.items()})
    pos=[r["position_angstrom"] for r in data]
    require(all(math.dist(pos[i],pos[j])>=.45 for i in range(len(a)) for j in range(i)),
            "atom centres must be at least 0.45 Å apart","E_USAGE")
    require(all(1.4<=math.dist(pos[i],pos[j])<=30 for i in f["A"] for j in f["B"]),
            "interfragment nucleus distances must be within 1.4–30 Å","E_USAGE")
    z=_charges(spec); counts=_count(spec)
    require(all(sum(z[j] for j in part)>=2 and sum(z[j] for j in part)%2==0 for part in f.values()),
            "each neutral fragment must have an even nonzero RHF singlet electron count","E_USAGE")
    require(sum(counts)<=MAX_AO,"general CP gradient has a 30 spherical AO cap in the dimer basis","E_USAGE")
    for active,real in _plans(spec).values():
        n=sum(counts[i] for i in active); no=sum(z[i] for i in real)//2
        require(1<=no<=n and no*(n-no)<=MAX_ROTATIONS,
                "unsupported number of RHF occupied/virtual rotations","E_USAGE")
    return spec

def _nuclear(spec,ids):
    xyz=_pa(spec);z=_charges(spec)
    return math.fsum(z[i]*z[j]/math.dist(xyz[i],xyz[j]) for k,i in enumerate(ids) for j in ids[:k])

def _derived(e):
    d,a0,b0,a,b=(e[k] for k in ROLES)
    return dict(uncorrected_interaction_hartree=math.fsum((d,-a0,-b0)),
        bsse_correction_hartree=math.fsum((a0,b0,-a,-b)),
        counterpoise_interaction_hartree=math.fsum((d,-a,-b)))

def _header(spec):
    return dict(schema=ENERGY_SCHEMA,ok=True,request=spec,request_sha256=_sha(spec),
        pyscf_version=VERSION,basis_source_sha256=BASIS_SHA, angular_representation="spherical",
        method="conventional-all-electron-neutral-singlet-RHF",
        convention="Boys-Bernardi-fixed-unrelaxed-two-fragment-geometry",bohr_angstrom=BOHR_A,
        energy_units="hartree",device="cpu",maximum_dimer_ao=MAX_AO,
        ghost_convention="zero nuclear charge; no electrons; retain AO centre motion")

def _g_header(spec):
    return dict(_header(spec),schema=OUTPUT,gradient_units="hartree/bohr",force_sign="force = negative gradient",
        gradient_property="analytic fixed-geometry Boys–Bernardi interaction gradient",
        native_rhf_gradient_source_sha256=old.RHF_GRAD_SHA,native_rhf_scf_source_sha256=old.RHF_SCF_SHA,
        native_scf_conv_tol_hartree=old.ENERGY_TOL,native_scf_conv_tol_grad=old.GRAD_TOL)

def _shells(data, wanted):
    require(type(data) is list and len(data)==len(wanted),"basis does not reproduce frozen spherical shell count")
    for actual,exact in zip(data,wanted):
        old._keys(actual,("angular","kappa","exponents","coefficients"),"bad scientific basis shell shape")
        require(all(type(actual[k]) is int and actual[k]==exact[k] for k in ("angular","kappa")),
                "angular/kappa basis fingerprint differs")
        ex=old._vector(actual["exponents"],len(exact["exponents"]),"wrong basis primitive exponents")
        require(ex==exact["exponents"],"basis primitive exponent fingerprint differs")
        coeff=actual["coefficients"]
        require(type(coeff) is list and len(coeff)==len(ex),"wrong primitive contraction array")
        for a,e in zip(coeff,exact["coefficients"]):
            a=old._vector(a,len(e),"invalid finite basis contraction")
            require(max(abs(x-y) for x,y in zip(a,e))<2e-12,"basis contraction fingerprint differs")

def _models(spec,gto):
    import numpy as np
    pos=np.asarray(_pa(spec)); c=_charges(spec); sz=_count(spec)
    syms=[r["symbol"] for r in spec["atoms"]]
    basis={label:gto.basis.load(spec["basis"],s) for s in set(syms) for label in (s,"ghost-"+s)}
    offsets=np.cumsum([0,*sz])
    ref=None
    for role,(active,real) in _plans(spec).items():
        labels=[syms[i] if i in real else "ghost-"+syms[i] for i in active]
        mol=gto.M(atom=list(zip(labels,pos[active].tolist())),basis=basis,unit="Bohr",
                  spin=0,charge=0,cart=False,symmetry=False,max_memory=400,verbose=0,parse_arg=False)
        z=[c[i] if i in real else 0 for i in active]
        require(mol.cart is False and mol.spin==0 and mol.charge==0 and not mol.ecp and not mol.pseudo
                and mol.nelectron==sum(z) and mol.atom_charges().tolist()==z
                and mol.natm==len(active) and np.max(abs(mol.atom_coords()-pos[active]))<1e-10
                and abs(mol.energy_nuc()-_nuclear(spec,real))<2e-11,
                "native real/ghost charge, basis, geometry or spin identity differs")
        centres=[dict(id=i,symbol=syms[i],ghost=i not in real,coordinates_bohr=mol.atom_coord(j).tolist(),shells=[])
                 for j,i in enumerate(active)]
        ao_list=mol.aoslice_by_atom()[:,2:]
        require((ao_list[:,1]-ao_list[:,0]).tolist()==[sz[i] for i in active],"wrong AO-to-atom ownership")
        for sh in range(mol.nbas):
            owner=mol.bas_atom(sh)
            require(0<=owner<len(centres),"invalid shell owner")
            centres[owner]["shells"].append(dict(angular=mol.bas_angular(sh),kappa=mol.bas_kappa(sh),
                exponents=mol.bas_exp(sh).tolist(),coefficients=mol.bas_ctr_coeff(sh).tolist()))
        for j,i in enumerate(active):
            _shells(centres[j]["shells"],registry.BASIS[spec["basis"]][syms[i]]["shells"])
        inds=[j for i in active for j in range(offsets[i],offsets[i+1])]
        require(mol.nao_nr()==len(inds),"frozen native spatial basis dimension differs")
        ov=mol.intor_symmetric("int1e_ovlp");kin=mol.intor_symmetric("int1e_kin")
        if ref is None:ref=(ov,kin)
        take=np.ix_(inds,inds)
        v=np.zeros_like(ov)
        for i in real:
            with mol.with_rinv_origin(pos[i]):
                v-=c[i]*mol.intor_symmetric("int1e_rinv")
        actual=mol.intor_symmetric("int1e_nuc")
        errors=(old.maxabs(ov-ref[0][take]),old.maxabs(kin-ref[1][take]),old.maxabs(actual-v))
        low=float(np.linalg.eigvalsh(ov)[0])
        require(low>=1e-6 and errors[0]<=2e-10 and errors[1]<=2e-10 and errors[2]<=3e-9,
                "native basis subblocks, real-only nuclear attraction or overlap conditioning failed")
        report=dict(centres=centres,nuclear_charges=z,real_atom_ids=real,ao_centre_ids=active,
            electron_count=mol.nelectron,ao_count=mol.nao_nr(),nuclear_repulsion_hartree=float(mol.energy_nuc()),
            overlap_min_eigenvalue=low,ao_overlap_vs_full_block_max=errors[0],
            ao_kinetic_vs_full_block_max_hartree=errors[1],hcore_vs_real_nuclei_max_hartree=errors[2])
        yield role,mol,ov,kin+v,report

def _same_header(data,expected,fields):
    old._keys(data,(*expected,*fields),"wrong typed result scope or unknown extra receipt fields")
    for k,v in expected.items():
        require(type(data[k]) is type(v) and _json(data[k])==_json(v),"exact model or input id not reproduced: "+k)

def verify(spec,data):
    # Called by the shared physical gradient engine, and independently by frontend.
    spec=normalize(spec); head=_header(spec)
    derived=[x+"_hartree" for x in old.DERIVED]
    _same_header(data,head,("energies_hartree","calculation_audits",*derived))
    ens,rs=data["energies_hartree"],data["calculation_audits"]
    for d in (ens,rs):old._keys(d,ROLES,"all five model roles required")
    z=_charges(spec); sizes=_count(spec);p=_pa(spec)
    for role,(active,real) in _plans(spec).items():
        r=rs[role]
        old._number(ens[role],"bad role energy")
        old._keys(r,old.AUDIT_KEYS,"incomplete energy/AO audit")
        for k in old.AUDIT_NUMBERS:old._number(r[k],"nonfinite or boolean role scalar")
        ne=sum(z[i] for i in real);nao=sum(sizes[i] for i in active);no=ne//2
        require(r["converged"] is True and all(type(r[k]) is int and r[k]==v for k,v in
                (("electron_count",ne),("ao_count",nao),("n_occupied",no))),
                "wrong neutral singlet occupation or basis count")
        old._indices(r["nuclear_charges"],[z[i] if i in real else 0 for i in active],"real or ghost charge mismatch")
        old._indices(r["ao_centre_ids"],active,"wrong AO centre sequence")
        old._indices(r["real_atom_ids"],real,"wrong real atom sequence")
        require(abs(r["density_trace_electrons"]-ne)<1e-7 and
                abs(r["nuclear_repulsion_hartree"]-_nuclear(spec,real))<2e-11 and
                abs(math.fsum((r["electronic_energy_hartree"],r["nuclear_repulsion_hartree"],-ens[role])))<2e-9
                and r["overlap_min_eigenvalue"]>=1e-6,
                "RHF electron trace, overlap or energy decomposition differs")
        tests=dict(ao_overlap_vs_full_block_max=2e-10,ao_kinetic_vs_full_block_max_hartree=2e-10,
            hcore_vs_real_nuclei_max_hartree=3e-9,density_metric_idempotency_max=2e-8,
            frobenius_orbital_gradient=1e-8)
        require(all(0<=r[k]<=v for k,v in tests.items()),"nonstationary or wrong basis/nuclear operator")
        gap=r["homo_lumo_gap_hartree"]
        require((nao==no and gap is None) or (nao>no and old._number(gap,"wrong gap")>=.03),"RHF occupation gap missing")
        centres=r["centres"]
        require(type(centres) is list and len(centres)==len(active),"AO centre list missing")
        for i,a in zip(active,centres):
            old._keys(a,("id","symbol","ghost","coordinates_bohr","shells"),"wrong AO centre record")
            require(type(a["id"]) is int and a["id"]==i and a["ghost"] is (i not in real) and
                    a["symbol"]==spec["atoms"][i]["symbol"],"actual real or ghost AO centre identity differs")
            pos=old._vector(a["coordinates_bohr"],3,"wrong AO centre coordinates")
            require(max(abs(x-y) for x,y in zip(pos,p[i]))<=1e-10,"AO coordinates differ")
            _shells(a["shells"],registry.BASIS[spec["basis"]][a["symbol"]]["shells"])
    for side in ("A","B"):
        require(ens["monomer_"+side+"_dimer_basis"]<=ens["monomer_"+side+"_own"]+2e-8,
                "ghost monomer failed variational closure")
    for k,v in _derived(ens).items():
        require(abs(old._number(data[k],"bad BSSE energy")-v)<2e-11,"derived CP energy signs differ")
    return data

def verify_gradient(spec,data):
    spec=normalize(spec)
    _same_header(data,_g_header(spec),old.TOP_KEYS)
    verify(spec,dict(_header(spec),energies_hartree=data["energies_hartree"],calculation_audits=data["calculation_audits"],
                     **{k+"_hartree":data[k+"_hartree"] for k in old.DERIVED}))
    roles=data["roles"];old._keys(roles,ROLES,"all role gradients missing")
    n=len(spec["atoms"]);pos=_pa(spec);z=_charges(spec);g={};drop={}
    for role,(active,real) in _plans(spec).items():
        a=roles[role]; old._keys(a,old.ROLE_KEYS,"all typed signed-gradient terms required")
        ar=data["calculation_audits"][role]; no=ar["n_occupied"];nao=ar["ao_count"]
        ghosts=[k for k in active if k not in real]
        for k,idx in (("ao_centre_ids",active),("real_atom_ids",real),("ghost_atom_ids",ghosts)):
            old._indices(a[k],idx,"AO/real/ghost gradient order differs")
        cur=old._vector(a["local_real_restricted_curvature_eigenvalues_hartree"],(nao-no)*no,"bad restricted Hessian")
        require(cur==sorted(cur) and (not cur or cur[0]>=old.CURVATURE_FLOOR)
                and 0<=old._number(a["fock_canonical_max_hartree"],"bad Fock residual")<1e-8,
                "local orbital stability or stationarity absent")
        grad=old._array(a["atom_major_gradient_hartree_per_bohr"],n,"malformed all-centre gradient")
        require(all(grad[j]==[0.,0.,0.] for j in range(n) if j not in active),"nonzero omitted basis row")
        g[role]=grad
        drop[role]=[[0.,0.,0.] if i in ghosts else row for i,row in enumerate(grad)]
        terms=a["dense_terms_on_ao_centre_ids_hartree_per_bohr"]
        old._keys(terms,old.GRADIENT_COMPONENTS,"wrong signed AO gradient component set")
        terms={k:old._array(m,len(active),"nonfinite/wrong gradient component") for k,m in terms.items()}
        ext=[[math.fsum(v[j][d] for v in terms.values()) for d in range(3)] for j in range(len(active))]
        for j,i in enumerate(active):
            nucleus=terms["real_nuclei_repulsion"][j]
            require(old._maxdiff((nucleus,),(old._nuclear_grad(pos,i,real,z),))<2e-10,
                    "real-only nuclear-repulsion derivative does not reproduce")
            if i in ghosts:
                require(nucleus==terms["attraction_nucleus_motion"][j]==[0.,0.,0.],
                        "ghost cannot have a nuclear-source derivative")
        metrics=(("analytic_dense_max_hartree_per_bohr",old._maxdiff(ext,[grad[i] for i in active]),old.NATIVE_DENSE),
                 ("gradient_translation_max_hartree_per_bohr",old._translation(grad),old.RIGID_TOL),
                 ("torque_max_hartree",old._torque(pos,grad),old.RIGID_TOL))
        require(all(0<=old._number(a[k],"bad residual")<cap and c<cap and abs(c-a[k])<2e-10 for k,c,cap in metrics),
                "analytic/dense gradient or rigid covariance did not replay")
    d,a0,b0,a,b=(g[k] for k in ROLES); c=old._difference(d,a,b)
    combo=dict(uncorrected_interaction=old._difference(d,a0,b0),bsse_correction=old._four(a0,b0,a,b),counterpoise_interaction=c)
    target=data["combined_gradients_hartree_per_bohr"];old._keys(target,old.DERIVED,"wrong gradient combination keys")
    for k,m in combo.items():require(old._maxdiff(m,old._array(target[k],n,"nonfinite derived gradient"))<2e-10,
                                    "derived signed CP gradient mismatch")
    F=old._array(data["counterpoise_force_hartree_per_bohr"],n,"nonfinite force")
    require(old._maxdiff(F,[[-v for v in row] for row in c])<2e-10
            and old._translation(c)<3*old.RIGID_TOL and old._torque(pos,c)<3*old.RIGID_TOL,
            "CP force sign or total rigid covariance differs")
    miss=old._difference(drop[ROLES[0]],drop[ROLES[3]],drop[ROLES[4]])
    require(old._maxdiff(miss,old._array(data["deliberately_dropped_ghost_gradient_hartree_per_bohr"],n,"bad comparison"))<2e-10,
            "drop-ghost diagnostic does not reproduce")
    return data

def _worker(job,output):
    try:
        legacy=old._legacy()
        spec=normalize(old._read(job,old.MAX_REQUEST,legacy))
        m=sys.modules[__name__]
        result=old._physical(spec,m,header=_g_header(spec))
        out=dict(ok=True,data=verify_gradient(spec,result))
    except ImportError:
        out=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="Pinned PySCF gradient backend unavailable"))
    except _error as e:
        out=dict(ok=False,error=dict(code=e.code,message=str(e)[:500]))
    except (RuntimeError,TypeError,ValueError,KeyError,IndexError,MemoryError):
        out=dict(ok=False,error=dict(code="E_COMPUTE",message="general CP worker refused model or numerical evidence"))
    Path(output).write_bytes(_json(out))
    return 0 if out["ok"] else 1

def run(task,*,pyscf_python=None,timeout=120):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith(("linux", "win")) and type(timeout) in (int,float) and 1<=timeout<=180,
            "general CP gradient requires CPU and a 1–180 second timeout","E_USAGE")
    legacy=old._legacy()
    try:
        raw=old._read(task,old.MAX_REQUEST,legacy) if isinstance(task,(str,os.PathLike)) else task
    except (ValueError,TypeError,OSError) as e:
        old.fail("E_INPUT",str(e)[:500])
    spec=normalize(raw)
    try:
        py=pyscf_executable(pyscf_python)
    except (OSError,ValueError,TypeError):
        old.fail("E_ENGINE_MISSING","cannot execute selected general CP backend")
    with tempfile.TemporaryDirectory(prefix="molviz-general-counterpoise-gradient-") as w:
        root=Path(w);job,reply,config=(root/x for x in ("request.json","result.json","pyscf_config.py"))
        job.write_bytes(_json(spec));config.write_text("# stock PySCF",encoding="ascii")
        env=dict(PATH=os.environ.get("PATH",os.defpath),HOME=w,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                 MKL_NUM_THREADS="1",PYSCF_CONFIG_FILE=str(config),PYSCF_TMPDIR=w,TMPDIR=w)
        try:
            q=subprocess.run([py,"-I","-B",str(Path(__file__).resolve()),"--worker-v1",str(job),str(reply)],
                 cwd=w,env=env,timeout=timeout,check=False,stdin=subprocess.DEVNULL,
                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            old.fail("E_TIMEOUT","general CP gradient worker timed out")
        except OSError:
            old.fail("E_ENGINE_MISSING","cannot execute selected general CP backend")
        try:
            data=old._read(reply,MAX_RECEIPT,legacy,private_receipt=True)
            require(type(data) is dict and type(data.get("ok")) is bool,"wrong worker envelope")
            if data["ok"]:
                old._keys(data,("ok","data"),"uncommitted general CP success envelope")
                require(q.returncode==0,"uncommitted general CP gradient result")
                return verify_gradient(spec,data["data"])
            old._keys(data,("ok","error"),"uncommitted general CP failure envelope")
            error=data["error"]
            old._keys(error,("code","message"),"malformed general CP worker error")
            require(q.returncode==1 and type(error["code"]) is str and error["code"] in old.ERROR_CODES
                 and type(error["message"]) is str and 0<len(error["message"])<=500,"unreadable worker status")
            old.fail(error["code"],error["message"])
        except _error:
            raise
        except (OSError,ValueError,TypeError,KeyError,IndexError):
            old.fail("E_COMPUTE","general CP gradient receipt failed validation")

if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker-v1":
        raise SystemExit("internal general counterpoise-gradient worker requires --worker-v1 INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))

