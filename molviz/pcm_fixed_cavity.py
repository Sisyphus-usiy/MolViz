"""Closed-shell fixed-cavity electrostatic solvation and apparent surface charge."""
from __future__ import annotations
import math

OPTION = FIELD = "pcm_fixed_cavity"
SCHEMA = "molviz.rhf-cpcm-fixed-cavity/1"
BACKEND = "2.15.1"
BOHR_A = .52917721092
RULES = {50:11,110:17,194:23,302:29}
# PySCF 2.15.1 built-in all-electron spherical contractions, Z = 1..18.
# These are preflight dimensions, not a geometry or molecule allowlist.
Z = {s:i for i,s in enumerate("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split(),1)}
SIZES = {"STO-3G":(1,)*2+(5,)*8+(9,)*8,
         "cc-pVDZ":(5,)*2+(14,)*8+(18,)*8,
         "def2-SVP":(5,)*2+(9,)*2+(14,)*6+(15,)+(18,)*7}
MAX_AO = 48
MAX_PATCHES = 906   # original pre-pruning maximum: 3 x 302
WIDTH_FACTOR = {50:4.89250673295,110:4.90101060987,194:4.90337644248,302:4.90498088169}

def _basis(name):
    key = str(name).strip().lower().replace("-", "")
    for label in SIZES:
        if key == label.lower().replace("-", ""):
            return label
    raise ValueError("fixed-cavity C-PCM requires spherical STO-3G, cc-pVDZ or def2-SVP")
SCF_TOL = 1e-12
SCF_GRAD_TOL = 1e-8
MAX_CYCLE = 120
ETOL = 2e-8
BTOL = 1e-9
ORBTOL = 2e-8
GAP = 1e-4
PUBLIC = {OPTION,"solvent","device","df","allow_cpu_fallback"}


def num(x):
    return type(x) in (int,float) and math.isfinite(x)


def request(options, engine, job, method):
    if OPTION not in options:
        return None
    if engine!="pyscf" or job!="sp" or str(method).strip().upper() not in {"HF","RHF"}:
        raise ValueError("pcm_fixed_cavity requires a PySCF restricted HF single point")
    v=options[OPTION]
    if not isinstance(v,dict) or set(v)!={"radii_angstrom","lebedev_points"}:
        raise ValueError("pcm_fixed_cavity requires radii_angstrom and lebedev_points")
    rad,ng=v["radii_angstrom"],v["lebedev_points"]
    if (not isinstance(rad,dict) or not rad or set(rad).difference(Z)
            or not all(num(x) and .8<=x<=3.5 for x in rad.values())):
        raise ValueError("cavity requires explicit radii for each element (H through Ar) in 0.8–3.5 Å")
    if type(ng) is not int or ng not in RULES:
        raise ValueError("lebedev_points must be 50, 110, 194 or 302")
    return dict(radii_angstrom={s:float(r) for s,r in sorted(rad.items())},lebedev_points=ng)


def native(cavity):
    return {OPTION:cavity,"df":False,"conv_tol":SCF_TOL,"max_cycle":MAX_CYCLE}


def scope(options, cavity, solvent, platform, device, basis, charge, mult, atoms, *, raw=True):
    if not platform.startswith(("linux", "win")) or device!="cpu":
        raise ValueError("fixed-cavity C-PCM requires CPU")
    if raw:
        if set(options)-PUBLIC:
            raise ValueError("unsupported fixed-cavity C-PCM options: "+", ".join(sorted(set(options)-PUBLIC)))
        s=options.get("solvent")
        if (not isinstance(s,dict) or set(s)!={"model","eps"} or s.get("model")!="C-PCM"
                or not num(s.get("eps"))):
            raise ValueError('fixed-cavity C-PCM requires solvent={"model":"C-PCM","eps":number}')
    else:
        controls=native(cavity)
        if (set(options)-set(controls)-{"device","allow_cpu_fallback"} or
            any(options.get(k,v)!=v or type(options.get(k,v)) is not type(v)
                for k,v in controls.items() if k!=OPTION)):
            raise ValueError("invalid fixed-cavity C-PCM native controls")
    if (str(options.get("device","cpu")).strip().lower()!="cpu"
            or options.get("allow_cpu_fallback",False) is not False or options.get("df",False) is not False):
        raise ValueError("fixed-cavity C-PCM requires conventional CPU integrals without fallback")
    if (not isinstance(solvent,dict) or set(solvent)!={"model","eps"} or solvent.get("model")!="C-PCM"
            or not num(solvent.get("eps")) or not 1<=solvent["eps"]<=120):
        raise ValueError("fixed-cavity C-PCM requires explicit static dielectric in 1–120")
    label=_basis(basis)
    if (type(charge) is not int or charge not in (-1,0,1)
            or type(mult) is not int or mult!=1):
        raise ValueError("fixed-cavity C-PCM requires an all-electron RHF singlet, charge −1/0/+1")
    if (not isinstance(atoms,(tuple,list)) or not atoms or len(atoms)*cavity["lebedev_points"]>MAX_PATCHES or
            any(not isinstance(a,(tuple,list)) or len(a)!=4 or not isinstance(a[0],str) or a[0] not in Z
                or not all(num(x) and abs(x)<=100 for x in a[1:]) for a in atoms)):
        raise ValueError("fixed-cavity C-PCM requires a finite H–Ar geometry in Å with at most 906 unpruned cavity points")
    if any(math.dist(a[1:],b[1:])<.55 for i,a in enumerate(atoms) for b in atoms[:i]):
        raise ValueError("fixed-cavity C-PCM requires centers at least 0.55 Å apart")
    symbols=[a[0] for a in atoms]
    if set(cavity["radii_angstrom"])!=set(symbols):
        raise ValueError("cavity radii must cover exactly the elements in the molecule")
    n=sum(SIZES[label][Z[s]-1] for s in symbols)
    if n>MAX_AO:
        raise ValueError("fixed-cavity C-PCM requires at most 48 spherical AOs")
    ne=sum(Z[s] for s in symbols)-charge
    if ne<2 or ne%2 or n<=ne//2:
        raise ValueError("fixed-cavity C-PCM requires occupied and virtual spatial orbitals")
    # Keep legacy STO-3G prepared and output receipts byte-compatible.
    return dict(**({} if label=="STO-3G" else {"basis":label}),
                cavity=cavity,dielectric=float(solvent["eps"]),charge=charge,nao=n,nelec=ne,
                symbols=symbols,coordinates_angstrom=[list(map(float,a[1:])) for a in atoms])


def _orb(mf,F,D,S,ne):
    import numpy as np
    n=len(D); occ=np.asarray(mf.mo_occ); eps=np.asarray(mf.mo_energy)
    C=np.asarray(mf.mo_coeff); no=ne//2
    if (not mf.converged or not math.isfinite(float(mf.e_tot)) or occ.tolist()!=[2.]*no+[0.]*(n-no)
            or eps.shape!=(n,) or np.iscomplexobj(eps) or not np.isfinite(eps).all()
            or any(a.shape!=(n,n) or np.iscomplexobj(a) or not np.isfinite(a).all() for a in (F,D,S,C))):
        raise ArithmeticError("fixed-cavity C-PCM missing valid closed-shell RHF")
    trace=float(np.einsum("ij,ji->",D,S))
    comm=float(np.max(abs(F@D@S-S@D@F)))
    orth=float(np.max(abs(C.T@S@C-np.eye(n))))
    idem=float(np.max(abs(D@S@D-2*D)))
    gap=float(eps[no:].min()-eps[:no].max())
    if max(abs(trace-ne),comm,orth,idem)>ORBTOL or gap<GAP:
        raise ArithmeticError("fixed-cavity C-PCM orbital stationarity or occupation check failed")
    return dict(density_ao=D.tolist(),trace_density_overlap=trace,rhf_residual_max_hartree=comm,
                gap_hartree=gap,scf_cycles=int(mf.cycles),converged=True)


def _surface(ws):
    keys=dict(coordinates_bohr="grid_coords",normals="norm_vec",patch_area_bohr2="area",
              angular_weight_sr="weights",gaussian_width_inv_bohr="charge_exp",swig_switch="switch_fun")
    p={k:ws.surface[v].tolist() for k,v in keys.items()}
    p["atom_indices"]=[i for i,(l,r) in enumerate(ws.surface["gslice_by_atom"]) for _ in range(l,r)]
    return p


def _point(ws,D,epsilon):
    import numpy as np
    e,V=ws.kernel(D)
    c=ws._intermediates
    q=np.array(c["q_sym"],copy=True)
    v=np.array(c["v_grids"],copy=True)
    S=np.asarray(c["S"]); V=np.asarray(V)
    n=len(ws.surface["grid_coords"])
    if (q.shape!=(n,) or v.shape!=(n,) or S.shape!=(n,n)
            or any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (q,v,S,V))
            or float(np.max(abs(S-S.T)))>1e-12):
        raise ValueError("invalid C-PCM boundary matrix")
    res=float(np.max(abs(S@q+(1-1/epsilon)*v)))
    e=float(e)
    if (res>BTOL or not num(e) or e>ETOL or abs(e-.5*float(q@v))>ETOL
            or (epsilon==1 and float(np.max(abs(q)))>BTOL)):
        raise ValueError("C-PCM boundary, half-interaction energy or no-screening check failed")
    return dict(apparent_charge_e=q.tolist(),solute_potential_au=v.tolist(),
                total_apparent_charge_e=float(q.sum()),reaction_field_energy_hartree=e,
                boundary_residual_max_au=res),V


def solve(mf,mol,want):
    import numpy as np
    import pyscf
    from pyscf import scf
    from pyscf.solvent import pcm
    if pyscf.__version__!=BACKEND:
        raise ValueError("fixed-cavity C-PCM requires PySCF "+BACKEND)
    ws=getattr(mf,"with_solvent",None)
    eps=want["dielectric"]; ne=want["nelec"]
    if (type(ws) is not pcm.PCM or ws.method!="C-PCM" or ws.eps!=eps or getattr(mf,"with_df",None) is not None
            or mol.spin!=0 or mol.has_ecp() or mol.nelectron!=ne or mol.nao_nr()!=want["nao"]
            or mol.charge!=want["charge"] or mol.cart is not False
            or _basis(mol.basis)!=want.get("basis","STO-3G")
            or not np.allclose(mol.atom_coords(unit="Angstrom"),want["coordinates_angstrom"],atol=1e-10,rtol=0)
            or [mol.atom_pure_symbol(i) for i in range(mol.natm)]!=want["symbols"]):
        raise ValueError("actual native C-PCM RHF Hamiltonian differs from requested scope")
    rad=pcm.modified_Bondi.copy()
    for s,r in want["cavity"]["radii_angstrom"].items():
        rad[Z[s]]=r/BOHR_A
    ws.radii_table=rad
    ws.lebedev_order=RULES[want["cavity"]["lebedev_points"]]
    ws.surface_discretization_method="SWIG"
    ws.frozen=False
    ws.equilibrium_solvation=True
    gas=scf.RHF(mol)
    for m in (gas,mf):
        m.chkfile=None
        m.conv_tol=SCF_TOL; m.conv_tol_grad=SCF_GRAD_TOL; m.max_cycle=MAX_CYCLE
    e0=float(gas.kernel())
    if not gas.converged or not num(e0):
        raise ArithmeticError("fixed-cavity C-PCM independent vacuum RHF did not converge")
    d0=np.asarray(gas.make_rdm1()); ov=np.asarray(gas.get_ovlp())
    ws.build()
    surface=_surface(ws)
    p0,_=_point(ws,d0,eps)
    p0.update(_orb(gas,gas.get_fock(dm=d0),d0,ov,ne))
    e1=float(mf.kernel(dm0=d0.copy()))
    if not mf.converged or not num(e1):
        raise ArithmeticError("fixed-cavity C-PCM immersed RHF did not converge")
    d1=np.asarray(mf.make_rdm1())
    applied=float(mf.scf_summary["e_solvent"])
    p1,V=_point(ws,d1,eps)
    if (surface!=_surface(ws) or ws.frozen or ws.method!="C-PCM" or ws.eps!=eps
            or ws.equilibrium_solvation is not True):
        raise ValueError("fixed cavity or C-PCM response changed during RHF")
    p1.update(_orb(mf,gas.get_fock(dm=d1)+V,d1,ov,ne))
    no=ne//2
    branch=float(np.linalg.svd(gas.mo_coeff[:,:no].T@ov@mf.mo_coeff[:,:no],compute_uv=False).min())
    e_g1=float(gas.energy_tot(dm=d1))
    for p,g in ((p0,e0),(p1,e_g1)):
        p["gas_hamiltonian_energy_hartree"]=g
        p["fixed_density_cpcm_total_hartree"]=g+p["reaction_field_energy_hartree"]
    data=dict(schema=SCHEMA,model="C-PCM",surface_discretization="SWIG",pyscf_version=BACKEND,
              scf_reference="RHF",equilibrium=True,electrostatic_only=True,
              **{"basis":"STO-3G",**want},surface=surface,vacuum_density=p0,relaxed_density=p1,occupied_overlap_min=branch,
              vacuum_energy_hartree=e0,cpcm_energy_hartree=e1,
              delta_electrostatic_solvation_hartree=e1-e0,
              gas_hamiltonian_reorganization_hartree=e_g1-e0,
              relaxation_on_cpcm_functional_hartree=e1-p0["fixed_density_cpcm_total_hartree"],
              applied_scf_reaction_field_energy_hartree=applied)
    verify(data,want,e1)
    return data


def verify(data,want,total):
    """Recheck model, fixed per-atom surface geometry and public energy closure."""
    def require(ok,problem):
        if not ok:
            raise ValueError("fixed-cavity C-PCM "+problem)
    def close(v,w,tol=ETOL):
        return num(v) and num(w) and abs(v-w)<=tol
    def vector(v,n):
        return isinstance(v,list) and len(v)==n and all(num(x) for x in v)
    tags=dict(schema=SCHEMA,model="C-PCM",surface_discretization="SWIG",pyscf_version=BACKEND,
              basis=want.get("basis","STO-3G"),scf_reference="RHF",equilibrium=True,electrostatic_only=True)
    require(isinstance(data,dict) and all(type(data.get(k)) is type(v) and data[k]==v
              for k,v in {**want,**tags}.items()),"model receipt mismatch")
    cav=data.get("surface")
    require(isinstance(cav,dict) and isinstance(cav.get("atom_indices"),list),"missing surface")
    indices=cav["atom_indices"]; m=len(indices); na=len(want["symbols"])
    ng=want["cavity"]["lebedev_points"]; n=want["nao"]
    require(1<=m<=ng*na and all(type(i) is int and 0<=i<na for i in indices)
            and all(indices.count(i)<=ng for i in range(na)),"exceeds surface cap")
    for k in ("coordinates_bohr","normals"):
        require(isinstance(cav.get(k),list) and len(cav[k])==m and all(vector(x,3) for x in cav[k]),
                "invalid coordinates/normals")
    for k in ("patch_area_bohr2","angular_weight_sr","gaussian_width_inv_bohr","swig_switch"):
        require(vector(cav.get(k),m),f"invalid surface fields ({k})")
    for j,i in enumerate(indices):
        rb=want["cavity"]["radii_angstrom"][want["symbols"][i]]/BOHR_A
        center=want["coordinates_angstrom"][i]
        normal=cav["normals"][j]; xyz=cav["coordinates_bohr"][j]
        a,w,xi,s=(cav[k][j] for k in ("patch_area_bohr2","angular_weight_sr","gaussian_width_inv_bohr","swig_switch"))
        require(abs(math.hypot(*normal)-1)<=1e-10
                and math.dist(xyz,[x/BOHR_A+rb*b for x,b in zip(center,normal)])<1e-8
                and 0<a and 0<w<=4*math.pi and 0<xi and 0<s<=1+1e-12
                and close(a,w*rb**2*s,1e-9),"surface radius/weights disagree with declared geometry")
        # Reconstruct the SWIG attenuation from the explicit radii and the
        # other atomic centres. This catches mislabeled widths/surface factors
        # even when the cached patch areas are made internally self-consistent.
        taper=1.
        for other,(sym,site) in enumerate(zip(want["symbols"],want["coordinates_angstrom"])):
            if i==other:
                continue
            radius=want["cavity"]["radii_angstrom"][sym]/BOHR_A
            width=radius*math.sqrt(14./ng)
            inner=radius-(.5+radius/width-math.sqrt((radius/width)**2-1./28))*width
            u=(math.dist(xyz,[r/BOHR_A for r in site])-inner)/width
            taper*=0. if u<1e-8 else (1. if u>=1. else u**3*(10.-15.*u+6.*u**2))
        require(close(xi,WIDTH_FACTOR[ng]/(rb*math.sqrt(w)),1e-10)
                and close(s,taper,1e-10) and w*s>1e-16,"surface Gaussian width or SWIG factor mismatch")
    if na==1:
        require(m==ng and all(close(s,1.,1e-12) for s in cav["swig_switch"])
                and close(math.fsum(cav["angular_weight_sr"]),4*math.pi,1e-9),"single sphere quadrature incomplete")
    p0=data.get("vacuum_density"); p1=data.get("relaxed_density")
    for point in (p0,p1):
        require(isinstance(point,dict) and point.get("converged") is True and
                type(point.get("scf_cycles")) is int and 0<=point["scf_cycles"]<=MAX_CYCLE
                and close(point.get("trace_density_overlap"),want["nelec"],ORBTOL)
                and num(point.get("rhf_residual_max_hartree")) and 0<=point["rhf_residual_max_hartree"]<=ORBTOL
                and num(point.get("gap_hartree")) and point["gap_hartree"]>=GAP,"missing valid RHF point")
        dens=point.get("density_ao")
        require(isinstance(dens,list) and len(dens)==n and all(vector(row,n) for row in dens)
                and max(abs(dens[i][j]-dens[j][i]) for i in range(n) for j in range(n))<=ORBTOL,
                "invalid density matrix")
        q=point.get("apparent_charge_e"); v=point.get("solute_potential_au")
        require(vector(q,m) and vector(v,m) and
                close(point.get("total_apparent_charge_e"),math.fsum(q),BTOL)
                and close(point.get("reaction_field_energy_hartree"),.5*math.fsum(x*y for x,y in zip(q,v)))
                and point["reaction_field_energy_hartree"]<=ETOL
                and num(point.get("boundary_residual_max_au"))
                and 0<=point["boundary_residual_max_au"]<=BTOL,"invalid apparent charge or discrete reaction energy")
        if want["dielectric"]==1:
            require(max(map(abs,q))<=BTOL,"nonzero apparent charge for dielectric 1")
        g=point.get("gas_hamiltonian_energy_hartree")
        require(num(g) and close(point.get("fixed_density_cpcm_total_hartree"),g+point["reaction_field_energy_hartree"]),
                "inconsistent gas and reaction components")
    e0=p0["gas_hamiltonian_energy_hartree"]; e1=p1["fixed_density_cpcm_total_hartree"]
    r=p1["gas_hamiltonian_energy_hartree"]-e0
    relax=e1-p0["fixed_density_cpcm_total_hartree"]
    overlap=data.get("occupied_overlap_min")
    require(num(overlap) and .9<=overlap<=1+ORBTOL and r>=-ETOL and relax<=ETOL
            and close(total,e1) and close(data.get("cpcm_energy_hartree"),total)
            and close(data.get("vacuum_energy_hartree"),e0) and close(data.get("delta_electrostatic_solvation_hartree"),total-e0)
            and close(data.get("gas_hamiltonian_reorganization_hartree"),r)
            and close(data.get("relaxation_on_cpcm_functional_hartree"),relax)
            and close(data.get("applied_scf_reaction_field_energy_hartree"),p1["reaction_field_energy_hartree"]),
            "fixed-density/relaxed energy cycle did not close")
    if want["dielectric"]==1:
        require(close(total,e0),"dielectric-1 energy did not reproduce vacuum")
