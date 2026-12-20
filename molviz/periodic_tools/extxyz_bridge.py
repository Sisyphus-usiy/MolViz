#!/usr/bin/env python3
"""Conservative standalone periodic Extended XYZ reader and canonical export bridge."""
import argparse,hashlib,json,math,os,re,sys,unicodedata
from pathlib import Path
SCHEMA="molviz.periodic-extxyz-inspection/1"
OLD_PHONON_SCHEMA="molviz.real-harmonic-displacement-export/1"
L_ANG="angstrom"
P1="species:S:1:pos:R:3"
P2="species:S:1:pos:R:3:atom_id:I:1"
MAX_BYTES=4*2**20; MAX_ATOMS=128; MAX_FRAMES=241; MAX_LINE=3072; MAX_METADATA=20
MIN_VOLUME_A3=1e-6; MAX_LATTICE_A=1e4; MAX_POS_A=1e5; ZERO_TOL=2e-8
C_CM_S=29979245800.0
HEX=re.compile(r"[0-9a-f]{64}\Z")
REAL=re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
INT=re.compile(r"(?:0|[1-9][0-9]*)\Z")
SIGNED_INT=re.compile(r"(?:0|-[1-9][0-9]*|[1-9][0-9]*)\Z")
KEY=re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,31}")
SYMBOLS=set("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split())
FIELDS={"Lattice","Properties","pbc","units","time_unit","title","comment","frame","status","q_index","time_fs"}
STATIC_BASE={"imaginary_static_only","unresolved_static_only","positive_static"}
STATIC=STATIC_BASE|{"selected_cluster_"+s for s in STATIC_BASE}
DYN="stable_harmonic_display"
STATUS=STATIC|{DYN}
class Refusal(ValueError):
    def __init__(self,code,reason):self.code=code;super().__init__(reason)
def ck(ok,code,msg):
    if not ok:raise Refusal(code,msg)
def sha(x):return hashlib.sha256(x).hexdigest()
def dump(x):return (json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
def numbers(xs,n):
    return isinstance(xs,(list,tuple)) and len(xs)==n and all(type(x) in (int,float) and math.isfinite(x) for x in xs)
def parse_real(x,limit,kind):
    ck(len(x)<=40 and REAL.fullmatch(x),"E_NUMBER",f"invalid {kind} number")
    r=float(x)
    ck(math.isfinite(r) and abs(r)<=limit,"E_NUMBER",f"nonfinite or excessive {kind}")
    return r
def small_int(x,ma,kind,signed=False):
    pattern=SIGNED_INT if signed else INT
    ck(len(x)<=11 and pattern.fullmatch(x),"E_SCHEMA",f"invalid {kind} integer")
    r=int(x)
    ck(abs(r)<=ma,"E_SCHEMA",f"excessive {kind} integer")
    return r
def safe_value(v,k):
    lim=580 if k=="Lattice" else 220
    ck(len(v)<=lim and not any(unicodedata.category(c).startswith("C") for c in v),
       "E_METADATA",f"unsupported size/control character in {k}")
    return v
def header(s):
    """Explicit contiguous key=value scanner; supported quote escapes are quote/backslash only."""
    d={};l=len(s);i=0
    while i<l:
        while i<l and s[i] in " \t":i+=1
        if i==l:break
        ck(len(d)<MAX_METADATA,"E_METADATA","too many metadata attributes")
        m=KEY.match(s,i)
        ck(m is not None,"E_METADATA","bad metadata key")
        k=m[0];i=m.end()
        ck(i<l and s[i]=="=","E_METADATA",f"missing '=' after {k}")
        ck(k in FIELDS or k.startswith("meta_") and len(k)>5,"E_METADATA",f"unsupported or ambiguous metadata key {k}")
        ck(k not in d,"E_METADATA",f"duplicate metadata key {k}")
        i+=1
        ck(i<l and s[i] not in " \t","E_METADATA",f"no value for {k}")
        if s[i]=='"':
            i+=1;v=[];closed=False
            while i<l:
                c=s[i];i+=1
                if c=='"':closed=True;break
                if c=="\\":
                    ck(i<l and s[i] in '"\\',"E_METADATA","unsupported quoted escape")
                    c=s[i];i+=1
                v.append(c)
            ck(closed and (i==l or s[i] in " \t"),"E_METADATA","unterminated quote or missing separator")
            j="".join(v)
        else:
            e=i
            while i<l and s[i] not in " \t":i+=1
            j=s[e:i]
            ck(not any(c in j for c in '"\'\\=[]{}'),"E_METADATA",f"unsupported unquoted value syntax for {k}")
        d[k]=safe_value(j,k)
    return d
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def norm(a):return math.sqrt(dot(a,a))
def frame_recip(A):
    cc=[cross(A[1],A[2]),cross(A[2],A[0]),cross(A[0],A[1])]
    det=dot(A[0],cc[0])
    ck(abs(det)>=MIN_VOLUME_A3,"E_CELL","singular or effectively zero-volume cell")
    inv=[tuple(x/det for x in v) for v in cc]
    k=math.sqrt(sum(dot(v,v) for v in A)*sum(dot(v,v) for v in inv))
    ck(math.isfinite(k) and k<=1e5,"E_CELL","cell conditioning out of robust supported range")
    return inv
def raw_is_safe(b):
    ck(len(b)<=MAX_BYTES,"E_RESOURCE","Extended XYZ exceeds byte cap")
    s=b.decode("utf-8").replace("\r\n","\n")
    ck(all(c in "\t\n" or not unicodedata.category(c).startswith("C") for c in s),
       "E_METADATA","unsupported control character, bare carriage return or format mark")
    a=s.split("\n")
    ck(all(len(z)<=MAX_LINE for z in a),"E_RESOURCE","an XYZ line exceeds the bounded length")
    return a
def load_checked(path,expected,max_size,essential=False):
    p=Path(path)
    ck(p.is_file() and p.stat().st_size<=max_size,"E_RESOURCE","not a bounded regular file")
    if essential:ck(type(expected) is str and HEX.fullmatch(expected),"E_SOURCE","explicit SHA256 required for this sidecar")
    b=p.read_bytes()
    ck(len(b)<=max_size,"E_RESOURCE","input changed size beyond read limit")
    if expected is not None:ck(type(expected) is str and HEX.fullmatch(expected) and sha(b)==expected,"E_SOURCE","input bytes do not match the expected SHA256")
    return b
def parse_sidecar(b,sig):
    ck(type(sig) is str and HEX.fullmatch(sig) and sha(b)==sig,"E_SOURCE","unverified sidecar bytes")
    def uq(x):
        a={}
        for k,v in x:
            ck(k not in a,"E_SOURCE","duplicate key in phonon sidecar")
            a[k]=v
        return a
    r=json.loads(b,object_pairs_hook=uq,
        parse_constant=lambda u:(_ for _ in ()).throw(Refusal("E_SOURCE","nonfinite phonon sidecar metadata")))
    ck(type(r) is dict and r.get("schema")==OLD_PHONON_SCHEMA
       and type(r.get("source_sha256")) is str and HEX.fullmatch(r["source_sha256"])
       and type(r.get("status")) is str and r["status"] in STATUS,
       "E_SOURCE","unsupported phonon sidecar schema or provenance")
    return r
def parse(b,*,assume_angstrom=False,sidecar=None,sidecar_sha256=None,require_periodic_closure=False):
    source=sidecar is not None
    s=parse_sidecar(sidecar,sidecar_sha256) if source else None
    lines=raw_is_safe(b);i=0;out=[];species=None;ids=None;format0=None;unit_flags=[]
    while i<len(lines):
        while i<len(lines) and not lines[i].strip():i+=1
        if i>=len(lines):break
        ck(len(out)<MAX_FRAMES,"E_RESOURCE","too many XYZ frames")
        frame_no=len(out)
        t=lines[i].strip();i+=1
        n=small_int(t,MAX_ATOMS,"atom count")
        ck(n>0,"E_SCHEMA","XYZ frame must not be empty")
        ck(i<len(lines) and i+n<len(lines),"E_TRUNCATED",f"truncated frame {frame_no}")
        m=header(lines[i]);i+=1
        ck({"Lattice","Properties","pbc"}<=set(m),"E_METADATA","explicit Lattice, Properties and pbc required for every frame")
        ll=m.pop("Lattice").split()
        ck(len(ll)==9,"E_CELL","Lattice must contain exactly three rows / nine scalars")
        z=[parse_real(x,MAX_LATTICE_A,"lattice") for x in ll]
        A=[z[j:j+3] for j in (0,3,6)];frame_recip(A)
        props=m.pop("Properties")
        ck(props in (P1,P2),"E_PROPERTIES","only species:S:1:pos:R:3 or additional atom_id:I:1 supported (no silent column dropping)")
        fl=m.pop("pbc").split()
        ck(len(fl)==3 and all(x in ("T","F") for x in fl),"E_METADATA","pbc must provide exactly three T/F flags")
        pbc=[x=="T" for x in fl];Pflag=m.pop("units",None)
        ck(len(m)<=MAX_METADATA-4,"E_METADATA","metadata leaves no room for explicit canonical length units")
        ck(Pflag in (None,L_ANG),"E_UNITS","only explicit angstrom coordinates are supported, never silently converted")
        ck(Pflag==L_ANG or assume_angstrom or source,"E_UNITS","missing units; provide --assume-angstrom or the matching pinned phonon sidecar")
        unit_flags.append(Pflag is not None)
        ck(out==[] or (out[0]["pbc"]==pbc and props==format0),"E_IDENTITY","PBC axis flags or atomic property schema changed between frames")
        if "frame" in m:m["frame"]=small_int(m["frame"],MAX_FRAMES-1,"frame index")
        if "status" in m:ck(m["status"] in STATUS,"E_METADATA","unrecognized physical-display status")
        if "q_index" in m:
            e=m["q_index"].split();ck(len(e)==3,"E_METADATA","q_index must give three discrete indices")
            m["q_index"]=[small_int(v,32,"q index",True) for v in e]
        if "time_fs" in m:
            z=parse_real(m["time_fs"],1e12,"time fs")
            ck(z>=0,"E_TIME","time fs cannot be negative");m["time_fs"]=z
        if "time_unit" in m:
            ck(m["time_unit"]=="fs" and "time_fs" in m,"E_UNITS","time units must be fs with an explicit time_fs value")
        coords=[];case_species=[];case_ids=[] if props==P2 else None
        for j in range(n):
            l=lines[i+j].split()
            ck(bool(l),"E_TRUNCATED",f"empty or missing coordinate row in frame {frame_no}")
            ck(len(l)==(5 if props==P2 else 4),"E_SCHEMA",f"wrong coordinate/ID atomic row arity in frame {frame_no}")
            ck(l[0] in SYMBOLS,"E_IDENTITY",f"unknown or noncanonical species {l[0]}")
            case_species.append(l[0]);coords.append([parse_real(u,MAX_POS_A,"coordinate angstrom") for u in l[1:4]])
            if case_ids is not None:case_ids.append(small_int(l[4],2**31-1,"atom ID"))
        i+=n
        if case_ids is not None:ck(len(set(case_ids))==n,"E_IDENTITY","duplicate atom identifier within a frame")
        if species is None: species=case_species;ids=case_ids;format0=props
        ck(species==case_species and ids==case_ids,"E_IDENTITY","ordered species or explicit ordered atom IDs are not invariant")
        out.append(dict(lattice_rows_angstrom=A,pbc=pbc,positions_angstrom=coords,metadata=m))
    ck(bool(out),"E_TRUNCATED","no complete XYZ frame")
    ff=[f["metadata"] for f in out]
    for k in ("status","q_index","frame","time_fs"):
        ck(sum(k in x for x in ff) in (0,len(ff)),"E_METADATA",f"{k} must be consistently present or absent")
    for k in ("status","q_index"):
        ck(all(x.get(k)==ff[0].get(k) for x in ff),"E_METADATA",f"{k} changed within one trajectory")
    if "frame" in ff[0]:ck([x["frame"] for x in ff]==list(range(len(ff))),"E_METADATA","frame indices must start at 0 and stay contiguous")
    times=[x["time_fs"] for x in ff] if "time_fs" in ff[0] else None
    if times is not None:ck(all(x<y for x,y in zip(times,times[1:])),"E_TIME","frame times are not strictly increasing")
    w=ff[0].get("status")
    if w in STATIC:ck(len(out)==1 and times is None,"E_TIME","static imaginary/unresolved/clustered displacement cannot have a timeline")
    if w==DYN:
        ck(len(out)>=2 and "frame" in ff[0] and ff[0].get("q_index") is not None and times is not None
           and times[0]==0. and all(f["lattice_rows_angstrom"]==out[0]["lattice_rows_angstrom"] and f["pbc"]==[True]*3 for f in out),
           "E_TIME","harmonic display requires a fixed fully periodic cell, ordered frame IDs, q label and a physical time sequence")
    cl=closure(out)
    if require_periodic_closure:ck(cl["equivalent_modulo_periodic_lattice_translation"] is True,"E_CLOSURE","ordered endpoint frames do not close in the declared lattice/PBC")
    notes=None
    if source:notes=sidecar_check(s,sidecar_sha256,out,species,times,cl)
    return dict(schema=SCHEMA,coordinate_unit=L_ANG,original_header_units_present_frames=sum(unit_flags),
          input_unit_basis=("all explicit header" if all(unit_flags) else "pinned phonon compatibility" if source else "caller-declared legacy angstrom"),
          properties=format0,species=species,atom_ids=ids,atom_identity_scope="explicit fixed atom IDs" if ids is not None
          else "fixed ordered species and index; same-species swaps are not observable without IDs",
          frames=out,aligned_periodic_endpoint_closure=cl,sidecar=notes,input_sha256=sha(b))
def diff(a,b):return [x-y for x,y in zip(a,b)]
def closure(out):
    a=out[0];b=out[-1];L=a["lattice_rows_angstrom"];B=b["lattice_rows_angstrom"]
    if len(out)<2:
        return dict(applicable=False,reason="single static frame",equivalent_modulo_periodic_lattice_translation=None)
    if max(abs(x-y) for xx,yy in zip(L,B) for x,y in zip(xx,yy))>ZERO_TOL:
        return dict(applicable=False,reason="endpoint lattice differs; no hidden reindexing or borrowed cell",
                    equivalent_modulo_periodic_lattice_translation=None)
    inv=frame_recip(L); flags=a["pbc"];largest=0.;raw=0.;all_shifts=[]
    for x,y in zip(a["positions_angstrom"],b["positions_angstrom"]):
        d=diff(y,x);raw=max(raw,norm(d));f=[dot(v,d) for v in inv]
        m=[round(x) if q else 0 for x,q in zip(f,flags)]
        resid=[d[k]-sum(m[j]*L[j][k] for j in range(3)) for k in range(3)]
        largest=max(largest,norm(resid));all_shifts.append(m)
    # Aligned means same ordered atom i and same row basis; never a best-fit rotation.
    return dict(applicable=True,tolerance_A=ZERO_TOL,
      aligned_ordered_max_cartesian_residual_A=largest,raw_ordered_max_cartesian_residual_A=raw,
      subtracted_integer_periodic_cell_shifts=all_shifts,
      equivalent_modulo_periodic_lattice_translation=largest<=ZERO_TOL,
      exactly_equal_unwrapped_positions=a["positions_angstrom"]==b["positions_angstrom"])
def sidecar_check(s,sig,out,species,times,cl):
    m=out[0]["metadata"];S=s["status"];t0=s.get("frame_times_fs")
    q=s.get("q_index");L=s.get("periodic_cell_A");tr=s.get("translations");la=s.get("primitive_atom_labels")
    signs=s.get("grouped_numerical_signs")
    ck("frame" in m and m.get("status")==S and m.get("q_index")==q and
       type(q) is list and len(q)==3 and all(type(v) is int for v in q),"E_SIDECAR","sidecar q/status/order does not match every physical frame")
    ck(type(L) is list and len(L)==3 and all(numbers(l,3) for l in L) and
       all(max(abs(x-y) for a,b in zip(L,f["lattice_rows_angstrom"]) for x,y in zip(a,b))<=2e-9 and f["pbc"]==[True]*3 for f in out),
       "E_SIDECAR","sidecar lattice or required full periodic flags disagree")
    ck(type(tr) is list and 1<=len(tr)<=16 and all(type(a) is list and len(a)==3 and all(type(x) is int and 0<=x<=8 for x in a)
       for a in tr) and len({tuple(v) for v in tr})==len(tr),"E_SIDECAR","malformed translation residue set")
    Ns=[max(v[i] for v in tr)+1 for i in range(3)]
    ck(math.prod(Ns)==len(tr) and all(-(n//2)<=x<n-n//2 for x,n in zip(q,Ns)),"E_SIDECAR","sidecar q alias or incomplete repeats")
    f=s.get("q_fractional")
    ck(numbers(f,3) and all(abs(f[i]-q[i]/Ns[i])<1e-12 for i in range(3)),"E_SIDECAR","wrong physical/discrete q alignment")
    ck(type(la) is list and bool(la) and len(la)<=32 and all(type(v) is str and v==str(i+1)+":"+v.split(":")[-1]
       and v.split(":")[-1] in SYMBOLS for i,v in enumerate(la)) and [v.split(":")[-1] for v in la]*len(tr)==species,
       "E_IDENTITY","ordered atom/species does not match pinned phonon sidecar")
    ck(type(signs) is list and bool(signs) and len(signs)<=3*len(la) and set(signs)<={"negative","unresolved","positive"},
       "E_SIDECAR","wrong stored signed-mode group")
    period=s.get("analytic_display_period_fs");freq=s.get("display_frequency_cm_inverse")
    if S in STATIC:
        ck(times is None and t0==[None] and s.get("display_kind")=="static" and freq is None and period is None and
           s.get("terminal_repeats_initial_exactly") is None,"E_TIME","static sidecar contradicts actual visual timeline")
        expect="negative" if "imaginary_static" in S else "unresolved" if "unresolved_static" in S else "positive"
        ck(expect in signs and (S.startswith("selected_cluster_") or signs==[expect]),"E_SIDECAR","static label contradicts signed eigenvalue provenance")
    else:
        ck(times is not None and numbers(t0,len(out)) and all(abs(x-y)<=max(2e-10,3e-12*abs(y)) for x,y in zip(times,t0))
           and type(period) in (int,float) and type(freq) in (int,float) and math.isfinite(period) and math.isfinite(freq) and period>0 and freq>0 and
           abs(period-times[-1])<=max(2e-10,3e-12*period) and abs(period*freq*C_CM_S/1e15-1)<7e-11 and signs==["positive"]
           and s.get("display_kind") in ("standing","travel") and s.get("terminal_repeats_initial_exactly") is True
           and cl.get("exactly_equal_unwrapped_positions") is True and cl.get("equivalent_modulo_periodic_lattice_translation") is True,
           "E_TIME","exact harmonic endpoints, frequency/period or signed timeline does not match sidecar")
        if s["display_kind"]=="travel":ck(s.get("self_conjugate") is False,"E_SIDECAR","self-inverse q cannot be a traveling display")
    return dict(bound_sidecar_sha256=sig,original_vibrational_source_sha256=s["source_sha256"],status=S,
         q_index=q,display_kind=s["display_kind"],analytic_display_period_fs=period,display_frequency_cm_inverse=freq,
         grouped_numerical_signs=signs,metadata_scope="matched saved control fields only; source verification does not independently solve vibrations")
def qstr(s):
    return '"'+str(s).replace("\\","\\\\").replace('"','\\"')+'"'
def fmt(n):
    return format(n,".17g")
def canonical(doc):
    pairs=[]
    opts=("status","q_index","frame","time_fs","time_unit","title","comment")
    for f in doc["frames"]:
        H=f["metadata"];opts_sorted=[k for k in opts if k in H]+sorted(k for k in H if k.startswith("meta_"))
        flat=" ".join(fmt(v) for r in f["lattice_rows_angstrom"] for v in r)
        pbc=" ".join("T" if x else "F" for x in f["pbc"])
        suffix=[]
        for k in opts_sorted:
            v=H[k]
            if k=="q_index":v=qstr(" ".join(str(i) for i in v))
            elif k in ("time_fs","frame"):v=fmt(v)
            else:v=qstr(v)
            suffix.append(k+"="+v)
        line=f'Lattice={qstr(flat)} Properties={doc["properties"]} pbc={qstr(pbc)} units=angstrom'
        pairs.append(str(len(doc["species"])))
        pairs.append(line+(" "+" ".join(suffix) if suffix else ""))
        for i,(s,x) in enumerate(zip(doc["species"],f["positions_angstrom"])):
            pairs.append(s+" "+" ".join(fmt(v) for v in x)+(" "+str(doc["atom_ids"][i]) if doc["atom_ids"] is not None else ""))
    return ("\n".join(pairs)+"\n").encode()
def preview(doc,k):
    ck(type(k) is int and 0<=k<len(doc["frames"]),"E_USAGE","preview frame index out of range")
    f=doc["frames"][k]
    return ("\n".join([str(len(doc["species"])),
        f"Inspection snapshot frame {k}; CELL/PBC/atom ID not represented in plain XYZ; Cartesian angstrom"]+
        [s+" "+" ".join(fmt(x) for x in y) for s,y in zip(doc["species"],f["positions_angstrom"])])+"\n").encode()
def sem(doc):
    return {k:doc[k] for k in ("coordinate_unit","properties","species","atom_ids","frames","aligned_periodic_endpoint_closure")}
def bridge(doc,d,k,sidecar_bytes=None):
    c=canonical(doc);p=preview(doc,k)
    c2=parse(c)
    ck(sem(c2)==sem(doc),"E_ROUNDTRIP","canonical export lost source semantics")
    note=doc.get("sidecar")
    ck((note is None and sidecar_bytes is None) or (type(sidecar_bytes) is bytes and note is not None and
       sha(sidecar_bytes)==note["bound_sidecar_sha256"]), "E_SIDECAR", "bridge cannot copy unmatched phonon sidecar metadata")
    pth=Path(d)
    ck(not os.path.lexists(pth),"E_OUTPUT","use a fresh output directory; existing data are not changed")
    pth.mkdir(mode=0o700,parents=False,exist_ok=False)
    files=[("periodic.extxyz",c),("inspection.json",dump(doc)),("snapshot.xyz",p)]
    if sidecar_bytes is not None:files.append(("phonon_metadata.json",sidecar_bytes))
    for name,data in files:
        with (pth/name).open("xb") as f:f.write(data)
def main(argv=None):
    p=argparse.ArgumentParser(description="Explicit optional multi-frame periodic Extended XYZ inspection")
    p.add_argument("input");p.add_argument("--sha256")
    p.add_argument("--assume-angstrom",action="store_true")
    p.add_argument("--phonon-sidecar");p.add_argument("--sidecar-sha256")
    p.add_argument("--require-periodic-closure",action="store_true")
    p.add_argument("--output-dir");p.add_argument("--preview-frame",type=int,default=0)
    a=p.parse_args(argv)
    try:
        ck(a.phonon_sidecar is not None or a.sidecar_sha256 is None,"E_USAGE","sidecar SHA is supplied without a sidecar")
        raw=load_checked(a.input,a.sha256,MAX_BYTES)
        s=None if a.phonon_sidecar is None else load_checked(a.phonon_sidecar,a.sidecar_sha256,256*1024,True)
        o=parse(raw,assume_angstrom=a.assume_angstrom,sidecar=s,sidecar_sha256=a.sidecar_sha256,require_periodic_closure=a.require_periodic_closure)
        if a.output_dir is None:print(dump(dict(ok=True,document=o)).decode(),end="")
        else:
            bridge(o,a.output_dir,a.preview_frame,s)
            print(json.dumps(dict(ok=True,frames=len(o["frames"]),atom_count=len(o["species"]),periodic="periodic.extxyz",
                 inspection="inspection.json",plain_preview="snapshot.xyz",
                 preserved_phonon_sidecar=None if s is None else "phonon_metadata.json"),sort_keys=True))
    except (ValueError,UnicodeError,TypeError,KeyError,IndexError,OSError,ArithmeticError,RecursionError) as ex:
        print(json.dumps(dict(ok=False,error=dict(code=getattr(ex,"code","E_INPUT"),reason=str(ex))),ensure_ascii=False))
        return 2
    return 0
if __name__=="__main__":sys.exit(main())
