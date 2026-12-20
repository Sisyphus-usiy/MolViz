#!/usr/bin/env python3
"""Safe public seed-preparation entry point; preserve the original scientific worker as-is."""
import argparse,os,sys
from pathlib import Path
def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("input");p.add_argument("output");p.add_argument("raw_directory")
    a=p.parse_args(argv)
    u=Path(a.input);v=Path(a.output);r=Path(a.raw_directory)
    if u.resolve()==v.resolve() or os.path.lexists(v) or os.path.lexists(r):
        print("E_USAGE: explicit new geometry output and a fresh, unused receipt directory required; no file was written",file=sys.stderr)
        return 2
    # Atomic directory claim prevents two concurrent public runs targeting the same raw path.
    try:r.mkdir(mode=0o700,parents=False,exist_ok=False)
    except OSError as e:
        print("E_RESOURCE: cannot claim fresh output receipt directory; no geometry written",file=sys.stderr);return 2
    from . import phase as Q
    try:
        from .prepare import solve
        # An unrelated program can create the geometry file after the preflight; write only to our
        # claimed work directory, then publish via an atomic no-replace hard link.
        w=r/"validated-new-geometry-private.json"
        solve(Q.read(u),r,w)
        os.link(w,v)
        w.unlink()
    except Q.Refusal as e:
        print(e.code,str(e),file=sys.stderr);return 2
    except ImportError:
        print("E_ENGINE_MISSING: exact pinned stock PySCF required",file=sys.stderr);return 2
    except OSError:
        print("E_RESOURCE: cannot publish the new geometry atomically; private receipt preserved",file=sys.stderr);return 2
    return 0
if __name__=="__main__":sys.exit(main())
