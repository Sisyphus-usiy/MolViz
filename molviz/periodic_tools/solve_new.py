#!/usr/bin/env python3
"""Atomic fresh-destination entry point for the standalone physical solver."""
import argparse,sys
from pathlib import Path
from . import phase as Q
def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument("task");p.add_argument("directory");p.add_argument("--screen",action="store_true")
    u=p.parse_args(argv);D=Path(u.directory);owner=False
    try:
        t=Q.read(u.task);Q.model(t)
        # Validate backend before claiming any output directory, including actual no-stock receivers.
        from . import stock
        from . import solve
        D.mkdir(mode=0o700,parents=False,exist_ok=False)
        owner=True
        solve.go(t,D,"screen" if u.screen else "full")
    except ImportError:
        print("E_ENGINE_MISSING: exact pinned stock PySCF required",file=sys.stderr);return 2
    except FileExistsError:
        print("E_USAGE: fresh output directory required; existing data unchanged",file=sys.stderr);return 2
    except Q.Refusal as e:
        if owner: Q.write(D/"worker_refusal.json",dict(ok=False,error=dict(code=e.code,reason=str(e))))
        print(e.code,str(e),file=sys.stderr);return 2
    except (TypeError,ValueError,OSError) as e:
        if owner: Q.write(D/"worker_refusal.json",dict(ok=False,error=dict(code="E_INPUT",reason=str(e))))
        print("E_INPUT",str(e),file=sys.stderr);return 2
    return 0
if __name__=="__main__":sys.exit(main())
