"""Full local training replay of the 22 historical studies from 024 through 045.

Use a new private directory under .tmp. A resumed run reports existing and new
records separately. Matching a copied result alone is not fresh training.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import subprocess
import sys

from study_archive import ROOT, catalog, digest, read, read_study, stable

LABELS=tuple(f"{n:03d}" for n in range(24,46))
SUBPARTS={"027":"return_probe_and_bilateral","028":"three_cycle"}


def check_stop():
    if (ROOT/"STOP_REQUESTED").exists():
        raise InterruptedError("STOP_REQUESTED")


def work_path(work_dir):
    base=ROOT.resolve()
    tmp=base/".tmp"
    path=work_dir.resolve()
    if not path.is_relative_to(tmp) or path==tmp:
        raise ValueError("Use a separate child of the project .tmp directory")
    return path


def study_command(label,folder,index,seconds,existing):
    pins,slots=index
    target=slots["runs/"+label]
    runner=ROOT/"scripts"/pins["runs"][label]["runner"]
    cmd=[sys.executable,"-S","-u",str(runner),"--run-dir",str(folder),"--minutes",str(seconds/60)]
    if target.get("configFile"):
        cmd+=["--config",str(ROOT/target["configFile"])]
    else:
        cmd+=["--out",str(folder.parent/(label+"-regenerated.json"))]
    if label in SUBPARTS:
        cmd+=["--part",SUBPARTS[label]]
    if existing:
        cmd.append("--resume")
    return cmd


def reject_links(folder):
    if folder.resolve()!=folder or folder.is_symlink():
        raise ValueError(f"Redirected destination: {folder.name}")
    if folder.exists():
        for p in folder.iterdir():
            if not p.is_file() or p.resolve()!=p or p.is_symlink() or p.stat().st_nlink!=1:
                raise ValueError(f"Invalid file in isolated study: {p.name}")


def interrupted_commit(exc, folder):
    """Only retry an interrupted Windows replacement of a private results file."""
    err=exc.stderr or ""
    if not isinstance(err,str) or not re.search(r"PermissionError: \[WinError (5|32)\]",err):
        return False
    return ("os.replace(" in err and "results.json.tmp." in err and
            str(folder/"results.json") in err.replace("\\\\","\\") and
            (folder/"results.json").is_file() and (folder/"run_manifest.json").is_file())


def replay(work_dir,studies,*,resume=False,seconds=105,max_batches=None):
    check_stop()
    path=work_path(work_dir)
    if len(set(studies))!=len(studies) or not studies or any(s not in LABELS for s in studies):
        raise ValueError("Choose each historical study at most once")
    if not 12<=seconds<=135 or max_batches is not None and max_batches<1:
        raise ValueError("Invalid training batch limit")
    if path.exists() and any(path.iterdir()) and not resume:
        raise ValueError("Directory is occupied. Choose a new location or explicitly resume.")
    path.mkdir(parents=True,exist_ok=True)
    index=catalog()
    environment=dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",
                     MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    new=total=batches=0
    for label in studies:
        check_stop()
        folder=path/label
        reject_links(folder)
        dest=path/(label+"-regenerated.json")
        proof=path/(label+".proof.json")
        for possible in (dest,proof):
            if possible.is_symlink() or possible.exists() and (not possible.is_file() or possible.stat().st_nlink!=1):
                raise ValueError("Redirected output file")
        spec=index[1]["runs/"+label]
        expected=len(spec["recordCanonicalSha256"])
        # Verify the reference before starting the offline runner.
        read_study(ROOT/"runs"/label,int(label),index=index)
        have=0
        if folder.exists() and any(folder.iterdir()):
            have=len(read_study(folder,int(label),index=index,resuming=True)[1]["records"])
        if have<expected and (dest.exists() or proof.exists()):
            raise ValueError("Orphaned output in partial run")
        first=have
        retries=0
        print(f"[{label}] verified existing {have}/{expected}",flush=True)
        while have<expected:
            if max_batches is not None and batches>=max_batches:
                print("PARTIAL: rerun the same command with --resume",flush=True)
                return False
            check_stop()
            cmd=study_command(label,folder,index,seconds,bool(folder.exists() and any(folder.iterdir())))
            interrupted=False
            try:
                proc=subprocess.run(cmd,cwd=ROOT,env=environment,check=True,
                                    stderr=subprocess.PIPE,text=True,encoding="utf8",errors="replace")
                if isinstance(proc.stderr,str) and proc.stderr:
                    sys.stderr.write(proc.stderr)
            except subprocess.CalledProcessError as exc:
                if exc.stderr:
                    sys.stderr.write(exc.stderr)
                if retries>=2 or not interrupted_commit(exc,folder):
                    raise
                interrupted=True
                retries+=1
            check_stop()
            reject_links(folder)
            # Never promote a staged file. The runner recomputes any uncommitted row.
            count=len(read_study(folder,int(label),index=index,resuming=True)[1]["records"])
            if interrupted and (count<have or count>=expected):
                raise RuntimeError(f"Unexpected checkpoint after interrupted commit in {label}")
            if not interrupted and count<=have:
                raise RuntimeError(f"No progress in {label}")
            if interrupted:
                print(f"[{label}] Windows interrupted a write. Revalidated {count} committed rows, retry {retries}/2",
                      flush=True)
            new+=count-have
            have=count
            batches+=1
            print(f"[{label}] verified {have}/{expected}",flush=True)
        _,data=read_study(folder,int(label),index=index)
        sha=digest(stable(data))
        if sha!=spec["canonicalContentSha256"]:
            raise ValueError(f"Non-timing content changed in {label}")
        record={"run":label,"checked":expected,"canonical":sha,"ok":True}
        if proof.exists():
            existing=read(proof)
            if any(existing.get(k)!=v for k,v in record.items()):
                raise ValueError("Prior proof does not describe the verified result")
        else:
            check_stop()
            with proof.open("x",encoding="utf8",newline="\n") as f:
                stamp=datetime.now(timezone.utc).isoformat(timespec="seconds")
                f.write(json.dumps({**record,"at":stamp,"existing":first,"new":have-first})+"\n")
        total+=expected
        print(f"[{label}] PASS {have-first} newly trained, {first} already present, {sha}",flush=True)
    check_stop()
    print(f"COMPLETE {len(studies)} studies, {total} checked, {new} newly trained, {batches} batches")
    return True


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir",type=Path,required=True)
    ap.add_argument("--studies",nargs="+",choices=LABELS,default=LABELS)
    ap.add_argument("--seconds",type=int,default=105)
    ap.add_argument("--max-batches",type=int)
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    replay(**vars(args))


if __name__=="__main__":
    main()
