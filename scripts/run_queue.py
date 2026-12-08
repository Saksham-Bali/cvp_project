"""Work through a manifest of training runs with one or more GPU workers sharing one queue.

Each worker claims the next unclaimed row (in file order = priority order) by atomically creating a
lock folder, trains it (scripts/train_gsplat.py), scores it (scripts/eval_run.py), deletes the bulky
per-view depth maps, optionally copies the run's files to --backup, and moves on. Safe to restart:
finished runs (geometry.json present) are skipped, claims of crashed workers can be cleared with
--reset-claims. Works the same on Kaggle (2 x T4: one worker per GPU), Colab, or any multi-GPU machine.

Manifest CSV columns: scene, condition, images, steps, tag, args
  images = blurred | sharp | mixed:0.25 ;  args = extra train_gsplat.py arguments, e.g. "--rule B --beta 0.5"
  "--cap-max from:<tag>" uses the final #Gaussians of run <tag> (same scene/condition): budget matching.
  A row whose dependency is not finished yet is skipped for now and retried later.

Usage:
  python scripts/run_queue.py --manifest manifests/baseline.csv --worker-name gpu0       # one worker
  CUDA_VISIBLE_DEVICES=1 python scripts/run_queue.py --manifest ... --worker-name gpu1      # a second one
  python scripts/run_queue.py --manifest ... --status                                      # progress
"""
import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

here = os.path.dirname(os.path.abspath(__file__))


def run_dir(out, r):
    return os.path.join(out, r["scene"], r["condition"], r["tag"], "s0")


def read_manifest(path):
    rows = []
    for r in csv.DictReader(l for l in open(path) if l.strip() and not l.startswith("#")):
        r = {k.strip(): (v or "").strip() for k, v in r.items()}
        rows.append(r)
    return rows


DONE_FILE = "geometry.json"          # "metrics.json" with --no-eval


def done(out, r, backup=None):
    if os.path.exists(os.path.join(run_dir(out, r), DONE_FILE)):
        return True
    return bool(backup) and os.path.exists(os.path.join(run_dir(backup, r), DONE_FILE))


def resolve_args(out, r, backup=None):
    """Replace 'from:<tag>' by the n_gaussians of that run. Returns (args list, ok)."""
    args = r.get("args", "").split()
    for i, tok in enumerate(args):
        if tok.startswith("from:"):
            ref = dict(r, tag=tok[5:])
            for root in (out, backup):
                if not root:
                    continue
                p = os.path.join(run_dir(root, ref), "metrics.json")
                if os.path.exists(p):
                    try:
                        args[i] = str(json.load(open(p))["n_gaussians"])
                    except (ValueError, KeyError, OSError):   # being written by another worker
                        continue
                    break
            else:
                return args, False
    return args, True


def status(rows, out, backup, qdir):
    n_done = sum(done(out, r, backup) for r in rows)
    claimed = [r for r in rows if os.path.isdir(os.path.join(qdir, key(r))) and not done(out, r, backup)]
    failed = [r for r in rows if os.path.exists(os.path.join(qdir, key(r), "FAILED"))]
    print(f"{n_done}/{len(rows)} done, {len(claimed)} claimed/running, {len(failed)} failed")
    for r in claimed:
        print("  running/claimed:", key(r), open(os.path.join(qdir, key(r), "owner")).read().strip()
              if os.path.exists(os.path.join(qdir, key(r), "owner")) else "")
    for r in failed:
        print("  FAILED:", key(r))


def key(r):
    return f"{r['scene']}__{r['condition']}__{r['tag']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--backup", default=None, help="copy each finished run here (e.g. Google Drive)")
    ap.add_argument("--worker-name", default=socket.gethostname())
    ap.add_argument("--stop-after-hours", type=float, default=1e9,
                    help="do not START new runs after this many hours (Kaggle: 12 h session limit)")
    ap.add_argument("--keep-depth", action="store_true", help="keep per-view depth .npz after scoring")
    ap.add_argument("--train-args", default="", help="appended to every run, e.g. '--no-lpips'")
    ap.add_argument("--sync-eval", action="store_true",
                    help="score each run before starting the next (default: score on CPU in the background "
                         "while the GPU already trains the next run)")
    ap.add_argument("--run-timeout-h", type=float, default=3.0, help="kill a training that hangs longer than this")
    ap.add_argument("--no-eval", action="store_true",
                    help="datasets without a laser scan: a run is done when metrics.json exists; depth is kept")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset-claims", action="store_true", help="forget claims of unfinished runs (after a crash)")
    a = ap.parse_args()
    global DONE_FILE
    if a.no_eval:
        DONE_FILE = "metrics.json"
    rows = read_manifest(a.manifest)
    qdir = os.path.join(a.out, "_queue", os.path.splitext(os.path.basename(a.manifest))[0])
    os.makedirs(qdir, exist_ok=True)
    if a.reset_claims:
        for r in rows:
            d = os.path.join(qdir, key(r))
            if os.path.isdir(d) and not done(a.out, r, a.backup):
                shutil.rmtree(d, ignore_errors=True)
    if a.status:
        return status(rows, a.out, a.backup, qdir)
    t_start = time.time()
    log_path = os.path.join(a.out, "queue_log.csv")
    log_lock = threading.Lock()
    pending = None
    while True:
        if (time.time() - t_start) / 3600 > a.stop_after_hours:
            print(f"[{a.worker_name}] time budget reached, not starting new runs")
            break
        todo = [r for r in rows if not done(a.out, r, a.backup)]
        claimed_one = False
        waiting = False
        for r in todo:
            args, ok = resolve_args(a.out, r, a.backup)
            if not ok:
                waiting = True
                continue
            lock = os.path.join(qdir, key(r))
            try:
                os.mkdir(lock)                         # atomic claim, also on shared filesystems
            except FileExistsError:
                continue
            open(os.path.join(lock, "owner"), "w").write(f"{a.worker_name} {time.ctime()}\n")
            claimed_one = True
            rd = run_dir(a.out, r)
            t0 = time.time()
            print(f"\n[{a.worker_name}] ########## {key(r)}  {r['images']}  {r['steps']} steps  {' '.join(args)}", flush=True)
            ok = True
            if os.path.exists(os.path.join(rd, "metrics.json")):
                print("already trained; scoring only")
            else:
                cmd = [sys.executable, os.path.join(here, "train_gsplat.py"), "--data", a.data, "--scene", r["scene"],
                       "--condition", r["condition"], "--images", r["images"], "--steps", r["steps"],
                       "--tag", r["tag"], "--out", a.out] + args + a.train_args.split()
                try:
                    ok = subprocess.run(cmd, timeout=a.run_timeout_h * 3600).returncode == 0
                except subprocess.TimeoutExpired:
                    print(f"[{a.worker_name}] {key(r)}: training exceeded {a.run_timeout_h} h, killed", flush=True)
                    ok = False
            t_train = time.time() - t0

            def finish(r=r, rd=rd, lock=lock, ok=ok, t0=t0, t_train=t_train):
                if ok and not a.no_eval:
                    ok = subprocess.run([sys.executable, os.path.join(here, "eval_run.py"), "--run", rd,
                                         "--data", a.data]).returncode == 0
                if ok and not a.keep_depth and not a.no_eval:
                    shutil.rmtree(os.path.join(rd, "depth"), ignore_errors=True)
                if ok and a.backup:
                    shutil.copytree(rd, run_dir(a.backup, r), dirs_exist_ok=True,
                                    ignore=shutil.ignore_patterns("depth"))
                if not ok:
                    open(os.path.join(lock, "FAILED"), "w").write(time.ctime())
                msg = dict(worker=a.worker_name, run=key(r), ok=ok, train_min=round(t_train / 60, 1),
                           total_min=round((time.time() - t0) / 60, 1), finished=time.ctime())
                with log_lock:
                    new = not os.path.exists(log_path)
                    with open(log_path, "a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(msg))
                        if new:
                            w.writeheader()
                        w.writerow(msg)
                print(f"[{a.worker_name}] {key(r)}: {'ok' if ok else 'FAILED'} "
                      f"(train {msg['train_min']} min, total {msg['total_min']} min)", flush=True)

            if pending is not None:
                pending.join()                         # at most one scoring job in flight per worker
            pending = threading.Thread(target=finish)
            pending.start()
            if a.sync_eval:
                pending.join()
            break                                      # re-read the queue from the top (priorities)
        if not claimed_one:
            if waiting and any(not os.path.exists(os.path.join(qdir, key(r), "FAILED"))
                               for r in rows if not done(a.out, r, a.backup)
                               and os.path.isdir(os.path.join(qdir, key(r)))):
                time.sleep(30)                         # a dependency is still running elsewhere
                continue
            if pending is not None and pending.is_alive():
                pending.join()                         # its result may unblock a dependent row
                pending = None
                continue
            print(f"[{a.worker_name}] nothing left to claim")
            break
    if pending is not None:
        pending.join()


if __name__ == "__main__":
    main()
