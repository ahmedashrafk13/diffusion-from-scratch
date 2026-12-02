"""Run every stage of the project in order, resumably.

    python scripts/run_all.py                 # profile from DFS_PROFILE (local by default)
    python scripts/run_all.py --smoke         # every stage for a few steps, in *_smoke directories (~10 min)
    python scripts/run_all.py --only inpaint synth
    python scripts/run_all.py --max-minutes 150   # per training stage (local use); rerun to continue

* A finished stage leaves runs/_done/<stage>; rerunning skips it. Training stages resume from last.pt.
* Each stage's output goes to the console and to logs/<stage>.log (logs_smoke/ for smoke runs).
* A failed stage is retried once; if it fails again the pipeline moves on (stages that depend on it are
  skipped) and a FAILED summary with the tail of each failing log is printed at the end.

Order: the MVTec chain (the project's headline result) comes first, so the downstream answer exists after the
first Colab session even if the CIFAR / CelebA training runs need more sessions.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# name, command, dependencies, is_training (exit 75 = time budget hit, not a failure)
STAGES = [
    ("inpaint",       ["scripts/train_inpaint.py"], [], True),
    ("synth",         ["scripts/synthesize.py", "--methods", "diffusion", "cutpaste"], ["inpaint"], False),
    ("sd_lora",       ["scripts/sd_lora.py"], [], False),
    ("synth_sd",      ["scripts/synthesize.py", "--methods", "sd", "--multiple", "1"], ["sd_lora"], False),
    ("down_cls",      ["scripts/downstream.py", "--task", "cls", "--arms", "real", "diff@0.5", "diff@1", "diff@2",
                       "diff@4", "cut@1", "diffonly@1", "sd@1"], ["synth", "synth_sd"], False),
    ("down_det",      ["scripts/downstream.py", "--task", "det", "--arms", "real", "diff@1", "diff@4", "cut@1",
                       "diffonly@1", "sd@1"], ["synth", "synth_sd"], False),
    ("eval_synth",    ["scripts/eval_generation.py", "synth"], ["synth", "synth_sd"], False),
    ("sd_showcase",   ["scripts/sd_showcase.py"], ["sd_lora"], False),
    ("cifar_cosine",  ["scripts/train.py", "--preset", "cifar10_cond_cosine"], [], True),
    ("eval_samplers", ["scripts/eval_generation.py", "samplers"], ["cifar_cosine"], False),
    ("eval_guidance", ["scripts/eval_generation.py", "guidance"], ["cifar_cosine"], False),
    ("cifar_linear",  ["scripts/train.py", "--preset", "cifar10_cond_linear"], ["cifar_cosine"], True),
    ("eval_schedule", ["scripts/eval_generation.py", "schedule"], ["cifar_cosine", "cifar_linear"], False),
    ("celeba",        ["scripts/train.py", "--preset", "celeba64_uncond"], [], True),
    ("eval_celeba",   ["scripts/eval_generation.py", "celeba"], ["celeba"], False),
    ("figures",       ["scripts/eval_generation.py", "figures"], ["cifar_cosine"], False),
    ("report",        ["scripts/report.py"], [], False),
]


def run_stage(name, cmd, log_path, env, max_minutes, training):
    full = [PY, "-u", *cmd] + (["--max-minutes", str(max_minutes)] if training and max_minutes else [])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(full)}\n")
        proc = subprocess.Popen(full, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(f"[{name}] {line}")
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return proc.wait()


def tail(path: Path, n=25) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="+", help="run just these stages (dependencies are not checked)")
    ap.add_argument("--max-minutes", type=float, help="time budget per training stage; rerun to continue")
    ap.add_argument("--keep-smoke", action="store_true", help="keep the *_smoke outputs after a smoke run")
    args = ap.parse_args()

    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if args.smoke:
        env["DFS_PROFILE"] = "smoke"
        for d in ("runs_smoke", "results_smoke", "logs_smoke", "data/synth_smoke"):
            shutil.rmtree(ROOT / d, ignore_errors=True)
    prof = env.get("DFS_PROFILE", "local")
    sfx = "_smoke" if prof == "smoke" else ""
    done_dir = ROOT / f"runs{sfx}" / "_done"
    log_dir = ROOT / f"logs{sfx}"
    done_dir.mkdir(parents=True, exist_ok=True)
    print(f"profile={prof}  python={PY}", flush=True)

    failed, skipped, budget = {}, [], []
    t_all = time.time()
    for name, cmd, deps, training in STAGES:
        if args.only and name not in args.only:
            continue
        marker = done_dir / name
        if marker.exists() and name != "report":
            print(f"= {name}: done", flush=True)
            continue
        missing = [d for d in deps if not (done_dir / d).exists()]
        if missing and not args.only:
            print(f"= {name}: skipped, waiting on {', '.join(missing)}", flush=True)
            skipped.append(name)
            continue
        log_path = log_dir / f"{name}.log"
        for attempt in (1, 2):
            t0 = time.time()
            print(f"\n== {name} (attempt {attempt})  {time.strftime('%H:%M:%S')}", flush=True)
            rc = run_stage(name, cmd, log_path, env, args.max_minutes, training)
            mins = (time.time() - t0) / 60
            if rc == 0:
                marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
                print(f"== {name}: ok in {mins:.1f} min", flush=True)
                failed.pop(name, None)
                break
            if training and rc == 75:
                print(f"== {name}: time budget reached after {mins:.1f} min; rerun to continue", flush=True)
                budget.append(name)
                break
            failed[name] = rc
            print(f"== {name}: FAILED (exit {rc}) after {mins:.1f} min" + ("; retrying once" if attempt == 1 else ""),
                  flush=True)

    print(f"\npipeline pass finished in {(time.time() - t_all) / 60:.1f} min", flush=True)
    if budget:
        print("stopped on time budget (rerun to continue): " + ", ".join(budget))
    if skipped:
        print("skipped (dependencies not done): " + ", ".join(skipped))
    if failed:
        print("\nFAILED stages:")
        for name, rc in failed.items():
            print(f"\n--- {name} (exit {rc}); last lines of {log_dir / (name + '.log')}:\n{tail(log_dir / (name + '.log'))}")
        sys.exit(1)
    if args.smoke and not args.keep_smoke:
        for d in ("runs_smoke", "results_smoke", "data/synth_smoke"):
            shutil.rmtree(ROOT / d, ignore_errors=True)
        print("smoke run passed; smoke outputs removed (logs kept in logs_smoke/)")
    if budget or skipped:
        sys.exit(75)


if __name__ == "__main__":
    main()
