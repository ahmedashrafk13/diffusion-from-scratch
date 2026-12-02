"""Regenerates colab_train.ipynb:  python notebooks/make_notebook.py notebooks/colab_train.ipynb"""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])

md0 = r"""# Diffusion from scratch + synthetic defect engine: one-click, auto-resuming Colab runner

**Every time: `Runtime → Run all`.** If Colab disconnects or times out, reconnect and *Run all* again;
it picks up where it stopped (finished stages are skipped, training resumes from its last checkpoint,
downstream runs skip every (category, arm, seed) already in the results file).

* Everything that matters is saved straight to **Google Drive** in `MyDrive/diffusion-from-scratch/` as it is
  produced, so a disconnect loses at most a few minutes of work:

  | what | saved | on Drive |
  |---|---|---|
  | from-scratch training (defect inpainter, CIFAR-10 ×2, CelebA) | every 1000 steps; the previous checkpoint is kept as a fallback | `runs/<run>/last.pt`, `last.prev.pt` |
  | SD 1.5 LoRA fine-tune | every 250 steps | `runs/sd_lora/resume.pt` |
  | downstream classifier / detector | after every (category, arm, seed) run | `results/downstream_*.jsonl` |
  | generation metrics | after every table row | `results/generation.json` |
  | finished stages | when each stage ends | `runs/_done/` |
  | prepared datasets, synthetic pools, logs | once built | `data/`, `synth/`, `logs/` |
* Keep the browser tab open while it runs (Colab stops idle runtimes). Free Colab also caps GPU hours per day;
  if it refuses a GPU, come back later and *Run all*: nothing is lost.
* First run only: `Runtime → Change runtime type → T4 GPU`, set `FIRST_RUN = True` in cell 1 (back to `False`
  afterwards), and allow Drive access when asked.
* Expected total: roughly **9–13 T4 hours**, so plan on 2–4 sessions. The MVTec chain (the headline result)
  runs first; CIFAR-10 and CelebA training come after it.

Secrets (key icon in the left sidebar, switch *Notebook access* on):

| secret | why |
|---|---|
| `GH_TOKEN` | **needed while the GitHub repo is private** (fine-grained token, *Contents: read and write* on this repo). Also lets the last cell push results + README. |
"""

c1 = r"""# 1) Drive, secrets, code, dependencies
import os, shutil, subprocess, sys
from pathlib import Path
from google.colab import drive, userdata
FIRST_RUN = False  # True only when starting this project from nothing on a brand-new Drive folder
drive.mount('/content/drive')
DRIVE = Path('/content/drive/MyDrive/diffusion-from-scratch')
# A helper account reaches the main account's folder through a shortcut in its My Drive. If that shortcut is
# missing, the folder looks empty and the notebook would quietly start over -- so stop and say so instead.
existing = sorted(p.name for p in DRIVE.iterdir()) if DRIVE.is_dir() else []
print(f'Drive folder {DRIVE}: {", ".join(existing) or "empty"}')
if not ((DRIVE / 'data').is_dir() or FIRST_RUN):
    raise RuntimeError(
        'This Google account sees no diffusion-from-scratch/data folder on Drive, so it would start the project over.\n'
        '  * Very first run of the project? Set FIRST_RUN = True at the top of this cell and Run all.\n'
        '  * Helper account? In the main account share the folder with this address as Editor, then in this account\n'
        '    add a shortcut to it in My Drive (Shared with me -> right-click -> Organize -> Add shortcut), and Run all.')
for d in ('data', 'runs', 'synth', 'results', 'logs'):
    (DRIVE / d).mkdir(parents=True, exist_ok=True)
LINKS = (('runs', 'runs'), ('results', 'results'), ('logs', 'logs'), ('data/synth', 'synth'))

def secret(name):
    try:
        return userdata.get(name) or ''
    except Exception:
        return ''
GH_TOKEN = secret('GH_TOKEN')

REPO = Path('/content/diffusion-from-scratch')
URL = (f'https://{GH_TOKEN}@github.com/ahmedashrafk13/diffusion-from-scratch.git' if GH_TOKEN
       else 'https://github.com/ahmedashrafk13/diffusion-from-scratch.git')
if (REPO / '.git').exists():
    # Run all again in the same session: unlink the Drive symlinks first so git can never write through them
    for link, _ in LINKS:
        if (REPO / link).is_symlink():
            (REPO / link).unlink()
    subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=False)
    subprocess.run(['git', '-C', str(REPO), 'reset', '-q', '--hard', 'origin/main'], check=False)
else:
    r = subprocess.run(['git', 'clone', '-q', URL, str(REPO)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit('git clone failed: the repo is private. Add a GH_TOKEN secret (see top) or make the repo public.')
os.chdir(REPO)
print(subprocess.run(['git', 'log', '-1', '--oneline'], capture_output=True, text=True).stdout)

# runs / results / logs / data/synth are symlinks into Drive, so every save survives a disconnect
(REPO / 'data').mkdir(exist_ok=True)
for link, target in LINKS:
    p = REPO / link
    if p.is_symlink():
        continue
    if p.exists():
        shutil.rmtree(p)
    p.symlink_to(DRIVE / target, target_is_directory=True)

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pytorch-fid', 'open_clip_torch', 'torchmetrics',
                'pycocotools', 'diffusers>=0.30', 'peft', 'accelerate'], check=True)
os.environ['DFS_PROFILE'] = 'colab'
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'  # download bars would flood the cell output

def run_py(*args, ok=(0,)):
    # stream a script's output into the cell; raise on failure
    p = subprocess.Popen([sys.executable, '-u', *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='')
    rc = p.wait()
    if rc not in ok:
        raise RuntimeError(f'{" ".join(args)} exited with {rc}; see the output above and Drive -> diffusion-from-scratch/logs/')
    return rc

import torch
assert torch.cuda.is_available(), 'No GPU: Runtime -> Change runtime type -> T4 GPU'
print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)
"""

c2 = r"""# 2) Data: built once and stored on Drive; later sessions copy it to fast local disk (~2 min)
FILES = {'cifar10': ['cifar10.npz'], 'mvtec': ['mvtec/bottle.npz', 'mvtec/hazelnut.npz', 'mvtec/carpet.npz'],
         'celeba': ['celeba64.npy']}
for name, files in FILES.items():
    local = [REPO / 'data' / f for f in files]
    if all(p.exists() for p in local):
        print(f'{name}: ready'); continue
    remote = [DRIVE / 'data' / f for f in files]
    if all(p.exists() for p in remote):
        print(f'{name}: copying from Drive ...')
        for r, l in zip(remote, local):
            l.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(r, l)
        continue
    print(f'{name}: first-time build (saved to Drive afterwards) ...')
    run_py('scripts/prepare_data.py', name)
    for r, l in zip(remote, local):
        r.parent.mkdir(parents=True, exist_ok=True)
        part = Path(str(r) + '.part')
        shutil.copy(l, part)
        part.rename(r)  # only a complete file ever gets the final name
print('data ready')
"""

c3 = r"""# 3) Smoke test: every stage for a few steps with tiny networks (~10 min). Runs once; remembered on Drive.
marker = DRIVE / 'results' / '.smoke_ok'
if not marker.exists():
    run_py('scripts/run_all.py', '--smoke')
    marker.touch()
else:
    print('smoke test already passed')
"""

c4 = r"""# 4) The full pipeline. Resumes automatically. If Colab cuts out: reconnect, Run all.
#    Exit code 75 = some stages still waiting (e.g. a dependency failed); the summary above says which.
done = sorted(p.name for p in (DRIVE / 'runs' / '_done').glob('*'))
print(f'stages finished in earlier sessions: {len(done)}/17' + (f' ({", ".join(done)})' if done else ''))
rc = run_py('scripts/run_all.py', ok=(0, 75))
print('ALL STAGES DONE' if rc == 0 else 'Not finished yet: Run all again (in a new session if this one is about to end).')
"""

c5 = r"""# 5) Results
run_py('scripts/report.py')
from IPython.display import Markdown, Image, display
for png in sorted((REPO / 'results' / 'figures').glob('*.png')):
    print(png.name); display(Image(str(png), width=640))
"""

c6 = r"""# 6) Publish: write results into README.md and push to GitHub (needs GH_TOKEN with write access)
if GH_TOKEN:
    pub = Path('/tmp/pub')
    shutil.rmtree(pub, ignore_errors=True)
    subprocess.run(['git', 'clone', '-q', URL, str(pub)], check=True)
    shutil.copytree(REPO / 'results', pub / 'results', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('cache', '.smoke_ok'))
    shutil.copy(REPO / 'README.md', pub / 'README.md')
    g = lambda *a: subprocess.run(['git', '-C', str(pub), *a], check=True)
    g('add', 'README.md', 'results')
    if subprocess.run(['git', '-C', str(pub), 'diff', '--cached', '--quiet']).returncode:
        g('-c', 'user.name=Ahmed Ashraf', '-c', 'user.email=ahmedashrafk13@users.noreply.github.com',
          'commit', '-qm', 'Add experiment results')
        g('push', '-q')
        print('pushed results + README to GitHub')
    else:
        print('nothing new to push')
else:
    print('No GH_TOKEN: results are in Drive -> diffusion-from-scratch/results/')
"""


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {"nbformat": 4, "nbformat_minor": 0,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "cells": [cell(md0, "markdown"), cell(c1), cell(c2), cell(c3), cell(c4), cell(c5), cell(c6)]}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
