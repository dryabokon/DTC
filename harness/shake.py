"""dtc shake: the shake benchmark (src/exp_shake.py) on this x86 PC - every model started at several frames and with
shifted / resized clicks; the verdict is the worst case and the spread. Not in the product UI: a research tool.

    dtc shake [--models KIN1,KIN2] [--seqs small/] [--offsets 0,10,20,30] [--perturb all] [--jobs N] [--smoke]
        -> runs/shake/NNNN/ (config.json, runs.jsonl, summary.json, index.html); --smoke = one run per model x video first
    dtc shake list                   the shake runs and their verdict lines
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'runs', 'shake')
# ----------------------------------------------------------------------------------------------------------------------
def add_parser(sub):
    s = sub.add_parser('shake', help='shake benchmark: starts and clicks varied (x86, this PC)')
    s.add_argument('action', nargs='?', default='run', choices=['run', 'list'])
    s.add_argument('--models', default='KIN1,KIN2'); s.add_argument('--seqs', default='small/')
    s.add_argument('--offsets', default='0,10,20,30'); s.add_argument('--perturb', default='all')
    s.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 4) - 2)); s.add_argument('--smoke', action='store_true')
# ----------------------------------------------------------------------------------------------------------------------
def main(a):
    os.makedirs(RUNS, exist_ok=True)
    done = sorted(d for d in os.listdir(RUNS) if d.isdigit())
    if a.action == 'list':
        for d in done:
            p = os.path.join(RUNS, d, 'summary.json')
            c = json.load(open(os.path.join(RUNS, d, 'config.json'), encoding='utf-8')) if os.path.exists(os.path.join(RUNS, d, 'config.json')) else {}
            print(d, c.get('created', ''), ','.join(c.get('models', [])), f"{len(c.get('seqs', []))} videos", 'smoke' if c.get('smoke') else '',
                  'done' if os.path.exists(p) else 'NOT FINISHED')
        return 0
    out = os.path.join(RUNS, f'{int(done[-1]) + 1 if done else 1:04d}')
    from harness import local_app
    py = local_app.venv_python()
    cmd = [py, '-u', os.path.join(ROOT, 'src', 'exp_shake.py'), '--out', out, '--models', a.models, '--seqs', a.seqs,
           '--offsets', a.offsets, '--perturb', a.perturb, '--jobs', str(a.jobs)] + (['--smoke'] if a.smoke else [])
    env = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1')
    with open(os.path.join(out if os.makedirs(out, exist_ok=True) is None else out, 'log.txt'), 'w', encoding='utf-8') as log:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in p.stdout:
            if 'Warning' in line or line.startswith('[SOT'):
                continue
            log.write(line); log.flush()
            sys.stdout.write(line); sys.stdout.flush()
        rc = p.wait()
    print(f'{"OK" if rc == 0 else "FAILED rc=" + str(rc)}: {out}')
    return rc
