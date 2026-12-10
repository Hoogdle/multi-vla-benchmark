#!/usr/bin/env python3
"""Read-only audit of the optional, private, local execution bundle."""
from pathlib import Path
import argparse
import json
import os
import subprocess


def audit(root):
    support = root / '.support'
    checks = []
    def check(name, ok, detail):
        checks.append(dict(name=name, ok=bool(ok), detail=detail))
    for relative in ['archives/migration', 'software/IsaacLab', 'software/Isaac-GR00T',
                     'software/openpi', 'software/Qwen2.5-VL', 'software/lerobot',
                     'envs/isaaclab/bin/python', 'envs/groot/bin/python', 'envs/pi05/bin/python',
                     'python/openpi_base/bin/python3.11', 'caches/huggingface/hub',
                     'caches/openpi/openpi-assets/checkpoints/pi05_base/params', 'runtime_env.sh']:
        check(relative, (support / relative).exists(), relative)
    external, broken = [], []
    for base in [support / name for name in ['envs', 'python', 'software', 'caches']]:
        for directory, dirs, files in os.walk(base, followlinks=False):
            for name in dirs + files:
                path = Path(directory) / name
                if not path.is_symlink(): continue
                target = path.resolve()
                if str(target).startswith('/home/') and not target.is_relative_to(root):
                    external.append(dict(path=str(path.relative_to(root)), target=str(target)))
                if not path.exists(): broken.append(str(path.relative_to(root)))
    check('runtime_external_home_links', not external, external)
    check('runtime_broken_links', not broken, broken)
    probe = ('import sys,json,importlib.util; '
             'print(json.dumps(dict(prefix=sys.prefix,base_prefix=sys.base_prefix,'
             'paths=[p for p in sys.path if p.startswith("/home/")],'
             'modules={n:importlib.util.find_spec(n).origin for n in sys.argv[1:]})))')
    for backend, modules in [('isaaclab', ['torch', 'isaacsim', 'isaaclab', 'lerobot']),
                             ('groot', ['gr00t', 'torch', 'transformers']),
                             ('pi05', ['openpi', 'openpi_client', 'jax'])]:
        command = [str(root / 'standalone'), 'exec', str(support / 'envs' / backend / 'bin/python'), '-c', probe, *modules]
        process = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)
        try:
            detail = json.loads(process.stdout.strip().splitlines()[-1])
            paths = [detail['prefix'], detail['base_prefix'], *detail['paths'], *detail['modules'].values()]
            ok = process.returncode == 0 and all(Path(p).resolve().is_relative_to(root) for p in paths if p)
        except (ValueError, IndexError, KeyError):
            ok, detail = False, process.stderr[-1000:]
        check(backend + '.internal_python_and_imports', ok, detail)
    process = subprocess.run([str(root / 'standalone'), 'doctor', '--runtime'], cwd=root, capture_output=True, text=True, timeout=90)
    try: detail = json.loads(process.stdout)
    except ValueError: detail = process.stderr[-1000:]
    check('runtime_doctor', process.returncode == 0, detail)
    return dict(status='pass' if all(c['ok'] for c in checks) else 'fail', root=str(root), checks=checks,
                scope='Retained project runtime and artifacts; OS/drivers and unrelated home projects are outside this audit.',
                full_policy_inference_or_training_retested=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = audit(args.root.resolve())
    print(json.dumps(result, indent=2))
    return int(result['status'] != 'pass')


if __name__ == '__main__':
    raise SystemExit(main())
