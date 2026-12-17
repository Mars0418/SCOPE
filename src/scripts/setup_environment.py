#!/usr/bin/env python3
"""Create an isolated project venv while reusing existing compatible torch.

No installation or edits occur in the donor environment. Its site-packages are
appended via a project-local .pth. Project packages take precedence.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
    parser.add_argument('--donor-python', default='/mnt/gpu01/disk1/users/zhuzhenghan/envs/rdt/bin/python')
    parser.add_argument('--install', action='store_true')
    args = parser.parse_args()
    root, donor = Path(args.project_root).resolve(), args.donor_python
    facts = json.loads(subprocess.check_output([donor, '-c', 'import json,site,torch,sys; print(json.dumps({"version":sys.version,"sites":site.getsitepackages(),"torch":torch.__version__,"cuda":torch.version.cuda}))'], text=True))
    if not facts['cuda'] or tuple(map(int, facts['cuda'].split('.'))) < (12, 8):
        raise RuntimeError('Donor must provide torch built for CUDA >= 12.8 for RTX5090')
    env = root / 'envs/selfmvgte'
    if not (env / 'bin/python').exists():
        subprocess.run([donor, '-m', 'venv', str(env)], check=True)
    python = str(env / 'bin/python')
    own_site = Path(json.loads(subprocess.check_output([python, '-c', 'import json,site; print(json.dumps(site.getsitepackages()))'], text=True))[0])
    own_site.joinpath('donor_readonly.pth').write_text('\n'.join(facts['sites']) + '\n')
    subprocess.run([python, '-c', 'import torch; print(torch.__version__, torch.version.cuda)'], check=True)
    if args.install:
        subprocess.run([python, '-m', 'pip', 'install', '-i', 'https://pypi.tuna.tsinghua.edu.cn/simple', '-e', str(root / 'src')], check=True)
        subprocess.run([python, '-m', 'pip', 'install', '-i', 'https://pypi.tuna.tsinghua.edu.cn/simple', '-r', str(root / 'src/requirements-runtime.txt')], check=True)
    output = root / 'outputs/assets'
    output.mkdir(parents=True, exist_ok=True)
    facts.update(project_python=python, donor_python=donor, donor_environment_modified=False)
    (output / 'environment.json').write_text(json.dumps(facts, indent=2))
    print(json.dumps(facts, indent=2))


if __name__ == '__main__':
    main()
