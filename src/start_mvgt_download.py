"""Resume the private-proxy MVGT download in the background without a live terminal."""
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
DATA = Path('/mnt/gpu09/disk1/zhuzhenghan/mvgt')


def main():
    os.umask(0o077)
    logdir = PROJECT / 'outputs/mvgt_download'
    logdir.mkdir(parents=True, exist_ok=True)
    # Restore the dependency even when the resumable downloader is still alive.
    subprocess.run([sys.executable, str(PROJECT / 'src/research_proxyctl.py'), 'start'], check=True)
    pid_file = logdir / 'download.pid'
    if pid_file.exists():
        pid = int(pid_file.read_text().strip())
        proc = Path('/proc') / str(pid)
        if proc.exists():
            if proc.stat().st_uid == os.getuid() and str(PROJECT / 'src/download_mvgt.py').encode() in (proc / 'cmdline').read_bytes().split(b'\0'):
                print('Download already running PID ' + str(pid))
                return
            print('Stale PID record; the unrelated process is left untouched')
    private = PROJECT / 'envs/research-proxy'
    command = [sys.executable, '-u', str(PROJECT / 'src/download_mvgt.py'),
               '--url-file', str(private / 'mvgt_url.txt'),
               '--proxy-file', str(private / 'proxy_env.json'),
               '--output', str(DATA / 'MVGT_Dataset.zip'),
               '--adopt-part', str(DATA / 'MVGT.archive.part')]
    with (logdir / 'download.log').open('ab', buffering=0) as log:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                start_new_session=True, cwd=PROJECT / 'src')
    pid_file.write_text(str(proc.pid))
    os.chmod(pid_file, 0o600)
    time.sleep(1)
    if proc.poll() is not None:
        raise RuntimeError('Downloader exited; inspect private download log')
    print('Started resumable download PID ' + str(proc.pid))


if __name__ == '__main__':
    main()
