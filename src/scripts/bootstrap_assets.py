#!/usr/bin/env python3
"""Find owned reusable assets first, then resume missing official downloads.

Run on the 5090 server. No credentials or global proxy changes are performed.
Uses the calling shell's proxy settings and records every asset/source outcome.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
import urllib.parse
from pathlib import Path

DA3_REVISION = '0e109ae307c5982f319a67cf6f9f99ccdc0ec97c'
ASSETS = {
    'dino': {
        'filename': 'dinov2_vitl14_pretrain.pth',
        'urls': ['https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth'],
        'minimum_bytes': 1_000_000_000,
        'architecture': 'dinov2_vitl14, no registers, embedding dim 1024, patch14',
    },
    'gazelle': {
        'filename': 'gazelle_dinov2_vitl14_inout.pt',
        'urls': ['https://github.com/fkryan/gazelle/releases/download/v1.0.0/gazelle_dinov2_vitl14_inout.pt'],
        'minimum_bytes': 1_000_000,
        'architecture': 'original official decoder, ViT-L/14 + in/out; no DINO backbone',
    },
    'gat': {
        'filename': 'gat_stwsge_gaze360_gf.ckpt',
        'urls': ['https://media.githubusercontent.com/media/idiap/gaze3d/main/checkpoints/gat_stwsge_gaze360_gf.ckpt'],
        'size': 126240134,
        'sha256': 'a3712eadc4fe2ee87e4d6f34e10e9c917492ae575be3ce7503dd26ff40af107a',
        'architecture': 'GaT, Gaze360+GazeFollow, Omnivore SwinT',
    },
    'da3': {
        'filename': 'da3-large-1.1/model.safetensors',
        'urls': [f'https://hf-mirror.com/depth-anything/DA3-LARGE-1.1/resolve/{DA3_REVISION}/model.safetensors',
                 f'https://huggingface.co/depth-anything/DA3-LARGE-1.1/resolve/{DA3_REVISION}/model.safetensors'],
        'size': 1643843860,
        'sha256': '739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64',
        'architecture': 'DA3-LARGE-1.1, relative multi-view depth; eye scale alignment required',
        'revision': DA3_REVISION,
    },
}
REPOSITORIES = {
    'dinov2': 'https://github.com/facebookresearch/dinov2.git',
    'gazelle': 'https://github.com/fkryan/gazelle.git',
    'gaze3d': 'https://github.com/idiap/gaze3d.git',
    'omnivore': 'https://github.com/facebookresearch/omnivore.git',
    'depth-anything-3': 'https://github.com/ByteDance-Seed/Depth-Anything-3.git',
    'mvgt_reference': 'https://github.com/cvlab-stonybrook/multi-view-gte.git',
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, spec):
    if not path.is_file():
        return None
    size = path.stat().st_size
    if size < spec.get('minimum_bytes', 1):
        return None
    if 'size' in spec and size != spec['size']:
        return None
    digest = sha256(path)
    if spec.get('sha256') and digest != spec['sha256']:
        return None
    method = 'official_sha256' if spec.get('sha256') else 'source_and_tensor_structure'
    if not spec.get('sha256'):
        try:
            import torch
        except ImportError:
            return {'path': str(path.resolve()), 'bytes': size, 'sha256': digest,
                    'status': 'unverified_requires_torch', 'verification': 'filename_is_not_sufficient'}
        state = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        if spec['filename'].startswith('dinov2'):
            if tuple(state.get('patch_embed.proj.weight', torch.empty(0)).shape) != (1024, 3, 14, 14):
                return None
            if tuple(state.get('blocks.0.attn.qkv.weight', torch.empty(0)).shape) != (3072, 1024):
                return None
            if any('register_tokens' in key for key in state):
                return None
        elif spec['filename'].startswith('gazelle'):
            if tuple(state.get('linear.weight', torch.empty(0)).shape) != (256, 1024, 1, 1):
                return None
            if not any(key.startswith('inout_head.') for key in state):
                return None
    return {'path': str(path.resolve()), 'bytes': size, 'sha256': digest,
            'status': 'ready', 'verification': method}


def owned_candidates(roots, names, max_depth=7):
    """Bounded traversal of user roots only; do not follow others' symlinks."""
    uid = os.getuid() if hasattr(os, 'getuid') else None
    found, visited = [], set()
    for base in roots:
        base = Path(base)
        if not base.exists():
            continue
        for folder, dirs, files in os.walk(base, followlinks=False):
            p = Path(folder)
            try:
                stat = p.stat()
            except OSError:
                dirs[:] = []; continue
            identity = (stat.st_dev, stat.st_ino)
            if identity in visited or (uid is not None and stat.st_uid != uid):
                dirs[:] = []; continue
            visited.add(identity)
            depth = len(p.relative_to(base).parts)
            dirs[:] = [d for d in dirs if d not in {'.git', 'node_modules', 'site-packages', 'Data', 'MVGT_Dataset', 'egocentric_color', 'kinect_color'} and depth < max_depth]
            for filename in files:
                q = p / filename
                try:
                    context = str(q).lower()
                    relevant = filename in names or ('dinov2' in filename.lower() and q.suffix in {'.pth', '.pt'})
                    relevant |= filename == 'model.safetensors' and ('da3' in context or 'depth-anything' in context)
                    if relevant and (uid is None or q.stat().st_uid == uid):
                        found.append(q)
                except OSError:
                    pass
    return found


def resume_download(urls, destination, log, expected_sha256=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + '.part')
    journal_path = part.with_suffix(part.suffix + '.journal.json')
    journal = json.loads(journal_path.read_text()) if journal_path.exists() else {}
    for url in urls:
        try:
            request = urllib.request.Request(url, method='HEAD')
            with urllib.request.urlopen(request, timeout=30) as response:
                current = {'url': url, 'final_host': urllib.parse.urlparse(response.url).hostname,
                           'content_length': response.headers.get('Content-Length'),
                           'etag': response.headers.get('ETag'), 'last_modified': response.headers.get('Last-Modified')}
        except Exception as exc:
            with log.open('a', encoding='utf-8') as handle:
                handle.write(f'HEAD failed {url}: {exc}\n')
            continue
        if part.exists() and part.stat().st_size > 0:
            if not journal and not expected_sha256:
                raise RuntimeError(f'Unidentified partial file preserved: {part}. Cannot verify its source.')
            if journal and not expected_sha256:
                if journal.get('url') != url:
                    continue
                for field in ['content_length', 'etag', 'last_modified']:
                    if journal.get(field) is not None and current.get(field) != journal[field]:
                        raise RuntimeError(f'Source metadata changed ({field}); preserve {part} and inspect before resuming')
        journal = {**current, 'expected_sha256': expected_sha256, 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S')}
        temporary = journal_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(journal, indent=2)); temporary.replace(journal_path)
        with log.open('a', encoding='utf-8') as handle:
            handle.write(f'\n{time.strftime("%Y-%m-%dT%H:%M:%S")} URL {url}\n')
            handle.flush()
            command = ['curl', '--fail', '--location', '--continue-at', '-', '--retry', '5',
                       '--retry-delay', '10', '--connect-timeout', '30', '--speed-limit', '1024',
                       '--speed-time', '120', '--output', str(part), url]
            result = subprocess.run(command, stdout=handle, stderr=handle)
        if result.returncode == 0:
            return part, url
    raise RuntimeError(f'Download incomplete; preserved {part}. See {log}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
    parser.add_argument('--scan-root', action='append')
    parser.add_argument('--download', action='store_true', help='Resume assets missing after bounded scan')
    parser.add_argument('--sources', action='store_true', help='Clone official source dependencies, Git-LFS payload disabled')
    parser.add_argument('--proxy-env', help='Optional mode600 JSON containing proxy environment variables; never printed')
    parser.add_argument('--only', nargs='+', choices=list(ASSETS), help='Process only these model assets; preserve other asset states')
    parser.add_argument('--sources-only', action='store_true', help='Prepare source repositories without touching model asset states')
    args = parser.parse_args()
    if args.proxy_env:
        private_env = json.loads(Path(args.proxy_env).read_text())
        if isinstance(private_env.get('environment'), dict):
            private_env = private_env['environment']
        for key, value in private_env.items():
            if key.lower() in {'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'}:
                os.environ[key] = str(value)
    root = Path(args.project_root).resolve()
    models, assets_output = root / 'models', root / 'outputs/assets'
    assets_output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    manifest_path = assets_output / 'manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    report = {'schema_version': 1, 'project_root': str(root), 'assets': previous.get('assets', {}), 'sources': previous.get('sources', {}),
              'scan_only_owned_files': True, 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S')}
    for source in report['sources'].values():
        if source.get('path') and Path(source['path']).exists():
            source['path'] = str(Path(source['path']).resolve())
    roots = args.scan_root or [str(models), '/home/hanyt22/.cache',
                              '/mnt/gpu01/disk1/users/zhuzhenghan/model',
                              '/mnt/gpu01/disk1/users/zhuzhenghan/src',
                              '/mnt/gpu09/disk1/zhuzhenghan']
    candidate_names = {Path(v['filename']).name for v in ASSETS.values()}
    candidates = owned_candidates(roots, candidate_names)
    touched_assets, touched_sources = set(), set()

    def save():
        import fcntl
        lock_path = assets_output / 'manifest.lock'
        lock = lock_path.open('a')
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        for field, touched in [('assets', touched_assets), ('sources', touched_sources)]:
            merged = current.get(field, {})
            merged.update({key: report[field][key] for key in touched})
            report[field] = merged
        temporary = manifest_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
        temporary.replace(manifest_path)
        fcntl.flock(lock, fcntl.LOCK_UN); lock.close()

    for key in ['gazelle', 'gat', 'da3', 'dino']:
        if args.sources_only:
            continue
        if args.only and key not in args.only:
            continue
        touched_assets.add(key)
        spec = ASSETS[key]
        destination = models / spec['filename']
        outcome = None
        matches = [p for p in candidates if p.name == Path(spec['filename']).name
                   or (key == 'dino' and 'dinov2' in p.name.lower())]
        for path in [destination] + matches:
            try:
                verified = verify(path, spec)
                if verified and verified['status'] == 'ready':
                    outcome = {**spec, **verified, 'reused': path != destination}
                    break
                if verified:
                    outcome = {**spec, **verified}
            except Exception as exc:
                report.setdefault('rejected_candidates', []).append({'path': str(path), 'reason': str(exc)})
        if outcome is None:
            part = destination.with_name(destination.name + '.part')
            outcome = {**spec, 'status': 'partial' if part.exists() else 'missing',
                       'partial_path': str(part), 'partial_bytes': part.stat().st_size if part.exists() else 0}
        report['assets'][key] = outcome
        save()
        if args.download and outcome['status'] in {'missing', 'partial'}:
            try:
                outcome.update(status='downloading', download_pid=os.getpid())
                save()
                part, source = resume_download(spec['urls'], destination, assets_output / f'{key}.download.log', spec.get('sha256'))
                checked = verify(part, spec)
                if checked is None or checked['status'] != 'ready':
                    raise RuntimeError('Downloaded payload failed checksum or architecture validation; preserved .part')
                if destination.exists():
                    raise RuntimeError(f'Existing invalid target preserved: {destination}; rename it before retry')
                part.replace(destination)
                report['assets'][key] = {**spec, **checked, 'path': str(destination.resolve()), 'source_url': source, 'reused': False}
            except Exception as exc:
                outcome['error'] = str(exc)
                part = destination.with_name(destination.name + '.part')
                outcome.update(status='partial' if part.exists() else 'missing', partial_bytes=part.stat().st_size if part.exists() else 0)
            save()
        print(key, report['assets'][key]['status'], flush=True)

    da3_outcome = report['assets'].get('da3', {})
    if da3_outcome.get('status') == 'ready' and args.download and (not args.only or 'da3' in args.only):
        config_path = Path(da3_outcome['path']).parent / 'config.json'
        if not config_path.exists():
            try:
                urls = [f'{host}/depth-anything/DA3-LARGE-1.1/resolve/{DA3_REVISION}/config.json'
                        for host in ['https://hf-mirror.com', 'https://huggingface.co']]
                part, source = resume_download(urls, config_path, assets_output / 'da3.config.log')
                json.loads(part.read_text()); part.replace(config_path)
            except Exception as exc:
                da3_outcome['config_error'] = str(exc)
        da3_outcome['config_ready'] = config_path.exists()
        save()
    if args.sources:
        for name, url in REPOSITORIES.items():
            touched_sources.add(name)
            destination = root / 'src/vendor' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                if not destination.exists():
                    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1')
                    subprocess.run(['git', 'clone', '--depth', '1', url, str(destination)], env=env, check=True)
                revision = subprocess.check_output(['git', '-C', str(destination), 'rev-parse', 'HEAD'], text=True).strip()
                report['sources'][name] = {'path': str(destination), 'url': url, 'revision': revision, 'status': 'ready'}
            except Exception as exc:
                report['sources'][name] = {'path': str(destination), 'url': url, 'status': 'missing_or_partial', 'error': str(exc)}
            save()
    print(f'Manifest: {manifest_path}', flush=True)


if __name__ == '__main__':
    main()
