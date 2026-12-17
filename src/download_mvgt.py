"""Resume one authorized ZIP download; URL and proxy credentials stay in private files."""
from __future__ import annotations

import argparse
import errno
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
import zipfile


class PermanentError(Exception):
    pass


_STATE = None
_SOURCE = None


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as fp:
        json.dump(value, fp, indent=2)
        fp.flush()
        os.fsync(fp.fileno())
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def opener(proxy_file):
    proxy = None
    if proxy_file:
        cfg = json.loads(Path(proxy_file).read_text())
        proxy = cfg.get('http_proxy') or cfg.get('https_proxy')
    return urllib.request.build_opener(urllib.request.ProxyHandler(
        {'http': proxy, 'https': proxy} if proxy else {}))


def open_checked(client, request, timeout=60):
    try:
        response = client.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 401, 403, 404, 407, 410):
            raise PermanentError(f'HTTP {exc.code}; refresh authorized URL or access') from None
        raise
    except urllib.error.URLError as exc:
        reason = str(exc.reason)
        for code in (401, 403, 407):
            if f'Tunnel connection failed: {code}' in reason:
                raise PermanentError(f'Proxy tunnel access/authentication failure HTTP {code}') from None
        raise
    if 'html' in response.headers.get('Content-Type', '').lower():
        response.close()
        raise PermanentError('Received HTML instead of ZIP; login/download URL required')
    return response


def get_source(client, url):
    for attempt in range(1, 6):
        try:
            with open_checked(client, urllib.request.Request(url, method='HEAD')) as r:
                size = int(r.headers.get('Content-Length', '0'))
                if size <= 0:
                    raise PermanentError('Missing valid Content-Length')
                if r.headers.get('Accept-Ranges', '').lower() != 'bytes':
                    raise PermanentError('Source does not advertise byte ranges')
                return {'size': size, 'etag': r.headers.get('ETag'),
                        'last_modified': r.headers.get('Last-Modified'),
                        'url_sha256': hashlib.sha256(url.encode()).hexdigest()}
        except PermanentError:
            raise
        except Exception as exc:
            if attempt == 5:
                raise PermanentError('Source metadata unavailable after 5 attempts: ' + type(exc).__name__) from None
            time.sleep(min(2 ** attempt, 30))


def prefix_check(client, url, local, total):
    length = min(local.stat().st_size, 65536)
    if not length:
        return
    with open_checked(client, urllib.request.Request(url, headers={
        'Range': f'bytes=0-{length - 1}', 'Accept-Encoding': 'identity'})) as r:
        expected = f'bytes 0-{length - 1}/{total}'
        if r.status != 206 or r.headers.get('Content-Range') != expected:
            raise PermanentError('Prefix verification returned unexpected Content-Range')
        remote = r.read(length + 1)
    with local.open('rb') as fp:
        if fp.read(length) != remote:
            raise PermanentError('Existing partial file is not this source; preserving it')


def main():
    global _STATE, _SOURCE
    ap = argparse.ArgumentParser()
    ap.add_argument('--url-file', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--proxy-file')
    ap.add_argument('--adopt-part')
    args = ap.parse_args()
    os.umask(0o077)
    target = Path(args.output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.part')
    state = target.with_name(target.name + '.download.json')
    _STATE = state
    lock = target.with_name(target.name + '.lock')
    # Kernel lock releases on disconnect or power loss; no stale lock problem.
    import fcntl
    lock_fp = lock.open('a')
    try:
        fcntl.flock(lock_fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise PermanentError('Another downloader owns the target') from None
    url = Path(args.url_file).read_text().strip()
    if not url.startswith('https://'):
        raise PermanentError('Expected authorized HTTPS URL')
    client = opener(args.proxy_file)
    source = get_source(client, url)
    _SOURCE = source
    if state.exists():
        old = json.loads(state.read_text())
        if old.get('source') != source:
            raise PermanentError('Source changed; preserving existing partial file')
    if target.exists():
        if target.stat().st_size != source['size']:
            raise PermanentError('Final output exists with unexpected size')
        validate(target, state, source)
        atomic_json(state, {'source': source, 'status': 'complete', 'bytes': source['size'],
                           'updated_unix': time.time(), 'zip_crc_passed': True})
        return
    if args.adopt_part and not partial.exists():
        existing = Path(args.adopt_part).resolve()
        if existing.exists():
            prefix_check(client, url, existing, source['size'])
            count = existing.stat().st_size
            with existing.open('rb') as src, partial.open('xb') as dst:
                remaining = count
                while remaining:
                    block = src.read(min(1024 * 1024, remaining))
                    if not block:
                        raise PermanentError('Existing partial file changed during adoption')
                    dst.write(block)
                    remaining -= len(block)
                dst.flush()
                os.fsync(dst.fileno())
            print(f'Adopted verified prefix: {count} bytes; original preserved', flush=True)
    if partial.exists():
        prefix_check(client, url, partial, source['size'])
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > source['size']:
        raise PermanentError('Partial file larger than source; preserving it')
    if shutil.disk_usage(target.parent).free < source['size'] - offset + 1024 ** 3:
        raise PermanentError('Not enough free storage for archive plus 1 GiB margin')
    started = time.monotonic()
    initial = offset
    failures = 0
    print(f'Source bytes={source["size"]}, resume={offset}', flush=True)
    while offset < source['size']:
        atomic_json(state, {'source': source, 'status': 'downloading', 'bytes': offset,
                           'updated_unix': time.time(), 'pid': os.getpid()})
        try:
            headers = {'Range': f'bytes={offset}-{source["size"] - 1}',
                       'Accept-Encoding': 'identity'}
            if source['etag']:
                headers['If-Range'] = source['etag']
            with open_checked(client, urllib.request.Request(url, headers=headers)) as r:
                expected = f'bytes {offset}-{source["size"] - 1}/{source["size"]}'
                if r.status != 206 or r.headers.get('Content-Range') != expected:
                    raise PermanentError('Range/source changed; preserving partial file')
                if source['etag'] and r.headers.get('ETag') != source['etag']:
                    raise PermanentError('ETag changed; preserving partial file')
                last_sync = time.monotonic()
                with partial.open('ab', buffering=0) as fp:
                    while offset < source['size']:
                        block = r.read(min(65536, source['size'] - offset))
                        if not block:
                            raise ConnectionError('Source closed before expected length')
                        if offset == 0 and block[:4] != b'PK\x03\x04':
                            raise PermanentError('Response is not a ZIP local header')
                        fp.write(block)
                        offset += len(block)
                        failures = 0
                        now = time.monotonic()
                        if now - last_sync >= 15:
                            os.fsync(fp.fileno())
                            speed = (offset - initial) / max(now - started, 0.001)
                            atomic_json(state, {'source': source, 'status': 'downloading',
                                'bytes': offset, 'average_bytes_per_second': speed,
                                'updated_unix': time.time(), 'pid': os.getpid()})
                            print(f'{offset}/{source["size"]} bytes, avg {speed/1024:.1f} KiB/s', flush=True)
                            last_sync = now
                    os.fsync(fp.fileno())
        except PermanentError:
            raise
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
                ConnectionError, socket.timeout, OSError, http.client.IncompleteRead) as exc:
            if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EACCES, errno.EROFS):
                raise PermanentError('Local storage failure: ' + errno.errorcode[exc.errno]) from None
            failures += 1
            offset = partial.stat().st_size if partial.exists() else 0
            delay = min(60, 2 ** min(failures, 6))
            print(f'Transient {type(exc).__name__}; resume at {offset} after {delay}s', flush=True)
            time.sleep(delay)
    validate(partial, state, source)
    os.replace(partial, target)
    atomic_json(state, {'source': source, 'status': 'complete', 'bytes': source['size'],
                       'updated_unix': time.time(), 'zip_crc_passed': True})
    print('Complete: ZIP CRC verified and final filename committed', flush=True)


def validate(path, state, source):
    atomic_json(state, {'source': source, 'status': 'validating', 'bytes': path.stat().st_size,
                       'updated_unix': time.time(), 'pid': os.getpid()})
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise PermanentError('ZIP CRC failed; partial preserved for inspection')
            print(f'ZIP entries={len(archive.infolist())}; CRC passed', flush=True)
    except zipfile.BadZipFile:
        raise PermanentError('Invalid ZIP structure; partial preserved for inspection') from None


if __name__ == '__main__':
    try:
        main()
    except PermanentError as exc:
        if _STATE is not None:
            try:
                previous = json.loads(_STATE.read_text()) if _STATE.exists() else {'source': _SOURCE}
                previous.update(status='stopped', reason=str(exc), updated_unix=time.time())
                atomic_json(_STATE, previous)
            except OSError:
                pass
        print('STOP: ' + str(exc), file=sys.stderr, flush=True)
        sys.exit(3)
