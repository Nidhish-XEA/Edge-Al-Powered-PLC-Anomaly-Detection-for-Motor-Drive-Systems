from __future__ import annotations
import re, time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse
import requests

BASE_URL = 'https://groups.uni-paderborn.de/kat/BearingDataCenter/'
PROJECT_DIR = Path(__file__).resolve().parent
DOWNLOAD_DIR = PROJECT_DIR / 'paderborn_downloads'
ALLOWED_EXTENSIONS = {'.rar', '.txt'}
CHUNK_SIZE = 1024 * 1024
MAX_RETRIES = 8
TIMEOUT = (20, 120)

class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        if tag.lower() == 'a':
            href = dict(attrs).get('href')
            if href: self.links.append(href)

def get_session():
    s = requests.Session()
    s.headers.update({'User-Agent': 'Mozilla/5.0 (compatible; research-dataset-downloader/1.0)'})
    return s

def discover_files(session):
    r = session.get(BASE_URL, timeout=TIMEOUT); r.raise_for_status()
    parser = LinkParser(); parser.feed(r.text)
    found, seen = [], set()
    base_path = urlparse(BASE_URL).path.rstrip('/')
    for href in parser.links:
        url = urljoin(BASE_URL, href); parsed = urlparse(url)
        name = unquote(Path(parsed.path).name)
        if parsed.netloc != urlparse(BASE_URL).netloc or Path(name).suffix.lower() not in ALLOWED_EXTENSIONS: continue
        if parsed.path.rstrip('/').rsplit('/', 1)[0] != base_path or name in seen: continue
        seen.add(name); found.append((name, url))
    return found

def remote_size(session, url):
    try:
        r = session.head(url, allow_redirects=True, timeout=TIMEOUT)
        value = r.headers.get('Content-Length') if r.status_code < 400 else None
        return int(value) if value and value.isdigit() else None
    except requests.RequestException:
        return None

def finalize_part(part, final):
    for attempt in range(1, 11):
        try:
            part.replace(final); return True
        except OSError as exc:
            print(f'  Could not rename partial file ({attempt}/10): {exc}')
            time.sleep(2)
    print(f'  Could not rename yet. Preserve {part}; rerun the script later.')
    return False

def download_one(session, name, url):
    final = DOWNLOAD_DIR / name; part = DOWNLOAD_DIR / (name + '.part')
    expected = remote_size(session, url)
    if final.exists():
        size = final.stat().st_size
        if expected is not None and size == expected:
            print(f'Already complete; keeping {name} ({size:,} bytes)'); return True
        if expected is None and size > 0:
            print(f'Remote size unavailable; keeping existing {name} ({size:,} bytes).'); return True
        backup = final.with_name(final.name + '.old')
        try:
            if backup.exists(): backup.unlink()
            final.replace(backup)
        except OSError as exc:
            print(f'  Cannot move old file aside: {exc}'); return False
    if part.exists() and expected is not None:
        size = part.stat().st_size
        if size == expected:
            print(f'{name}.part already has expected size; finalizing without downloading again.')
            return finalize_part(part, final)
        if size > expected:
            print('  Partial file is larger than expected; restarting from zero.'); part.unlink()
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {'Range': f'bytes={existing}-'} if existing else {}
            with session.get(url, headers=headers, stream=True, timeout=TIMEOUT) as response:
                if response.status_code == 416:
                    current = part.stat().st_size if part.exists() else 0
                    if expected is not None and current == expected:
                        print(f'  HTTP 416, but {name}.part is complete; finalizing.')
                        return finalize_part(part, final)
                    print(f'  HTTP 416: server rejected resume offset for {name}; restarting from byte zero.')
                    part.unlink(missing_ok=True); time.sleep(1); continue
                if response.status_code == 200 and existing:
                    mode = 'wb'  # Server ignored Range; overwrite rather than append duplicate bytes.
                elif response.status_code == 206 and existing:
                    mode = 'ab'
                    content_range = response.headers.get('Content-Range', '')
                    match = re.match(r'bytes\s+(\d+)-', content_range, re.I)
                    if match and int(match.group(1)) != existing:
                        print(f'  Unexpected Content-Range {content_range}; restarting.')
                        part.unlink(missing_ok=True); continue
                else:
                    response.raise_for_status(); mode = 'wb'
                response.raise_for_status()
                print(f'Downloading {name} (attempt {attempt}/{MAX_RETRIES})...')
                with open(part, mode) as out:
                    for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk: out.write(chunk)
            actual = part.stat().st_size
            if expected is not None and actual != expected:
                print(f'  Size mismatch: received {actual:,}, expected {expected:,} bytes.')
                if actual > expected: part.unlink(missing_ok=True)
                continue
            if actual == 0:
                print('  Empty response; retrying.'); continue
            if finalize_part(part, final):
                print(f'Completed {name} ({actual:,} bytes)'); return True
            return False
        except (requests.RequestException, OSError) as exc:
            print(f'  Attempt {attempt} failed for {name}: {exc}'); time.sleep(min(2 * attempt, 10))
    print(f'FAILED: {name} after {MAX_RETRIES} attempts. Partial file preserved.'); return False

def main():
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    session = get_session()
    print(f'Download folder: {DOWNLOAD_DIR}')
    print('Reading official Paderborn Bearing Data Center file listing...')
    try: files = discover_files(session)
    except requests.RequestException as exc: raise SystemExit(f'Could not read dataset listing: {exc}')
    if not files: raise SystemExit('No .rar or .txt files found. Check the dataset page or internet connection.')
    print(f'Found {len(files)} files.')
    failed = []
    for i, (name, url) in enumerate(files, 1):
        print(f'\n[{i}/{len(files)}] {name}')
        if not download_one(session, name, url): failed.append(name)
    print('\nDownload run finished.')
    if failed:
        print('Files needing attention:'); [print(f'  - {n}') for n in failed]
        print('Rerun later; completed files are kept and partial files are resumed safely.')
    else: print('All listed files are present according to available size checks.')

if __name__ == '__main__': main()
