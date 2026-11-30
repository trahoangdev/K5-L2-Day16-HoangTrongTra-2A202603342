"""Optional parallel, hash-checked download from the official PyTorch wheel index.

Windows CPython 3.12 only; install the resulting wheel with uv/pip afterwards.
Useful for slow individual CDN connections. No TLS checks are disabled.
"""
import concurrent.futures
import hashlib
import json
import re
import time
import urllib.parse
from pathlib import Path

import requests


def main():
    index = "https://download.pytorch.org/whl/cu128/torch/"
    filename = "torch-2.9.1+cu128-cp312-cp312-win_amd64.whl"
    response = requests.get(index, timeout=30)
    response.raise_for_status()
    matches = [url for url in re.findall(r'href="([^"]+)"', response.text)
               if filename == urllib.parse.unquote(url.split("#")[0].rsplit("/", 1)[-1])]
    if len(matches) != 1:
        raise ValueError("Expected exactly one matching wheel in official PyTorch index")
    wheel_url = urllib.parse.urljoin(index, matches[0])
    expected_hash = urllib.parse.parse_qs(urllib.parse.urlparse(wheel_url).fragment)["sha256"][0]
    wheel_url = wheel_url.split("#")[0]
    head = requests.head(wheel_url, timeout=30)
    head.raise_for_status()
    size = int(head.headers["Content-Length"])
    cache = Path(__file__).resolve().parent / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / filename
    part = cache / (filename + ".part")
    if target.exists():
        digest = hashlib.file_digest(target.open("rb"), "sha256").hexdigest()
        if digest == expected_hash:
            print(f"Already downloaded and verified: {target}", flush=True)
            return
        raise ValueError("Existing wheel hash differs from official index")
    with part.open("wb") as stream:
        stream.truncate(size)
    block = 16 * 1024 * 1024
    jobs = [(start, min(start + block - 1, size - 1)) for start in range(0, size, block)]

    def fetch(job):
        start, end = job
        expected_range = f"bytes {start}-{end}/{size}"
        for attempt in range(3):
            try:
                with requests.get(wheel_url, headers={"Range": f"bytes={start}-{end}"},
                                  stream=True, timeout=(15, 90)) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                        raise ValueError(f"Unexpected CDN byte range: {response.status_code} {response.headers.get('Content-Range')}")
                    received = 0
                    with part.open("r+b") as stream:
                        stream.seek(start)
                        for chunk in response.iter_content(1024 * 1024):
                            stream.write(chunk)
                            received += len(chunk)
                    if received != end - start + 1:
                        raise ValueError("Incomplete download segment")
                return received
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    done_bytes, started = 0, time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for number, future in enumerate(concurrent.futures.as_completed([pool.submit(fetch, j) for j in jobs]), 1):
            done_bytes += future.result()
            if number % 8 == 0 or done_bytes == size:
                print(f"PyTorch wheel: {done_bytes / size:.0%}, {done_bytes / 1024**2:.0f}/{size / 1024**2:.0f} MiB", flush=True)
    with part.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_hash:
        raise ValueError(f"Wheel SHA256 mismatch: {digest}")
    part.replace(target)
    (cache / "torch_wheel_provenance.json").write_text(json.dumps({
        "index": index, "wheel_url": wheel_url, "sha256": digest, "bytes": size,
        "seconds": time.perf_counter() - started,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Verified official SHA256: {digest}\nSaved: {target}", flush=True)


if __name__ == "__main__":
    main()
