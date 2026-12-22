"""Write crab_arena/gpu_libs.json: which library files `crab setup gpu` takes out of
NVIDIA's own wheels on PyPI, and where each one lies in its wheel.

    python tools/release/gpu_libs.py WHEEL_DIR

WHEEL_DIR holds the wheels, or receives them (2.3 GB). Each wheel is checked against the
SHA-256 that PyPI lists, and each file against the wheel's own RECORD. A wheel is a zip
file, and PyPI never changes a file once it is published, so Crab asks for the bytes of
one member at a time and checks what it unpacks against the SHA-256 written here.
"""
import base64
import csv
import hashlib
import io
import json
import struct
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "crab_arena" / "gpu_libs.json"

# The versions every GPU measurement of Crab was made with.
SET = "cuda12.6-cudnn9.10.2"
CUDA = ("NVIDIA CUDA Toolkit End User License Agreement", "https://docs.nvidia.com/cuda/eula/index.html")
CUDNN = ("NVIDIA cuDNN Software License Agreement", "https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html")
PACKAGES = [
    ("NVRTC", "nvidia-cuda-nvrtc-cu12", "12.6.85", CUDA),
    ("cuBLAS", "nvidia-cublas-cu12", "12.6.4.1", CUDA),
    ("cuDNN", "nvidia-cudnn-cu12", "9.10.2.21", CUDNN),
]
PLATFORMS = {"windows-x86_64": "win_amd64", "linux-x86_64": "x86_64"}
# Never loaded by Crab: a second NVRTC, the BLAS drop-in, and cuDNN's recurrent and
# attention layers (a fifth of the download).
SKIP = ("nvrtc64_120_0.alt.dll", "nvblas64_12.dll", "libnvblas.so.12", "cudnn_adv64_9.dll", "libcudnn_adv.so.9")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def member(wheel, raw, info, record):
    raw.seek(info.header_offset)
    head = raw.read(30)
    assert head[:4] == b"PK\3\4" and info.compress_type == zipfile.ZIP_DEFLATED, info.filename
    names = sum(struct.unpack("<HH", head[26:30]))
    h, size = hashlib.sha256(), 0
    with wheel.open(info) as f:
        while block := f.read(1 << 20):
            h.update(block)
            size += len(block)
    listed = record[info.filename].removeprefix("sha256=")
    assert base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode() == listed, info.filename
    return {"offset": info.header_offset + 30 + names, "packed": info.compress_size, "bytes": size, "sha256": h.hexdigest()}


def package(folder, tag, title, name, version, licence):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json") as r:
        listed = [u for u in json.load(r)["urls"] if tag in u["filename"]]
    assert len(listed) == 1, (name, tag)
    wheel = listed[0]
    path = folder / wheel["filename"]
    if not path.is_file():
        subprocess.run(["curl", "-fL", "--retry", "5", "-o", str(path), wheel["url"]], check=True)
    assert path.stat().st_size == wheel["size"] and sha256(path) == wheel["digests"]["sha256"], path
    files = []
    with zipfile.ZipFile(path) as z, open(path, "rb") as raw:
        record = next(n for n in z.namelist() if n.endswith(".dist-info/RECORD"))
        record = {r[0]: r[1] for r in csv.reader(io.StringIO(z.read(record).decode()))}
        for info in z.infolist():
            base = info.filename.rsplit("/", 1)[-1]
            if base.lower() == "license.txt":
                files.append({"name": f"LICENSE-{name}.txt"} | member(z, raw, info, record))
            elif (base.endswith(".dll") or ".so" in base) and base not in SKIP:
                files.append({"name": base} | member(z, raw, info, record))
    files.sort(key=lambda f: (not f["name"].startswith("LICENSE"), f["packed"]))
    return {
        "title": title, "package": name, "version": version, "licence": licence[0], "licence_url": licence[1],
        "wheel": wheel["filename"], "url": wheel["url"], "wheel_bytes": wheel["size"], "files": files,
    }


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    out = {"schema": 1, "set": SET, "platforms": {
        p: [package(folder, tag, *row) for row in PACKAGES] for p, tag in PLATFORMS.items()
    }}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for p, packages in out["platforms"].items():
        files = [f for k in packages for f in k["files"]]
        print(f"{p}: {len(files)} files, {sum(f['packed'] for f in files) / 1e6:.0f} MB to fetch, "
              f"{sum(f['bytes'] for f in files) / 1e6:.0f} MB on disk")


if __name__ == "__main__":
    main()
