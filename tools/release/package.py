"""Release packaging for the crab executable (standard library only).

    python tools/release/package.py zip --binary PATH --platform NAME --out DIR [--no-smoke]
    python tools/release/package.py sums DIR
    python tools/release/package.py check-tag TAG
    python tools/release/package.py check-tree
    python tools/release/package.py check-docs

zip        stages crab-v<version>-<platform>/ with the executable (renamed crab or
           crab.exe), LICENSE-MIT and LICENSE-APACHE (both required), README.md
           and the user docs (DOCS) under their repository paths,
           THIRD-PARTY-NOTICES.txt (tools/release/third_party.py) and a
           BUILD.txt (commit, rustc, target, rustflags, features), runs
           `crab --version` (under $CRAB_SMOKE_RUNNER, if set) unless
           --no-smoke, and writes DIR/<stage>.zip. A relative link in the
           docs to a file the zip does not carry becomes a link to that file
           at tag v<version> of the public repository; a link to a file that
           does not exist fails the build, and so does any relative link
           left that does not resolve inside the stage.
check-docs stages the docs alone, as zip does, and runs the same link check.
           Word lists and weights are never packed.
sums       writes DIR/SHA256SUMS ("<sha256>  <file>" per line, sorted), the
           layout of Macondo's releases.
check-tag  fails unless TAG is v<version of crab_arena/Cargo.toml>, README.md
           has no RELEASE-TODO placeholders left and it lists every platform's zip.
weights-entry NAME PATH --version vN
           prints the crab_arena/weights.json entry for a weights file, named
           crab-net-vN.bin for crab-net and crab-racknet-vN.bin for racknet.
           Refuses another NAME, a file without that model's magic (MAGIC),
           and a file name the manifest already lists with other bytes.
check-only ONLY --cuda true|false
           fails unless ONLY is empty or one PLATFORMS name, and not a -cuda
           platform while the CUDA builds are off: a manual run's selector.
check-weights [--repo OWNER/NAME]
           fails unless every published entry of crab_arena/weights.json is an
           asset of the release the manifest names, with the listed size,
           SHA-256 and leading magic. A published entry whose `format` is not
           its model's magic (MAGIC) fails too. Downloads each asset with
           the gh CLI.
cuda-libs  [--beside DIR] reports where the CUDA 12 libraries the -cuda builds
           load are found (DIR first, then the system search path). It
           only reports; it never fails.
check-tree fails if git tracks a word list, a leave table, network weights or
           a new file over the size cap.
"""

import argparse
import hashlib
import os
import posixpath
import re
import stat
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import formats  # noqa: E402
# The zip names the README lists. A new platform is added here and there together.
PLATFORMS = {
    "linux-x86_64": "Linux, any x86_64 CPU",
    "linux-x86_64-v3": "Linux, x86-64-v3 CPU (AVX2: Intel 2013+, AMD 2015+)",
    "linux-aarch64": "Linux, arm64",
    "linux-x86_64-cuda": "Linux, x86_64 with an NVIDIA GPU",
    "windows-x86_64": "Windows, any x86_64 CPU",
    "windows-x86_64-v3": "Windows, x86-64-v3 CPU (AVX2: Intel 2013+, AMD 2015+)",
    "windows-x86_64-cuda": "Windows, x86_64 with an NVIDIA GPU",
    "osx-arm64": "macOS, Apple silicon",
}
# Tracked research fixtures already over the cap. Nothing may join them.
SIZE_CAP = 8 << 20
OVERSIZE_ALLOWED = {"tools/fixtures/afterfield/physical-lines-player.zip"}


def version():
    text = (ROOT / "crab_arena" / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        sys.exit("no version in crab_arena/Cargo.toml")
    return m.group(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_info(a):
    try:
        rustc = subprocess.run(["rustc", "-V"], capture_output=True, text=True).stdout.strip()
    except OSError:
        rustc = "rustc unknown"
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    lines = [
        f"crab {version()} {a.platform}: {PLATFORMS[a.platform]}",
        f"commit {commit or 'unknown'}",
        rustc,
        f"target {a.target or 'host'}",
        f"rustflags {a.rustflags.strip() or '(none)'}",
        f"features {a.features.strip() or '(default)'}",
    ]
    return "\n".join(lines) + "\n"


# The public repository. Links from the zipped docs to files the zip does not
# carry point at the release tag there.
PUBLIC_REPO = "https://github.com/Tomodovodoo/Crab"
# Every file a zip carries besides the executable, the licenses and the
# generated notes, under its repository path, so README.md's relative links
# resolve inside the archive. Each is reviewed: add a file here only after
# it is in the public export.
DOCS = (
    "README.md", "CHANGELOG.md",
    "docs/cli.md", "docs/integrations.md", "docs/training.md", "docs/benchmarks.md", "docs/architecture.md",
    "docs/api/README.md", "docs/api/cli.md", "docs/api/formats.md", "docs/api/library.md",
    "docs/api/ndjson.md", "docs/api/siu.md",
    "docs/api/schema/ndjson-v1/codes.json", "docs/api/schema/ndjson-v1/output.schema.json",
    "docs/api/schema/ndjson-v1/request.schema.json",
)
# Public files under docs/ that zips leave out on purpose. Any other public or
# untracked file under docs/ fails the check, so nothing is shipped or left
# out unreviewed.
DOCS_NOT_ZIPPED = (
    "docs/release/RELEASING.md", "docs/release/STOP-LATENCY.md",
    "docs/release/stop-latency.json",
)
SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]{1,31}:")


def git_files():
    """Tracked files, or None without git."""
    try:
        r = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    except OSError:
        return None
    return set(filter(None, r.stdout.decode("utf-8").split("\0"))) if r.returncode == 0 else None


# The development repository's reviewed export lists, and the marker a public
# export carries instead: the exporter writes every exported path into it.
INVENTORY = "tools/release/public-inventory.txt"
DENY = "tools/release/public-deny.txt"
EXPORT_MARKER = "tools/release/exported-files.txt"
EXPORT_HEADER = "# crab public export"


def public_view():
    """(public files, tracked files or None, source). In the development
    repository: the tracked files in the reviewed inventory that no deny
    pattern excludes (every export checks the inventory against its lists).
    In a public export: the paths its marker lists. Anywhere else the check
    cannot tell what is public, and exits."""
    tracked = git_files()
    read = lambda p: [l.strip() for l in (ROOT / p).read_text(encoding="utf-8").splitlines() if l.strip()]
    if (ROOT / INVENTORY).is_file():
        if tracked is None:
            sys.exit(f"{INVENTORY} is here but git is not: cannot tell which files are tracked")
        if not (ROOT / DENY).is_file():
            sys.exit(f"{INVENTORY} exists but {DENY} does not")
        inventory = {l.partition(" sha256:")[0].strip() for l in read(INVENTORY) if not l.startswith("#")}
        deny = [l for l in read(DENY) if not l.startswith("#")]
        return {f for f in tracked & inventory if not any(formats.matches(f, d) for d in deny)}, tracked, "lists"
    if (ROOT / EXPORT_MARKER).is_file():
        lines = read(EXPORT_MARKER)
        if not lines or lines[0] != EXPORT_HEADER:
            sys.exit(f"{EXPORT_MARKER} does not start with {EXPORT_HEADER!r}")
        return {l for l in lines if not l.startswith("#")}, tracked, "marker"
    sys.exit(f"cannot tell which files are public: neither {INVENTORY} (the development repository) "
             f"nor {EXPORT_MARKER} (a public export) is here")


def linked(path):
    """Whether `path` is a symbolic link, a junction or another reparse point."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return (stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            or bool(getattr(os.path, "isjunction", lambda _: False)(path)))


def link_problems(files):
    """Listed files that are, or sit under, a link: a zip copies only what the repository holds."""
    bad = []
    for f in files:
        p = ROOT / f
        while p != ROOT and ROOT in p.parents:
            if linked(p):
                bad.append(f"{f}: {p.relative_to(ROOT).as_posix()} is a symbolic link, junction or reparse point")
                break
            p = p.parent
    return bad


QUOTE = re.compile(r"(?: {0,3}>[ \t]?)+")


def code_mask(text):
    """`text` with blockquote markers, fenced code blocks and inline code
    spans blanked (newlines kept), so offsets still match the original."""
    out = list(text)
    lines = text.splitlines(keepends=True)
    pos, fence, prose = 0, None, []
    for line in lines:
        q = QUOTE.match(line)
        prefix, depth = (q.end(), q.group(0).count(">")) if q else (0, 0)
        for i in range(pos, pos + prefix):
            out[i] = " "
        content = line[prefix:]
        body = content.lstrip(" ")
        indent = len(content) - len(body)
        m = re.match(r"(`{3,}|~{3,})", body) if indent <= 3 else None
        if fence and depth < fence[1]:
            fence = None  # the blockquote holding the fence ended, and the fence with it
        if fence:
            if m and m.group(1)[0] == fence[0][0] and len(m.group(1)) >= len(fence[0]) and not body[len(m.group(1)):].strip():
                fence = None
            for i in range(pos + prefix, pos + len(line.rstrip("\r\n"))):
                out[i] = " "
        elif m and not (m.group(1)[0] == "`" and "`" in body[len(m.group(1)):]):
            fence = (m.group(1), depth)
            for i in range(pos + prefix, pos + len(line.rstrip("\r\n"))):
                out[i] = " "
        else:
            prose.append((pos, line))
        pos += len(line)
    s = "".join(out)
    # Code spans, within one paragraph: a run of N backticks to the next run of exactly N.
    para = []
    for start, line in prose + [(len(text), "")]:
        blank = not s[start:start + len(line)].strip()
        if not blank and (not para or para[-1][0] + len(para[-1][1]) == start):
            para.append((start, line))
            continue
        if para:
            a = para[0][0]
            b = para[-1][0] + len(para[-1][1])
            seg = s[a:b]
            i = 0
            while i < len(seg):
                if seg[i] == "\\":
                    i += 2
                    continue
                if seg[i] != "`":
                    i += 1
                    continue
                n = len(re.match(r"`+", seg[i:]).group(0))
                close = re.compile(rf"(?<!`)`{{{n}}}(?!`)").search(seg, i + n)
                if close:
                    for k in range(a + i, a + close.end()):
                        if out[k] not in "\r\n":
                            out[k] = " "
                    i = close.end()
                else:
                    i += n
        para = [] if blank else [(start, line)]
    return "".join(out)


def _space(s, i, newline=True):
    """Skip spaces and tabs, and at most one line ending when `newline`."""
    while i < len(s) and s[i] in " \t":
        i += 1
    if newline and s.startswith("\r\n", i):
        i += 2
    elif newline and i < len(s) and s[i] == "\n":
        i += 1
    while i < len(s) and s[i] in " \t":
        i += 1
    return i


def _destination(s, i):
    """(end, angle) of a link destination starting at s[i], or None."""
    if i < len(s) and s[i] == "<":
        j = i + 1
        while j < len(s) and s[j] not in "<>\n":
            j += 2 if s[j] == "\\" else 1
        return (j + 1, True) if j < len(s) and s[j] == ">" else None
    j, depth = i, 0
    while j < len(s) and not s[j].isspace() and ord(s[j]) >= 32:
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            if depth == 0:
                break
            depth -= 1
        j += 1
    return (j, False) if depth == 0 else None


def _title(s, i):
    """End of a link title starting at s[i], or None."""
    if i >= len(s) or s[i] not in "\"'(":
        return None
    close = ")" if s[i] == "(" else s[i]
    j = i + 1
    while j < len(s) and s[j] != close:
        j += 2 if s[j] == "\\" else 1
    return j + 1 if j < len(s) else None


def md_links(text):
    """Every link destination outside code: inline links and images, and
    reference definitions. Yields (start, end, dest, angle, image), where
    text[start:end] is the destination as written."""
    s = code_mask(text)
    for m in re.finditer(r"\]\(", s):
        # The opening bracket, for images: the nearest unmatched "[" before.
        depth, k = 0, m.start() - 1
        while k >= 0 and not (s[k] == "[" and depth == 0) and not s.startswith("\n\n", k):
            depth += {"]": 1, "[": -1}.get(s[k], 0)
            k -= 1
        if k < 0 or s[k] != "[":
            continue
        i = _space(s, m.end())
        d = _destination(s, i)
        if not d:
            continue
        end, angle = d
        j = _space(s, end)
        if j < len(s) and s[j] != ")" and j > end:
            t = _title(s, j)
            j = _space(s, t) if t else -1
        if j < 0 or j >= len(s) or s[j] != ")":
            continue
        dest = text[i + 1:end - 1] if angle else text[i:end]
        yield i, end, dest, angle, k > 0 and s[k - 1] == "!"
    # Reference definitions, an image's when an image uses the label:
    # ![alt][label], ![label][] and ![label].
    norm = lambda label: " ".join(label.split()).casefold()
    images = set()
    for m in re.finditer(r"!\[((?:[^\]\\]|\\.)*)\](?:\[((?:[^\]\\]|\\.)*)\])?(?!\()", s):
        images.add(norm(m.group(2) or m.group(1)))
    for m in re.finditer(r"(?m)^[ \t]*\[((?:[^\]\\\n]|\\.)+)\]:", s):
        i = _space(s, m.end())
        d = _destination(s, i)
        if d and d[0] > i:
            end, angle = d
            yield i, end, (text[i + 1:end - 1] if angle else text[i:end]), angle, norm(m.group(1)) in images


def is_relative(dest):
    return bool(dest) and not dest.startswith(("#", "//")) and not SCHEME.match(dest)


def link_path(doc, dest):
    """The repository path a relative destination in `doc` names (escapes
    and percent-encoding undone), or None if it leaves the tree."""
    from urllib.parse import unquote
    path = unquote(re.sub(r"\\(.)", r"\1", re.split(r"[#?]", dest, maxsplit=1)[0]))
    if not path:
        return doc
    if path.startswith("/"):
        return None
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(doc), path))
    return None if joined == ".." or joined.startswith("../") else joined


def docs_listing_problems(public, tracked, source):
    """Files under docs/ that are neither zipped nor left out on purpose, and
    listed files that are not public."""
    listed = set(DOCS) | set(DOCS_NOT_ZIPPED)
    bad = []
    for p in sorted((ROOT / "docs").rglob("*")):
        f = p.relative_to(ROOT).as_posix()
        if not p.is_file() or f in listed or "__pycache__" in p.parts:
            continue
        if tracked is not None and f not in tracked:
            bad.append(f"{f}: untracked file under docs/; remove it, or commit and review it")
        elif f in public:
            bad.append(f"{f}: public, but neither in DOCS nor in DOCS_NOT_ZIPPED")
        elif source == "marker":
            bad.append(f"{f}: under docs/ but not in the public export ({EXPORT_MARKER})")
    for f in DOCS:
        if not (ROOT / f).is_file():
            bad.append(f"{f}: listed in DOCS but missing")
        elif f not in public:
            bad.append(f"{f}: listed in DOCS but not in the public export")
    return bad + link_problems(DOCS)


def stage_docs(stage, ref):
    """Copy DOCS into `stage`, point links to public files it lacks at `ref`
    of the public repository, and return what is wrong."""
    from urllib.parse import quote
    public, tracked, source = public_view()
    problems = docs_listing_problems(public, tracked, source)
    if problems:
        return problems
    for f in DOCS:
        (stage / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, stage / f, follow_symlinks=False)

    def is_public(target):
        return target in public or ((ROOT / target).is_dir() and any(f.startswith(target + "/") for f in public))

    for f in DOCS:
        if not f.endswith(".md"):
            continue
        text = (stage / f).read_bytes().decode("utf-8")
        edits = []
        for start, end, dest, angle, image in md_links(text):
            if not is_relative(dest):
                continue
            target = link_path(f, dest)
            if target is not None and (stage / target).exists():
                continue
            if target is None or not (ROOT / target).exists():
                problems.append(f"{f}: link {dest} names a file that is not in the repository")
                continue
            if not is_public(target):
                problems.append(f"{f}: link {dest} names {target}, which is not in the public export")
                continue
            kind = "raw" if image else "tree" if (ROOT / target).is_dir() else "blob"
            rest = dest[len(re.split(r"[#?]", dest, maxsplit=1)[0]):]
            url = f"{PUBLIC_REPO}/{kind}/{ref}/{quote(target)}{rest}"
            edits.append((start, end, f"<{url}>" if angle else url))
        for start, end, new in sorted(edits, reverse=True):
            text = text[:start] + new + text[end:]
        if edits:
            (stage / f).write_bytes(text.encode("utf-8"))
    return problems + broken_links(stage)


def broken_links(stage):
    """Relative links in the staged Markdown, outside code, that do not resolve inside the stage."""
    bad = []
    for p in sorted(Path(stage).rglob("*.md")):
        doc = p.relative_to(stage).as_posix()
        for _, _, dest, _, _ in md_links(p.read_bytes().decode("utf-8")):
            if not is_relative(dest):
                continue
            target = link_path(doc, dest)
            if target is None or not (Path(stage) / target).exists():
                bad.append(f"{doc}: link {dest} does not resolve inside the zip")
    return bad


def cmd_check_docs(_):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for lic in ("LICENSE-MIT", "LICENSE-APACHE"):
            shutil.copy2(ROOT / lic, Path(d) / lic)
        bad = stage_docs(Path(d), f"v{version()}")
        n = sum(1 for _ in Path(d).rglob("*") if _.is_file())
    if bad:
        sys.exit("docs check failed:\n  " + "\n  ".join(bad))
    print(f"docs check passed: {n} files staged, every relative link resolves inside the zip")


def cmd_zip(a):
    if a.platform not in PLATFORMS:
        sys.exit(f"unknown platform {a.platform}; add it to PLATFORMS and the README together")
    binary = Path(a.binary)
    if not binary.is_file():
        sys.exit(f"no executable at {binary}")
    exe = "crab.exe" if binary.suffix.lower() == ".exe" else "crab"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"crab-v{version()}-{a.platform}"
    stage = out / name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    shutil.copy2(binary, stage / exe)
    os.chmod(stage / exe, 0o755)
    for required in ("LICENSE-MIT", "LICENSE-APACHE"):
        if not (ROOT / required).is_file():
            sys.exit(f"{required} is missing: every release zip carries both license files")
        shutil.copy2(ROOT / required, stage / required)
    bad = stage_docs(stage, f"v{version()}")
    if bad:
        sys.exit("docs check failed:\n  " + "\n  ".join(bad))
    (stage / "BUILD.txt").write_text(build_info(a), encoding="utf-8", newline="\n")
    # The licenses of every crate compiled into this build; fails on a
    # copyleft-only crate or vendored native code.
    import third_party
    third_party.generate(a.target, a.features, stage / "THIRD-PARTY-NOTICES.txt")
    for p in stage.rglob("*"):
        if formats.is_wordlist(p.name):
            sys.exit(f"refusing to pack word-list data {p}")
    if not a.no_smoke:
        # CRAB_SMOKE_RUNNER runs a cross-compiled binary, e.g. "qemu-aarch64 -L /usr/aarch64-linux-gnu".
        runner = shlex.split(os.environ.get("CRAB_SMOKE_RUNNER", ""))
        r = subprocess.run(runner + [str(stage / exe), "--version"], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            sys.exit(f"{exe} --version failed ({r.returncode}): {r.stderr.strip()}")
        print(r.stdout.strip())
    archive = out / f"{name}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(f for f in stage.rglob("*") if f.is_file()):
            info = zipfile.ZipInfo.from_file(p, f"{name}/{p.relative_to(stage).as_posix()}")
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if p.name == exe else 0o644
            info.external_attr = (0o100000 | mode) << 16
            with open(p, "rb") as f:
                z.writestr(info, f.read())
    shutil.rmtree(stage)
    print(f"{sha256(archive)}  {archive.name}")


def cmd_sums(a):
    d = Path(a.dir)
    files = sorted(p for p in d.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    if not any(p.suffix == ".zip" for p in files):
        sys.exit(f"no release zips to sum in {d}")
    lines = [f"{sha256(p)}  {p.name}\n" for p in files]
    (d / "SHA256SUMS").write_text("".join(lines), encoding="ascii", newline="\n")
    sys.stdout.write("".join(lines))


def cmd_check_tag(a):
    want = f"v{version()}"
    if a.tag != want:
        sys.exit(f"tag {a.tag} does not match crab_arena/Cargo.toml version ({want})")
    todo = [i + 1 for i, line in enumerate((ROOT / "README.md").read_text(encoding="utf-8").splitlines())
            if "RELEASE-TODO" in line]
    if todo:
        sys.exit(f"README.md still has RELEASE-TODO placeholders on lines {todo}")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # Direct links, so that a player needs one click: they name this version.
    missing = [p for p in PLATFORMS if f"/releases/download/{want}/crab-{want}-{p}.zip" not in readme]
    if missing:
        sys.exit(f"README.md does not link the {want} zips for {missing}")
    print(f"tag {a.tag} matches; README has no placeholders")


WEIGHTS = ROOT / "crab_arena" / "weights.json"
# Release asset stems by manifest key: crab-net-v1.bin, crab-racknet-v2.bin.
ASSET_STEM = {"crab-net": "crab-net", "crab-net-2": "crab-net-2", "racknet": "crab-racknet"}
# The leading 8 bytes each published model must start with.
MAGIC = {"crab-net": "CRABSP01", "crab-net-2": "CRABSP01", "racknet": "CRABRN02"}


def asset_name(name, version):
    if not re.fullmatch(r"v[1-9][0-9]*", version):
        raise ValueError(f"--version must look like v1, not {version!r}")
    return f"{ASSET_STEM.get(name, 'crab-' + name)}-{version}.bin"


def weights_entry(name, path, version, manifest):
    """The manifest entry for a weights file, or ValueError if its asset name is taken."""
    if name not in MAGIC:
        raise ValueError(f"unknown weights {name!r}; the manifest's models are {', '.join(MAGIC)}")
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(8)
    if head != MAGIC[name].encode("ascii"):
        raise ValueError(f"{path} starts with {head!r}, not {MAGIC[name]}: it is not {name} weights")
    entry = {"file": asset_name(name, version), "bytes": path.stat().st_size,
             "sha256": sha256(path), "format": MAGIC[name]}
    for key, e in [*manifest["files"].items(), *manifest.get("optional", {}).items()]:
        if e.get("file") == entry["file"] and e.get("sha256") and e["sha256"] != entry["sha256"]:
            raise ValueError(f"{entry['file']} is already {key} with SHA-256 {e['sha256']}; "
                             "a published name never changes its bytes, so choose a new --version")
    return entry


def cmd_weights_entry(a):
    import json
    try:
        entry = weights_entry(a.name, a.path, a.version, json.loads(WEIGHTS.read_text(encoding="utf-8")))
    except ValueError as e:
        sys.exit(str(e))
    print(json.dumps({a.name: entry}, indent=2))


def selected(only, cuda):
    """The platforms a manual run builds, or an error message."""
    if cuda not in ("true", "false"):
        return None, f"--cuda must be true or false, not {cuda!r}"
    if only and only not in PLATFORMS:
        return None, f"unknown platform {only!r}; choose one of: {', '.join(PLATFORMS)}"
    if only.endswith("-cuda") and cuda == "false":
        return None, f"{only} is a CUDA build, but the CUDA builds are off; set cuda to true"
    chosen = [p for p in PLATFORMS if (not only or p == only) and (cuda == "true" or not p.endswith("-cuda"))]
    if not chosen:
        return None, "the selection builds nothing"
    return chosen, None


def cmd_check_only(a):
    # The workflow passes the selector after "--", so a value such as "-h"
    # arrives here as data instead of being read as an option.
    chosen, error = selected(a.only, a.cuda)
    if error:
        sys.exit(error)
    print("building " + ", ".join(chosen))


def weights_problems(manifest, assets, fetch):
    """What is wrong with the release against the manifest. `assets` maps asset
    names to sizes; `fetch(file)` returns the local path of a downloaded asset."""
    bad = []
    for name, e in manifest["files"].items():
        if not e.get("sha256"):
            continue  # not published yet
        want = MAGIC.get(name)
        if want is None or e.get("format") != want:
            bad.append(f"{name}: manifest format is {e.get('format')!r}; "
                       + (f"it must be {want}" if want else f"unknown model (known: {', '.join(MAGIC)})"))
            continue
        f = e["file"]
        if f not in assets:
            bad.append(f"{name}: {f} is not an asset of {manifest['release']}")
            continue
        if assets[f] != e["bytes"]:
            bad.append(f"{name}: {f} is {assets[f]} bytes, manifest says {e['bytes']}")
            continue
        try:
            path = Path(fetch(f))
        except (OSError, subprocess.CalledProcessError) as x:
            bad.append(f"{name}: download of {f} failed: {x}")
            continue
        got = sha256(path)
        if got != e["sha256"]:
            bad.append(f"{name}: {f} has SHA-256 {got}, manifest says {e['sha256']}")
        with open(path, "rb") as h:
            head = h.read(8)
        if head != want.encode("ascii"):
            bad.append(f"{name}: {f} starts with {head!r}, not {want}")
    return bad


def optional_releases(manifest):
    """Each optional file of the manifest as a manifest of its own release."""
    return [{"release": e["release"], "files": {name: e}} for name, e in manifest.get("optional", {}).items()]


def cmd_check_weights(a):
    import json
    import tempfile
    repo = ["--repo", a.repo] if a.repo else []

    def check(m):
        """Why the release cannot be read, or None; ends the program if it is wrong."""
        r = subprocess.run(["gh", "release", "view", m["release"], "--json", "assets", *repo],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return r.stderr.strip()
        assets = {x["name"]: x["size"] for x in json.loads(r.stdout)["assets"]}
        with tempfile.TemporaryDirectory() as d:
            def fetch(f):
                subprocess.run(["gh", "release", "download", m["release"], "--pattern", f, "--dir", d, *repo],
                               check=True, capture_output=True)
                return Path(d) / f
            bad = weights_problems(m, assets, fetch)
        if bad:
            sys.exit("weights check failed:\n  " + "\n  ".join(bad))
        print(f"weights on {m['release']} match the manifest (size, SHA-256 and magic)")

    m = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    missing = check(m)
    if missing is not None:
        sys.exit(f"release {m['release']} not found ({missing}); upload the weights first "
                 "(docs/release/RELEASING.md, step 2)")
    for one in optional_releases(m):
        missing = check(one)
        if missing is not None:
            # Crab does without the file and says nothing until it is there.
            print(f"optional release {one['release']} not found ({missing}); Crab works without it")


# The names cudarc 0.19 (cuda-12060, cudnn-09010) loads, and the cuDNN 9
# sub-libraries cudnn loads beside itself. nvrtc loads its builtins beside itself.
CUDA_LIBS = {
    "windows": [
        ("driver", ["nvcuda.dll"]),
        ("NVRTC", ["nvrtc64_120_0.dll", "nvrtc-builtins64_12*.dll"]),
        ("cuBLAS", ["cublas64_12.dll", "cublasLt64_12.dll"]),
        ("cuDNN 9", ["cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll",
                     "cudnn_engines_precompiled64_9.dll", "cudnn_engines_runtime_compiled64_9.dll",
                     "cudnn_heuristic64_9.dll"]),
    ],
    "linux": [
        ("driver", ["libcuda.so.1"]),
        ("NVRTC", ["libnvrtc.so.12", "libnvrtc-builtins.so.12*"]),
        ("cuBLAS", ["libcublas.so.12", "libcublasLt.so.12"]),
        ("cuDNN 9", ["libcudnn.so.9", "libcudnn_graph.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9",
                     "libcudnn_engines_precompiled.so.9", "libcudnn_engines_runtime_compiled.so.9",
                     "libcudnn_heuristic.so.9"]),
    ],
}


def cmd_cuda_libs(a):
    system = "windows" if os.name == "nt" else "linux"
    dirs = [Path(a.beside)] if a.beside else []
    if system == "windows":
        dirs += [Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        dirs.append(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32")
    else:
        dirs += [Path(p) for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
        dirs += [Path(p) for p in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib")]
    found_all = True
    for group, names in CUDA_LIBS[system]:
        for name in names:
            hit = next((m for d in dirs if d.is_dir() for m in sorted(d.glob(name))), None)
            found_all &= hit is not None
            print(f"{group:8} {name:40} {hit if hit else 'missing'}")
    print("all CUDA libraries found" if found_all else
          "some CUDA libraries are missing: crab will play crab-deep-v2 on the CPU")


def cmd_check_tree(_):
    files = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode().split("\0")
    bad = []
    for f in filter(None, files):
        p = ROOT / f
        if not p.is_file():
            continue
        if formats.is_wordlist(f):
            if not formats.is_free_list(f, p.read_bytes()):
                bad.append(f"{f}: word list or leave table (NASPA/Collins copyright)")
            continue
        size = p.stat().st_size
        if size > SIZE_CAP and f not in OVERSIZE_ALLOWED:
            bad.append(f"{f}: {size / 1e6:.1f} MB tracked; publish large files as release assets")
        with open(p, "rb") as h:
            head = h.read(16)
        kind = formats.model(head)
        if kind:
            bad.append(f"{f}: network weights ({kind}); list them in crab_arena/weights.json instead")
    if bad:
        sys.exit("tree check failed:\n  " + "\n  ".join(bad))
    print(f"tree check passed ({len(files)} tracked files)")


USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)(.*)$")


def pin_faults(name, text):
    """Each `uses:` of a workflow pinned to a full commit SHA with its
    version beside it (`owner/repo@<40 hex> # vX.Y.Z`), and each checkout
    keeping no credentials."""
    faults = []
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        m = USES.match(line)
        if not m:
            continue
        ref, rest = m.group(1), m.group(2)
        if ref.startswith("./"):
            continue
        if not re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", ref) or not re.match(r"\s+# v\d", rest):
            faults.append(f"{name}:{i}: {ref} is not pinned to a full commit SHA with a version comment")
            continue
        if ref.startswith("actions/checkout@"):
            indent = len(line) - len(line.lstrip(" -"))
            step = []
            for later in lines[i:]:
                # The step ends at the next step or a shallower key.
                if later.lstrip().startswith("- ") or (later.strip() and len(later) - len(later.lstrip(" ")) < indent):
                    break
                step.append(later.strip())
            if "persist-credentials: false" not in step:
                faults.append(f"{name}:{i}: checkout keeps its credentials (set persist-credentials: false)")
    return faults


def cmd_check_pins(_):
    files = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    bad = [f for p in files for f in pin_faults(p.name, p.read_text(encoding="utf-8"))]
    if bad:
        sys.exit("pin check failed:\n  " + "\n  ".join(bad))
    print(f"pin check passed ({len(files)} workflows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zip")
    z.add_argument("--binary", required=True)
    z.add_argument("--platform", required=True)
    z.add_argument("--out", required=True)
    z.add_argument("--no-smoke", action="store_true")
    z.add_argument("--target", default="")
    z.add_argument("--rustflags", default="")
    z.add_argument("--features", default="")
    z.set_defaults(run=cmd_zip)
    s = sub.add_parser("sums")
    s.add_argument("dir")
    s.set_defaults(run=cmd_sums)
    t = sub.add_parser("check-tag")
    t.add_argument("tag")
    t.set_defaults(run=cmd_check_tag)
    w = sub.add_parser("weights-entry")
    w.add_argument("name")
    w.add_argument("path")
    w.add_argument("--version", required=True, help="asset version, such as v1")
    w.set_defaults(run=cmd_weights_entry)
    co = sub.add_parser("check-only")
    co.add_argument("only")
    co.add_argument("--cuda", required=True)
    co.set_defaults(run=cmd_check_only)
    cw = sub.add_parser("check-weights")
    cw.add_argument("--repo", default="")
    cw.set_defaults(run=cmd_check_weights)
    cl = sub.add_parser("cuda-libs")
    cl.add_argument("--beside", default="")
    cl.set_defaults(run=cmd_cuda_libs)
    cd = sub.add_parser("check-docs")
    cd.set_defaults(run=cmd_check_docs)
    c = sub.add_parser("check-tree")
    c.set_defaults(run=cmd_check_tree)
    cp = sub.add_parser("check-pins")
    cp.set_defaults(run=cmd_check_pins)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
