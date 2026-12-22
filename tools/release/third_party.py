"""Third-party license notices for the crab executable (standard library only).

    python tools/release/third_party.py [--target TRIPLE] [--features F] [--out FILE] [--check]

Reads the dependency graph `cargo metadata --locked` resolves for crab_arena
with the given target and features. It keeps the crates reachable through
normal dependency edges, not dev or build dependencies: a conservative list
that may name a crate the final link drops. Only Crab's own manifests
(FIRST_PARTY) are exempt; path dependencies are checked like any other. It
writes each crate's name, version, license expression and repository, plus the
text of every LICENSE, COPYING, NOTICE or COPYRIGHT file the crate ships and
the file its manifest names in `license-file`.

It fails when a crate:
- has an SPDX expression that leaves no way to use it under reviewed licenses
  (REVIEWED): OR needs one acceptable side, AND needs both. A GPL-family
  license (GPL, LGPL, AGPL, SSPL) is never acceptable, an unknown or
  LicenseRef- id is unreviewed, and an expression that does not parse fails;
- has no license expression; names a `license-file` that is missing or empty;
  or, without one, ships no non-empty LICENSE, COPYING or UNLICENSE file
  (a NOTICE or COPYRIGHT file alone does not count);
- builds or links native code (a cc, cmake, bindgen, autotools, pkg-config or
  vcpkg build dependency).
License ids match case-insensitively, as SPDX specifies; the operators AND, OR
and WITH are upper case. Adding a license to REVIEWED is a release decision:
MPL-2.0, for one, is not on it, because of its source-access terms, and gets
reviewed if a dependency ever needs it. A first-party manifest that is a link
or resolves outside the repository fails the check. --check runs the checks
without writing anything.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTICE_FILE = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|COPYRIGHT|UNLICENSE)([-_.].*)?$", re.I)
LICENSE_TEXT = re.compile(r"^(LICEN[CS]E|COPYING|UNLICENSE)([-_.].*)?$", re.I)
NATIVE_BUILD = {"cc", "cmake", "bindgen", "autotools", "pkg-config", "vcpkg"}
COPYLEFT = re.compile(r"^(A?GPL|LGPL|SSPL)", re.I)
# Licenses whose terms the release has reviewed (SPDX ids, exact spelling).
# Compared case-insensitively.
REVIEWED = {i.lower() for i in ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "0BSD",
                                "BSL-1.0", "Unicode-3.0", "Unicode-DFS-2016", "Unlicense", "CC0-1.0")}
REVIEWED_EXCEPTIONS = {("apache-2.0", "llvm-exception")}
OPERATORS = ("AND", "OR", "WITH", "(", ")")


def metadata(target, features):
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked",
           "--manifest-path", str(ROOT / "crab_arena" / "Cargo.toml")]
    if target:
        cmd += ["--filter-platform", target]
    if features:
        cmd += ["--features", features]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def shipped(meta):
    """Packages reachable from crab-arena through normal dependency edges."""
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"]
    seen, todo = set(), [root]
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        for dep in nodes[pid]["deps"]:
            if any(k["kind"] is None for k in dep["dep_kinds"]):
                todo.append(dep["pkg"])
    return seen


def spdx_tokens(expr):
    # Crates still write the old "MIT/Apache-2.0", meaning OR.
    toks = re.findall(r"\(|\)|/|[A-Za-z0-9.+:-]+", expr)
    if "".join(toks) != re.sub(r"\s+", "", expr):
        raise ValueError(f"unexpected characters in {expr!r}")
    return ["OR" if t == "/" else t for t in toks]


def spdx_parse(expr):
    """Parse an SPDX expression into nested tuples: ("OR", a, b), ("AND", a, b),
    ("WITH", id, exception) or a license id. AND binds tighter than OR."""
    toks, pos = spdx_tokens(expr), 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take(want=None):
        nonlocal pos
        t = peek()
        if t is None or (want and t != want):
            raise ValueError(f"expected {want or 'a term'} in {expr!r}")
        pos += 1
        return t

    def atom():
        if peek() == "(":
            take("(")
            node = either()
            take(")")
        else:
            t = take()
            if t in ("AND", "OR", "WITH", ")"):
                raise ValueError(f"unexpected {t} in {expr!r}")
            node = t
        if peek() == "WITH":
            take("WITH")
            exception = take()
            if exception in OPERATORS or not isinstance(node, str):
                raise ValueError(f"WITH needs a license id and an exception id in {expr!r}")
            node = ("WITH", node, exception)
        return node

    def both():
        node = atom()
        while peek() == "AND":
            take("AND")
            node = ("AND", node, atom())
        return node

    def either():
        node = both()
        while peek() == "OR":
            take("OR")
            node = ("OR", node, both())
        return node

    tree = either()
    if pos != len(toks):
        raise ValueError(f"trailing {toks[pos]!r} in {expr!r}")
    return tree


def acceptable(node):
    """True if the crate may be used under reviewed terms alone: OR needs one
    acceptable side, AND needs both. A WITH exception is acceptable only as a
    reviewed pair, so GPL-2.0 WITH Classpath-exception-2.0 still fails."""
    if isinstance(node, str):
        return node.lower() in REVIEWED and not COPYLEFT.search(node)
    op, a, b = node
    if op == "OR":
        return acceptable(a) or acceptable(b)
    if op == "AND":
        return acceptable(a) and acceptable(b)
    return (a.lower(), b.lower()) in REVIEWED_EXCEPTIONS  # WITH


def unreviewed(node):
    """License ids in the expression that are neither reviewed nor copyleft."""
    if isinstance(node, str):
        return set() if node.lower() in REVIEWED or COPYLEFT.search(node) else {node}
    op, a, b = node
    if op == "WITH":
        return set() if (a.lower(), b.lower()) in REVIEWED_EXCEPTIONS or COPYLEFT.search(a) \
            else {f"{a} WITH {b}"}
    return unreviewed(a) | unreviewed(b)


def license_ok(expr):
    """(ok, reason) for a crate's license expression."""
    try:
        tree = spdx_parse(expr)
    except ValueError as e:
        return False, f"unparseable license expression ({e})"
    if acceptable(tree):
        return True, ""
    unknown = unreviewed(tree)
    if unknown:
        return False, f"unreviewed license {', '.join(sorted(unknown))} ({expr}); review it and add it to REVIEWED"
    return False, f"copyleft required ({expr})"


# Crab's own crates, by canonical manifest path. Every other package, path
# dependencies included, is third-party and is checked.
FIRST_PARTY = ("crab-core", "crab_inference", "crab_arena", "crab_train", "replybench")


def first_party(manifest_path):
    """True for one of Crab's own manifests at its place in this repository.
    Raises ValueError for such a path that is a link or resolves elsewhere, so a
    first-party name can never exempt a file outside the repository."""
    raw = os.path.normcase(os.path.abspath(manifest_path))
    if raw not in {os.path.normcase(os.path.abspath(ROOT / c / "Cargo.toml")) for c in FIRST_PARTY}:
        return False
    real = os.path.normcase(os.path.realpath(manifest_path))
    root = os.path.normcase(os.path.realpath(ROOT))
    if real != raw or not real.startswith(root + os.sep):
        raise ValueError(f"first-party manifest {manifest_path} resolves to {os.path.realpath(manifest_path)}")
    return True


def license_problem(p):
    """Why the package's license text is missing, or None."""
    folder = Path(p["manifest_path"]).parent
    if p.get("license_file"):
        declared = folder / p["license_file"]
        if not declared.is_file() or not declared.read_text(encoding="utf-8", errors="replace").strip():
            return f"declared license-file {p['license_file']} is missing or empty"
        return None
    texts = [f for f in folder.iterdir() if f.is_file() and LICENSE_TEXT.match(f.name)
             and f.read_text(encoding="utf-8", errors="replace").strip()]
    return None if texts else "ships no non-empty LICENSE, COPYING or UNLICENSE file"


def notice_files(p):
    """The license files a package ships: LICENSE/COPYING/NOTICE/COPYRIGHT in its
    folder, plus the file its manifest names in `license-file`."""
    folder = Path(p["manifest_path"]).parent
    files = {f for f in folder.iterdir() if f.is_file() and NOTICE_FILE.match(f.name)}
    if p.get("license_file"):
        declared = (folder / p["license_file"]).resolve()
        if declared.is_file():
            files.add(declared)
    return sorted(files)


def collect_from(meta):
    packages = {p["id"]: p for p in meta["packages"]}
    ids = shipped(meta)
    crates, problems = [], []
    for pid in sorted(ids, key=lambda i: (packages[i]["name"], packages[i]["version"])):
        p = packages[pid]
        try:
            own = first_party(p["manifest_path"])
        except ValueError as e:
            problems.append(str(e))
            continue
        if pid == meta["resolve"]["root"] and not own:
            problems.append(f"the root package {p['manifest_path']} is not crab_arena in this repository")
            continue
        if own:
            continue
        name = f"{p['name']} {p['version']}" + ("" if p["source"] else f" (path {Path(p['manifest_path']).parent})")
        expr = p.get("license") or ""
        if not expr:
            problems.append(f"{name}: no license expression" + (" (license-file only)" if p.get("license_file") else ""))
        else:
            ok, why = license_ok(expr)
            if not ok:
                problems.append(f"{name}: {why}")
        # A `links` key alone only reserves a name (rayon-core uses it so two
        # copies never link). Native code needs a C build: cc, cmake or bindgen.
        build_deps = {d["name"] for d in p["dependencies"] if d.get("kind") == "build"}
        if build_deps & NATIVE_BUILD:
            problems.append(f"{name}: builds vendored native code (build deps {sorted(build_deps & NATIVE_BUILD)})")
        files = notice_files(p)
        missing = license_problem(p)
        if missing:
            problems.append(f"{name}: {missing}")
        crates.append((p, expr, files))
    return crates, problems


def collect(target, features):
    return collect_from(metadata(target, features))


def render(crates, target, features):
    """Every crate with its license files; identical texts are printed once."""
    import hashlib
    texts, order = {}, []  # sha -> (label, text)
    refs = []
    for p, expr, files in crates:
        labels = []
        for f in files:
            text = f.read_text(encoding="utf-8", errors="replace").strip()
            key = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
            if key not in texts:
                texts[key] = (f"[{len(texts) + 1}]", text)
                order.append(key)
            labels.append(f"{f.name} {texts[key][0]}")
        refs.append((p, expr, labels))
    out = [
        "Third-party software in crab",
        "============================",
        "",
        "crab is licensed under MIT OR Apache-2.0 (LICENSE-MIT, LICENSE-APACHE).",
        "It includes the following Rust crates, compiled into the executable",
        f"(target {target or 'host'}, features {features or 'default'}).",
        "No word list or leave table is included.",
        "",
        "Each crate lists its license expression and the license files it ships;",
        "the numbers refer to the texts that follow, each printed once. The list",
        "follows every normal dependency edge cargo metadata resolves for this",
        "target, so it can name a crate the build does not finally link: it errs",
        "on the side of listing too much.",
        "",
    ]
    for p, expr, labels in refs:
        out.append(f"{p['name']} {p['version']}")
        out.append(f"  License: {expr}")
        if p.get("repository"):
            out.append(f"  Repository: {p['repository']}")
        out.append("  Files: " + ", ".join(labels))
    for key in order:
        label, text = texts[key]
        out += ["", "-" * 78, label, "", text]
    return "\n".join(out) + "\n"


def generate(target="", features="", out=None):
    crates, problems = collect(target, features)
    if problems:
        sys.exit("third-party check failed:\n  " + "\n  ".join(problems))
    text = render(crates, target, features)
    if out:
        Path(out).write_text(text, encoding="utf-8", newline="\n")
    return crates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="")
    ap.add_argument("--features", default="")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    crates = generate(a.target, a.features, None if a.check else a.out)
    licenses = sorted({expr for _, expr, _ in crates})
    print(f"{len(crates)} third-party crates, every license reviewed, no vendored native code")
    for expr in licenses:
        print(f"  {sum(1 for _, e, _ in crates if e == expr):3}  {expr}")


if __name__ == "__main__":
    main()
