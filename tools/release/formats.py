"""File-format checks shared by package.py and the public export (standard library only).

Formats are told by their first bytes, not their names, except word lists and
leave tables, which have no signature and are told by extension.
"""

import hashlib
import re

WORDLIST = re.compile(r"(?i)\.(kwg|klv2?|wmp|gaddag|dawg|kad)$")
# Compression suffixes stripped before the word-list test: NWL23.kwg.gz is a word list.
COMPRESSED = re.compile(r"(?i)\.(gz|gzip|tgz|bz2|xz|zst|lz4|z|zip)$")
# Every Crab file format starts with CRAB and four capitals or digits
# (CRABSP01, CRABJC02, CRABSR03, CRABRK01, ...): checkpoints, optimizer state,
# shards. None belongs in the source tree or a release zip.
CRAB_MAGIC = re.compile(rb"CRAB[A-Z0-9]{4}")
MODELS = (
    (b"\x93NUMPY", "NumPy array"),
    (b"\x89HDF\r\n\x1a\n", "HDF5 file"),
    (b"GGUF", "GGUF model"),
)
ARCHIVES = (
    (b"PK\x03\x04", "zip"),
    (b"PK\x05\x06", "zip"),
    (b"\x1f\x8b", "gzip"),
    (b"BZh", "bzip2"),
    (b"\xfd7zXZ\x00", "xz"),
    (b"\x28\xb5\x2f\xfd", "zstd"),
    (b"\x04\x22\x4d\x18", "lz4"),
    (b"7z\xbc\xaf\x27\x1c", "7z"),
    (b"Rar!\x1a\x07", "rar"),
    (b"MSCF", "cab"),
)


# The word list of the tests: ENABLE, in the public domain, with a leave table of
# our own (data/lexica/README.md). Only these paths with these bytes pass the
# word-list checks of the tree and the public export. No zip holds a word list.
FREE_LISTS = {
    "data/lexica/ENABLE.kwg": "19f028c7e042e44e8e35b81a7a94858070408401f135345519623389acf23309",
    "data/lexica/ENABLE.klv2": "23a77a0529893df8fe5a33ece09ad3e41a6699f99e21ab28b7c6d69d6c22e9db",
}


def is_free_list(path, data):
    """The bytes of a word list that may be published, at its own path."""
    want = FREE_LISTS.get(path)
    return want is not None and hashlib.sha256(data).hexdigest() == want


def is_wordlist(name):
    """A word list or leave table by name, under any compression suffixes."""
    base = name.rsplit("!", 1)[-1].rsplit("/", 1)[-1]
    while COMPRESSED.search(base):
        base = COMPRESSED.sub("", base)
    return bool(WORDLIST.search(base))


def model(head):
    """What kind of learned weights the bytes start with, or None."""
    if CRAB_MAGIC.match(head[:8]):
        return f"Crab format {head[:8].decode('ascii')}"
    for sig, kind in MODELS:
        if head.startswith(sig):
            return kind
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return "Python pickle"
    if len(head) >= 10 and head[8:10] == b'{"' and 0 < int.from_bytes(head[:8], "little") < 1 << 27:
        return "safetensors"
    return None


def archive(data):
    """The archive or compression format, by signature, or None."""
    for sig, kind in ARCHIVES:
        if data.startswith(sig):
            return kind
    if len(data) >= 262 and data[257:262] == b"ustar":
        return "tar"
    return None


def is_text(data):
    """UTF-8 without NUL bytes. Anything else is binary."""
    if b"\0" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


# Path patterns of the export lists, shared by the export and the packager.
def glob_regex(pattern):
    """`*` and `?` stay within one folder; `**/` spans folders; a trailing `/**` is a whole folder."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("/**", i) and i + 3 == len(pattern):
            out.append("/.*")
            i += 3
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def matches(path, pattern):
    return glob_regex(pattern).match(path) is not None
