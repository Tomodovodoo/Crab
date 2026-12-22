"""Tests for tools/release/third_party.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import third_party  # noqa: E402


class Copyleft(unittest.TestCase):
    def ok(self, expr):
        return third_party.license_ok(expr)[0]

    def test_permissive_and_dual_licenses_pass(self):
        for expr in ("MIT", "MIT OR Apache-2.0", "Apache-2.0 OR MIT", "MIT/Apache-2.0", "ISC",
                     "(MIT OR Apache-2.0) AND Unicode-3.0", "Unlicense OR MIT", "BSD-2-Clause OR Apache-2.0 OR MIT",
                     "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT"):
            self.assertTrue(self.ok(expr), expr)

    def test_a_gpl_choice_beside_a_permissive_one_passes(self):
        for expr in ("MIT OR GPL-3.0", "GPL-3.0-only OR MIT", "(GPL-2.0 OR LGPL-2.1) OR Apache-2.0",
                     "MIT AND (Apache-2.0 OR GPL-3.0)"):
            self.assertTrue(self.ok(expr), expr)

    def test_copyleft_that_cannot_be_avoided_fails(self):
        for expr in ("GPL-3.0", "GPL-2.0-or-later", "LGPL-2.1", "AGPL-3.0-only", "SSPL-1.0",
                     "GPL-3.0-only AND (MIT OR Apache-2.0)", "(MIT OR Apache-2.0) AND LGPL-2.1",
                     "LGPL-2.1 AND MIT", "GPL-3.0 OR LGPL-3.0", "(GPL-2.0 OR GPL-3.0)",
                     "GPL-2.0 WITH Classpath-exception-2.0", "MIT AND (GPL-2.0 OR AGPL-3.0)",
                     "((MIT AND GPL-3.0)) OR (LGPL-2.1 AND Apache-2.0)"):
            self.assertFalse(self.ok(expr), expr)

    def test_unknown_licenses_fail_closed(self):
        for expr in ("LicenseRef-Proprietary", "MIT AND LicenseRef-Vendor", "Apache-2.0 WITH Commons-Clause",
                     "BUSL-1.1", "SSPL-1.0 OR LicenseRef-X", "mitt", "MPL-2.0", "MPL-2.0 AND MIT"):
            ok, why = third_party.license_ok(expr)
            self.assertFalse(ok, expr)
        self.assertIn("unreviewed license LicenseRef-Proprietary", third_party.license_ok("LicenseRef-Proprietary")[1])
        self.assertIn("copyleft required", third_party.license_ok("GPL-3.0 AND MIT")[1])
        self.assertTrue(self.ok("LicenseRef-X OR MIT"))

    def test_license_ids_match_case_insensitively(self):
        for expr in ("mit", "Mit OR gpl-3.0", "APACHE-2.0 WITH llvm-exception", "isc", "(MIT OR Apache-2.0) AND unicode-3.0"):
            self.assertTrue(self.ok(expr), expr)
        for expr in ("gpl-3.0", "Gpl-3.0-only AND mit", "mit and apache-2.0"):
            self.assertFalse(self.ok(expr), expr)

    def test_with_needs_an_exception_id(self):
        for expr in ("GPL-3.0 WITH ) OR MIT", "MIT WITH ( OR MIT", "MIT WITH AND OR MIT", "MIT WITH OR MIT",
                     "(MIT OR GPL-3.0) WITH LLVM-exception OR MIT", "MIT WITH"):
            ok, why = third_party.license_ok(expr)
            self.assertFalse(ok, expr)
            self.assertIn("unparseable", why, expr)

    def test_and_binds_tighter_than_or(self):
        self.assertEqual(third_party.spdx_parse("MIT OR GPL-3.0 AND Apache-2.0"),
                         ("OR", "MIT", ("AND", "GPL-3.0", "Apache-2.0")))
        self.assertTrue(self.ok("MIT OR GPL-3.0 AND Apache-2.0"))
        self.assertFalse(self.ok("(MIT OR GPL-3.0) AND GPL-2.0"))

    def test_malformed_expressions_fail(self):
        for expr in ("", "MIT OR", "(MIT", "MIT)", "AND MIT", "MIT WITH", "MIT; GPL-3.0", "MIT OR OR Apache-2.0"):
            ok, why = third_party.license_ok(expr)
            self.assertFalse(ok, expr)
            self.assertIn("unparseable", why)

    def test_notice_file_names(self):
        for name in ("LICENSE", "LICENSE-MIT", "LICENSE-APACHE", "LICENCE.txt", "COPYING",
                     "NOTICE", "COPYRIGHT", "UNLICENSE", "license.md"):
            self.assertTrue(third_party.NOTICE_FILE.match(name), name)
        for name in ("README.md", "Cargo.toml", "licenses_note.rs"):
            self.assertFalse(third_party.NOTICE_FILE.match(name), name)


if __name__ == "__main__":
    unittest.main()


class Graph(unittest.TestCase):
    """collect_from and generate on synthetic cargo metadata."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.packages, self.nodes = [], []
        root = third_party.ROOT / "crab_arena" / "Cargo.toml"
        self.add("crab-arena", None, root, license=None, files=False)
        self.add("crab-core", None, third_party.ROOT / "crab-core" / "Cargo.toml", license=None, files=False)
        self.edge("crab-arena", "crab-core")
        self.root = "crab-arena"

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, name, source, manifest=None, license="MIT", files=True, license_file=None, build=()):
        if manifest is None:
            d = self.dir / name
            d.mkdir()
            manifest = d / "Cargo.toml"
            manifest.write_text("")
            if files:
                (d / "LICENSE").write_text(f"{name} license text")
            if license_file:
                (d / license_file).write_text("custom terms")
        self.packages.append({"id": name, "name": name, "version": "1.0.0", "source": source, "license": license,
                              "license_file": license_file, "manifest_path": str(manifest), "repository": None,
                              "dependencies": [{"name": b, "kind": "build"} for b in build]})
        self.nodes.append({"id": name, "deps": []})

    def edge(self, a, b, kind=None):
        node = next(n for n in self.nodes if n["id"] == a)
        node["deps"].append({"pkg": b, "dep_kinds": [{"kind": kind}]})

    def meta(self):
        return {"packages": self.packages, "resolve": {"root": self.root, "nodes": self.nodes}}

    def problems(self):
        return third_party.collect_from(self.meta())[1]

    def test_clean_graph_lists_only_third_party_crates(self):
        self.add("serde", "registry+https://github.com/rust-lang/crates.io-index", license="MIT OR Apache-2.0")
        self.edge("crab-arena", "serde")
        crates, problems = third_party.collect_from(self.meta())
        self.assertEqual(problems, [])
        self.assertEqual([p["name"] for p, _, _ in crates], ["serde"])

    def test_a_gpl_path_dependency_is_not_exempt(self):
        self.add("vendored", None, license="GPL-3.0-only")
        self.edge("crab-core", "vendored")
        self.assertTrue(any("vendored" in p and "copyleft" in p for p in self.problems()), self.problems())

    def test_nested_mandatory_gpl_fails(self):
        self.add("mixed", "registry+x", license="GPL-3.0-only AND (MIT OR Apache-2.0)")
        self.edge("crab-arena", "mixed")
        self.assertTrue(any("mixed" in p for p in self.problems()))

    def test_dev_and_build_edges_are_not_shipped(self):
        self.add("gpl-dev", "registry+x", license="GPL-3.0")
        self.add("gpl-build", "registry+x", license="GPL-3.0")
        self.edge("crab-arena", "gpl-dev", kind="dev")
        self.edge("crab-arena", "gpl-build", kind="build")
        self.assertEqual(self.problems(), [])

    def test_missing_license_data_fails(self):
        self.add("nolicense", "registry+x", license=None, license_file="TERMS.txt", files=False)
        self.add("nofiles", "registry+x", license="MIT", files=False)
        self.edge("crab-arena", "nolicense")
        self.edge("crab-arena", "nofiles")
        found = self.problems()
        self.assertTrue(any("nolicense" in p and "license-file only" in p for p in found), found)
        self.assertTrue(any("nofiles" in p and "no non-empty LICENSE" in p for p in found), found)

    def test_license_text_must_be_real(self):
        self.add("notice-only", "registry+x", files=False)
        (self.dir / "notice-only" / "NOTICE").write_text("credits")
        self.add("empty", "registry+x", files=False)
        (self.dir / "empty" / "LICENSE-MIT").write_text("  \n")
        self.add("gone", "registry+x", files=True)
        self.packages[-1]["license_file"] = "TERMS.txt"  # declared, never written; LICENSE exists
        self.add("blank-terms", "registry+x", files=True, license_file="TERMS.txt")
        (self.dir / "blank-terms" / "TERMS.txt").write_text("")
        self.add("copying", "registry+x", files=False)
        (self.dir / "copying" / "COPYING").write_text("terms")
        for n in ("notice-only", "empty", "gone", "blank-terms", "copying"):
            self.edge("crab-arena", n)
        found = self.problems()
        for n in ("notice-only", "empty"):
            self.assertTrue(any(p.startswith(n + " ") and "no non-empty LICENSE" in p for p in found), (n, found))
        for n in ("gone", "blank-terms"):
            self.assertTrue(any(p.startswith(n + " ") and "missing or empty" in p for p in found), (n, found))
        self.assertFalse(any(p.startswith("copying ") for p in found), found)

    def test_a_first_party_manifest_that_resolves_elsewhere_fails(self):
        from unittest import mock
        own = str(third_party.ROOT / "crab-core" / "Cargo.toml")
        outside = str(self.dir / "elsewhere" / "Cargo.toml")
        real = third_party.os.path.realpath
        with mock.patch.object(third_party.os.path, "realpath", lambda p: outside if str(p) == own else real(p)):
            found = self.problems()
        self.assertTrue(any("first-party manifest" in p and "resolves to" in p for p in found), found)

    def test_a_link_into_the_repository_is_not_first_party(self):
        import os
        link = self.dir / "linked"
        try:
            os.symlink(third_party.ROOT / "crab-core", link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symbolic links are not available here")
        self.assertFalse(third_party.first_party(link / "Cargo.toml"))

    def test_declared_license_file_is_included(self):
        self.add("terms", "registry+x", license="MIT", files=False, license_file="TERMS.txt")
        self.edge("crab-arena", "terms")
        crates, problems = third_party.collect_from(self.meta())
        self.assertEqual(problems, [])
        self.assertEqual([f.name for f in crates[0][2]], ["TERMS.txt"])

    def test_native_build_dependency_fails(self):
        self.add("sys-crate", "registry+x", build=("cc",))
        self.edge("crab-arena", "sys-crate")
        self.assertTrue(any("native code" in p for p in self.problems()))

    def test_generate_fails_the_build_and_writes_nothing(self):
        self.add("vendored", None, license="AGPL-3.0-only")
        self.edge("crab-arena", "vendored")
        out = self.dir / "NOTICES.txt"
        saved = third_party.metadata
        third_party.metadata = lambda target, features: self.meta()
        try:
            with self.assertRaises(SystemExit):
                third_party.generate("x86_64-unknown-linux-gnu", "", out)
            self.assertFalse(out.exists())
        finally:
            third_party.metadata = saved

    def test_generate_writes_notices_for_a_clean_graph(self):
        self.add("serde", "registry+x", license="MIT OR Apache-2.0")
        self.edge("crab-arena", "serde")
        out = self.dir / "NOTICES.txt"
        saved = third_party.metadata
        third_party.metadata = lambda target, features: self.meta()
        try:
            third_party.generate("", "", out)
        finally:
            third_party.metadata = saved
        text = out.read_text()
        self.assertIn("serde 1.0.0", text)
        self.assertIn("serde license text", text)
        self.assertNotIn("crab-core", text.split("\n\n", 1)[1].split("----")[0])
