"""Tests for tools/release/package.py. Run: python -m unittest discover -s tools/release -p "test_*.py"."""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "package.py"
WORKFLOW = HERE.parents[1] / ".github" / "workflows" / "release.yml"
sys.path.insert(0, str(HERE))
import package  # noqa: E402


def run(*args):
    return subprocess.run([sys.executable, str(PACKAGE), *args], capture_output=True, text=True)


def check_only(only, cuda):
    # Exactly the argument order the workflow uses.
    return run("check-only", "--cuda", cuda, "--", only)


class CheckOnly(unittest.TestCase):
    def test_every_platform_is_accepted_when_its_builds_are_on(self):
        for p in package.PLATFORMS:
            r = check_only(p, "true")
            self.assertEqual(r.returncode, 0, (p, r.stderr))
            self.assertEqual(r.stdout.strip(), f"building {p}")

    def test_empty_builds_everything_cuda_or_not(self):
        r = check_only("", "true")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count(","), len(package.PLATFORMS) - 1)
        r = check_only("", "false")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("-cuda", r.stdout)

    def test_help_flags_are_data_not_options(self):
        for flag in ("-h", "--help", "--cuda", "--version", "-"):
            for cuda in ("true", "false"):
                r = check_only(flag, cuda)
                self.assertNotEqual(r.returncode, 0, (flag, cuda, r.stdout))
                self.assertNotIn("usage:", r.stdout)

    def test_injection_strings_are_rejected_without_running(self):
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / "pwned"
            for s in (f'x"; touch {marker}; "', f"$(touch {marker})", f"`touch {marker}`",
                      f"osx-arm64\ntouch {marker}", "osx-arm64 ", " osx-arm64", "osx-arm64;", "*"):
                r = check_only(s, "true")
                self.assertNotEqual(r.returncode, 0, repr(s))
            self.assertFalse(marker.exists())

    def test_unknown_names_are_rejected(self):
        for s in ("win64", "OSX-ARM64", "linux", "macos-arm64", "linux-x86_64-v4"):
            r = check_only(s, "true")
            self.assertNotEqual(r.returncode, 0, s)
            self.assertIn("unknown platform", r.stderr)

    def test_cuda_platforms_need_cuda_on(self):
        for p in (p for p in package.PLATFORMS if p.endswith("-cuda")):
            r = check_only(p, "false")
            self.assertNotEqual(r.returncode, 0, p)
            self.assertIn("CUDA builds are off", r.stderr)

    def test_cuda_flag_must_be_a_boolean(self):
        for cuda in ("", "yes", "1", "True"):
            self.assertNotEqual(check_only("", cuda).returncode, 0, cuda)

    def test_nothing_selected_is_an_error(self):
        self.assertIsNone(package.selected("", "true")[1])
        self.assertIsNotNone(package.selected("nope", "true")[1])


class Workflow(unittest.TestCase):
    text = WORKFLOW.read_text(encoding="utf-8")

    def test_selector_reaches_the_check_after_double_dash(self):
        self.assertIn('package.py check-only --cuda "$CUDA" -- "$ONLY"', self.text)

    def test_no_input_or_ref_is_interpolated_into_a_script(self):
        runs = re.findall(r"run: [|>]?\n((?:\s{10,}.*\n)+)|run: (.*)", self.text)
        for block, line in runs:
            body = block or line
            self.assertNotRegex(body, r"\$\{\{\s*(inputs|github\.(ref|head_ref|event))", body)

    def job(self, name):
        """The text of one job."""
        return re.search(rf"(?ms)^  {name}:\n.*?(?=^  \S|\Z)", self.text).group(0)

    def platforms(self, job):
        return re.findall(r"^\s+- platform: (\S+)", self.job(job), re.M)

    def test_matrix_names_are_the_platform_list(self):
        self.assertEqual(sorted(self.platforms("build")), sorted(package.PLATFORMS))
        self.assertEqual(set(self.platforms("first-run")), set(package.PLATFORMS))

    def test_the_first_run_informs_and_decides_nothing(self):
        job = self.job("first-run")
        self.assertIn("\n    continue-on-error: true\n", job)
        self.assertIn("github.repository == 'Tomodovodoo/Crab'", job)
        needs = re.findall(r"^    needs: (.*)$", self.text, re.M)
        self.assertEqual(needs, ["check", "build", "build", "sums"])  # build, first-run, sums, draft-release


class Pins(unittest.TestCase):
    SHA = "11d5960a326750d5838078e36cf38b85af677262"

    def test_every_workflow_passes_and_the_release_check_runs_it(self):
        r = run("check-pins")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("package.py check-pins", WORKFLOW.read_text(encoding="utf-8"))

    def test_a_tag_a_short_sha_or_no_version_comment_fails(self):
        for ref in ["actions/cache@v4", f"actions/cache@{self.SHA[:12]} # v4.3.0", f"actions/cache@{self.SHA}",
                    f"actions/cache@{self.SHA.upper()} # v4.3.0", "actions/cache@main # v4"]:
            with self.subTest(ref=ref):
                self.assertEqual(len(package.pin_faults("w.yml", f"    steps:\n      - uses: {ref}\n")), 1)
        good = f"    steps:\n      - uses: actions/cache@{self.SHA} # v4.3.0\n      - uses: ./local\n"
        self.assertEqual(package.pin_faults("w.yml", good), [])

    def test_a_checkout_must_drop_its_credentials(self):
        head = f"    steps:\n      - uses: actions/checkout@{self.SHA} # v4.4.0\n"
        kept = head + "        with:\n          fetch-depth: 0\n      - run: echo hi\n          persist-credentials: false\n"
        self.assertEqual(len(package.pin_faults("w.yml", head)), 1)
        self.assertEqual(len(package.pin_faults("w.yml", kept)), 1)
        dropped = head + "        if: always()\n        with:\n          persist-credentials: false\n      - run: echo hi\n"
        self.assertEqual(package.pin_faults("w.yml", dropped), [])


class Sums(unittest.TestCase):
    def test_no_zips_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertNotEqual(run("sums", d).returncode, 0)
            Path(d, "notes.txt").write_text("x")
            self.assertNotEqual(run("sums", d).returncode, 0)

    def test_sums_list_every_zip(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("crab-v0-a.zip", "crab-v0-b.zip"):
                with zipfile.ZipFile(Path(d, n), "w") as z:
                    z.writestr("x", n)
            r = run("sums", d)
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = Path(d, "SHA256SUMS").read_text().splitlines()
            self.assertEqual([l.split("  ")[1] for l in lines], ["crab-v0-a.zip", "crab-v0-b.zip"])


class CheckTag(unittest.TestCase):
    def test_a_wrong_tag_fails(self):
        r = run("check-tag", "v999.0.0")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("does not match", r.stderr)


class Docs(unittest.TestCase):
    def test_the_real_docs_resolve_inside_the_zip(self):
        with tempfile.TemporaryDirectory() as d:
            stage = Path(d)
            for lic in ("LICENSE-MIT", "LICENSE-APACHE"):
                (stage / lic).write_text("license", encoding="utf-8")
            self.assertEqual(package.stage_docs(stage, "v9.9.9"), [])
            for f in ("README.md", "docs/cli.md", "docs/integrations.md", "docs/training.md",
                      "docs/benchmarks.md", "docs/architecture.md", "docs/api/README.md"):
                self.assertTrue((stage / f).is_file(), f)
            self.assertFalse((stage / "CLI.md").exists())
            readme = (stage / "README.md").read_text(encoding="utf-8")
            self.assertIn("](docs/cli.md", readme)
            self.assertIn("](LICENSE-MIT)", readme)
            guide = (stage / "docs/cli.md").read_text(encoding="utf-8")
            self.assertIn(f"]({package.PUBLIC_REPO}/blob/v9.9.9/crab_arena/weights.json)", guide)
            self.assertEqual(package.broken_links(stage), [])

    def fake_repo(self, d, files, public=None, untracked=(), source="lists"):
        """A repository of `files` (path -> text) under d/repo: tracked unless
        listed in `untracked`; public = tracked minus non-public, by default all."""
        root = Path(d) / "repo"
        for f, text in files.items():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_bytes(text.encode("utf-8"))
        tracked = set(files) - set(untracked)
        public = tracked if public is None else set(public)
        stage = Path(d) / "stage"
        stage.mkdir()
        return root, stage, mock.patch.multiple(package, ROOT=root, git_files=lambda: tracked,
                                                public_view=lambda: (public, tracked, source))

    def stage(self, d, files, docs, **kw):
        root, stage, patch = self.fake_repo(d, files, **kw)
        with patch, mock.patch.object(package, "DOCS", docs), mock.patch.object(package, "DOCS_NOT_ZIPPED", ()):
            problems = package.stage_docs(stage, "v1.2.3")
        return stage, problems

    URL = package.PUBLIC_REPO + "/{}/v1.2.3/{}"

    def test_only_listed_public_docs_are_zipped(self):
        files = {"README.md": "[api](docs/api/a.md)\n", "docs/api/a.md": "a\n",
                 "docs/api/seed-domains.json": "{}", "docs/api/MESSAGING.md": "m", "docs/api/private.log": "l"}
        with tempfile.TemporaryDirectory() as d:  # stray files on disk fail the check
            stage, problems = self.stage(d, files, ("README.md", "docs/api/a.md"),
                                         untracked=("docs/api/seed-domains.json", "docs/api/MESSAGING.md",
                                                    "docs/api/private.log"))
            self.assertEqual(len(problems), 3, problems)
            self.assertTrue(all("untracked file under docs/" in p for p in problems))
            self.assertEqual(list(stage.iterdir()), [])
        with tempfile.TemporaryDirectory() as d:  # tracked private files are never zipped
            stage, problems = self.stage(d, files, ("README.md", "docs/api/a.md"),
                                         public={"README.md", "docs/api/a.md"})
            self.assertEqual(problems, [])
            self.assertEqual(sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()),
                             ["README.md", "docs/api/a.md"])
        with tempfile.TemporaryDirectory() as d:  # a public file must be listed one way or the other
            _, problems = self.stage(d, files, ("README.md", "docs/api/a.md"),
                                     public={"README.md", "docs/api/a.md", "docs/api/MESSAGING.md"})
            self.assertEqual(problems, ["docs/api/MESSAGING.md: public, but neither in DOCS nor in DOCS_NOT_ZIPPED"])
        with tempfile.TemporaryDirectory() as d:  # and a listed file must be public
            _, problems = self.stage(d, files, ("README.md", "docs/api/a.md", "docs/api/private.log"),
                                     public={"README.md", "docs/api/a.md"})
            self.assertTrue(any("docs/api/private.log: listed in DOCS but not in the public export" in p
                                for p in problems), problems)

    def test_code_is_neither_rewritten_nor_checked(self):
        readme = ("Run `[x](src/x.rs)` or ``a ` [y](missing.md) ``.\n\n"
                  "```markdown\n[x](missing.md)\n```\n\n~~~~\n[z](missing.md)\n~~~~\n\n"
                  "[real](src/x.rs) and `unclosed [also](src/x.rs)\n")
        with tempfile.TemporaryDirectory() as d:
            stage, problems = self.stage(d, {"README.md": readme, "src/x.rs": ""}, ("README.md",))
            self.assertEqual(problems, [])
            out = (stage / "README.md").read_text(encoding="utf-8")
            self.assertIn("`[x](src/x.rs)`", out)
            self.assertIn("```markdown\n[x](missing.md)\n```", out)
            self.assertIn("[real](" + self.URL.format("blob", "src/x.rs") + ")", out)
            self.assertIn("[also](" + self.URL.format("blob", "src/x.rs") + ")", out)

    def test_commonmark_destinations(self):
        files = {"README.md": "[a]( missing.md )\n\n[b][r]\n\n[r]:\n  missing-too.md\n\n"
                              "[web](//example.com/x) ![ext](https://example.com/i.png)\n"
                              "[t](docs/a.md \"title\") [paren](docs/a.md#x(1))\r\n",
                 "docs/a.md": "[sp](<../src/b c.rs>) [enc](../src/b%20c.rs) ![img](../art/p.png)\n",
                 "src/b c.rs": "", "art/p.png": ""}
        with tempfile.TemporaryDirectory() as d:
            stage, problems = self.stage(d, files, ("README.md", "docs/a.md"))
            self.assertEqual(len(problems), 4, problems)  # each dead link: not in the repository, not in the zip
            self.assertTrue(any("link missing.md names a file" in p for p in problems), problems)
            self.assertTrue(any("link missing-too.md names a file" in p for p in problems), problems)
            readme = (stage / "README.md").read_bytes().decode()
            self.assertIn("[web](//example.com/x) ![ext](https://example.com/i.png)", readme)
            self.assertIn('[t](docs/a.md "title") [paren](docs/a.md#x(1))\r\n', readme)
            a = (stage / "docs/a.md").read_text(encoding="utf-8")
            self.assertIn("[sp](<" + self.URL.format("blob", "src/b%20c.rs") + ">)", a)
            self.assertIn("[enc](" + self.URL.format("blob", "src/b%20c.rs") + ")", a)
            self.assertIn("![img](" + self.URL.format("raw", "art/p.png") + ")", a)

    def test_rewritten_targets_must_be_public(self):
        files = {"docs/api/cli.md": "[private](../release/PUBLIC-EXPORT.md) [ok](../../src/x.rs)\n",
                 "docs/release/PUBLIC-EXPORT.md": "", "src/x.rs": "", "src/dir/y.rs": "", "README.md": "[d](src/dir)\n"}
        with tempfile.TemporaryDirectory() as d:
            stage, problems = self.stage(d, files, ("README.md", "docs/api/cli.md"),
                                         public={"README.md", "docs/api/cli.md", "src/x.rs", "src/dir/y.rs"})
            self.assertTrue(any("../release/PUBLIC-EXPORT.md names docs/release/PUBLIC-EXPORT.md, which is not "
                                "in the public export" in p for p in problems), problems)
            self.assertIn("[ok](" + self.URL.format("blob", "src/x.rs") + ")",
                          (stage / "docs/api/cli.md").read_text(encoding="utf-8"))
            self.assertIn("[d](" + self.URL.format("tree", "src/dir") + ")", (stage / "README.md").read_text())

    def test_public_view_needs_the_lists_or_the_export_marker(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tracked = {"README.md", "docs/a.md", "docs/release/PUBLIC-EXPORT.md", "src/x.rs"}
            with mock.patch.multiple(package, ROOT=root, git_files=lambda: tracked):
                with self.assertRaisesRegex(SystemExit, "cannot tell which files are public"):
                    package.public_view()  # a copy with neither: fail closed
                (root / "tools/release").mkdir(parents=True)
                (root / package.EXPORT_MARKER).write_text("not the header\nREADME.md\n")
                with self.assertRaisesRegex(SystemExit, "does not start with"):
                    package.public_view()
                (root / package.EXPORT_MARKER).write_text(package.EXPORT_HEADER + "\n# commit x\nREADME.md\nsrc/x.rs\n")
                self.assertEqual(package.public_view(), ({"README.md", "src/x.rs"}, tracked, "marker"))
                (root / package.INVENTORY).write_text("# reviewed\nREADME.md\ndocs/a.md\n"
                                                      "docs/release/PUBLIC-EXPORT.md\nbin.dat sha256:00\n")
                with self.assertRaises(SystemExit):
                    package.public_view()  # an inventory without its deny list
                (root / package.DENY).write_text("docs/release/PUBLIC-EXPORT.md\n")
                self.assertEqual(package.public_view(), ({"README.md", "docs/a.md"}, tracked, "lists"))
            with mock.patch.multiple(package, ROOT=root, git_files=lambda: None):
                with self.assertRaisesRegex(SystemExit, "git is not"):
                    package.public_view()  # the lists without git

    def test_an_export_without_git_validates_targets_against_its_marker(self):
        files = {"README.md": "[private](private.log) [ok](src/x.rs)\n", "private.log": "", "src/x.rs": ""}
        with tempfile.TemporaryDirectory() as d:
            stage, problems = self.stage(d, files, ("README.md",), public={"README.md", "src/x.rs"}, source="marker")
            self.assertTrue(any("private.log, which is not in the public export" in p for p in problems), problems)
            self.assertIn("[ok](" + self.URL.format("blob", "src/x.rs") + ")", (stage / "README.md").read_text())
        with tempfile.TemporaryDirectory() as d:  # an export's docs/ holds only exported files
            _, problems = self.stage(d, {"README.md": "", "docs/stray.md": ""}, ("README.md",),
                                     public={"README.md"}, source="marker")
            self.assertEqual(problems, ["docs/stray.md: under docs/ but not in the public export "
                                        f"({package.EXPORT_MARKER})"])

    def link_or_skip(self, link, target, directory):
        try:
            if directory and sys.platform == "win32":
                import _winapi
                _winapi.CreateJunction(str(target), str(link))
            else:
                os.symlink(target, link, target_is_directory=directory)
        except (OSError, NotImplementedError, AttributeError) as e:
            self.skipTest(f"cannot create a link here: {e}")

    def test_listed_files_under_links_are_refused(self):
        for directory in (True, False):
            with self.subTest(directory=directory), tempfile.TemporaryDirectory() as d:
                outside = Path(d) / "outside"
                outside.mkdir()
                (outside / "codes.json").write_text("{\"outside\": true}")
                files = {"README.md": "", "docs/api/schema/keep.txt": ""}
                root, stage, patch = self.fake_repo(d, files, public={"README.md", "docs/api/schema/v1/codes.json"})
                if directory:
                    self.link_or_skip(root / "docs/api/schema/v1", outside, True)
                else:
                    (root / "docs/api/schema/v1").mkdir(parents=True)
                    self.link_or_skip(root / "docs/api/schema/v1/codes.json", outside / "codes.json", False)
                self.assertTrue(package.linked(root / "docs/api/schema/v1" if directory
                                               else root / "docs/api/schema/v1/codes.json"))
                docs = ("README.md", "docs/api/schema/v1/codes.json")
                with patch, mock.patch.object(package, "DOCS", docs), mock.patch.object(package, "DOCS_NOT_ZIPPED", ()), \
                        mock.patch.object(package, "docs_listing_problems",
                                          lambda public, tracked, source: package.link_problems(docs)):
                    problems = package.stage_docs(stage, "v1.2.3")
                self.assertEqual(len(problems), 1, problems)
                self.assertIn("symbolic link, junction or reparse point", problems[0])
                self.assertFalse((stage / "docs/api/schema/v1/codes.json").exists())
        self.assertFalse(package.linked(Path(__file__)))

    def test_blockquotes(self):
        readme = ("> ```\n> [x](missing.md)\n> ```\n\n"
                  "> > ~~~\n> > [y](missing.md)\n> > ~~~\n\n"
                  "> [quoted](src/x.rs) and `> [code](missing.md)`\n\n"
                  "> [r]:\n>   missing-next-line.md\n\n"
                  "> ```\n> fence ends with its quote\n\n[after](src/x.rs)\n")
        with tempfile.TemporaryDirectory() as d:
            stage, problems = self.stage(d, {"README.md": readme, "src/x.rs": ""}, ("README.md",))
            self.assertEqual(len(problems), 2, problems)
            self.assertTrue(all("missing-next-line.md" in p for p in problems), problems)
            out = (stage / "README.md").read_text(encoding="utf-8")
            self.assertIn("> [quoted](" + self.URL.format("blob", "src/x.rs") + ")", out)
            self.assertIn("[after](" + self.URL.format("blob", "src/x.rs") + ")", out)
            self.assertIn("> [x](missing.md)", out)

    def test_reference_style_images_get_the_raw_file(self):
        readme = ("![chart][plot] ![Logo] ![collapsed][] [doc][d]\n\n"
                  "[plot]: figure.png\n[logo]: art/logo.svg\n[COLLAPSED]: <art/c d.png>\n[d]: src/x.rs\n")
        files = {"README.md": readme, "figure.png": "", "art/logo.svg": "", "art/c d.png": "", "src/x.rs": ""}
        with tempfile.TemporaryDirectory() as d:
            stage, problems = self.stage(d, files, ("README.md",))
            self.assertEqual(problems, [])
            out = (stage / "README.md").read_text(encoding="utf-8")
            self.assertIn("[plot]: " + self.URL.format("raw", "figure.png"), out)
            self.assertIn("[logo]: " + self.URL.format("raw", "art/logo.svg"), out)
            self.assertIn("[COLLAPSED]: <" + self.URL.format("raw", "art/c%20d.png") + ">", out)
            self.assertIn("[d]: " + self.URL.format("blob", "src/x.rs"), out)

    def test_docs_changes_trigger_the_release_check(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        trigger = text[text.index("pull_request:"):text.index("permissions:")]
        paths = re.findall(r'- "([^"]+)"', trigger)
        for f in package.DOCS + package.DOCS_NOT_ZIPPED:
            self.assertTrue(any(re.fullmatch(re.escape(p).replace(r"\*\*", ".*").replace(r"\*", "[^/]*"), f)
                                for p in paths), f)

    def test_check_docs_command_passes_and_runs_in_the_release_check(self):
        r = run("check-docs")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("package.py check-docs", WORKFLOW.read_text(encoding="utf-8"))


class Weights(unittest.TestCase):
    def manifest(self, **files):
        return {"schema": 1, "release": "weights-t", "base_url": "https://example.invalid", "files": files}

    def test_asset_names_are_versioned(self):
        self.assertEqual(package.asset_name("crab-net", "v1"), "crab-net-v1.bin")
        self.assertEqual(package.asset_name("racknet", "v2"), "crab-racknet-v2.bin")
        for bad in ("1", "v0", "v1.1", "latest", ""):
            with self.assertRaises(ValueError):
                package.asset_name("crab-net", bad)

    def test_entry_refuses_a_published_name_with_other_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ema.bin"
            f.write_bytes(b"CRABSP01" + b"\0" * 24)
            entry = package.weights_entry("crab-net", f, "v1", self.manifest())
            self.assertEqual((entry["file"], entry["bytes"], entry["format"]), ("crab-net-v1.bin", 32, "CRABSP01"))
            same = self.manifest(**{"crab-net": dict(entry)})
            self.assertEqual(package.weights_entry("crab-net", f, "v1", same), entry)
            other = self.manifest(**{"crab-net": dict(entry, sha256="0" * 64)})
            with self.assertRaises(ValueError):
                package.weights_entry("crab-net", f, "v1", other)
            self.assertEqual(package.weights_entry("crab-net", f, "v2", other)["file"], "crab-net-v2.bin")

    def test_entry_needs_the_model_magic(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "w.bin"
            for name, body in (("crab-net", b"\x00\x01binary" * 4), ("crab-net", b"CRABRN02" + b"\0" * 8),
                               ("racknet", b"CRABSP01" + b"\0" * 8), ("racknet", b"CRAB"), ("other", b"CRABSP01")):
                f.write_bytes(body)
                with self.assertRaises(ValueError, msg=(name, body)):
                    package.weights_entry(name, f, "v1", self.manifest())
            f.write_bytes(b"CRABRN02" + b"\0" * 8)
            self.assertEqual(package.weights_entry("racknet", f, "v2", self.manifest())["format"], "CRABRN02")

    def test_check_refuses_a_null_or_unknown_format(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "a.bin"
            good.write_bytes(b"CRABSP01 net")
            e = package.weights_entry("crab-net", good, "v1", self.manifest())
            assets = {e["file"]: e["bytes"]}
            for files in ({"crab-net": dict(e, format=None)}, {"crab-net": dict(e, format="CRABRN02")},
                          {"other": dict(e, format="CRABSP01")}):
                bad = package.weights_problems(self.manifest(**files), assets, lambda f: good)
                self.assertEqual(len(bad), 1, files)
                self.assertIn("manifest format", bad[0])

    def test_check_compares_size_hash_and_magic_of_every_published_file(self):
        with tempfile.TemporaryDirectory() as d:
            good, wrong_magic = Path(d) / "a.bin", Path(d) / "b.bin"
            good.write_bytes(b"CRABSP01 net")
            wrong_magic.write_bytes(b"XXXXXXXX net")
            e = package.weights_entry("crab-net", good, "v1", self.manifest())
            m = self.manifest(**{"crab-net": e, "later": {"file": None, "bytes": None, "sha256": None}})
            ok = package.weights_problems(m, {e["file"]: e["bytes"]}, lambda f: good)
            self.assertEqual(ok, [])
            missing = package.weights_problems(m, {}, lambda f: good)
            self.assertIn("not an asset of weights-t", missing[0])
            size = package.weights_problems(m, {e["file"]: 3}, lambda f: good)
            self.assertIn("bytes", size[0])
            swapped = package.weights_problems(m, {e["file"]: e["bytes"]}, lambda f: wrong_magic)
            self.assertEqual(len(swapped), 2)
            self.assertIn("SHA-256", swapped[0])
            self.assertIn("not CRABSP01", swapped[1])
            def fail(f):
                raise subprocess.CalledProcessError(1, ["gh"])
            self.assertIn("download", package.weights_problems(m, {e["file"]: e["bytes"]}, fail)[0])

    def test_manifest_names_the_renamed_assets(self):
        import json
        m = json.loads(package.WEIGHTS.read_text(encoding="utf-8"))
        self.assertEqual(sorted(m["files"]), ["crab-net", "racknet"])
        self.assertEqual(m["files"]["crab-net"]["file"], "crab-net-v1.bin")
        self.assertEqual(m["files"]["racknet"]["file"], "crab-racknet-v2.bin")
        self.assertEqual(m["base_url"], f"https://github.com/Tomodovodoo/Crab/releases/download/{m['release']}")
        for key, e in m["files"].items():
            version = re.search(r"-(v[0-9]+)\.bin$", e["file"])[1]
            self.assertEqual(package.asset_name(key, version), e["file"])
            self.assertEqual(e["format"], package.MAGIC[key])
        # An optional file has a release of its own, so that the first one never changes.
        for key, e in m["optional"].items():
            self.assertNotEqual(e["release"], m["release"])
            self.assertEqual(e["base_url"], f"https://github.com/Tomodovodoo/Crab/releases/download/{e['release']}")
            self.assertEqual(package.asset_name(key, re.search(r"-(v[0-9]+)\.bin$", e["file"])[1]), e["file"])
            self.assertEqual(e["format"], package.MAGIC[key])

    def test_an_optional_file_is_checked_on_its_own_release(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "a.bin"
            good.write_bytes(b"CRABSP01 net")
            e = package.weights_entry("crab-net-2", good, "v1", self.manifest())
            self.assertEqual(e["file"], "crab-net-2-v1.bin")
            m = dict(self.manifest(), optional={"crab-net-2": dict(e, release="weights-o")})
            [own] = package.optional_releases(m)
            self.assertEqual(package.weights_problems(own, {e["file"]: e["bytes"]}, lambda f: good), [])
            self.assertIn("not an asset of weights-o", package.weights_problems(own, {}, lambda f: good)[0])
            good.write_bytes(b"CRABSP01 other")
            with self.assertRaises(ValueError):
                package.weights_entry("crab-net-2", good, "v1", m)


if __name__ == "__main__":
    unittest.main()
