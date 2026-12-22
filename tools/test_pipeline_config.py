"""Tests for tools/pipeline_config.py. Run: python -m unittest tools/test_pipeline_config.py"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_config as pc  # noqa: E402


def data(d: Path) -> Path:
    (d / "lexica" / "gaddag").mkdir(parents=True, exist_ok=True)
    (d / pc.KWG).write_bytes(b"k")
    (d / pc.KLV).write_bytes(b"l")
    return d


class Resolution(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cache, self.home = self.root / "cache", self.root / "home"
        self.home.mkdir()
        self.env = {"CRAB_CACHE": str(self.cache), "HOME": str(self.home), "USERPROFILE": str(self.home),
                    "LOCALAPPDATA": str(self.home)}

    def tearDown(self):
        self.tmp.cleanup()

    def test_unset_with_nothing_names_where_it_looked(self):
        with self.assertRaises(FileNotFoundError) as e:
            pc.nwl23(self.env)
        self.assertIn("CRAB_DATA", str(e.exception))

    def test_cache_only_layout(self):
        data(self.cache / "NWL23")
        k, l, why = pc.nwl23(self.env)
        self.assertEqual((l, why), (self.cache / "NWL23" / pc.KLV, "cache"))

    def test_incomplete_cache_is_not_used(self):
        # The cache holds only the word graph (this workstation's layout): not a match.
        (self.cache / "NWL23" / "lexica" / "gaddag").mkdir(parents=True)
        (self.cache / "NWL23" / pc.KWG).write_bytes(b"k")
        with self.assertRaises(FileNotFoundError):
            pc.nwl23(self.env)

    def test_pipeline_file_keeps_exact_paths(self):
        (self.cache / "NWL23" / "lexica" / "gaddag").mkdir(parents=True)
        kwg = self.cache / "NWL23" / pc.KWG
        kwg.write_bytes(b"k")
        engines = data(self.root / "engines")
        (self.cache / "pipeline.toml").write_text(
            f'# this machine\nkwg = "{kwg.as_posix()}"\nklv = "{(engines / pc.KLV).as_posix()}"\n')
        k, l, why = pc.nwl23(self.env)
        self.assertEqual((k, l), (kwg, engines / pc.KLV))
        self.assertTrue(why.endswith("pipeline.toml"))

    def test_pipeline_file_data_folder(self):
        engines = data(self.root / "engines")
        (self.cache).mkdir()
        (self.cache / "pipeline.toml").write_text(f'data = "{engines.as_posix()}"\n')
        self.assertEqual(pc.nwl23(self.env)[1], engines / pc.KLV)
        (self.cache / "pipeline.toml").write_text(f'data = "{(self.root / "nowhere").as_posix()}"\n')
        with self.assertRaises(FileNotFoundError):
            pc.nwl23(self.env)

    def test_configured_crab_data_wins_and_must_be_complete(self):
        data(self.cache / "NWL23")
        other = data(self.root / "other")
        self.assertEqual(pc.nwl23(self.env | {"CRAB_DATA": str(other)})[2], "CRAB_DATA")
        with self.assertRaises(FileNotFoundError):
            pc.nwl23(self.env | {"CRAB_DATA": str(self.root / "empty")})

    def test_named_files_win(self):
        k, l, why = pc.nwl23({"CRAB_KWG": "a.kwg", "CRAB_KLV": "b.klv2", "CRAB_DATA": "x"})
        self.assertEqual((k, l, why), (Path("a.kwg"), Path("b.klv2"), "CRAB_KWG and CRAB_KLV"))

    def test_macondo_install_before_cache(self):
        data(self.cache / "NWL23")
        if pc.WINDOWS:
            macondo = self.home / "Macondo" / "data"
        elif pc.MACOS:
            macondo = self.home / "Library" / "Application Support" / "Macondo" / "data"
        else:
            macondo = self.home / ".local" / "share" / "macondo" / "data"
        data(macondo)
        self.assertEqual(pc.nwl23(self.env)[2], "Macondo data")

    def test_gaddag_leaves_are_never_used(self):
        d = self.root / "d"
        (d / "lexica" / "gaddag").mkdir(parents=True)
        (d / pc.KWG).write_bytes(b"k")
        (d / "lexica" / "gaddag" / "NWL23.klv2").write_bytes(b"other")
        with self.assertRaises(FileNotFoundError):
            pc.nwl23({"CRAB_DATA": str(d)})

    def test_cache_folder(self):
        self.assertEqual(pc.cache({"CRAB_CACHE": "/c"}), Path("/c"))
        self.assertEqual(pc.cache({"HOME": "/h", "USERPROFILE": "/h"}), Path("/h") / ".cache" / "crab")
        if not pc.WINDOWS:
            self.assertEqual(pc.cache({"HOME": "/h", "XDG_CACHE_HOME": "/x"}), Path("/x") / "crab")


if __name__ == "__main__":
    unittest.main()
