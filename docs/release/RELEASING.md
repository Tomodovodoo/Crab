# Releasing Crab

This page is for the maintainers. A tag builds every download and makes a draft
release. A person publishes it.

## 1. License

Crab is `MIT OR Apache-2.0`: `LICENSE-MIT` and `LICENSE-APACHE` are at the
root, and every `Cargo.toml` says `license = "MIT OR Apache-2.0"`.
`tools/release/package.py` puts both files in every zip, with a
`THIRD-PARTY-NOTICES.txt` that `tools/release/third_party.py` writes for that
build's target and features. The notices step fails the build when a crate
it lists:

- cannot be used under reviewed licenses alone (`REVIEWED` in the script).
  GPL-family licenses (GPL, LGPL, AGPL, SSPL) are never reviewed, and an
  unknown or `LicenseRef-` license fails until someone reviews it;
- has no license expression, or no license text: a declared `license-file`
  that is missing or empty, or else no non-empty LICENSE, COPYING or
  UNLICENSE file (a NOTICE alone does not count);
- builds native code.

License ids match case-insensitively, as SPDX specifies. Path dependencies are
checked too; only Crab's own five manifests are exempt, and only at their own
place in the repository: a link or a path that resolves elsewhere fails the
check. MPL-2.0 is not on the reviewed list, because of its source-access
terms; it gets reviewed if a dependency ever needs it.

Code from Macondo or MAGPIE (both GPL-3.0) must never be copied or translated
into Crab. Reimplementing their published ideas is fine.

The conformance client `tools/conformance/woogles_bot/main.go` also imports
Macondo. Its source is MIT OR Apache-2.0 and is exported, but any binary built
from it links Macondo and is GPL-3.0. No release zip contains it, and
`macondo_e2e.py` builds it only against the user's own Macondo checkout.

## 2. Network files

The networks are files of a release of their own, apart from the program. The
release is named in [`crab_arena/weights.json`](../../crab_arena/weights.json)
(`release` and `base_url`). `crab` downloads each file on first use and checks
its size, SHA-256 and first bytes against that list:

| Key | File | Format | Used by |
| --- | --- | --- | --- |
| `crab-net` | `crab-net-v1.bin` | `CRABSP01` | the GPU engine |
| `racknet` | `crab-racknet-v2.bin` | `CRABRN02` | the rack models `bayesian` and `racknet`, on the NWL23 files of Macondo and MAGPIE |

The build of a tag runs `package.py check-weights`. It downloads every file and
stops if one is missing or differs from the list. So this release must exist
before the first tag.

**A weights release never changes.** It has every file in the list, and nobody
replaces a file in it. A new network gets a new version and a new release, and
that release has the unchanged files too. `weights-v2`, for example, would have
`crab-net-v1.bin` again beside the new file. Then `release` and `base_url`
point at the new release.

To make the release that the list names, from a shell in the root of the
repository, with both files in a folder `weights`:

```powershell
$tag = (Get-Content crab_arena/weights.json -Raw | ConvertFrom-Json).release
# Each prints an entry that must be the same as the one in weights.json.
python tools/release/package.py weights-entry crab-net weights/crab-net-v1.bin --version v1
python tools/release/package.py weights-entry racknet weights/crab-racknet-v2.bin --version v2
gh release create $tag weights/crab-net-v1.bin weights/crab-racknet-v2.bin --latest=false --title "Crab network files ($tag)" --notes "Crab downloads these on first use."
python tools/release/package.py check-weights
```

To publish a new network, run `weights-entry NAME PATH --version vN` with a new
version, paste the output into `weights.json`, keep the `description`, and make
the next release with every file that the list then names. `weights-entry`
refuses a name that the list already has with other bytes.

## 3. The program

1. `python tools/release/package.py check-weights` must pass.
2. Set `version` in `crab_arena/Cargo.toml` and run `cargo update -w` in
   `crab_arena`, so that `Cargo.lock` agrees. Add the version to
   `CHANGELOG.md`.
3. `README.md` must have no `RELEASE-TODO` left. The build of a tag stops when
   it finds one.
4. If you like, try it first: **Actions > Release > Run workflow** builds
   everything and publishes nothing.
5. Push the tag: `git tag v<version>` and `git push origin v<version>`. The
   workflow checks the version and the network files, and builds eight zips:
   Linux x86_64 (`portable` and `x86-64-v3`), aarch64 and CUDA, Windows x86_64
   (`portable` and `x86-64-v3`) and CUDA, and macOS arm64. `BUILD.txt` in each
   zip names the commit, compiler, target, flags and features. The workflow then
   writes `SHA256SUMS` and makes a **draft** release.
6. Download a zip, compare it with `SHA256SUMS`, run `crab --version` and a
   short analysis. Then publish the draft.

A zip is called `crab-v<version>-<platform>.zip`. `SHA256SUMS` has one line for
each: `<sha256>  <file>`. The platforms are listed once, in `PLATFORMS` in
`tools/release/package.py`. The build of a tag stops if the README's download
table leaves one out.

The workflow runs only by hand or on a tag. It builds Linux aarch64 on an x86_64
machine.
