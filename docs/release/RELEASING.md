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
| `crab-net-2` | `crab-net-2-v1.bin` | `CRABSP01` | long analyses with the GPU engine, beside the first; optional |
| `racknet` | `crab-racknet-v2.bin` | `CRABRN02` | the rack models `bayesian` and `racknet`, on NWL23 as Crab downloads it, or the NWL23 files of Macondo and MAGPIE |

The build of a tag runs `package.py check-weights`. It downloads every file and
stops if one is missing or differs from the list. So this release must exist
before the first tag.

The files under `optional` have releases of their own, named in their entries: `crab-net-2` is in
`weights-gen0-v1`. Crab fetches such a file in the background and does without it until it is
there. So `check-weights` checks those releases if they exist, and does not stop when one is
missing.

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

And the optional one:

```powershell
python tools/release/package.py weights-entry crab-net-2 weights/crab-net-2-v1.bin --version v1
gh release create weights-gen0-v1 weights/crab-net-2-v1.bin --latest=false --title "Second network for long analyses (weights-gen0-v1)" --notes "Crab downloads this during the first long analysis on the GPU."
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
3. In `README.md`, put the new version in the download links. A player clicks them
   on the project page, so they name the zip of one version. The build of a tag
   stops when a link of a platform is missing or names another version, and when
   a `RELEASE-TODO` is left.
4. If you like, try it first: **Actions > Release > Run workflow** builds
   everything and publishes nothing.
5. Push the tag: `git tag v<version>` and `git push origin v<version>`. The
   workflow checks the version and the network files, and builds eight zips:
   Linux x86_64 (`portable` and `x86-64-v3`), aarch64 and CUDA, Windows x86_64
   (`portable` and `x86-64-v3`) and CUDA, and macOS arm64. `BUILD.txt` in each
   zip names the commit, compiler, target, flags and features. The workflow then
   writes `SHA256SUMS` and makes a **draft** release.
6. Download a zip, compare it with `SHA256SUMS`, run `crab --version` and a
   short analysis. Then publish the draft. The `first-run` jobs of the workflow
   show how each zip does on a new computer. Look at them if they are done; you
   do not have to wait for them.

A zip is called `crab-v<version>-<platform>.zip`. `SHA256SUMS` has one line for
each: `<sha256>  <file>`. The platforms are listed once, in `PLATFORMS` in
`tools/release/package.py`.

The workflow runs only by hand or on a tag. It builds Linux aarch64 on an x86_64
machine.

### How a zip does on a new computer

On the public repository, the workflow starts every zip on one of GitHub's own
Windows, Linux or macOS machines, as somebody who has just downloaded it. This
informs you and decides nothing: the draft appears whether these jobs are green,
red or still running, and a red one does not make the run red. The summary of the
run has one line for each check.

To do the same with a release that is already out: **Actions > Release > Run
workflow**, with its tag in `start`, such as `v0.1.1`. That builds nothing.

You can also run it yourself on your own system:

```sh
python tools/release/first_run.py crab-v<version>-windows-x86_64.zip
```

`tools/release/first_run.py` unpacks the zip into a new folder and starts `crab`
with an empty home folder and no settings, so that nothing on the computer can
help it. The word lists come from a small server in the script. It serves the free
list in `data/lexica` under the name NWL23. With `--real`, as in one job of the
workflow, Crab fetches NWL23 from the real site instead.
