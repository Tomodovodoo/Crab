# The free word list

`ENABLE.kwg` is ENABLE, the Enhanced North American Benchmark Lexicon, in the
word graph format that Crab reads. ENABLE is in the public domain. Crab's tests
use it. It is not in the zips. With `crab --data data --lexicon ENABLE`, started
from the root folder of this repository, you play with it. It is not the word
list of any club or tournament: it dates from 2000, so it lacks newer words such
as QI and ZA.

`ENABLE.klv2` holds the values of the tiles a player keeps. Crab made it from
its own games with this list, as `crab leaves` does for any list.

## Source

Mendel Cooper published ENABLE. Alan Beale did most of the research and
compiled it. This is the second edition, ENABLE2K, of 14 April 2000,
as its authors packed it:

- Package: `enable2k.zip` from Cooper's own page,
  `http://personal.riverusers.com/~thegrendel/enable2k.zip`. The page is gone.
  The Internet Archive [kept the file][zip] on 9 November 2005.
- SHA-256 of the package:
  `44e2dd5c16c14336e8d4075a2f625af55a47cbb8b9f9ebcb7fcc3b5b1e1f0e5e`
- The list in it: `WORD.LST`, 173,528 words, SHA-256
  `f1e9b50e535a31d0d8451f7b373bb7966637d225e256a7c485983a0c7545fcd3`

[zip]: https://web.archive.org/web/20051109231624id_/http://personal.riverusers.com:80/~thegrendel/enable2k.zip

## Public domain

The package's `README` says:

> The ENABLE master word list, WORD.LST, is herewith formally released into the
> Public Domain. Anyone is free to use it or distribute it in any manner they
> see fit. No fee or registration is required for its use [...]

It asks others to "mention the source and credit us as originators of the
list", as this page does, and says that nobody may restrict the
redistribution of the list. About the official North American list of the
time it says: "We did not and do not have direct access to the so-called
TWL98, and the ENABLE list is not derivative from it."

## Nothing mixed in

The package's `CHECKSUM.DOC` gives the MD5 of `WORD.LST` as
`B175518814B6B8787CFE34C7BB8705B6`. The file used here has that MD5, so it is
the authors' list and nothing was added later.

## Make it again

```sh
crab import WORD.LST --name MYENABLE
```

This writes the same bytes as `ENABLE.kwg`, under the other name. It keeps the
169,266 words of 2 to 15 letters. The other 4,262 are too long for the board.

SHA-256 of `ENABLE.kwg`:
`19f028c7e042e44e8e35b81a7a94858070408401f135345519623389acf23309`
