# Using Crab from code

## What you can rely on

Other programs should talk to Crab through one of its two protocols, with Crab
running as a separate process:

- **SIU 0.3** ([siu.md](siu.md)), for hosts that already drive Scrabble
  engines: Macondo, the open-protocols tools, anything written against
  macondo-zig.
- **NDJSON v1** ([ndjson.md](ndjson.md)), for new code. Every message has a
  JSON Schema, a `protocol_version`, typed error codes and stated
  compatibility rules.

Macondo and the SIU tools also start their engines this way. It keeps Crab's
threads, memory and GPU out of your program, and it works from every
language.

## The Rust crates

`crab-core` (move generation, the referee, search, belief, endgames) and
`crab_arena` (players, arena and the CLI) are research code and are
versioned `0.x`. Their `pub` items are public for Crab's own binaries and
tests, not for outside use. They change without notice, and no
compatibility promise covers them. Depend on them by git commit if you
must, and expect to follow changes.

The release CLI lives in the `crab-arena` binary (`crab_arena/src/cli/`), not
in a library target.

## Other bindings

Version 0.1 has no C library and no native Python module. The Python client
below starts `crab json` and needs no build. If you need Crab inside another
process, open an issue and say what for.

## Python client

`tools/crabclient/crab_client.py` needs Python 3.9 or later and nothing else.

```python
from crab_client import Crab

with Crab(lexicon="NWL23") as crab:          # starts `crab json`
    crab.position(cgp="15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL23")
    for msg in crab.go(movetime=2000, top=3):  # yields info messages, then the bestmove
        print(msg["type"], msg["best"], msg["lines"][0]["win"])
    print(crab.play(movetime=1000)["move"])
```

It finds `crab` on `PATH`, or takes `Crab(exe=...)` (a path, or a command
prefix as a list). A message of type `error` raises `CrabError` with its
`code`. It ignores unknown fields, as
[ndjson.md](ndjson.md#6-compatibility-rules) requires.

- **The engine.** The client asks for `best`, the best engine this computer can run, and
  `crab.set()["engine"]` says which that is. `Crab(engine="v2")` or
  `Crab(engine="hybrid")` names one. A Crab before 0.2.3 does not know `best` and plays
  `crab-deep-v2`.
- **Routing.** One reader thread reads every message and routes it by id to
  the request that sent it, so requests may overlap: an `isready` or `stop`
  while a `go` or `play` runs loses nothing. `send(cmd, **fields)` returns the
  id and `replies(id)` yields that request's messages up to its final one.
  The client assigns every id; passing `id=` raises `ValueError`. A message
  without an id goes to the only pending request when there is one, and to
  the `unrouted` queue otherwise.
- **Timeouts.** `timeout` (120 s by default) is an inactivity limit: how long
  a call waits for its request's next message. After a `TimeoutError` the
  session stays usable; send `stop` to end a search you no longer read.
- **Failures.** If crab exits, or writes a line that is not a JSON object in
  UTF-8, every pending and later call raises `TransportError`. If startup
  fails (no hello, a hello for another version, a timeout), the child is
  killed and reaped before the error is raised. `close()` sends `quit`,
  kills crab if it has not exited within 10 s, reaps it, closes its pipes and
  joins the reader threads. `stderr` keeps the last 200 lines.
