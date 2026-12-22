# Crab's interfaces

These pages describe everything that a program can rely on when it starts
Crab. They should be enough to write a client.

| Page | Covers |
| --- | --- |
| [siu.md](siu.md) | SIU 0.3: the commands, options and parameters Crab supports, what it adds under `x-crab-`, and how Macondo's hosts are served |
| [ndjson.md](ndjson.md) and [schema/ndjson-v1/](schema/ndjson-v1/) | NDJSON protocol version 1: every message, as JSON Schema, with error codes and compatibility rules |
| [formats.md](formats.md) | CGP, GCG and move notation: blanks, exchanges, passes, challenges, phonies, lexicon tags |
| [cli.md](cli.md) | Every mode, option, environment variable and exit code |
| [library.md](library.md) | The Rust crates' status, the Python client, and what does not exist yet |
| [../integrations.md](../integrations.md) | Which programs can start Crab, and how to connect each one |

## Versioning

- **SIU** follows the open-protocols draft that `id protocol` names (0.3).
  Crab's additions start with `x-crab-` and never take a name the spec uses.
- **NDJSON** carries `protocol_version` in every message. The rules for adding
  fields compatibly are in [ndjson.md §6](ndjson.md#6-compatibility-rules).
- **The command line** keeps its option names and exit codes within a major
  version of Crab.
- The REPL's text and the `bot` line protocol are for people and for Crab's
  own match runner. They are not covered.

## Tests

`tools/conformance/` checks these pages against real output.
`.github/workflows/conformance.yml` runs the fast part on every pull request
that touches the CLI, the protocols or these docs: the CLI unit tests, the
open-protocols suite and the Python suites. The heavy part (the protocol
fuzzer, and Macondo's shell, desktop app tests and Woogles bot interface)
runs only when the workflow is dispatched by hand before a release. CI
uses a lexicon built from
the public-domain ENABLE word list (`tools/conformance/ci_lexicon.py`),
because NWL23 and CSW24 may not be redistributed. Locally, run the same tests
on NWL23. The suites need Python 3.12 or later and `jsonschema`
(`pip install jsonschema==4.26.0`, as CI does); the client in
`tools/crabclient` itself needs only the standard library:

```
cd tools/conformance
export CRAB_BIN=/path/to/crab CRAB_DATA=/path/to/data CRAB_TEST_LEXICON=NWL23
python -m unittest -v test_siu test_ndjson test_formats test_cli test_client test_harness test_clock
python clock_torture.py --gpu --arena
python fuzz.py --iterations 2000
python run_open_protocols.py --open-protocols /path/to/open-protocols
python macondo_e2e.py --macondo /path/to/macondo --nats-server /path/to/nats-server --gui-tests
```

| Test | Checks |
| --- | --- |
| `run_open_protocols.py` | The open-protocols SIU suite at commit `ecc7871f`, on substitute positions in the test lexicon |
| `test_siu.py` | Crab's SIU behaviour: naming, Macondo's options and parameters, limits, stop latency, `eq` semantics, seeds |
| `test_ndjson.py` | Every NDJSON line Crab writes validates against the schema; ids, busy, stop and errors |
| `test_formats.py` | GCG import in the spec's and Macondo's dialects; CGP round trips and refusals |
| `test_cli.py` | Exit codes, option checking, data and weights errors |
| `test_client.py` | The Python client and the example in [library.md](library.md) |
| `test_harness.py` | The harness's own hygiene: no diagnostic prints a secret, and a bot legality control counts as refused only on the checker's own `FAIL illegal move:` verdict |
| `test_clock.py` | The fast part of `clock_torture.py`, under a minute: every request gets one legal answer, near its limit, that says why it stopped |
| `clock_torture.py` | The clock on every interface: limits from 1 ms to 30 s, whole games, a clock that is almost gone at every bag size, stops, iteration limits, odd positions, 1 to 24 threads, cold starts, a busy machine, no GPU, long sessions. Its quick suite takes under 10 minutes on a quiet machine, and each failure prints the command that repeats it. `--suite full` is exhaustive |
| `fuzz.py` | Malformed input in both protocols never panics, hangs, or reports an undocumented error |
| `macondo_e2e.py` | Macondo's own shell (Lua script), Woogles' bot interface (a `BotRequest` over NATS to Macondo's bot server) and, with `--gui-tests`, the desktop app's service tests (on NWL23, or in CI on NWLCI served under the name NWL23, the lexicon those tests assume), all with Crab as their engine |
