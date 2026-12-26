"""A stand-in for `crab json`, for the client's failure tests (test_client).

    python fake_crab.py MODE PIDFILE json [flags...]

It writes its pid to PIDFILE, then behaves as MODE says:
  silent      writes nothing and waits
  badhello    a hello for another protocol version
  malformed   a good hello, then a line that is not JSON
  badutf8     a good hello, then bytes that are not UTF-8
  flood       a good hello and 100,000 stderr lines, then answers isready
  deaf        a good hello, answers isready, and ignores quit
  noread      a good hello, then never reads its input
  replay      a good hello, then answers every go with $FAKE_CRAB_REPLY
"""
import json
import sys
import time

mode, pidfile = sys.argv[1], sys.argv[2]
with open(pidfile, "w") as f:
    import os
    f.write(str(os.getpid()))
out = sys.stdout.buffer


def say(obj):
    out.write((json.dumps(obj) + "\n").encode())
    out.flush()


hello = {"type": "hello", "protocol_version": 1, "engine": "crab"}
if mode == "silent":
    time.sleep(600)
elif mode == "noread":
    say(hello)
    time.sleep(600)
elif mode == "badhello":
    say(dict(hello, protocol_version=99))
    time.sleep(600)
else:
    say(hello)
    if mode == "malformed":
        out.write(b"this is not json\n")
        out.flush()
        time.sleep(600)
    elif mode == "badutf8":
        out.write(b'{"type":"readyok","x":"\xff\xfe"}\n')
        out.flush()
        time.sleep(600)
    if mode == "flood":
        for i in range(100_000):
            sys.stderr.write(f"noise {i}\n")
        sys.stderr.flush()
    for line in sys.stdin:
        msg = json.loads(line)
        if msg.get("cmd") == "isready":
            say({"type": "readyok", "protocol_version": 1, "id": msg.get("id")})
        elif msg.get("cmd") == "go" and mode == "replay":
            say(dict(json.loads(os.environ["FAKE_CRAB_REPLY"]), id=msg.get("id")))
        elif msg.get("cmd") == "quit" and mode != "deaf":
            break
    if mode == "deaf":
        time.sleep(600)
