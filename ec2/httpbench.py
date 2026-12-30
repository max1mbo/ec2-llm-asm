#!/usr/bin/env python3
"""ec2/httpbench.py - slotbench.py's load over the OpenAI HTTP API (any server).

    ec2/httpbench.py HOST[:PORT] [--clients 1,2,4,8,16] [--tokens 100]

The Linux side of the slots= comparison: the same prompts and max_tokens as
ec2/slotbench.py, B clients at once, one non-streamed POST
/v1/chat/completions each (e.g. llama-server --parallel 16, ec2/bench/llama-server.sh).
"""
import argparse
import http.client
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slotbench import body  # noqa: E402


def one(host, port, b, out, k):
    t0 = time.monotonic()
    c = http.client.HTTPConnection(host, port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read())
    out[k] = (r, time.monotonic() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--clients", default="1,2,4,8,16")
    ap.add_argument("--tokens", type=int, default=100)
    a = ap.parse_args()
    host, _, port = a.host.partition(":")
    port = int(port or 7777)
    base = None
    print(f"{'clients':>7} {'wall s':>7} {'tokens':>7} {'tok/s':>7} {'gain':>5}  per request ms/token")
    for n in [int(x) for x in a.clients.split(",")]:
        out = {}
        ts = [threading.Thread(target=one, args=(host, port, body(i, a.tokens), out, i)) for i in range(n)]
        t0 = time.monotonic()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        wall = time.monotonic() - t0
        toks = sum(r["usage"]["completion_tokens"] for r, _ in out.values())
        rate = toks / wall
        base = base or rate
        per = sorted(r["timings"]["predicted_per_token_ms"] if "timings" in r else dt * 1000 / max(1, r["usage"]["completion_tokens"])
                     for r, dt in out.values())
        print(f"{n:7d} {wall:7.2f} {toks:7d} {rate:7.1f} {rate / base:5.1f}  "
              f"{per[0]:.1f} .. {per[-1]:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
