#!/usr/bin/env python3
"""ec2/slotbench.py - LLMP throughput vs concurrent requests (slots=).

    ec2/slotbench.py HOST [--clients 1,2,4,8,16] [--tokens 100]

B clients send one request each at the same moment (a prompt that runs to
max_tokens); reported: wall time, total generated tokens, aggregate tok/s and
the gain over one client. The server decodes up to slots= of them as one batch.
"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmp  # noqa: E402


def body(i, n):
    return {"messages": [{"role": "user", "content":
                          f"Client {i}: list the numbers from 1 to 300, one per line."}],
            "max_tokens": n, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}


def one(host, b, out, k):
    while True:
        try:
            out[k] = llmp.Client(host, timeout=600).chat(b)
            return
        except llmp.Busy as e:
            time.sleep(max(e.retry_ms, 20) / 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--clients", default="1,2,4,8,16")
    ap.add_argument("--tokens", type=int, default=100)
    a = ap.parse_args()
    base = None
    print(f"{'clients':>7} {'wall s':>7} {'tokens':>7} {'tok/s':>7} {'gain':>5}  per request ms/token")
    for n in [int(x) for x in a.clients.split(",")]:
        out = {}
        ts = [threading.Thread(target=one, args=(a.host, body(i, a.tokens), out, i))
              for i in range(n)]
        t0 = time.monotonic()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        wall = time.monotonic() - t0
        toks = sum(r.usage["completion_tokens"] for r in out.values())
        rate = toks / wall
        base = base or rate
        per = sorted(r.usage["decode_ms"] / max(1, r.usage["completion_tokens"] - 1)
                     for r in out.values())
        print(f"{n:7d} {wall:7.2f} {toks:7d} {rate:7.1f} {rate / base:5.1f}  "
              f"{per[0]:.1f} .. {per[-1]:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
