#!/usr/bin/env python3
"""ec2/netsplit.py - where the time goes: network vs model, HTTP vs LLMP.

    ec2/netsplit.py HOST [--n 10] [--serial console.txt]

Client-side clocks for every request; the server's own prefill / decode times
come from its log lines ("[http] prompt N tok (cached C), prefill P ms, G tok
in D ms"), one per generation, in order - pass the COM1 log (EC2:
aws ec2 get-console-output --latest) with --serial after the run, or the
script prints the client side only. Model time = P + D; the rest is network,
protocol and queueing.

1. network only: ICMP ping, TCP connect, GET /health, LLMP REQ -> RACK and an
   empty request ("{}": error END, no model)
2. one token (max_tokens=1, a fresh prompt each time): total client time
3. 200 streamed tokens: time to first token, inter-token gaps vs decode/token
"""
import argparse
import http.client
import json
import os
import random
import re
import socket
import statistics
import struct
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmp  # noqa: E402

TCP_PORT, UDP_PORT = 7777, 7778


def ms(x):
    return f"{x * 1000:7.1f}"


def stats(xs):
    xs = sorted(xs)
    return statistics.median(xs), xs[len(xs) // 10], xs[min(len(xs) - 1, len(xs) * 9 // 10)]


def row(name, xs, note=""):
    if not xs:
        print(f"  {name:42s}      -")
        return
    m, lo, hi = stats(xs)
    print(f"  {name:42s} {ms(m)} ms  (p10 {ms(lo).strip()}, p90 {ms(hi).strip()}, n={len(xs)}) {note}")


def body(n_tok, tag, q="name three colours of the rainbow, one line."):
    return {"messages": [{"role": "user", "content": f"Request {tag}: {q}"}],
            "max_tokens": n_tok, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}


# ---------------------------------------------------------------- network only
def ping(host, n):
    out = subprocess.run(["ping", "-c", str(n), "-i", "0.2", host], capture_output=True,
                         text=True).stdout
    return [float(x) / 1000 for x in re.findall(r"time=([\d.]+) ms", out)]


def tcp_connect(host):
    t = time.monotonic()
    s = socket.create_connection((host, TCP_PORT), timeout=10)
    dt = time.monotonic() - t
    s.close()
    return dt


def http_health(host):
    t = time.monotonic()
    c = http.client.HTTPConnection(host, TCP_PORT, timeout=10)
    c.request("GET", "/health")
    c.getresponse().read()
    c.close()
    return time.monotonic() - t


def llmp_empty(host):
    """REQ "{}" -> RACK (one RTT), then END with an error (parse, no model)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(2)
    rid = random.getrandbits(32)
    t = time.monotonic()
    s.sendto(llmp.HDR.pack(llmp.T_REQ, 1, 0, rid, 0, 2) + b"{}", (host, UDP_PORT))
    t_rack = t_end = None
    while t_end is None:
        pkt, _ = s.recvfrom(2048)
        typ = pkt[0]
        if typ == llmp.T_RACK and t_rack is None:
            t_rack = time.monotonic() - t
        elif typ == llmp.T_END:
            t_end = time.monotonic() - t
            s.sendto(llmp.HDR.pack(llmp.T_ACK, 1, 1, rid, 0, 0), (host, UDP_PORT))
    s.close()
    return t_rack, t_end


# ---------------------------------------------------------------- with the model
def http_chat(host, b, stream):
    """-> (total, first token, [arrival times of content chunks])"""
    t = time.monotonic()
    c = http.client.HTTPConnection(host, TCP_PORT, timeout=120)
    b = dict(b, stream=stream)
    c.request("POST", "/v1/chat/completions", json.dumps(b),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    arr = []
    if stream:
        while True:
            line = r.fp.readline()
            if not line:
                break
            if line.startswith(b"data: {") and b'"content":"' in line and b'"content":""' not in line:
                arr.append(time.monotonic() - t)
            if line.startswith(b"data: [DONE]"):
                break
    else:
        r.read()
    c.close()
    total = time.monotonic() - t
    return total, (arr[0] if arr else None), arr


def llmp_chat(host, b):
    arr = []
    t = time.monotonic()
    r = llmp.Client(host, UDP_PORT).chat(b, on_data=lambda d: arr.append(time.monotonic() - t))
    return r.t_end, r.t_first, arr, r


def gaps(arr):
    return [b - a for a, b in zip(arr, arr[1:])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--serial", help="COM1 log of the server, for its own times")
    ap.add_argument("--save", help="write the client measurements here (JSON)")
    ap.add_argument("--load", help="read them instead of measuring (with --serial)")
    a = ap.parse_args()
    n = a.n

    if a.load:
        M = json.load(open(a.load))
    else:
        M = {"order": []}               # generation requests, in server order
        print("measuring network ...", file=sys.stderr)
        M["ping"] = ping(a.host, 20)
        # one TCP slot: let the previous connection close before the next probe
        M["connect"] = [tcp_connect(a.host) for _ in range(n) if not time.sleep(0.2)]
        M["health"] = [http_health(a.host) for _ in range(n) if not time.sleep(0.2)]
        e = [llmp_empty(a.host) for _ in range(n)]
        M["rack"] = [x[0] for x in e]
        M["empty"] = [x[1] for x in e]
        print("one token ...", file=sys.stderr)
        M["http1"], M["llmp1"] = [], []
        for i in range(n):
            M["http1"].append(http_chat(a.host, body(1, f"h{i}-{random.random()}"), False)[0])
            M["order"].append("http1")
            M["llmp1"].append(llmp_chat(a.host, body(1, f"l{i}-{random.random()}"))[0])
            M["order"].append("llmp1")
        print("200 streamed tokens ...", file=sys.stderr)
        M["https"], M["llmps"] = [], []
        for i in range(3):
            tot, first, arr = http_chat(a.host, body(200, f"H{i}", "count from 1 to 100, separated by commas."), True)
            M["https"].append({"total": tot, "first": first, "arr": arr})
            M["order"].append("https")
            tot, first, arr, _ = llmp_chat(a.host, body(200, f"L{i}", "count from 1 to 100, separated by commas."))
            M["llmps"].append({"total": tot, "first": first, "arr": arr})
            M["order"].append("llmps")
        if a.save:
            json.dump(M, open(a.save, "w"))

    srv = {}
    if a.serial:
        log = open(a.serial, errors="replace").read()
        lines = re.findall(r"\[http\] prompt (\d+) tok \(cached (\d+)\), prefill (\d+) ms, "
                           r"(\d+) tok in (\d+) ms", log)
        lines = lines[-len(M["order"]):]
        if len(lines) == len(M["order"]):
            for kind, l in zip(M["order"], lines):
                srv.setdefault(kind, []).append([int(x) for x in l])
        else:
            print(f"(server log: {len(lines)} lines for {len(M['order'])} requests, ignored)")

    print(f"\n{a.host}: median (p10, p90)\n\n1. network only")
    row("ICMP ping RTT", M["ping"])
    row("TCP connect (SYN -> SYN/ACK)", M["connect"])
    row("HTTP GET /health (connect + req + close)", M["health"])
    row("LLMP REQ -> RACK", M["rack"])
    row("LLMP empty request -> END", M["empty"])

    print("\n2. one token, fresh prompt (client total; server = prefill + 1 decode)")
    for k, name in (("http1", "HTTP POST, not streamed"), ("llmp1", "LLMP")):
        row(name + ", client", M[k])
        if k in srv:
            s = [(p + d) / 1000 for _, _, p, _, d in srv[k]]
            row(name + ", server (model)", s)
            row(name + ", client - server", [c - x for c, x in zip(M[k], s)],
                "<- network + protocol")

    print("\n3. 200 streamed tokens")
    for k, name in (("https", "HTTP SSE"), ("llmps", "LLMP")):
        runs = M[k]
        row(name + ": first token, client", [r["first"] for r in runs])
        if k in srv:
            pf = [p / 1000 for _, _, p, _, _ in srv[k]]
            row(name + ": prefill, server", pf)
            row(name + ": first token - prefill", [r["first"] - p for r, p in zip(runs, pf)],
                "<- network + protocol")
            per = [d / g / 1000 for _, _, _, g, d in srv[k]]
            row(name + ": decode per token, server", per)
        g = [x for r in runs for x in gaps(r["arr"])]
        row(name + ": gap between chunks, client", g)
        if g:
            print(f"  {'':42s} jitter (stdev) {statistics.pstdev(g) * 1000:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
