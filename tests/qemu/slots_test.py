#!/usr/bin/env python3
"""tests/qemu/slots_test.py - several LLMP requests decoded as one batch (slots=).

Boots net=http slots=N in QEMU (or uses --host), runs each prompt alone for a
reference, then all at once: every reply must be byte-identical to its
reference (greedy; without AMX the batched kernels give the same bits), and
the batch must be faster. Also: more clients than slots (BUSY, retry after
retry_ms), a long prompt arriving while the others decode, HTTP meanwhile.

Every prompt is run once first, so that each later run finds it whole in a
slot's cache and prefills the same one token: on EC2 a long prefill chunk
takes AMX and a short one VNNI, and the greedy text can depend on that - the
comparison is about the batched decode, not about the prefill kernels.

    make os && tests/qemu/slots_test.py [--slots 4] [--host H]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "ec2"))
import llmp  # noqa: E402

KERNEL = os.path.join(ROOT, "build", "asm-llm-os.elf")
MODEL = os.environ.get("MODEL", os.path.join(ROOT, "models", "qwen3-0.6b-q8_0.asmbin"))

TOPICS = ["the sea", "a mountain", "the city at night", "an old library", "winter",
          "a train journey", "the desert", "a garden in spring", "the moon", "a storm",
          "a lighthouse", "the forest", "a market", "the river", "a quiet morning", "snow"]


def body(i, n=80):
    return {"messages": [{"role": "user", "content": f"Write four lines about {TOPICS[i]}."}],
            "max_tokens": n, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}


def chat_retry(host, b, out, k, busy_count):
    """one client: retry after BUSY's retry_ms"""
    while True:
        try:
            out[k] = llmp.Client(host, timeout=300).chat(b)
            return
        except llmp.Busy as e:
            busy_count[k] = busy_count.get(k, 0) + 1
            time.sleep(max(e.retry_ms, 20) / 1000)


def run_all(host, bodies):
    out, busy = {}, {}
    ts = [threading.Thread(target=chat_retry, args=(host, b, out, k, busy))
          for k, b in enumerate(bodies)]
    t0 = time.monotonic()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return [out[k] for k in range(len(bodies))], time.monotonic() - t0, busy


class Run:
    fails = 0

    def check(self, name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
        self.fails += not ok


def tests(host, n_slots, t):
    n = n_slots
    run_all(host, [body(i) for i in range(2 * n)])     # each prompt cached in a slot
    # reference: one at a time
    t0 = time.monotonic()
    ref = [llmp.Client(host).chat(body(i)) for i in range(2 * n)]
    t_seq = time.monotonic() - t0
    toks = sum(r.usage["completion_tokens"] for r in ref[:n])
    t_one = sum(r.t_end for r in ref[:n])

    # n at once
    got, t_par, _ = run_all(host, [body(i) for i in range(n)])
    same = [g.text == r.text for g, r in zip(got, ref)]
    t.check(f"{n} at once: same text as alone", all(same),
            f"{sum(same)}/{n} identical")
    t.check(f"{n} at once: faster", t_par < t_one,
            f"{toks} tokens in {t_par:.2f} s vs {t_one:.2f} s one by one "
            f"({t_one / t_par:.1f}x)")

    # 2n clients for n slots: BUSY, retry, all served
    got, t_par2, busy = run_all(host, [body(i) for i in range(2 * n)])
    same = [g.text == r.text for g, r in zip(got, ref)]
    t.check(f"{2 * n} clients, {n} slots", all(same),
            f"{sum(same)}/{2 * n} identical, {sum(busy.values())} BUSY replies, "
            f"{t_par2:.2f} s vs {t_seq:.2f} s one by one")

    # a long prompt arrives while the others decode
    long = {"messages": [{"role": "user", "content": "Summarize in one sentence:\n"
                          + "The quick brown fox jumps over the lazy dog. " * 150}],
            "max_tokens": 20, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    bodies = [body(i, 120) for i in range(n - 1)]
    run_all(host, bodies + [long])
    long_ref = llmp.Client(host).chat(long)
    refs = [llmp.Client(host).chat(b) for b in bodies]
    out, busy = {}, {}
    ts = [threading.Thread(target=chat_retry, args=(host, b, out, k, busy))
          for k, b in enumerate(bodies)]
    for x in ts:
        x.start()
    time.sleep(0.5)
    out["long"] = llmp.Client(host, timeout=300).chat(long)
    for x in ts:
        x.join()
    ok = all(out[k].text == refs[k].text for k in range(n - 1)) and \
        out["long"].text == long_ref.text
    t.check("long prompt during decoding", ok,
            f"{long_ref.usage['prompt_tokens']} prompt tokens, chunked between decode steps")

    # HTTP while the slots decode
    bodies = [body(i) for i in range(n - 1)]
    out, busy = {}, {}
    ts = [threading.Thread(target=chat_retry, args=(host, b, out, k, busy))
          for k, b in enumerate(bodies)]
    for x in ts:
        x.start()
    time.sleep(0.3)
    req = urllib.request.Request(f"http://{host}:7777/v1/chat/completions",
                                 data=json.dumps(body(0)).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        h = json.load(r)["choices"][0]["message"]["content"]
    for x in ts:
        x.join()
    ok = h == ref[0].text and all(out[k].text == ref[k].text for k in range(n - 1))
    t.check("HTTP while slots decode", ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--host")
    a = ap.parse_args()
    t = Run()
    if a.host:
        tests(a.host, a.slots, t)
        return t.fails
    if not os.path.exists(MODEL):
        print(f"SKIP no model at {MODEL}")
        return 0
    serial = os.path.join(tempfile.mkdtemp(), "serial.txt")
    q = subprocess.Popen(
        ["qemu-system-x86_64", "-enable-kvm", "-cpu", "host", "-m", "6G", "-smp", "4",
         "-kernel", KERNEL, "-initrd", MODEL,
         "-append", f"net=http ip=10.0.2.15 slots={a.slots} ctx=4096",
         "-netdev", "user,id=n0,hostfwd=tcp:127.0.0.1:7777-:7777,"
                    "hostfwd=udp:127.0.0.1:7778-:7778",
         "-device", "virtio-net-pci,netdev=n0,disable-legacy=on", "-display", "none",
         "-serial", f"file:{serial}", "-monitor", "none", "-no-reboot"],
        stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            if os.path.exists(serial) and b"[llmp]" in open(serial, "rb").read():
                break
            time.sleep(0.5)
        else:
            print("FAIL server did not start")
            return 1
        line = [x for x in open(serial, errors="replace").read().splitlines() if "[llmp]" in x]
        print(line[0].strip())
        tests("127.0.0.1", a.slots, t)
        return t.fails
    finally:
        q.kill()
        q.wait()
        print(f"(serial log: {serial})")


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
