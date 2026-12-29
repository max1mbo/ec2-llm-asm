#!/usr/bin/env python3
"""tests/qemu/llmp_test.py - LLMP (02-baremetal-os/llmp.asm) in QEMU, end to end.

Boots net=http with the model (TCP 7777 and UDP 7778 forwarded on 127.0.0.1),
then checks the protocol against HTTP and under loss, resend, resume, busy,
cancel and a client that goes silent (LEASE, ~10 s). Greedy decoding, so the
same request must give the same bytes - when the KV cache holds the same
prefix: a cold prompt and one prefilled after a cached prefix take different
kernels on EC2 (AMX for a long chunk, VNNI for a short one), so greedy text can
differ. Each comparison runs the request once first to warm the cache.

    make os && tests/qemu/llmp_test.py [--host H]   (--host: a running server)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "ec2"))
import llmp  # noqa: E402

KERNEL = os.path.join(ROOT, "build", "asm-llm-os.elf")
MODEL = os.environ.get("MODEL", os.path.join(ROOT, "models", "qwen3-0.6b-q8_0.asmbin"))


def body(prompt, n=64, think=False):
    return {"messages": [{"role": "user", "content": prompt}], "max_tokens": n,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": think}}


def http_chat(host, b):
    req = urllib.request.Request(f"http://{host}:7777/v1/chat/completions",
                                 data=json.dumps(b).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["choices"][0]["message"]


class Run:
    def __init__(self, host, serial, slots=1):
        self.host, self.serial, self.fails, self.slots = host, serial, 0, slots

    def log(self):
        return open(self.serial, "rb").read().decode("utf-8", "replace") if self.serial else ""

    def check(self, name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
        self.fails += not ok

    def client(self, **kw):
        return llmp.Client(self.host, 7778, **kw)


def tests(t):
    sea = body("Write a short poem about the sea.", 120)

    # 1. same bytes as HTTP (cache warmed with this prompt)
    http_chat(t.host, sea)
    ref = http_chat(t.host, sea)["content"]
    c = t.client()
    r = c.chat(sea)
    t.check("same text as HTTP", r.text == ref and r.finish == "stop",
            f"{len(r.data)} bytes, finish {r.finish}, first byte {r.t_first*1000:.0f} ms")
    t.check(f"credit {t.slots} once done", c.credit == t.slots)

    # 2. loss in both directions
    for loss in (0.05, 0.2, 0.4):
        r = t.client(loss=loss, seed=int(loss * 100)).chat(sea)
        t.check(f"loss {loss:.0%}", r.text == ref,
                f"{r.dropped}/{r.sent + r.recv} dropped, {r.dup_bytes} dup bytes, "
                f"{r.t_end:.2f} s")

    # 3. a body of many fragments (~1700 tokens), with loss
    long = body("Summarize in one sentence:\n" + "The quick brown fox jumps over "
                "the lazy dog near the river bank. " * 120, 30)
    n = len(json.dumps(long))
    r = t.client(loss=0.2, seed=3).chat(long)
    t.check("long prompt", r.finish in ("stop", "length") and r.usage["prompt_tokens"] > 1500,
            f"{n} bytes in {(n + 1399) // 1400} fragments, {r.usage['prompt_tokens']} tokens")

    # 4. a resent REQ (same id) does not run the request again
    c = t.client()
    r1 = c.chat(sea, rid=1001)
    runs = t.log().count("[http] prompt")
    r2 = c.chat(sea, rid=1001)
    t.check("resent REQ is idempotent",
            r2.text == r1.text and t.log().count("[http] prompt") == runs,
            f"{runs} runs before and after")

    # 5. client dies mid-reply, another socket resumes with the id
    count = body("Count from 1 to 60, separated by commas.", 300)
    t.client().chat(count)
    ref = t.client().chat(count).text
    t.client().chat(count, rid=2002, stop_after=20)
    time.sleep(0.5)
    r = t.client().chat(count, rid=2002)
    t.check("resume from another address", r.text == ref, f"{len(r.data)} bytes")

    # 6. cancel
    r = t.client().chat(body("Count from 1 to 500.", 1500), cancel_after=10)
    t.check("cancel", r.finish == "cancelled" and r.usage["completion_tokens"] < 100,
            f"{r.usage['completion_tokens']} tokens")

    if t.slots > 1:                     # one request cannot fill the slots:
        print("SKIP busy / retry / lease checks (slots > 1: tests/qemu/slots_test.py)")
        m = http_chat(t.host, body("What is the capital of France? One sentence.", 30))
        t.check("HTTP after LLMP", "paris" in m["content"].lower(), m["content"].strip())
        return

    # 7. BUSY's retry time vs when the slot really frees (ends on max_tokens)
    t.client().chat(body("Count from 1 to 500.", 100), stop_after=10)
    try:
        t.client(timeout=5).chat(sea)
        est = None
    except llmp.Busy as e:
        est = e.retry_ms / 1000
    t1 = time.monotonic()
    while True:
        try:
            t.client(timeout=20).chat(body("Hi", 1))
            break
        except llmp.Busy:
            time.sleep(0.02)
    real = time.monotonic() - t1
    t.check("retry estimate", est is not None and 0.6 * real <= est <= 1.6 * real + 0.1,
            f"estimate {est} s, slot freed after {real:.2f} s" if est else "not busy")

    # 8. slot taken -> BUSY; silent client -> LEASE frees the slot
    t0 = time.monotonic()
    t.client().chat(body("Count from 1 to 2000.", 1900), rid=3003, stop_after=5)
    try:
        t.client(timeout=5).chat(sea)
        busy = None
    except llmp.Busy as e:
        busy = e
    t.check("busy while another request runs, with a retry time",
            busy is not None and 20 <= busy.retry_ms <= 10000,
            f"retry in {busy.retry_ms} ms" if busy else "not busy")
    r = None
    while time.monotonic() - t0 < 40:
        time.sleep(1)
        t_try = time.monotonic()
        try:
            r = t.client(timeout=20).chat(sea)
            break
        except llmp.Busy:
            pass
    gone = "client gone" in t.log() if t.serial else True
    t.check("silent client released (lease)", r is not None and r.finish == "stop" and gone,
            f"slot free {t_try - t0:.1f} s after the client went silent (LEASE 10 s)")

    # 9. HTTP still works
    m = http_chat(t.host, body("What is the capital of France? One sentence.", 30))
    t.check("HTTP after LLMP", "paris" in m["content"].lower(), m["content"].strip())




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", help="a running server (no QEMU)")
    ap.add_argument("--cmdline", default="", help="more kernel options (QEMU), e.g. slots=4")
    ap.add_argument("--slots", type=int, help="the server's slots= (default: from --cmdline, or 1)")
    a = ap.parse_args()
    m = re.search(r"slots=(\d+)", a.cmdline)
    slots = a.slots or (int(m.group(1)) if m else 1)
    if a.host:
        t = Run(a.host, None, slots)
        tests(t)
        return t.fails
    if not os.path.exists(MODEL):
        print(f"SKIP no model at {MODEL}")
        return 0
    tmp = tempfile.mkdtemp()
    serial = os.path.join(tmp, "serial.txt")
    q = subprocess.Popen(
        ["qemu-system-x86_64", "-enable-kvm", "-cpu", "host", "-m", "4G", "-smp", "4",
         "-kernel", KERNEL, "-initrd", MODEL, "-append", f"net=http ip=10.0.2.15 {a.cmdline}".strip(),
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
        t = Run("127.0.0.1", serial, slots)
        tests(t)
        return t.fails
    finally:
        q.kill()
        q.wait()


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
