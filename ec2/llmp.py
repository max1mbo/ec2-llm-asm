#!/usr/bin/env python3
"""LLMP client (02-baremetal-os/llmp.asm): chat over UDP, stdlib only.

    ec2/llmp.py HOST "What is the capital of France?" [--port 7778]
                [--max-tokens N] [--loss 0.05] [--think]

As a library: Client(host, port, loss=...).chat(body) -> Reply.
--loss drops that fraction of datagrams in both directions (on this side),
to see how the protocol repairs them.
"""
import argparse
import json
import os
import random
import socket
import struct
import sys
import time

T_REQ, T_RACK, T_OUT, T_ACK, T_END, T_CANCEL, T_BUSY = range(1, 8)
VER = 2
HDR = struct.Struct("<BBHIIHH16s")      # type, version, code, off, aux, credit, 0, id
DATA_MAX = 1400
FINISH = {0: "stop", 1: "length", 2: "error", 3: "cancelled", 4: "client gone"}


class Busy(Exception):
    def __init__(self, reason, retry_ms=0):
        super().__init__(f"{reason}, retry in {retry_ms} ms")
        self.reason, self.retry_ms = reason, retry_ms


def as_id(rid):
    """int (tests) or 16 bytes -> the 16-byte id; None -> 128 random bits"""
    if rid is None:
        return os.urandom(16)
    if isinstance(rid, int):
        return rid.to_bytes(16, "little")
    assert len(rid) == 16
    return bytes(rid)


def pack(typ, rid, off=0, aux=0, code=0, data=b""):
    return HDR.pack(typ, VER, code, off, aux, 0, 0, rid) + data


def unpack(pkt):
    """-> (type, code, id, off, aux, credit, data) or None"""
    if len(pkt) < HDR.size:
        return None
    typ, ver, code, off, aux, credit, _, rid = HDR.unpack_from(pkt)
    if ver != VER:
        return None
    return typ, code, rid, off, aux, credit, pkt[HDR.size:]


class Reply:
    def __init__(self):
        self.data = b""
        self.finish = None
        self.usage = None
        self.error = ""
        self.t_first = None             # first reply byte, s after start
        self.t_end = None
        self.sent = self.recv = self.dropped = 0
        self.dup_bytes = 0              # reply bytes received twice

    @property
    def text(self):
        return self.data.decode("utf-8", "replace")


class Client:
    RTO = 0.2
    KEEPALIVE = 1.0

    def __init__(self, host, port=7778, loss=0.0, seed=None, timeout=120):
        self.addr = (host, port)
        self.loss = loss
        self.rng = random.Random(seed)
        self.timeout = timeout
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.credit = None              # from the last server packet

    def close(self):
        self.sock.close()

    def _send(self, r, typ, rid, off=0, aux=0, code=0, data=b""):
        r.sent += 1
        if self.loss and self.rng.random() < self.loss:
            r.dropped += 1
            return
        self.sock.sendto(pack(typ, rid, off, aux, code, data), self.addr)

    def _recv(self, r, wait):
        self.sock.settimeout(max(wait, 0.001))
        try:
            pkt, _ = self.sock.recvfrom(2048)
        except socket.timeout:
            return None
        r.recv += 1
        if self.loss and self.rng.random() < self.loss:
            r.dropped += 1
            return None
        m = unpack(pkt)
        if m:
            self.credit = m[5]
        return m

    def chat(self, body, rid=None, on_data=None, stop_after=None, cancel_after=None,
             resume=False):
        """Send the request body (dict or bytes), return the Reply.

        stop_after=n: return once n reply bytes are in (no END, no more ACKs) -
        a client that dies. resume=True: the request is already on the server
        (same rid): skip nothing, ask for the reply from offset 0.
        cancel_after=n: send CANCEL once n bytes are in.
        """
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        rid = as_id(rid)
        r = Reply()
        t0 = time.monotonic()
        deadline = t0 + self.timeout

        # upload: send from the server's RACK on, until it has the whole body
        have = 0
        while have < len(body):
            if time.monotonic() > deadline:
                raise TimeoutError("upload")
            for off in range(have, len(body), DATA_MAX):
                self._send(r, T_REQ, rid, off, len(body), data=body[off:off + DATA_MAX])
            t_wait = time.monotonic() + self.RTO
            while (now := time.monotonic()) < t_wait:
                m = self._recv(r, t_wait - now)
                if not m or m[2] != rid:
                    continue
                if m[0] == T_BUSY:
                    raise Busy("too large" if m[1] == 1 else "slot taken", m[4])
                if m[0] == T_RACK:
                    have = max(have, m[3]) if not resume else m[3]
                    if have >= len(body):
                        break
                if m[0] in (T_OUT, T_END):  # already running (a resent REQ)
                    have = len(body)
                    break

        # reply: ACK what we have; keepalive while the server is quiet
        got = 0
        last_ack = time.monotonic()
        cancelled = False
        self._send(r, T_ACK, rid, 0)
        while True:
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError("reply")
            if now - last_ack >= self.KEEPALIVE:
                self._send(r, T_ACK, rid, got)
                last_ack = now
            m = self._recv(r, self.KEEPALIVE - (now - last_ack))
            if not m or m[2] != rid:
                continue
            typ, code, _, off, aux, _, data = m
            if typ == T_OUT:
                if off <= got < off + len(data):
                    new = data[got - off:]
                    r.dup_bytes += len(data) - len(new)
                    if r.t_first is None:
                        r.t_first = time.monotonic() - t0
                    r.data += new
                    got += len(new)
                    if on_data:
                        on_data(new)
                else:
                    r.dup_bytes += len(data)
                if stop_after is not None and got >= stop_after:
                    return r
                if cancel_after is not None and got >= cancel_after and not cancelled:
                    self._send(r, T_CANCEL, rid)
                    cancelled = True
                self._send(r, T_ACK, rid, got)
                last_ack = time.monotonic()
            elif typ == T_END:
                if off != got:          # bytes missing: say where we are
                    self._send(r, T_ACK, rid, got)
                    last_ack = time.monotonic()
                    continue
                r.finish = FINISH.get(code, str(code))
                if len(data) >= 20:
                    p, c, g, pf, dc = struct.unpack_from("<5I", data)
                    r.usage = dict(prompt_tokens=p, cached_tokens=c, completion_tokens=g,
                                   prefill_ms=pf, decode_ms=dc)
                    r.error = data[20:].decode("utf-8", "replace")
                r.t_end = time.monotonic() - t0
                self._send(r, T_ACK, rid, got, code=1)
                return r
            elif typ == T_BUSY:
                raise Busy("slot taken", aux)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("host")
    ap.add_argument("prompt")
    ap.add_argument("--port", type=int, default=7778)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    body = {"messages": [{"role": "user", "content": a.prompt}],
            "max_tokens": a.max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": a.think}}
    c = Client(a.host, a.port, loss=a.loss)
    r = c.chat(body, on_data=lambda b: (sys.stdout.buffer.write(b), sys.stdout.flush()))
    print()
    print(f"[{r.finish}] {r.usage} first byte {r.t_first:.3f}s, end {r.t_end:.3f}s, "
          f"packets {r.sent} out / {r.recv} in, {r.dropped} dropped, "
          f"{r.dup_bytes} duplicate bytes", file=sys.stderr)


if __name__ == "__main__":
    main()
