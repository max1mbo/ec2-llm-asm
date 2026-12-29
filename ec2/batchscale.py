#!/usr/bin/env python3
"""ec2/batchscale.py - would batched decode pay off? Step time vs batch size N.

    ec2/batchscale.py HOST [--ctx 100,1000] [--reps 3]

A decode step for N sequences multiplies every weight matrix by N columns -
the same work as prefilling N new tokens after a cached prefix of P tokens
(attention: N queries over ~P keys each). LLMP's END reports the cached and
prefilled token counts and the prefill time, so each request past a cached
prefix measures one "step" of n = prompt - cached tokens. N = 1 is a real
decode step (decode ms / generated tokens).

The chat template adds ~13 tokens after the user text (and a random tag
starts the new part), so the smallest measurable n is ~14; below that only
N = 1.

Gain(N) = N x t(1) / t(N): throughput of one batched step over N single steps.
"""
import argparse
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmp  # noqa: E402

FILLER = ("The committee reviewed the annual report on river water quality, "
          "noting changes in temperature, flow and the number of fish species. ")


def req(text, max_tokens):
    return {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--ctx", default="100,1000", help="cached prefix sizes (approx tokens)")
    ap.add_argument("--extra", default="0,4,8,16,24,40,56,88,120",
                    help="words after the prefix (each ~1 token; + ~14 more)")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    c = llmp.Client(a.host)
    for ctx in [int(x) for x in a.ctx.split(",")]:
        base = FILLER * max(1, ctx // 22)
        c.chat(req(base, 1))                    # cache the prefix
        r = c.chat(req(base + "\nSay ok.", 40))
        u = r.usage
        t1 = u["decode_ms"] / max(1, u["completion_tokens"] - 1)
        print(f"\nprefix ~{u['cached_tokens']} tokens; decode step (N=1): {t1:.1f} ms "
              f"({u['completion_tokens']} tokens)")
        print(f"  {'N':>4} {'step ms':>8} {'ms/token':>9} {'gain':>6}")
        print(f"  {1:4d} {t1:8.1f} {t1:9.2f} {1:6.1f}")
        for k in [int(x) for x in a.extra.split(",")]:
            ns, ts = [], []
            for _ in range(a.reps):
                tag = random.randint(1000, 9999)        # diverge right after the prefix
                r = c.chat(req(base + f"\n{tag}:" + " one" * k, 1))
                ns.append(r.usage["prompt_tokens"] - r.usage["cached_tokens"])
                ts.append(r.usage["prefill_ms"])
            n, t = statistics.median(ns), statistics.median(ts)
            print(f"  {n:4.0f} {t:8.1f} {t / n:9.2f} {n * t1 / t:6.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
