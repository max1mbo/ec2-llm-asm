#!/usr/bin/env python3
"""
ec2/ebs_upload.py — Upload a raw disk image into an EBS snapshot via the EBS
direct APIs, using only the AWS CLI (no SDK, no coldsnap, no S3, no IAM role).

    start-snapshot -> put-snapshot-block (512 KiB, SHA256, parallel) -> complete-snapshot

All-zero blocks are skipped: blocks never written to a snapshot without a
parent read back as zeros. Prints the snapshot ID on stdout; progress on stderr.

With --raw the file is a plain binary (a model volume: the .asmbin from LBA 0)
of any size: the volume is rounded up to whole GiB and the tail reads as zeros.

Usage: ebs_upload.py <image> [--raw] [--jobs N] [--description TEXT] [--tag Key=Value ...]
       ebs_upload.py <image> --dry-run      # only count / checksum blocks
"""
import argparse
import base64
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

BLOCK = 512 * 1024
GiB = 1 << 30


def log(msg):
    print(f"[ebs] {msg}", file=sys.stderr, flush=True)


def aws(*args):
    out = subprocess.run(["aws", *args, "--output", "json"],
                         check=True, capture_output=True, text=True)
    return json.loads(out.stdout) if out.stdout.strip() else {}


def scan_blocks(path):
    """Yield (index, data) for every non-zero 512 KiB block."""
    zero = bytes(BLOCK)
    with open(path, "rb") as f:
        idx = 0
        while True:
            data = f.read(BLOCK)
            if not data:
                return
            if len(data) < BLOCK:
                data += bytes(BLOCK - len(data))
            if data != zero:
                yield idx, data
            idx += 1


def put_block(snap, idx, data, tmpdir):
    checksum = base64.b64encode(hashlib.sha256(data).digest()).decode()
    path = os.path.join(tmpdir, f"{idx}.blk")
    with open(path, "wb") as f:
        f.write(data)
    try:
        for attempt in range(5):
            try:
                aws("ebs", "put-snapshot-block", "--snapshot-id", snap,
                    "--block-index", str(idx), "--block-data", path,
                    "--data-length", str(BLOCK), "--checksum", checksum,
                    "--checksum-algorithm", "SHA256")
                return idx
            except subprocess.CalledProcessError as e:
                if attempt == 4:
                    raise RuntimeError(f"block {idx}: {e.stderr.strip()}") from e
                time.sleep(2 ** attempt)
    finally:
        os.unlink(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--description", default="asm-llm OS disk")
    ap.add_argument("--tag", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--raw", action="store_true", help="any size: round the volume up to whole GiB")
    a = ap.parse_args()

    size = os.path.getsize(a.image)
    if size % GiB and not a.raw:
        sys.exit(f"error: image size {size} is not a whole number of GiB (--raw for a plain file)")
    size_gib = (size + GiB - 1) // GiB
    total = (size + BLOCK - 1) // BLOCK

    if a.dry_run:
        n = sum(1 for _ in scan_blocks(a.image))
        log(f"{a.image}: {size_gib} GiB, {total} blocks, {n} non-zero "
            f"({n * BLOCK / (1 << 20):.0f} MiB to upload)")
        return

    tags = []
    for t in a.tag:
        k, _, v = t.partition("=")
        tags.append(f"Key={k},Value={v}")
    start = ["ebs", "start-snapshot", "--volume-size", str(size_gib),
             "--timeout", "60", "--description", a.description]
    if tags:
        start += ["--tags", *tags]
    snap = aws(*start)["SnapshotId"]
    log(f"started {snap} ({size_gib} GiB, {total} blocks)")

    t0 = time.time()
    done = 0
    with tempfile.TemporaryDirectory(prefix="ebs-upload-") as tmpdir, \
            cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        pending = set()
        for idx, data in scan_blocks(a.image):
            pending.add(pool.submit(put_block, snap, idx, data, tmpdir))
            if len(pending) >= a.jobs * 4:      # bound memory (~64 x 512 KiB)
                finished, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                for fut in finished:
                    fut.result()
                    done += 1
                if done % 100 < len(finished):
                    log(f"{done} blocks, {done * BLOCK / (1 << 20) / (time.time() - t0):.1f} MiB/s")
        for fut in cf.as_completed(pending):
            fut.result()
            done += 1

    aws("ebs", "complete-snapshot", "--snapshot-id", snap,
        "--changed-blocks-count", str(done))
    log(f"completed {snap}: {done} blocks in {time.time() - t0:.0f} s")
    print(snap)


if __name__ == "__main__":
    main()
