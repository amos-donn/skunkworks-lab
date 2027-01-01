"""Experiment 26: stream the public LLNL/UCSD bandpassed HCP-YA connectomes.

Reads one bzip2 tar archive (Schaefer resolution 100 or 200, non-GSR) without
extracting raw files.  Decompression is done by the system bzip2 binary and a
small buffered tar reader (Python tarfile was too slow on 20k+ members);
template parsing runs in a worker pool.  For each subject, per-run Pearson
correlation matrices are clipped to +/-0.9999 and Fisher-z transformed, then
averaged over the four resting-state runs (REST1/2 LR/RL) and over the fourteen
task runs (seven tasks x LR/RL).  Only upper-triangle edge vectors and run
counts stay in the cache outside git.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
import subprocess
import time

import numpy as np

_CACHE = os.path.expanduser("~/hcp_cache/exp26")
PAT = re.compile(r"^connectomes_(\d+)/(\d+)/(\d+)_(rfMRI_REST[12]_(?:LR|RL)|tfMRI_[A-Z]+_(?:LR|RL))_\d+$")


def parse_member(args):
    n, subj, run, data = args
    tri = np.triu_indices(n, 1)
    txt = data.decode("utf-8", errors="replace")
    vals = np.fromstring(txt, dtype=np.float32, sep=" ")
    if vals.size not in (n * n, 214 * 214):
        side = int(round(np.sqrt(vals.size)))
        if side * side != vals.size or side < n:
            return None
        mat = vals.reshape(side, side)[:n, :n].astype(np.float32)
    else:
        side = int(round(np.sqrt(vals.size)))
        mat = vals.reshape(side, side)[:n, :n].astype(np.float32)
    if not np.isfinite(mat).all():
        return None
    mat = np.clip(mat, -0.9999, 0.9999)
    e = np.arctanh(mat)[tri].astype(np.float32)
    return subj, run, e


class FastTarStream:
    """Buffered tar reader over a byte stream (only regular files)."""

    def __init__(self, f, chunk=4 * 1024 * 1024):
        self.f = f
        self.chunk = chunk
        self.buf = bytearray()
        self.pos = 0
        self.eof = False

    def _fill(self, k):
        while len(self.buf) - self.pos < k:
            nread = max(self.chunk, k - (len(self.buf) - self.pos))
            chunk = self.f.read(nread)
            if not chunk:
                self.eof = True
                return False
            if self.pos > 0:
                del self.buf[: self.pos]
                self.pos = 0
            self.buf.extend(chunk)
        return True

    def next_member(self):
        if not self._fill(512):
            return None
        hdr = bytes(self.buf[self.pos : self.pos + 512])
        self.pos += 512
        name_raw = hdr[:100].split(b"\x00", 1)[0]
        if not name_raw.strip():
            return None
        name = name_raw.decode("utf-8", errors="replace")
        try:
            size = int(hdr[124:136].split(b"\x00", 1)[0].strip() or b"0", 8)
        except ValueError:
            size = 0
        typ = hdr[156:157]
        pad = (512 - size % 512) % 512
        if typ not in (b"0", b"\x00"):
            # directory/link/header: skip payload
            if size + pad:
                if not self._fill(size + pad):
                    return None
                self.pos += size + pad
            return ("", b"")
        if not self._fill(size + pad):
            return None
        data = bytes(self.buf[self.pos : self.pos + size])
        self.pos += size + pad
        return (name, data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--scale", type=int, required=True, choices=[100, 200, 300])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--plain", action="store_true", help="archive is already decompressed tar")
    args = ap.parse_args()
    n = int(args.scale)
    n_edges = n * (n - 1) // 2
    rest, task = {}, {}
    rest_runs, task_runs = {}, {}
    t0 = time.time()
    n_files = 0
    n_seen = 0
    if args.plain:
        proc = None
        rawf = open(args.archive, "rb")
    else:
        proc = subprocess.Popen(["bzip2", "-dc", args.archive], stdout=subprocess.PIPE)
        rawf = proc.stdout
    reader = FastTarStream(rawf)
    pending = {}
    max_pending = 64
    n_parsed = 0

    def add_result(res):
        nonlocal n_parsed
        if res is None:
            return
        subj, run, e = res
        if run.startswith("rfMRI"):
            if subj not in rest:
                rest[subj] = np.zeros(n_edges, dtype=np.float64)
                rest_runs[subj] = 0
            rest[subj] += e
            rest_runs[subj] += 1
        else:
            if subj not in task:
                task[subj] = np.zeros(n_edges, dtype=np.float64)
                task_runs[subj] = 0
            task[subj] += e
            task_runs[subj] += 1
        n_parsed += 1

    with mp.get_context("fork").Pool(processes=max(1, args.workers)) as pool:
        while True:
            item = reader.next_member()
            if item is None:
                break
            name, data = item
            if not name:
                continue
            n_seen += 1
            mm = PAT.match(name)
            if not mm or int(mm.group(1)) != n:
                continue
            subj = mm.group(2)
            run = mm.group(4)
            fut = pool.apply_async(parse_member, ((n, subj, run, data),))
            pending[fut] = fut
            n_files += 1
            while len(pending) > max_pending:
                fut0 = next(iter(pending))
                pending.pop(fut0)
                add_result(fut0.get())
            if n_files % 1000 == 0:
                print(
                    f"scale {n}: files {n_files} seen {n_seen} parsed {n_parsed} "
                    f"subjects rest={len(rest)} task={len(task)} {time.time()-t0:.0f}s",
                    flush=True,
                )
        for fut in list(pending.values()):
            add_result(fut.get())
    try:
        rawf.close()
        if proc is not None:
            proc.wait(timeout=10)
    except Exception:
        if proc is not None:
            proc.kill()
    subs = sorted(set(rest) | set(task))
    print(
        f"scale {n}: files {n_files} seen {n_seen} parsed {n_parsed}, "
        f"{len(subs)} subjects, rest={len(rest)}, task={len(task)}, {time.time()-t0:.0f}s"
    )
    Xr = np.full((len(subs), n_edges), np.nan, dtype=np.float32)
    Xt = np.full((len(subs), n_edges), np.nan, dtype=np.float32)
    nr = np.zeros(len(subs), dtype=np.int32)
    nt = np.zeros(len(subs), dtype=np.int32)
    for i, s in enumerate(subs):
        if s in rest and rest_runs[s] > 0:
            Xr[i] = (rest[s] / rest_runs[s]).astype(np.float32)
            nr[i] = rest_runs[s]
        if s in task and task_runs[s] > 0:
            Xt[i] = (task[s] / task_runs[s]).astype(np.float32)
            nt[i] = task_runs[s]
    out = os.path.join(_CACHE, f"hcp_public_schaefer{n}.npz")
    np.savez_compressed(out, subjects=np.asarray(subs), X_rest=Xr, X_task=Xt, n_rest_runs=nr, n_task_runs=nt)
    print("saved", out, Xr.shape, "rest4", int((nr == 4).sum()), "task14", int((nt == 14).sum()), flush=True)


if __name__ == "__main__":
    main()
