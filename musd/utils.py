# Copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Small helpers used by the training loop.

* ``EasyDict``: a dict with attribute access.
* ``Logger``: tee stdout/stderr into a log file.
* ``format_time``: seconds -> "1h 02m 03s".
* ``dist_*``: thin wrappers around ``torch.distributed``.
* ``report`` / ``report0`` / ``collect``: per-tick statistics (count, mean, std), summed over ranks.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Dict, Optional

import torch


class EasyDict(dict):
    """``d.key`` is ``d["key"]``."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        del self[name]


class Logger:
    """Write everything printed to stdout/stderr to ``file_name`` as well."""

    def __init__(self, file_name: Optional[str] = None, file_mode: str = "a", should_flush: bool = True):
        self.file = open(file_name, file_mode, encoding="utf-8") if file_name else None
        self.should_flush = should_flush
        self.stdout = sys.stdout
        self.stderr = sys.stderr
        sys.stdout = self
        sys.stderr = self

    def write(self, text):
        if isinstance(text, bytes):
            text = text.decode()
        if not text:
            return
        if self.file is not None:
            self.file.write(text)
        self.stdout.write(text)
        if self.should_flush:
            self.flush()

    def flush(self):
        if self.file is not None:
            self.file.flush()
        self.stdout.flush()

    def close(self):
        self.flush()
        if sys.stdout is self:
            sys.stdout = self.stdout
        if sys.stderr is self:
            sys.stderr = self.stderr
        if self.file is not None:
            self.file.close()
            self.file = None


def format_time(seconds: float) -> str:
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    if s < 86400:
        return f"{s // 3600}h {(s // 60) % 60:02d}m {s % 60:02d}s"
    return f"{s // 86400}d {(s // 3600) % 24:02d}h {(s // 60) % 60:02d}m"


# ----------------------------------------------------------------------------
# torch.distributed


def dist_init():
    """Initialise the process group from the torchrun environment (a single process works too)."""

    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    backend = "gloo" if os.name == "nt" else "nccl"
    torch.distributed.init_process_group(backend=backend, init_method="env://")
    torch.cuda.set_device(get_local_rank())


def get_rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def get_world_size() -> int:
    return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def print0(*args, **kwargs):
    if get_rank() == 0:
        print(*args, **kwargs)


# ----------------------------------------------------------------------------
# Statistics. Values are accumulated on the CPU as (count, sum, sum of squares) and
# summed over ranks once per tick, so every name reported on any rank is logged.

_moments: Dict[str, torch.Tensor] = {}


def report(name: str, value) -> None:
    """Add ``value`` (a number, a tensor, or a list of numbers; may be empty) to statistic ``name``."""

    if name not in _moments:
        _moments[name] = torch.zeros(3, dtype=torch.float64)
    v = torch.as_tensor(value).detach().flatten().to(device="cpu", dtype=torch.float64)
    if v.numel():
        _moments[name] += torch.stack([torch.tensor(float(v.numel()), dtype=torch.float64), v.sum(), v.square().sum()])


def report0(name: str, value):
    """Like ``report``, but only rank 0 contributes. Returns ``value``."""

    report(name, value if get_rank() == 0 else [])
    return value


def collect(device: Optional[torch.device] = None) -> Dict[str, dict]:
    """Sum the statistics over ranks, return ``{name: {num, mean, std}}`` and reset them."""

    names = sorted(_moments)
    if get_world_size() > 1:
        gathered = [None] * get_world_size()
        torch.distributed.all_gather_object(gathered, names)
        names = sorted(set().union(*gathered))
    stacked = torch.stack([_moments.get(n, torch.zeros(3, dtype=torch.float64)) for n in names]) \
        if names else torch.zeros(0, 3, dtype=torch.float64)
    if get_world_size() > 1 and names:
        stacked = stacked.to(device)
        torch.distributed.all_reduce(stacked)
        stacked = stacked.cpu()
    out = {}
    for name, (n, s, ss) in zip(names, stacked.tolist()):
        mean = s / n if n > 0 else float("nan")
        var = max(ss / n - mean * mean, 0.0) if n > 0 else float("nan")
        out[name] = dict(num=n, mean=mean, std=math.sqrt(var) if n > 0 else float("nan"))
    _moments.clear()
    return out
