"""Progress reports for the portal's % done and time left.

The portal sets MAKE3D_PROGRESS to a file for each job; tools write their overall fraction done
to it (nothing is written when the variable isn't set, e.g. on the command line). Ranges nest:
inside `with part(0.2, 0.6):` a report of 0.5 means 40% overall. A tool started by another tool
gets its slice through MAKE3D_PROGRESS_SPAN (see `child_env`).

Report fractions that track *time*, not just steps (weight long phases more), and count only
work that will really be done (cached results skipped), so the portal's estimate holds up.
"""
import contextlib, json, os, re, subprocess, time

PATH = os.environ.get("MAKE3D_PROGRESS")
try:
    _span = [float(x) for x in os.environ.get("MAKE3D_PROGRESS_SPAN", "0,1").split(",")][:2]
except ValueError:
    _span = [0.0, 1.0]
_last = {"f": -1.0, "t": 0.0, "w": 0.0, "msg": ""}


def report(frac, msg=None):
    """frac (0-1) of the current range is done; msg says what's happening (kept until changed)."""
    if not PATH:
        return
    f = _span[0] + (_span[1] - _span[0]) * min(max(float(frac), 0.0), 1.0)
    f = max(f, _last["f"])   # never backwards
    msg = _last["msg"] if msg is None else msg
    now = time.time()
    if f - _last["f"] < 0.002 and msg == _last["msg"] and now - _last["w"] < 30:
        return
    if f > _last["f"]:   # "t" is when progress last moved (a new message alone doesn't count)
        _last["t"] = now
    _last.update(f=f, w=now, msg=msg)
    try:
        tmp = PATH + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"f": round(f, 4), "t": round(_last["t"], 1), "msg": msg[:120]}, fh)
        os.replace(tmp, PATH)
    except OSError:
        pass


@contextlib.contextmanager
def part(a, b, msg=None):
    """Run a block as the a..b slice of the current range."""
    old = _span[:]
    lo, hi = old
    _span[:] = [lo + (hi - lo) * a, lo + (hi - lo) * b]
    report(0, msg)
    try:
        yield
    finally:
        _span[:] = old
    report(b)


def child_env(env=None):
    """Environment for a sub-tool, so its 0-100% fills the current range."""
    env = dict(os.environ if env is None else env)
    env["MAKE3D_PROGRESS_SPAN"] = f"{_span[0]:.5f},{_span[1]:.5f}"
    return env


STEP = re.compile(rb"\|\s*(\d+)/(\d+) - [\d.]+ ?(?:it/s|s/it)")


def run_sd(cmd, log, env=None, sampling=(0.04, 0.72), decoding=(0.72, 0.98)):
    """Run sd-cli with its output going to the open file `log`, reporting its progress bars
    (sd-cli prints '| 3/8 - 2.1s/it'). The first bar is sampling; later ones are the tiled
    decoder. Loading is the first 4%. Returns the exit code."""
    report(0.01, "loading models")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    buf, bar, prev = b"", 0, (0, 0)
    while True:
        chunk = p.stdout.read1(65536) if hasattr(p.stdout, "read1") else p.stdout.read(4096)
        if not chunk:
            break
        log.write(chunk.decode(errors="replace"))
        buf += chunk
        end = 0
        for m in STEP.finditer(buf):
            d, n = int(m.group(1)), int(m.group(2))
            end = m.end()
            if (d, n) == prev or not n:
                continue
            if prev[1] and (n != prev[1] or d < prev[0]):   # a new bar started
                bar += 1
            prev = (d, n)
            lo, hi = sampling if bar == 0 else decoding
            if bar > 1:   # more decoder bars: share what's left
                lo = decoding[0] + (decoding[1] - decoding[0]) * (1 - 0.5 ** (bar - 1))
            report(lo + (hi - lo) * d / n, (f"sampling {d}/{n}" if bar == 0 else f"decoding {d}/{n}"))
        buf = buf[end:][-1024:] if end else buf[-1024:]
        if b"sampling completed" in buf and bar == 0 and prev[0] == prev[1] and prev[1]:
            report(sampling[1], "decoding")
    return p.wait()
