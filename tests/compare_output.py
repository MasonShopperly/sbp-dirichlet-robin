"""Compare a program's output with its recorded output, number by number.

    python3 tests/compare_output.py EXPECTED ACTUAL [--rtol 1e-6]

The two files must have the same words in the same order. Each number must agree within rtol (relative), or within
1e-12 absolute near zero. A diverged value (nan, inf, or magnitude above 1e10) matches any other diverged value: past
an overflow the digits depend on the platform, and "diverged" is the result. Exit 0 on a match; otherwise print each
mismatch and exit 1.
"""
import argparse
import math
import re
import sys

NUM = re.compile(r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf)$")


def diverged(x):
    return math.isnan(x) or math.isinf(x) or abs(x) > 1e10


def tokens(path):
    return [w.strip(",;:()[]") for w in open(path, encoding="utf-8").read().split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expected")
    ap.add_argument("actual")
    ap.add_argument("--rtol", type=float, default=1e-6)
    a = ap.parse_args()
    exp, act = tokens(a.expected), tokens(a.actual)
    bad, n = [], 0
    if len(exp) != len(act):
        bad.append(f"word count differs: {len(exp)} expected, {len(act)} actual")
    for i, (e, x) in enumerate(zip(exp, act)):
        if NUM.match(e) and NUM.match(x):
            n += 1
            fe, fx = float(e), float(x)
            if diverged(fe) or diverged(fx):
                ok = diverged(fe) and diverged(fx)
            else:
                ok = abs(fe - fx) <= max(a.rtol * abs(fe), 1e-12)
            if not ok:
                bad.append(f"word {i}: expected {e}, got {x}")
        elif e != x:
            bad.append(f"word {i}: expected {e!r}, got {x!r}")
    for b in bad[:40]:
        print("MISMATCH", b)
    print(f"{a.actual}: {n} numbers compared, {len(bad)} mismatches (rtol {a.rtol:g})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
