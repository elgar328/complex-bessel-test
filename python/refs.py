"""Reference-point test: complex-bessel against fixed mpmath values.

Pass/fail checks of individual points where an earlier complex-bessel was
measurably wrong, against mpmath references (40 digits) kept here. The crate
itself checks these fixes by rules (identities, coefficients, sequence vs
single); the values to so many digits live here. Not part of `all`.

Regions:
  axis_zeros   Components of Y(-x) and H2(-x) beyond the order that are Y_m
               alone, next to their zeros (recomputed from J_m and Y_m in
               complex-bessel). Single values (Y also scaled) and the same
               element of a `_seq_into` sequence of 45 that crosses nu = 0
               where the orders allow it exactly. Errors are in units of
               eps * (|alpha| + |beta|) * |H_m(x)|, the error to expect of a
               normwise accurate value: Amos's are 31 to 1746 units here
               (f32 up to 13809), complex-bessel's at most ~7.
  cospi        Y of negative order next to a half-integer: the small
               cos(nu pi) multiplies the large Y_nu (old errors 4.2e-8 and
               4.8e-5).
  ik_ratio     An (I, K) component at |small|/|large| = 5e-3 on the imaginary
               axis: Amos's Im H2 is off by 5.2e-14, the recomputed one by
               < 1e-15.

Uses the `edge` binary (`./run build-rust`).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUST_EDGE = ROOT / "target" / "release" / "edge"

DTYPE = {"f64": np.float64, "f32": np.float32}
EPS = {"f64": 2.0**-52, "f32": 2.0**-23}

# (prec, function, nu, x, component (0 re, 1 im), mpmath value,
#  (|alpha| + |beta|) * |H_m(x)|); z = -x. Function "Y" or "H2".
AXIS_ZEROS = [
    (
        "f64",
        "Y",
        0.5404395744314369,
        14.199204647196062,
        0,
        1.7790766124893162e-07,
        0.02683,
    ),
    (
        "f64",
        "Y",
        5.4579621742598405,
        17.955980580074737,
        0,
        6.434329040379513e-07,
        0.02539,
    ),
    (
        "f64",
        "Y",
        8.553187617888364,
        14.839639619602085,
        0,
        6.376630874085129e-06,
        0.03803,
    ),
    (
        "f64",
        "Y",
        10.466204201871951,
        20.809512383347556,
        0,
        -0.0003560905884186947,
        0.01992,
    ),
    (
        "f64",
        "Y",
        12.541375369126225,
        19.383109940166836,
        0,
        -0.0010992113067365456,
        0.02685,
    ),
    (
        "f64",
        "Y",
        15.457226611852212,
        17.934577879174395,
        0,
        -0.0009456667810636375,
        0.03461,
    ),
    (
        "f64",
        "Y",
        -1.0000000505613758,
        18.058798586324336,
        0,
        -0.002889004423008248,
        0.1879,
    ),
    ("f64", "Y", -9.0, 15.361301343580108, 0, -7.680400842858634e-13, 0.2257),
    ("f64", "Y", -1e-08, 13.361097489864841, 0, 6.9195873309076905e-09, 0.2182),
    ("f64", "Y", -14.0, 84.44679697015918, 0, -1.9655202108533837e-08, 0.08743),
    ("f64", "Y", -16.0002, 100.03440128478886, 0, -5.04102359239503e-05, 0.08034),
    ("f64", "Y", 16.5001, 100.74840631508634, 1, -1.572667517633897e-11, 0.08008),
    ("f64", "Y", 16.50001, 100.74885123627298, 1, 3.4050198315155154e-12, 0.08004),
    ("f64", "H2", 2.0, 13.209986713986947, 1, 8.25474504044067e-10, 0.2207),
    ("f64", "H2", 14.0, 84.44679697015918, 1, 1.9655202108533837e-08, 0.08743),
    ("f64", "H2", 17.0, 56.32193676896589, 1, 1.067480680320756e-12, 0.1089),
    ("f64", "H2", 5.5, 7.293692200815263, 0, 2.0120730332658653e-11, 0.3557),
    ("f64", "H2", 14.5, 85.15744139214142, 0, 3.7729005022425324e-05, 0.0871),
    ("f64", "H2", -5.5, 21.283248938558053, 1, 1.5177917276336462e-11, 0.1759),
    ("f64", "H2", -17.5, 60.27562453458215, 1, -1.0842178117582853e-11, 0.1051),
    ("f64", "H2", 0.0001, 13.360940502860311, 1, 0.0001371041719352024, 0.2183),
    ("f64", "H2", -16.5001, 100.74840631508634, 1, 2.0689729735150853e-11, 0.08008),
    ("f64", "H2", 16.5001, 100.74840631508634, 0, -2.5143155227226787e-05, 0.08011),
    (
        "f32",
        "Y",
        0.42830756306648254,
        7.750723838806152,
        0,
        0.0003261815181377399,
        0.06399,
    ),
    (
        "f32",
        "Y",
        3.5858168601989746,
        8.841499328613281,
        0,
        3.636876710628325e-05,
        0.0746,
    ),
    (
        "f32",
        "Y",
        11.286245346069336,
        38.86476516723633,
        0,
        0.0005308631669817854,
        0.0814,
    ),
    (
        "f32",
        "Y",
        12.348158836364746,
        40.268272399902344,
        0,
        8.929377383150825e-08,
        0.05917,
    ),
    (
        "f32",
        "Y",
        17.424158096313477,
        53.573184967041016,
        0,
        6.935261359731625e-07,
        0.02646,
    ),
    (
        "f32",
        "Y",
        -13.999799728393555,
        39.09739303588867,
        0,
        0.00014275489424510885,
        0.1321,
    ),
    ("f32", "Y", -17.0, 49.711029052734375, 0, 0.0025988763574300126, 0.1167),
    (
        "f32",
        "Y",
        14.500100135803223,
        39.73927688598633,
        1,
        -1.494391009619099e-06,
        0.1312,
    ),
    ("f32", "H2", 17.0, 49.711029052734375, 1, 0.0025988763574300126, 0.1167),
    ("f32", "H2", 12.0, 39.807090759277344, 1, -5.3511832603744025e-06, 0.1295),
    ("f32", "H2", 16.5, 45.684940338134766, 0, -3.289102085362203e-06, 0.1222),
    (
        "f32",
        "H2",
        -16.500099182128906,
        38.856502532958984,
        1,
        4.2589171368920826e-05,
        0.1346,
    ),
]
AXIS_UNITS = 16.0
SEQ_LEN = 45

# (nu, z, mpmath Y_nu(z))
COSPI = [
    (-1.500000001, 1e-5 + 0j, -0.07926656189549441 + 0j),
    (-20.499999999999, -3.0 + 0.5j, 22.825467418360233 - 109.6379263279235j),
]
COSPI_TOL = 5e-14

# (nu, z, mpmath Im H2_nu(z))
IK_RATIO = [(9.99999999, 8.1999999918j, -0.015700603715088221)]
IK_TOL = 1e-14


def fmt(x):
    return repr(float(x))


def seq_start(prec, nu):
    """(nu0, j): the sequence from nu0 = nu - j whose element j has order
    exactly nu, with the largest j <= 20, so that the sequence crosses nu = 0
    where it can (for nu < 0 it does even with j = 0). The order of a
    negative element is computed as |nu0| - j."""
    t = DTYPE[prec]
    tnu = t(nu)
    for j in range(20, -1, -1):
        jt = t(j)
        nu0 = tnu - jt
        ok = abs(nu0) - jt == abs(tnu) if nu < 0 else nu0 + jt == tnu
        if ok:
            return nu0, j
    raise ValueError(f"no exact start for nu={nu}")


def run(lines):
    proc = subprocess.run(
        [str(RUST_EDGE)],
        input="".join(lines),
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout.splitlines()
    if len(out) != len(lines):
        sys.exit(f"edge: {len(out)} output lines for {len(lines)} inputs")
    return out


def values(line, prec):
    """-> (code, single_flag, [complex values]); code 0/3 is a value. f32
    output is the shortest decimal that rounds to the value, not the value
    itself, so it is rounded back to f32."""
    f = line.split()
    nums = [float(DTYPE[prec](x)) for x in f[3:]]
    return (
        int(f[0]),
        int(f[2]),
        [complex(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)],
    )


def main():
    if not RUST_EDGE.exists():
        sys.exit("edge binary missing: run `./run build-rust` first")

    # (region, label, input line, check(values) -> (ok, measure))
    checks = []
    for prec, fn, nu, x, k, want, scale in AXIS_ZEROS:
        unit = EPS[prec] * scale
        label = f"{prec} {fn} nu={nu} x=-{x} {'re' if k == 0 else 'im'}"
        nu0, j = seq_start(prec, nu)

        def axis_check(vals, idx, want=want, unit=unit, k=k):
            v = vals[idx]
            units = abs((v.real if k == 0 else v.imag) - want) / unit
            return units < AXIS_UNITS, units

        kodes = (1, 2) if fn == "Y" else (1,)
        for kode in kodes:
            line = f"{prec} {fn} {kode} 1 {fmt(nu)} {fmt(-x)} 0.0\n"
            checks.append(
                (
                    "axis_zeros",
                    f"{label} kode={kode}",
                    line,
                    lambda v, c=axis_check: c(v, 0),
                )
            )
        line = f"{prec} {fn} 1 {SEQ_LEN} {fmt(nu0)} {fmt(-x)} 0.0 into\n"
        checks.append(
            (
                "axis_zeros",
                f"{label} seq[{j}]",
                line,
                lambda v, c=axis_check, j=j: c(v, j),
            )
        )

    for nu, z, want in COSPI:

        def cospi_check(vals, want=want):
            err = abs(vals[0] - want) / abs(want)
            return err < COSPI_TOL, err

        line = f"f64 Y 1 1 {fmt(nu)} {fmt(z.real)} {fmt(z.imag)}\n"
        checks.append(("cospi", f"Y nu={nu} z={z}", line, cospi_check))

    for nu, z, want in IK_RATIO:

        def ik_check(vals, want=want):
            err = abs((vals[0].imag - want) / want)
            return err < IK_TOL, err

        line = f"f64 H2 1 1 {fmt(nu)} {fmt(z.real)} {fmt(z.imag)}\n"
        checks.append(("ik_ratio", f"H2 nu={nu} z={z} im", line, ik_check))

    out = run([c[2] for c in checks])
    failures = []
    worst = {}
    for (region, label, line, check), res in zip(checks, out):
        code, single, vals = values(res, line.split()[0])
        if code not in (0, 3) or single:
            failures.append(f"{region}: {label}: code {code}, single differs {single}")
            continue
        ok, measure = check(vals)
        cur = worst.get(region, 0.0)
        if not np.isnan(cur) and not measure <= cur:  # a NaN stays the worst
            worst[region] = measure
        if not ok:
            failures.append(f"{region}: {label}: {measure:.3g}")

    units = {"axis_zeros": "units", "cospi": "rel", "ik_ratio": "rel"}
    for region in ("axis_zeros", "cospi", "ik_ratio"):
        n = sum(1 for c in checks if c[0] == region)
        print(
            f"{region:10s} {n:3d} checks, worst {worst.get(region, 0.0):.3g} {units[region]}"
        )
    for f in failures:
        print(f"  FAIL {f}")
    print(
        f"\n{'FAIL' if failures else 'PASS'}: {len(failures)} failing of {len(checks)} checks"
    )
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
