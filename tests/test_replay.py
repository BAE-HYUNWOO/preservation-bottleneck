import pandas as pd
from preservation_bottleneck.replay import ROOT, run

EXPECTED = {
    "benchmark_hdr.csv",
    "combined.csv",
    "combined_by_fold.csv",
    "core.csv",
    "core_by_fold.csv",
    "directional_oracle.csv",
    "expanded_oracle.csv",
    "external.csv",
    "external_by_fold.csv",
    "oracle_decomposition.csv",
}


def compare(ref, actual):
    a = pd.read_csv(ref)
    b = pd.read_csv(actual)

    assert list(a.columns) == list(b.columns), ref
    assert len(a) == len(b), ref
    assert len(a) > 0, ref

    key = [
        c for c in a
        if not pd.api.types.is_numeric_dtype(a[c])
    ]

    if key:
        a = a.sort_values(key).reset_index(drop=True)
        b = b.sort_values(key).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        a, b,
        check_dtype=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )


def main():
    out = run()
    actual = {p.name for p in out.glob("*.csv")}

    assert actual == EXPECTED, {
        "missing": sorted(EXPECTED - actual),
        "unexpected": sorted(actual - EXPECTED),
    }

    for name in sorted(EXPECTED):
        compare(ROOT / "results" / name, out / name)
        print("[PASS]", name)

    print("PASS: 10/10 final reference tables match.")


if __name__ == "__main__":
    main()
