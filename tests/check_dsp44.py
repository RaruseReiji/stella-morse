"""Check the OST DSP experiment after running --benchmark."""

import sys
from pathlib import Path
import pandas as pd


def check(folder):
    trials = pd.read_csv(folder / "dsp_trials.csv", keep_default_na=False)
    assert len(trials) == 256 and len(pd.read_csv(folder / "dsp_neg.csv")) == 32
    assert len(pd.read_csv(folder / "dsp_cells.csv")) == 3 * (234 + 462 + 218)
    assert len(pd.read_csv(folder / "dsp_ost.csv")) == 9
    assert trials.groupby(["win", "trial"]).ref.nunique().eq(1).all()
    assert not trials.duplicated(["win", "trial", "wave", "snr"]).any()
    expected = {
        ("weak_odd", -9): [576, 324, 288, 327],
        ("weak_odd", -3): [576, 133, 95, 164],
        ("pure_sine", -9): [576, 324, 324, 324],
        ("pure_sine", -3): [576, 133, 133, 133],
    }
    totals = trials.groupby(["wave", "snr"])[
        ["n", "low_ed", "full_ed", "shift_ed"]
    ].sum()
    print(totals)
    for key, values in expected.items():
        assert list(totals.loc[key]) == values, key
    print("PASS reference edition and nominal DSP control totals")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
