"""No music required. Exercise all public 8F jobs in isolated directories."""

import sys, tempfile, subprocess, json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline(device="cpu"):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        rng = np.random.default_rng(328)
        for i in range(3):
            p = work / "music" / str(i)
            p.mkdir(parents=True)
            sf.write(p / "bg.wav", rng.normal(0, 0.02, (44100 * 17, 2)), 44100)

        def run(job, *args):
            cmd = [
                sys.executable,
                str(ROOT / "train/train_v2.py"),
                job,
                "--index",
                "tracks.csv",
                *args,
            ]
            if job != "index":
                cmd.extend(["--device", device, "--workers", "2"])
            subprocess.run(cmd, cwd=work, check=True)

        run("index", "--music-root", "music", "--groups", "1")
        opts = ["--epochs", "1", "--samples", "3", "--batch", "2", "--seeds", "42"]
        run("train", "--out", "scratch", *opts)
        run("train", "--out", "scratch", *opts, "--resume")
        path = "weights/v2_wideband_s42.pt"
        run(
            "train", "--out", "adapt", *opts, "--init", str(ROOT / path), "--heads-only"
        )

        def state(p):
            return torch.load(p, weights_only=True, map_location="cpu")["model"]

        original = state(ROOT / path)
        adapted = state(work / "adapt" / Path(path).name)
        assert all(
            torch.equal(original[k], adapted[k])
            for k in original
            if k.startswith("u_bg.")
        )
        assert any(
            not torch.equal(original[k], adapted[k])
            for k in original
            if k.startswith("key_head.")
        )
        run(
            "eval",
            "--out",
            "test",
            "--weights",
            "scratch/" + Path(path).name,
            "adapt/" + Path(path).name,
        )
        metrics = json.loads((work / "test/metrics.json").read_text())
        assert [r["offset"] for r in metrics] == [0, 2.5]
        assert all(np.isfinite(list(row.values())).all() for row in metrics)
        assert len((work / "test/trials_0.csv").read_text().splitlines()) == 17
        print("PASS index, scratch, resume, transfer, held-out evaluation")


if __name__ == "__main__":
    test_pipeline(*sys.argv[1:])
