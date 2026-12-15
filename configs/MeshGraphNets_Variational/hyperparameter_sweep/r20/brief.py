"""r20 result: train mse of every evaluation-AE arm (arms.txt), at any time.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r20/brief.py

The r19 Shell AE sits at ~0.60 (it reconstructs only the shape-mean field); below ~0.55 an arm has
left that plateau. Residual arms report the same units (full-field sd), so the numbers compare.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "output", "metric_ae", "r20")


def arms():
    for line in open(os.path.join(HERE, "arms.txt")):
        line = line.split("%")[0].split()
        if line:
            yield line


def main():
    print("An AE reproduces the seed-to-seed spread once its mse is well below the seed-to-seed variance\n"
          "(= mse of the shape-mean field). Target ~10 % of it: shell <= 0.06 (of 0.60), wing <= 0.0014 (of 0.014),\n"
          "eflow <= 0.011 (of 0.11).")
    print("arm  data  latent batch lr    states layers seed resid | epoch   mse   min    hours")
    for a, ds, lat, bat, lr, st, _ck, lay, seed, res in arms():
        head = (f"{a:<4} {ds:<5} {lat:>6} {bat:>5} {lr:<5} {'all' if st == '0' else st:>6} {lay:>6} {seed:>4} "
                f"{'yes' if res == '1' else 'no':>5} |")
        try:
            out = open(os.path.join(OUT, a, "stdout.log")).read()
        except OSError:
            out = None
        try:
            log = open(os.path.join(OUT, a, f"{ds}_train.log")).read()
        except OSError:
            log = ""
        ep = re.findall(r"epoch (\d+)/\S+ train mse ([\d.e-]+) .*\[(\d+)s\]", log)
        if not ep:   # what it is doing before its first epoch line
            if out is None:
                print(f"{head} not started")
            elif "Traceback" in out:
                err = [l for l in out.splitlines() if "Error" in l][-1:]
                print(f"{head} FAILED {err[0].strip()[:70] if err else '(see stdout.log)'}")
            elif "steps per epoch" in out:
                spe = re.search(r"~(\d+) steps per epoch", out)
                print(f"{head} training, first epoch not done yet ({spe.group(1) if spe else '?'} steps per epoch)")
            else:
                rd = re.findall(r"read (\d+/\d+) geometries \[(\d+)s\]", out)
                print(f"{head} loading data" + (f" (read {rd[-1][0]} geometries, {rd[-1][1]}s)" if rd else ""))
            continue
        mse = [float(m) for _, m, _ in ep]
        done = " done" if "final:" in log else ""
        if not done and out and "Traceback" in out:
            done = " FAILED (see stdout.log)"
        print(f"{head} {ep[-1][0]:>5} {mse[-1]:.3f} {min(mse):.3f} {int(ep[-1][2]) / 3600:5.1f}{done}")


if __name__ == "__main__":
    main()
