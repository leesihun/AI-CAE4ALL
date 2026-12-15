"""r20 result: train mse of every Shell evaluation-AE arm (arms.txt), at any time.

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
    print("arm  latent batch lr    seeds layers seed resid | epoch   mse   min    hours")
    for a, lat, bat, lr, st, _ck, lay, seed, res in arms():
        head = f"{a:<4} {lat:>6} {bat:>5} {lr:<5} {st:>5} {lay:>6} {seed:>4} {'yes' if res == '1' else 'no':>5} |"
        try:
            log = open(os.path.join(OUT, a, "shell_train.log")).read()
        except OSError:
            err = ""
            try:
                err = [l for l in open(os.path.join(OUT, a, "stdout.log")) if "Error" in l][-1:]
            except OSError:
                pass
            print(f"{head} {'FAILED ' + err[0].strip()[:60] if err else 'not started'}")
            continue
        ep = re.findall(r"epoch (\d+)/\S+ train mse ([\d.e-]+) .*\[(\d+)s\]", log)
        if not ep:
            print(f"{head} no epoch yet")
            continue
        mse = [float(m) for _, m, _ in ep]
        done = " done" if "final:" in log else ""
        try:
            if not done and "Traceback" in open(os.path.join(OUT, a, "stdout.log")).read():
                done = " FAILED (see stdout.log)"
        except OSError:
            pass
        print(f"{head} {ep[-1][0]:>5} {mse[-1]:.3f} {min(mse):.3f} {int(ep[-1][2]) / 3600:5.1f}{done}")


if __name__ == "__main__":
    main()
