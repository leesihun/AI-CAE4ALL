"""Copy a directory to the server with several ssh connections (one connection reaches only about 1.7 MB/s).

  python joint_upload.py <local dir> <remote dir> [--workers 8]

Each file is cut into 32 MiB blocks that are written in place with dd; a finished file is compared by md5.
Before each block the free space of /data is checked: the copy stops when less than 70 GB would stay free.
Blocks that are already there (same md5) are skipped, so an interrupted copy can be started again.
The mark _COMPLETE is written last, when every other file is equal: a half copied dataset never looks finished.
From Git Bash set MSYS_NO_PATHCONV=1: otherwise /data/... arrives here as C:/Program Files/Git/data/... (refused below).
"""
import argparse
import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "root@100.91.92.59"
BLOCK = 32 << 20
FLOOR = 70 * 10**9                                                             # free bytes that must stay on /data


def ssh(cmd, data=None):
    for k in range(5):
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", HOST, cmd], input=data,
                           capture_output=True)
        if r.returncode == 0:
            return r.stdout.decode()
        if r.returncode == 75:
            raise RuntimeError(f"stopped: /data has less than {FLOOR / 1e9:.0f} GB free; start the same command again later")
        time.sleep(5 * (k + 1))
    raise RuntimeError(r.stderr.decode()[-500:])


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if not a.dst.startswith("/data/"):
        raise SystemExit(f"remote directory must start with /data/, got {a.dst!r}")
    files = sorted(p for p in a.src.rglob("*") if p.is_file() and p.name != "_COMPLETE")
    mark = a.src / "_COMPLETE"
    rel = [p.relative_to(a.src).as_posix() for p in files]
    dirs = sorted({str(Path(r).parent.as_posix()) for r in rel})
    ssh("mkdir -p " + " ".join(f"'{a.dst}/{d}'" for d in dirs))
    have = {}
    for line in ssh(f"cd '{a.dst}' && find . -type f -printf '%s %P\\n'").splitlines():
        s, n = line.split(" ", 1)
        have[n] = int(s)
    sums = dict(zip(rel, map(md5, files)))

    def remote(names):
        out = ssh(f"cd '{a.dst}' && md5sum " + " ".join(f"'{n}'" for n in names)) if names else ""
        return {l[34:].strip(): l[:32] for l in out.splitlines()}

    same = remote([n for n, p in zip(rel, files) if have.get(n) == p.stat().st_size])
    todo = [(n, p) for n, p in zip(rel, files) if same.get(n) != sums[n]]
    jobs = []
    for n, p in todo:
        size = p.stat().st_size
        there = []
        if have.get(n) == size and size > BLOCK:                                # an interrupted copy: which blocks are complete?
            there = ssh(f"cd '{a.dst}' && python3 -c \"import hashlib,sys\nf=open(sys.argv[1],'rb')\n"
                        f"while True:\n b=f.read({BLOCK})\n if not b: break\n print(hashlib.md5(b).hexdigest())\" '{n}'").split()
        else:
            ssh(f"truncate -s 0 '{a.dst}/{n}' && truncate -s {size} '{a.dst}/{n}'")
        with open(p, "rb") as f:
            for i, o in enumerate(range(0, size, BLOCK)):
                if i >= len(there) or hashlib.md5(f.read(BLOCK)).hexdigest() != there[i]:
                    jobs.append((n, p, o))
    if todo and mark.exists():
        ssh(f"rm -f '{a.dst}/_COMPLETE'")
    total = sum(min(BLOCK, p.stat().st_size - o) for _, p, o in jobs)
    print(f"{len(files)} files, {len(todo)} to copy, {total / 1e9:.2f} GB in {len(jobs)} blocks", flush=True)
    t0, done = time.time(), 0

    def send(j):
        n, p, o = j
        with open(p, "rb") as f:
            f.seek(o)
            b = f.read(BLOCK)
        ssh(f"[ $(df --output=avail -B1 /data | tail -1) -gt {FLOOR + BLOCK} ] || exit 75; dd of='{a.dst}/{n}' bs=1M seek={o >> 20} conv=notrunc iflag=fullblock status=none", b)
        return len(b)

    with ThreadPoolExecutor(a.workers) as ex:
        last = t0
        for k in ex.map(send, jobs):
            done += k
            if time.time() - last > 30:
                last = time.time()
                r = done / (last - t0)
                print(f"  {done / 1e9:.2f}/{total / 1e9:.2f} GB, {r / 1e6:.1f} MB/s, {(total - done) / r / 60:.0f} min left", flush=True)
    bad = [n for n, s in remote([n for n, _ in todo]).items() if s != sums[n]]
    if not bad and mark.exists():
        ssh(f"cat > '{a.dst}/_COMPLETE'", mark.read_bytes())
    print(f"{'FAILED ' + str(bad) if bad else 'all files equal'}, {time.time() - t0:.0f} s", flush=True)
    raise SystemExit(bool(bad))


main()
