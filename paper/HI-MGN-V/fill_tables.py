"""The rows of tab:main and tab:ablation from the typed B300 r16 / r17 briefs.

    python paper/HI-MGN-V/fill_tables.py typed.txt

typed.txt holds both TYPE THIS BACK blocks as typed (any order, extra lines ignored):
r16/brief.py's line 2 (starts with `e60`) and r17/brief.py's lines 2 (`np`) and 4 (`f`).
Prints the LaTeX rows, a plain-text copy, and what is still missing. Writes nothing.

What goes where (brief values are x100 and ordered outside 150-157 / inside 200-207; the
tables are inside | outside):
    R, W2joint  r17 line 4: fe (FE results alone), det, ens, ldgn, sar, hyb, glo, loc, np, post
    W2QoI       the equal-sample-size value '|a/b' (k = 128 against the other 128 FE results):
                r16 line 2 for e120 / g / l, r17 line 2 for np / det / sar / ldgn / ens;
                FE results alone = fq, posterior encoder = post (both 128 against 128)
The full-sample W2QoI (the first two numbers of an entry) is not used in the tables.
"""
import re
import sys

MAIN = [("FE results alone", "fe"), None,
        (r"HI-MGN \cite{lee2026himgn}", "det"),
        (r"LDGN \cite{lino2025distributions}", "ldgn"), (r"SAR \cite{lino2026sar}", "sar"), None,
        ("HI-MGN-V", "hyb")]
# tab:ablation (2026-12-07): HI-MGN-V in the results is the hybrid model; global / local, the regularizer and the
# learned prior are ablations. The KL row comes from the aarl run hybrid_kl10_s42, which no brief carries: it is
# printed as '--' and filled by hand. Whether the table uses these B300 three-seed means or the aarl seed-42 runs is
# still open (see the TODO in sec:ablation).
ABLATION = [("Reference (hybrid, MMD, learned prior)", "hyb"), None,
            ("Local latent variable only", "loc"), ("Global latent variable only", "glo"), None,
            ("Kullback--Leibler regularizer", "kl"), None,
            (r"Without the learned prior, $\bz\sim\N(0,I)$", "np"),
            ("Latent variable from the posterior encoder", "post")]
R16_NAMES = {"e120": "hyb", "g": "glo", "l": "loc"}


def nums(text):
    out = []
    for t in text.split("/"):
        try:
            out.append(float(t) / 100)
        except ValueError:
            out.append(None)   # '-' or 'nan'
    return out


def entry(token):
    """'a/b/c/d|e/f~g/h:n' -> {'main': [...], 'k': [...], 'spread': [...], 'seeds': n or 3}."""
    seeds = 3
    m = re.search(r":(\d+)$", token)
    if m:
        seeds, token = int(m.group(1)), token[:m.start()]
    token, _, spread = token.partition("~")
    main, _, k = token.partition("|")
    return {"main": nums(main), "k": nums(k) if k else [], "spread": nums(spread) if spread else [],
            "seeds": seeds}


def parse(text):
    """-> {'r16': {...}, 'q': {...}, 'f': {...}}: entries by typed name per line."""
    got = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        kind = {"e60": "r16", "np": "q", "f": "f"}.get(parts[0])
        if kind is None:
            continue
        if kind == "f":
            parts = parts[1:]
        if len(parts) % 2:
            raise SystemExit(f"odd number of tokens in the {kind} line: {line}")
        got[kind] = {parts[i]: entry(parts[i + 1]) for i in range(0, len(parts), 2)}
    return got


def cells(got):
    """name -> [R in, W2joint in, W2QoI in, R out, W2joint out, W2QoI out] (None = missing)."""
    r16, q, f = got.get("r16", {}), got.get("q", {}), got.get("f", {})
    qoi = {}   # name -> [out, in]
    for typed, name in R16_NAMES.items():
        qoi[name] = (r16.get(typed) or {}).get("k") or []
    for name in ("np", "det", "sar", "ldgn", "ens"):
        qoi[name] = (q.get(name) or {}).get("k") or []
    qoi["fe"] = (q.get("fq") or {}).get("main") or []
    qoi["post"] = (q.get("post") or {}).get("main") or []

    def at(v, i):
        return v[i] if len(v) > i else None

    out = {}
    for name in ("fe", "det", "ens", "ldgn", "sar", "hyb", "glo", "loc", "np", "post"):
        fv = (f.get(name) or {}).get("main") or []
        if name == "fe":   # 'fe a/b' = the field W2 floor; R is 1 by definition
            r_out, r_in, w_out, w_in = (1.0 if fv else None), (1.0 if fv else None), at(fv, 0), at(fv, 1)
        else:
            r_out, r_in, w_out, w_in = at(fv, 0), at(fv, 1), at(fv, 2), at(fv, 3)
        out[name] = [r_in, w_in, at(qoi[name], 1), r_out, w_out, at(qoi[name], 0)]
    out["kl"] = [None] * 6   # aarl hybrid_kl10_s42, not in a brief
    return out


def ranks(rows, names):
    """Per column: {name: 1 or 2} for the best and second best of `names` (R: nearest to 1)."""
    marks = [{} for _ in range(6)]
    for c in range(6):
        vals = [(abs(rows[n][c] - 1) if c % 3 == 0 else rows[n][c], n) for n in names if rows[n][c] is not None]
        vals.sort()
        for place, (v, n) in enumerate(vals[:2], 1):
            marks[c][n] = 1 if v == vals[0][0] else place   # a tie for the best: both bold
    return marks


def tex(v, mark):
    if v is None:
        return "--"
    s = f"{v:.2f}"
    return {1: rf"\underline{{\textbf{{{s}}}}}", 2: rf"\underline{{{s}}}"}.get(mark, s)


def table(layout, rows, ranked):
    marks = ranks(rows, ranked) if ranked else [{} for _ in range(6)]
    lines, plain = [], []
    for item in layout:
        if item is None:
            lines.append(r"\hline")
            continue
        label, name = item
        lines.append(f"{label} & " + " & ".join(tex(rows[name][c], marks[c].get(name)) for c in range(6)) + r" \\")
        plain.append(f"  {name:5s} " + "  ".join("  -- " if v is None else f"{v:5.2f}" for v in rows[name]))
    return lines, plain


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as fh:
        got = parse(fh.read())
    for kind, what in (("r16", "r16 line 2 (e60 ...)"), ("q", "r17 line 2 (np ...)"), ("f", "r17 line 4 (f ...)")):
        if kind not in got:
            print(f"MISSING LINE: {what}")
    rows = cells(got)
    head = "        R_in  W2j_in W2q_in  R_out W2j_out W2q_out"
    for title, layout, ranked in (("tab:main", MAIN, ["det", "ldgn", "sar", "hyb"]),   # 'ens' still parsed, not printed
                                  ("tab:ablation", ABLATION, None)):
        lines, plain = table(layout, rows, ranked)
        print(f"\n%% {title}")
        print("\n".join(lines))
        print(head)
        print("\n".join(plain))

    print("\nnotes")
    for kind, names in (("r16", R16_NAMES), ("q", None), ("f", None)):
        for typed, e in got.get(kind, {}).items():
            if e["seeds"] < 3:
                print(f"  {kind} {typed}: only {e['seeds']} seed(s)")
    hyb_f = (got.get("f", {}).get("hyb") or {}).get("spread") or []
    hyb_q = (got.get("r16", {}).get("e120") or {}).get("spread") or []
    if hyb_f:
        print("  HI-MGN-V seed max - min, R out / in / W2joint out / in:",
              " / ".join("-" if v is None else f"{v:.2f}" for v in hyb_f))
    if hyb_q:
        print("  HI-MGN-V seed max - min, W2QoI (k = 128) out / in:",
              " / ".join("-" if v is None else f"{v:.2f}" for v in hyb_q))
    for name, e in got.get("r16", {}).items():
        if name in R16_NAMES or not e["main"]:
            continue
        print(f"  r16 {name} (not in a table), full-sample W2QoI out / in:",
              " / ".join("-" if v is None else f"{v:.2f}" for v in e["main"][:2]))
    missing = [f"{n}[{c}]" for n, v in rows.items() if n != "kl" for c, x in enumerate(v) if x is None]
    print("  empty cells:", ", ".join(missing) if missing else "none")


if __name__ == "__main__":
    main()
