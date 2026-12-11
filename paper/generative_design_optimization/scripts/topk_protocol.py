"""Top-k FEA verification protocol on the 26 verified designs.

Candidates = verified designs with predicted max|u_z| <= limit * (1 + margin), ranked by predicted mass.
For k = 1..K the result is the lightest FEA-feasible design among the first k. The margin is a bias
correction measured on existing held-out data only (label mesh +2.7%, MC mesh +5.7%).
Pool caveat: only the 26 verified designs are ranked (unverified surrogate-feasible designs are skipped).
"""
import pandas as pd

LIMIT, BASE = 0.25, 1.525043
d = pd.read_csv('data/verification_table.csv').sort_values('mass_pred')
rows = []
for name, m in [('none', 0.0), ('label-mesh bias 2.7%', 0.027), ('MC-mesh bias 5.7%', 0.057)]:
    c = d[d.uz_pred <= LIMIT * (1 + m)].reset_index(drop=True)
    for k in range(1, 7):
        ok = c.iloc[:k][c.iloc[:k].uz_fea <= LIMIT]
        best = ok.iloc[0] if len(ok) else None
        rows.append(dict(margin=name, k=k, tried=','.join(c.id[:k]),
                         best=None if best is None else best.id,
                         mass=None if best is None else round(best.mass_pred, 3),
                         saving_pct=None if best is None else round((1 - best.mass_pred / BASE) * 100, 1)))
t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv('data/topk_protocol.csv', index=False)
