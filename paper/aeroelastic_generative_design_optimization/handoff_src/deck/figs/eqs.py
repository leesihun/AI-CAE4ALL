"""Equation PNGs (matplotlib mathtext) for the deck.  python -I eqs.py <out_dir>"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
INK = "#1A2230"
EQ = {
    "eq_stress": r"$\boldsymbol{\sigma}_e=\mathbf{D}\,\mathbf{B}_e\,\mathbf{u}_n,\qquad n\in\{2.5,\,-1\}$",
    "eq_stress_g": r"$g_\sigma=\mathrm{KS}\!\left(\sigma_{vM}/\sigma_{\mathrm{allow}}\right)-1\leq 0,"
                   r"\qquad g_b=\mathrm{KS}\!\left(\sigma/\sigma_{cr}(t,h_s,t_s)\right)-1\leq 0$",
    "eq_flutter": r"$\left[\left(V/b_r\right)^2 p^2\,\mathbf{I}+\boldsymbol{\Omega}^2-\frac{1}{2}\rho V^2\,\mathbf{Q}_{hh}(k)\right]\mathbf{q}=\mathbf{0},"
                  r"\qquad \mathbf{Q}_{hh}=\boldsymbol{\Phi}^{T}\mathbf{G}^{T}\mathbf{Q}_{aa}(k)\,\mathbf{G}\,\boldsymbol{\Phi}$",
    "eq_flutter_g": r"$g_F=\max_{V\leq 1.15V_D}\ g(V)\leq 0,\qquad g_D=1-q_D/q_{1.15V_D}\leq 0,"
                    r"\quad \det\!\left(\boldsymbol{\Omega}^2-q_D\,\mathbf{Q}_{hh}(0)\right)=0$",
    "eq_gust": r"$w_g(t)=\frac{U_{ds}}{2}\left(1-\cos\frac{\pi V t}{H}\right),\quad H\in[9,107]\,\mathrm{m}$",
    "eq_gust_s": r"$\boldsymbol{\sigma}(t)=\boldsymbol{\sigma}_{1g}+\sum_i \eta_i(t)\,\mathbf{D}\mathbf{B}\boldsymbol{\Phi}_i$",
    "eq_mass": r"$m=\sum_e \rho\left(t_e+h_{s,e}\,t_{s,e}/b\right)A_e,\qquad b=0.15\ \mathrm{m}$",
    "eq_loss": r"$\mathcal{L}=\|\hat{\mathbf{u}}-\mathbf{u}\|^2+\lambda_\varepsilon\|\mathbf{B}(\hat{\mathbf{u}}-\mathbf{u})\|^2"
               r"+\lambda_f\sum_i\left(\frac{\hat f_i-f_i}{f_i}\right)^2+\lambda_\Phi\sum_i\left(1-\mathrm{MAC}(\hat{\boldsymbol{\Phi}}_i,\boldsymbol{\Phi}_i)\right)$",
    "eq_opt": r"$\min_{\mathbf{x}}\ m(\mathbf{x})\quad \mathrm{s.t.}\quad g_F,\ g_D,\ g_\sigma,\ g_b,\ g_G\ \leq 0$",
}
for k, s in EQ.items():
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, s, fontsize=22, color=INK)
    fig.savefig(OUT / f"{k}.png", dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig); print(k)
