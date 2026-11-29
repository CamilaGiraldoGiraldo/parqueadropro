"""
Simulación del sistema de pago de parqueaderos - Supercentro
Tres cajeros independientes por salida, modelados como colas de un servidor (M/M/1 por tipo de usuario).
Ejecutar:  python simulacion_parqueadero.py
Genera: figuras/*.png, resultados/*.csv y resultados/resultados.json
"""
import numpy as np, heapq, json, math, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SEED = 2026
rng = np.random.default_rng(SEED)
BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figuras"); RES = os.path.join(BASE, "resultados")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

# ----------------------------- Parámetros del enunciado -----------------------------
TIPOS   = ["Rápido", "Normal", "Lento", "Muy lento"]
P       = np.array([0.25, 0.20, 0.30, 0.25])   # supuesto: el 55% restante se reparte 30% lento / 25% muy lento
S_MEAN  = np.array([1., 3., 4., 6.])            # media del servicio (min)
A_MEAN  = np.array([3., 3., 5., 7.])            # media entre llegadas (min)
N_CAJ   = 3
JORNADA = 720.0                                 # 12 horas en minutos
Z95     = 1.96

# ----------------------------- Teoría de referencia ---------------------------------
ES, EA = (P*S_MEAN).sum(), (P*A_MEAN).sum()
ES2, EA2 = (P*2*S_MEAN**2).sum(), (P*2*A_MEAN**2).sum()
lam = 1/EA; rho = lam*ES
cs2 = (ES2-ES**2)/ES**2; ca2 = (EA2-EA**2)/EA**2
Wq_PK  = lam*ES2/(2*(1-rho))                      # Pollaczek-Khinchine (llegadas Poisson)
Wq_KGM = rho/(1-rho)*(ca2+cs2)/2*ES               # aproximación de Kingman (GI/G/1)
TEO = dict(ES=ES, EA=EA, lam=lam, rho=rho, ca2=ca2, cs2=cs2, Wq_PK=Wq_PK, W_PK=Wq_PK+ES,
           Wq_Kingman=Wq_KGM, W_Kingman=Wq_KGM+ES)

# ----------------------------- Generadores y colas ----------------------------------
def gen(R, N, a_scale=1.0, poisson=False, p=P, s_mean=S_MEAN, a_mean=A_MEAN):
    t = rng.choice(len(p), size=(R, N), p=p)
    if poisson:  A = rng.exponential((p*a_mean).sum()*a_scale, size=(R, N))
    else:        A = rng.exponential(a_mean[t]*a_scale)
    S = rng.exponential(s_mean[t])
    return t, A, S

def lindley(A, S):
    """Cola de un servidor FIFO: Wq_n = max(0, Wq_{n-1} + S_{n-1} - A_n)."""
    R, N = A.shape; Wq = np.zeros((R, N))
    for n in range(1, N):
        Wq[:, n] = np.maximum(0, Wq[:, n-1] + S[:, n-1] - A[:, n])
    return Wq

def multi(A, S, c):
    """Cola única FIFO con c servidores."""
    R, N = A.shape; Wq = np.zeros((R, N)); arr = np.cumsum(A, axis=1)
    for r in range(R):
        free = [0.0]*c; heapq.heapify(free)
        for n in range(N):
            f = heapq.heappop(free); st = max(arr[r, n], f)
            Wq[r, n] = st-arr[r, n]; heapq.heappush(free, st+S[r, n])
    return Wq

def ci(x):
    x = np.asarray(x); m = x.mean(); h = stats.t.ppf(.975, len(x)-1)*x.std(ddof=1)/math.sqrt(len(x))
    return m, h

# =========================== 1. ESTADO ESTABLE (piloto) ==============================
R0, N = 300, 4000
t0, A0, S0 = gen(R0*N_CAJ, N)
Wq0 = lindley(A0, S0); W0 = Wq0 + S0                 # tiempo en sistema por cliente
mn = W0.mean(axis=0)                                  # media por posición del cliente (promedio sobre réplicas)
w = 200
sm = np.convolve(mn, np.ones(w)/w, mode="valid")      # media móvil (Welch)
nivel = mn[int(.6*N):].mean()                         # nivel estable estimado con el último 40%
tol = 0.05
dentro = np.abs(sm-nivel) <= tol*nivel
d = next(i for i in range(len(dentro)) if dentro[i:].all()) + w//2   # fin del transitorio (n. de cliente)
d = int(math.ceil(d/50)*50)

rep_means_pilot = W0[:, d:].mean(axis=1)
mp, sp = rep_means_pilot.mean(), rep_means_pilot.std(ddof=1)
R_calc = math.ceil((Z95*sp/(0.05*mp))**2)             # error relativo 5 %, confianza 95 %
R_FIN = int(max(30, math.ceil(R_calc/10)*10))
# promedio acumulado sobre réplicas (técnica del promedio)
cum = np.cumsum(rep_means_pilot)/np.arange(1, len(rep_means_pilot)+1)
k = np.arange(1, len(rep_means_pilot)+1)
half = Z95*np.array([rep_means_pilot[:i].std(ddof=1)/math.sqrt(i) if i > 1 else np.nan for i in k])

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].plot(mn, color="#9ecae1", lw=.8, label="Promedio por cliente (sobre 900 series)")
ax[0].plot(np.arange(w//2, w//2+len(sm)), sm, color="#08519c", lw=2, label=f"Media móvil (ventana {w})")
ax[0].axhline(nivel, color="k", ls="--", lw=1, label=f"Nivel estable ≈ {nivel:.2f} min")
ax[0].axhspan(nivel*(1-tol), nivel*(1+tol), color="green", alpha=.12, label="Banda ±5 %")
ax[0].axvline(d, color="red", lw=2, label=f"Fin del transitorio d = {d}")
ax[0].axvspan(0, d, color="red", alpha=.07)
ax[0].set_xlabel("Número de cliente atendido n"); ax[0].set_ylabel("Tiempo medio en el sistema (min)")
ax[0].set_title("Estado estable: media por posición (Welch)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].plot(k, cum, color="#08519c", lw=2, label="Promedio acumulado de réplicas")
ax[1].fill_between(k, cum-half, cum+half, color="#08519c", alpha=.2, label="IC 95 %")
ax[1].axvline(R_FIN, color="red", ls="--", label=f"Réplicas adoptadas R = {R_FIN}")
ax[1].set_xlabel("Número de réplicas"); ax[1].set_ylabel("Tiempo medio en el sistema (min)")
ax[1].set_title("Estabilización del promedio vs. número de réplicas"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig1_estado_estable.png", dpi=150); plt.close()

# =========================== 2. CORRIDA FINAL (escenario actual) ====================
RF = R_FIN
tF, AF, SF = gen(RF*N_CAJ, N)
WqF = lindley(AF, SF); WF = WqF + SF
def cajero_blocks(x): return x.reshape(RF, N_CAJ, N)       # (réplica, cajero, cliente)
Wq3, W3, S3, t3, A3 = map(cajero_blocks, (WqF, WF, SF, tF, AF))
arr3 = np.cumsum(A3, axis=2)

filas = []
for c in range(N_CAJ):
    rw = W3[:, c, d:].mean(1); rq = Wq3[:, c, d:].mean(1); rs = S3[:, c, d:].mean(1)
    pw = (Wq3[:, c, d:] > 10).mean(1)
    util = S3[:, c, d:].sum(1)/ (arr3[:, c, -1]-arr3[:, c, d-1])
    mw, hw = ci(rw); mq, hq = ci(rq); ms, hs = ci(rs); mu, hu = ci(util); mpw, hpw = ci(pw)
    filas.append(dict(Cajero=f"Cajero {c+1}", T_sistema=mw, IC_sistema=hw, T_espera=mq, IC_espera=hq,
                      T_servicio=ms, IC_servicio=hs, Utilizacion=mu, P_espera_mayor_10=mpw))
df_caj = pd.DataFrame(filas); df_caj.to_csv(f"{RES}/estadisticas_por_cajero.csv", index=False)
anova = stats.f_oneway(*[W3[:, c, d:].mean(1) for c in range(N_CAJ)])
friedman = stats.friedmanchisquare(*[W3[:, c, d:].mean(1) for c in range(N_CAJ)])
i_min, i_max = df_caj.T_sistema.idxmin(), df_caj.T_sistema.idxmax()

# tiempo en sistema por tipo de usuario
por_tipo = []
for k_, nom in enumerate(TIPOS):
    m = (t3[:, :, d:] == k_); por_tipo.append(dict(Tipo=nom, Prop=m.mean(), T_sistema=W3[:, :, d:][m].mean(),
                                                    T_espera=Wq3[:, :, d:][m].mean(), T_servicio=S3[:, :, d:][m].mean()))
df_tipo_t = pd.DataFrame(por_tipo); df_tipo_t.to_csv(f"{RES}/tiempos_por_tipo.csv", index=False)

# usuarios por tipo en una jornada de 12 h en estado estable
t_ini = arr3[:, :, [d]]
mask = (arr3 >= t_ini) & (arr3 < t_ini+JORNADA)
cont = np.zeros((RF, N_CAJ, 4))
for k_ in range(4): cont[:, :, k_] = (mask & (t3 == k_)).sum(2)
filas = []
for c in range(N_CAJ):
    row = {"Cajero": f"Cajero {c+1}"}
    for k_, nom in enumerate(TIPOS): row[nom] = cont[:, c, k_].mean()
    row["Total"] = cont[:, c, :].sum(1).mean(); filas.append(row)
tot = {"Cajero": "Promedio por cajero"}
for k_, nom in enumerate(TIPOS): tot[nom] = cont[:, :, k_].mean()
tot["Total"] = cont.sum(2).mean(); filas.append(tot)
tot2 = {"Cajero": "Total 3 cajeros (salida)"}
for k_, nom in enumerate(TIPOS): tot2[nom] = cont[:, :, k_].sum(1).mean()
tot2["Total"] = cont.sum((1, 2)).mean(); filas.append(tot2)
df_cont = pd.DataFrame(filas); df_cont.to_csv(f"{RES}/usuarios_por_tipo.csv", index=False)
ic_tipo = {nom: ci(cont[:, :, k_].sum(1))[1] for k_, nom in enumerate(TIPOS)}

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(N_CAJ)
ax[0].bar(x, df_caj.T_sistema, yerr=df_caj.IC_sistema, capsize=6, color=["#6baed6", "#3182bd", "#08519c"])
ax[0].bar(x, df_caj.T_servicio, color="#fd8d3c", width=.4, label="Servicio")
ax[0].axhline(TEO["W_Kingman"], color="k", ls="--", label=f"Aprox. Kingman {TEO['W_Kingman']:.1f}")
ax[0].set_xticks(x); ax[0].set_xticklabels(df_caj.Cajero); ax[0].set_ylabel("Minutos")
ax[0].set_title("Tiempo medio en el sistema por cajero (IC 95 %)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, axis="y")
wd = .2
for k_, nom in enumerate(TIPOS):
    ax[1].bar(x+(k_-1.5)*wd, [cont[:, c, k_].mean() for c in range(N_CAJ)], width=wd, label=nom)
ax[1].set_xticks(x); ax[1].set_xticklabels(df_caj.Cajero); ax[1].set_ylabel("Usuarios por jornada de 12 h")
ax[1].set_title("Promedio de usuarios por tipo y cajero"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_cajeros_y_tipos.png", dpi=150); plt.close()

# =========================== 3. ESCENARIOS ==========================================
def resumen(Wq, S, rho_s, nombre, cajeros, drop):
    rq = Wq[:, drop:].mean(1); rw = (Wq+S)[:, drop:].mean(1); pw = (Wq[:, drop:] > 10).mean(1)
    p95 = np.percentile(Wq[:, drop:].ravel(), 95)
    mq, hq = ci(rq); mw, hw = ci(rw); mp_, hp = ci(pw)
    return dict(Escenario=nombre, Cajeros=cajeros, rho=rho_s, Wq=mq, IC_Wq=hq, W=mw, IC_W=hw, P_Wq_gt10=mp_, IC_P=hp, P95_Wq=p95)
esc = [resumen(WqF, SF, rho, "A. Actual: 3 cajeros, 3 filas", 3, d)]
# B: 4 cajeros con filas independientes (la misma demanda se reparte en 4)
tB, AB, SB = gen(RF*4, N, a_scale=4/3); WqB = lindley(AB, SB)
esc.append(resumen(WqB, SB, rho*3/4, "B. 4 cajeros, 4 filas", 4, d))
# C: 3 cajeros con una sola fila; D: 4 cajeros con una sola fila (misma demanda total de la salida)
NS = 3*N
tC, AC, SC = gen(RF, NS, a_scale=1/3); WqC = multi(AC, SC, 3)
esc.append(resumen(WqC, SC, rho, "C. 3 cajeros, fila única", 3, 3*d))
WqD = multi(AC, SC, 4)
esc.append(resumen(WqD, SC, rho*3/4, "D. 4 cajeros, fila única", 4, 3*d))
df_esc = pd.DataFrame(esc)
# criterios de decisión
UMB_WQ, UMB_P, UMB_RHO = 5.0, 0.10, 0.85
df_esc["C1_Wq<=5"] = df_esc.Wq <= UMB_WQ
df_esc["C2_P(Wq>10)<=10%"] = df_esc.P_Wq_gt10 <= UMB_P
df_esc["C3_rho<=0.85"] = df_esc.rho <= UMB_RHO
df_esc["Cumple"] = df_esc[["C1_Wq<=5", "C2_P(Wq>10)<=10%", "C3_rho<=0.85"]].all(axis=1)
df_esc.to_csv(f"{RES}/escenarios.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
lab = ["A\n3 filas", "B\n4 filas", "C\n3 + fila única", "D\n4 + fila única"]
col = ["#de2d26", "#fd8d3c", "#31a354", "#006d2c"]
for a, (c_, ttl, thr) in zip(ax, [("Wq", "Espera media en fila (min)", UMB_WQ), ("P_Wq_gt10", "P(espera > 10 min)", UMB_P), ("rho", "Utilización ρ", UMB_RHO)]):
    vals = df_esc[c_].values; err = df_esc["IC_Wq"].values if c_ == "Wq" else (df_esc["IC_P"].values if c_ == "P_Wq_gt10" else None)
    a.bar(lab, vals, yerr=err, capsize=5, color=col); a.axhline(thr, color="k", ls="--", label=f"Umbral {thr}")
    a.set_title(ttl); a.legend(fontsize=8); a.grid(alpha=.3, axis="y"); a.tick_params(axis="x", labelsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_escenarios.png", dpi=150); plt.close()

# =========================== 4. VERIFICACIÓN / VALIDACIÓN ===========================
Rv, Nv, dv = 300, 4000, 1000
# (i) M/M/1 puro: λ=1/5, μ=1/3  -> W=7.5, Wq=4.5
a_, s_ = 5., 3.
A_i = rng.exponential(a_, (Rv, Nv)); S_i = rng.exponential(s_, (Rv, Nv)); Wq_i = lindley(A_i, S_i)
rho_i = s_/a_; teo_i = (s_*rho_i/(1-rho_i))
# (ii) llegadas Poisson + servicio mezcla -> Pollaczek-Khinchine exacto
t_ii, A_ii, S_ii = gen(Rv, Nv, poisson=True); Wq_ii = lindley(A_ii, S_ii)
# (iii) modelo completo vs Kingman (aprox.)
ver = [("M/M/1 puro\n(exacto)", ci(Wq_i[:, dv:].mean(1)), teo_i),
       ("M/G/1 mezcla\nP-K (exacto)", ci(Wq_ii[:, dv:].mean(1)), TEO["Wq_PK"]),
       ("Modelo del caso\nKingman (aprox.)", ci(WqF.reshape(-1, N)[:, d:].mean(1)), TEO["Wq_Kingman"])]
df_ver = pd.DataFrame([dict(Prueba=v[0].replace("\n", " "), Simulado=v[1][0], IC=v[1][1], Teorico=v[2],
                            Error_rel=abs(v[1][0]-v[2])/v[2], Dentro_IC=abs(v[1][0]-v[2]) <= v[1][1]) for v in ver])
df_ver.to_csv(f"{RES}/verificacion.csv", index=False)

# calibración: sensibilidad al reparto lento / muy lento
sens = []
for pl, pm in [(0.35, 0.20), (0.30, 0.25), (0.275, 0.275), (0.25, 0.30), (0.20, 0.35)]:
    pp = np.array([.25, .20, pl, pm]); ESs = (pp*S_MEAN).sum(); EAs = (pp*A_MEAN).sum()
    tt, AA, SS = gen(100, N, p=pp); WW = lindley(AA, SS)
    sens.append(dict(Lento=pl, Muy_lento=pm, rho=ESs/EAs, Wq_sim=WW[:, d:].mean(), W_sim=(WW+SS)[:, d:].mean()))
df_sens = pd.DataFrame(sens); df_sens.to_csv(f"{RES}/calibracion_sensibilidad.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
xs = np.arange(len(ver))
ax[0].bar(xs-.18, [v[2] for v in ver], .36, label="Teoría", color="#969696")
ax[0].bar(xs+.18, [v[1][0] for v in ver], .36, yerr=[v[1][1] for v in ver], capsize=5, label="Simulación (IC 95 %)", color="#3182bd")
ax[0].set_xticks(xs); ax[0].set_xticklabels([v[0] for v in ver], fontsize=8); ax[0].set_ylabel("Espera media Wq (min)")
ax[0].set_title("VERIFICACIÓN: simulación vs. teoría"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, axis="y")
ax[1].plot(df_sens.Muy_lento*100, df_sens.Wq_sim, "o-", color="#08519c", label="Wq simulada")
ax[1].set_xlabel("% usuarios 'muy lentos' (lento = 55 % − muy lento)"); ax[1].set_ylabel("Wq (min)")
ax[1].set_title("CALIBRACIÓN: sensibilidad al reparto del 55 %"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
Rr = np.arange(10, 301, 10); errs = [Z95*rep_means_pilot[:r].std(ddof=1)/math.sqrt(r)/rep_means_pilot[:r].mean()*100 for r in Rr]
ax[2].plot(Rr, errs, "o-", color="#31a354"); ax[2].axhline(5, color="red", ls="--", label="Meta: 5 %")
ax[2].set_xlabel("Réplicas"); ax[2].set_ylabel("Error relativo IC 95 % (%)")
ax[2].set_title("CALIBRACIÓN: precisión vs. réplicas"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_verificacion_calibracion_validacion.png", dpi=150); plt.close()

# =========================== 5. ANTES / DESPUÉS del transitorio ====================
W_all = WF.reshape(-1, N)                                   # réplicas finales (todas las series)
ens = W_all.mean(0)
run_before = np.cumsum(W_all, axis=1)/np.arange(1, N+1)     # promedio acumulado por serie desde n=1
run_after = np.cumsum(W_all[:, d:], axis=1)/np.arange(1, N-d+1)
nivel_ref = TEO["W_Kingman"]
est_antes = W_all.mean(axis=1); est_desp = W_all[:, d:].mean(axis=1)
mA, hA = ci(est_antes); mD, hD = ci(est_desp)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
ax[0].plot(ens, color="#9ecae1", lw=.7); ax[0].plot(np.arange(w//2, w//2+len(np.convolve(ens, np.ones(w)/w, 'valid'))), np.convolve(ens, np.ones(w)/w, 'valid'), color="#08519c", lw=2)
ax[0].axvspan(0, d, color="red", alpha=.12, label="Transitorio"); ax[0].axhline(mD, color="k", ls="--", label=f"Media estable {mD:.2f}")
ax[0].set_title("ANTES: serie completa (con transitorio)"); ax[0].set_xlabel("Cliente n"); ax[0].set_ylabel("Tiempo en el sistema (min)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ens2 = ens[d:]; sm2 = np.convolve(ens2, np.ones(w)/w, 'valid')
ax[1].plot(np.arange(d, N), ens2, color="#a1d99b", lw=.7); ax[1].plot(np.arange(d+w//2, d+w//2+len(sm2)), sm2, color="#006d2c", lw=2)
ax[1].axhline(mD, color="k", ls="--", label=f"Media estable {mD:.2f}"); ax[1].set_title(f"DESPUÉS: se eliminan los primeros d = {d} clientes")
ax[1].set_xlabel("Cliente n"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
ax[2].plot(run_before.mean(0), color="#de2d26", lw=2, label="Promedio acumulado CON transitorio")
ax[2].plot(np.arange(d, N), run_after.mean(0)[:N-d], color="#006d2c", lw=2, label="Promedio acumulado SIN transitorio")
ax[2].axhline(mD, color="k", ls="--", lw=1); ax[2].set_title("Sesgo del estimador (antes vs. después)"); ax[2].set_xlabel("Cliente n"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig5_antes_despues.png", dpi=150); plt.close()
df_ad = pd.DataFrame([dict(Estimador="Con transitorio (n=1..4000)", Media=mA, IC=hA),
                      dict(Estimador=f"Sin transitorio (n>{d})", Media=mD, IC=hD),
                      dict(Estimador="Referencia Kingman", Media=TEO["W_Kingman"], IC=np.nan)])
df_ad.to_csv(f"{RES}/antes_despues.csv", index=False)

# =========================== Exportar resultados ====================================
out = dict(seed=SEED, P=P.tolist(), TEO=TEO, R0=R0, N=N, w=w, tol=tol, nivel=float(nivel), d=int(d),
           mp=float(mp), sp=float(sp), R_calc=int(R_calc), R_FIN=int(R_FIN),
           cajeros=df_caj.to_dict("records"), i_min=int(i_min), i_max=int(i_max),
           anova_F=float(anova.statistic), anova_p=float(anova.pvalue), fried_p=float(friedman.pvalue),
           tipo_tiempos=df_tipo_t.to_dict("records"), conteos=df_cont.to_dict("records"), ic_tipo=ic_tipo,
           escenarios=df_esc.to_dict("records"), verificacion=df_ver.to_dict("records"),
           sens=df_sens.to_dict("records"), antes_despues=df_ad.to_dict("records"),
           umbrales=dict(Wq=UMB_WQ, P=UMB_P, rho=UMB_RHO))
json.dump(out, open(f"{RES}/resultados.json", "w"), indent=1, default=float, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ["d", "R_calc", "R_FIN", "nivel", "TEO"]}, indent=1, default=float))
for n_, df_ in [("cajeros", df_caj), ("tipo", df_tipo_t), ("conteos", df_cont), ("esc", df_esc), ("ver", df_ver), ("sens", df_sens), ("ad", df_ad)]:
    print("\n", n_); print(df_.round(3).to_string())
print("ANOVA", anova, "Friedman", friedman)
