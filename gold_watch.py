"""
Gold Watch · panel de fase del oro (automático)
Rafa González Bautista (@rafauskiv) · Cazadores del Profit

Descarga todo lo que necesita, calcula los 6 componentes con las reglas del backtest validado
y publica la lectura en docs/ (index.html, gold_watch.json, historico.csv, gráficos).

Fuentes (públicas, sin registro):
  SPDR Gold Trust (precio de GLD, onzas por participación, toneladas) · FRED (tipo real, dólar amplio,
  IPC, letras) · CFTC (COT desagregado, oro 088691) · FMI (reservas de oro declaradas por país).

Reglas FIJADAS ANTES de ver resultados (no se optimiza nada). Decisión al cierre del viernes.
   1 TENDENCIA   GLD por encima/debajo de su media de 40 semanas.
   2 DÓLAR       dólar amplio (1 semana de retraso de publicación) baja/sube en 13 semanas.
   3 TIPO REAL   tipo real 10a baja/sube en 13 semanas, solo si la beta móvil (104 s) es
                 significativamente negativa (t < -2); si no, 0.
   4 POSICIÓN    managed money neto %OI, z-score 156 s: z > 1,5 -> -1; z < -1,5 -> +1.
   5 FLUJOS ETF  toneladas de GLD (1 semana de retraso) suben/bajan en 13 semanas.
   6 BANCOS C.   compras declaradas al FMI (2 meses de retraso; saltos > 80 t/mes fuera):
                 suma 6 meses por encima/debajo de su media de 60 meses.
   Puntuación = media de los 6.  Contexto, NO señal de entrada.

Uso: python gold_watch.py            (escribe en ./docs)
     FRED_API_KEY opcional: si existe, se usa la API oficial de FRED en lugar del CSV público.
"""
from __future__ import annotations

import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
DOCS = BASE / "docs"
CACHE = BASE / "cache"
DOCS.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

START = "2004-01-01"
OZ_T = 32150.7466
COSTE = 0.0005
UA = {"User-Agent": "GoldWatch/1.0 (+https://github.com)"}

# Modelo fijo de la brecha: log(oro/IPC) = A + B·tipo real + C·log(dólar amplio), 2006-2021
A, B_REAL, C_USD = 4.760549, -0.248822, -0.637704


# ───────────────────────── descarga ─────────────────────────
def get(url, **kw):
    last = None
    for i in range(4):
        try:
            r = requests.get(url, timeout=120, headers={**UA, **kw.pop("headers", {})}, **kw)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 * (i + 1))
    raise last


def cached(name, fn):
    """Descarga; si falla, usa la última copia buena (y lo deja anotado)."""
    p = CACHE / f"{name}.pkl"
    try:
        obj = fn()
        pd.to_pickle(obj, p)
        return obj, "ok"
    except Exception as e:  # noqa: BLE001
        if p.exists():
            print(f"[aviso] {name}: descarga fallida ({e}); uso caché")
            return pd.read_pickle(p), "caché"
        raise


def fred(sid):
    key = os.environ.get("FRED_API_KEY")
    if key:
        r = get("https://api.stlouisfed.org/fred/series/observations",
                params={"series_id": sid, "api_key": key, "file_type": "json", "observation_start": START})
        df = pd.DataFrame(r.json()["observations"])[["date", "value"]]
    else:
        r = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={START}")
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ["date", "value"]
    s = pd.Series(pd.to_numeric(df["value"], errors="coerce").values, index=pd.to_datetime(df["date"]), name=sid)
    return s.dropna()


def spdr():
    r = get("https://api.spdrgoldshares.com/api/v1/historical-archive?product=gld&exchange=NYSE&lang=en")
    df = pd.read_excel(io.BytesIO(r.content), sheet_name="US GLD Historical Archive")
    df["date"] = pd.to_datetime(df["Date"], format="%d-%b-%Y", errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    out = pd.DataFrame({
        "gld": pd.to_numeric(df["Closing Price"], errors="coerce"),
        "oz_sh": pd.to_numeric(df["Ounces of Gold per Share"], errors="coerce"),
        "ton": pd.to_numeric(df["Tonnes of Gold"], errors="coerce"),
    })
    out["oro"] = out.gld / out.oz_sh          # oro implícito en USD/oz
    return out


def cot():
    r = get("https://publicreporting.cftc.gov/resource/72hh-3qpy.json", params={
        "$where": "cftc_contract_market_code='088691'",
        "$select": "report_date_as_yyyy_mm_dd,open_interest_all,m_money_positions_long_all,m_money_positions_short_all",
        "$order": "report_date_as_yyyy_mm_dd", "$limit": 50000})
    df = pd.DataFrame(r.json())
    df["date"] = pd.to_datetime(df.pop("report_date_as_yyyy_mm_dd"))
    df = df.set_index("date").apply(pd.to_numeric, errors="coerce")
    return 100 * (df.m_money_positions_long_all - df.m_money_positions_short_all) / df.open_interest_all


def fmi():
    r = get("https://api.imf.org/external/sdmx/2.1/data/IMF.STA,IL/.RGV_REVS..M?startPeriod=2004-01",
            headers={"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"})
    d = pd.read_csv(io.StringIO(r.text), usecols=["COUNTRY", "UNIT", "TIME_PERIOD", "OBS_VALUE"])
    d = d[d.COUNTRY.str.fullmatch(r"[A-Z]{3}") & (d.UNIT == "FTO")]
    d["date"] = pd.PeriodIndex(d.TIME_PERIOD.str.replace("-M", "-"), freq="M").to_timestamp("M")
    return d.pivot_table(index="date", columns="COUNTRY", values="OBS_VALUE") / OZ_T


# ───────────────────────── cálculo ─────────────────────────
def fri(s):
    return s.dropna().resample("W-FRI").last()


def ols_roll(y, X, n):
    """Regresión móvil con constante: devuelve DataFrame con betas, t y R²."""
    cols = X.columns
    out = pd.DataFrame(index=y.index, columns=[f"b_{c}" for c in cols] + [f"t_{c}" for c in cols] + ["r2"], dtype=float)
    Z = pd.concat([y, X], axis=1).values
    for i in range(n - 1, len(Z)):
        blk = Z[i - n + 1:i + 1]
        blk = blk[~np.isnan(blk).any(axis=1)]
        if len(blk) < int(0.75 * n):
            continue
        yy, A_ = blk[:, 0], np.column_stack([np.ones(len(blk)), blk[:, 1:]])
        b, *_ = np.linalg.lstsq(A_, yy, rcond=None)
        e = yy - A_ @ b
        se = np.sqrt(np.diag(e @ e / (len(yy) - A_.shape[1]) * np.linalg.inv(A_.T @ A_)))
        r2 = 1 - (e @ e) / ((yy - yy.mean()) @ (yy - yy.mean()))
        out.iloc[i] = list(b[1:]) + list(b[1:] / se[1:]) + [r2]
    return out


def calcular(sp, fr, mm, piv):
    ult = sp.index.max()
    w = pd.DataFrame({
        "gld": fri(sp.gld), "oro": fri(sp.oro), "ton": fri(sp.ton),
        "real": fri(fr["DFII10"]), "usd": fri(fr["DTWEXBGS"]), "cpi": fri(fr["CPIAUCSL"].resample("D").ffill()),
        "tb": fri(fr["DTB3"]), "mm": mm.resample("W-FRI").last(),
    })
    w = w.loc[:ult + pd.offsets.Week(weekday=4)]
    w[["real", "tb", "cpi"]] = w[["real", "tb", "cpi"]].ffill(limit=2)
    w[["ton", "usd"]] = w[["ton", "usd"]].ffill(limit=2).shift(1)   # retraso de publicación
    w["usd_c"] = fri(fr["DTWEXBGS"]).reindex(w.index).ffill(limit=2)  # contemporáneo, solo para describir
    w["mm"] = w.mm.ffill(limit=1)

    # bancos centrales declarados (FMI)
    dm = piv.diff()
    dm = dm.where(dm.abs() <= 80)
    bc_m = dm.sum(axis=1, min_count=1)
    bc_m.index = bc_m.index + pd.DateOffset(months=2)
    bc6 = bc_m.rolling(6).sum()
    bc_sig = np.sign(bc6 - bc6.rolling(60, min_periods=36).mean())
    w["bc_6m_t"] = bc6.resample("W-FRI").last().ffill().reindex(w.index, method="ffill")
    w["bc_sig"] = bc_sig.resample("W-FRI").last().ffill().reindex(w.index, method="ffill")

    ret = np.log(w.gld).diff()
    s = pd.DataFrame(index=w.index)
    s["tendencia"] = np.sign(w.gld - w.gld.rolling(40).mean())
    s["dolar"] = -np.sign(w.usd.diff(13))
    reg_bt = ols_roll(ret, pd.DataFrame({"real": w.real.diff(), "usd": np.log(w.usd).diff()}), 104)
    t_real = reg_bt.t_real
    s["tipo_real"] = np.where(t_real < -2, -np.sign(w.real.diff(13)), 0.0)
    s.loc[t_real.isna(), "tipo_real"] = np.nan
    z = (w.mm - w.mm.rolling(156).mean()) / w.mm.rolling(156).std()
    s["posicion"] = np.select([z > 1.5, z < -1.5], [-1.0, 1.0], 0.0)
    s.loc[z.isna(), "posicion"] = np.nan
    s["flujos_etf"] = np.sign(w.ton.diff(13))
    s["bancos_c"] = w.bc_sig
    comp = ["tendencia", "dolar", "tipo_real", "posicion", "flujos_etf", "bancos_c"]
    s["puntuacion"] = s[comp].mean(axis=1, skipna=False)

    # régimen descriptivo (dólar contemporáneo) y brecha
    reg = ols_roll(np.log(w.oro).diff(), pd.DataFrame({"real": w.real.diff(), "usd": np.log(w.usd_c).diff()}), 104)
    cpi_l = w.cpi.shift(6)
    fit = A + B_REAL * w.real + C_USD * np.log(w.usd_c)
    brecha = 100 * (np.exp(np.log(w.oro / cpi_l) - fit) - 1)

    det = pd.DataFrame({
        "oro": w.oro, "gld": w.gld, "vs_media40_pct": 100 * (w.gld / w.gld.rolling(40).mean() - 1),
        "dolar_13s_pct": 100 * (w.usd / w.usd.shift(13) - 1), "tipo_real": w.real,
        "tipo_real_13s_pp": w.real.diff(13), "t_beta_real_bt": t_real, "z_cot": z, "mm_pct_oi": w.mm,
        "gld_toneladas": w.ton, "gld_ton_13s": w.ton.diff(13), "bc_declarado_6m_t": w.bc_6m_t,
        "regimen_r2": reg.r2, "regimen_t_real": reg.t_real, "regimen_t_dolar": reg.t_usd, "brecha_pct": brecha,
    })
    return w, s, det, ret


def backtest(pos, ret, cash):
    held = pos.reindex(ret.index).fillna(0).clip(0, 1).shift(1).fillna(0)
    trade = held.diff().abs().fillna(held.iloc[0])
    rs = held * (np.exp(ret.fillna(0)) - 1) + (1 - held) * cash - trade * COSTE
    eq = (1 + rs).cumprod()
    yrs = len(rs) / 52.18
    vol = rs.std() * np.sqrt(52)
    tr, en, ini = [], False, None
    for t, h in held.items():
        if h > 0 and not en:
            en, ini = True, eq.index.get_loc(t)
        elif h == 0 and en:
            en = False
            tr.append(eq.iloc[eq.index.get_loc(t)] / eq.iloc[max(ini - 1, 0)] - 1)
    if en:
        tr.append(eq.iloc[-1] / eq.iloc[max(ini - 1, 0)] - 1)
    tr = pd.Series(tr)
    g, p = tr[tr > 0], tr[tr <= 0]
    return {"cagr_pct": round(100 * (eq.iloc[-1] ** (1 / yrs) - 1), 1), "vol_pct": round(100 * vol, 1),
            "sharpe": round(((rs - cash).mean() * 52) / vol, 2), "max_dd_pct": round(100 * (eq / eq.cummax() - 1).min(), 1),
            "tiempo_invertido_pct": round(100 * held.mean()), "operaciones": int(len(tr)),
            "acierto_pct": round(100 * len(g) / len(tr)) if len(tr) else None,
            "ganancia_perdida": round(g.mean() / -p.mean(), 2) if len(g) and len(p) else None}, eq


# ───────────────────────── salida ─────────────────────────
INK, INK2, AZ, NAR, GRIS = "#191919", "#666666", "#257de0", "#e0662a", "#9a9a9a"


def estilo(ax, titulo):
    ax.set_title(titulo, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    for sp_ in ("left", "bottom"):
        ax.spines[sp_].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8.5)


def graficos(s, det, eqs):
    h = s.dropna(subset=["puntuacion"]).loc["2016":]
    d = det.loc[h.index]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    ax = axes[0]
    ax.plot(d.index, d.oro, color=INK2, lw=1.2)
    col = np.where(h.puntuacion > 0, AZ, np.where(h.puntuacion < 0, NAR, GRIS))
    ax.scatter(d.index, d.oro, c=col, s=9, zorder=3)
    ax.set_yscale("log")
    estilo(ax, "Oro (USD/oz, escala log), coloreado por la lectura: azul a favor · naranja en contra · gris neutral")
    ax = axes[1]
    ax.bar(h.index, h.puntuacion, width=6, color=col)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-1.05, 1.05)
    estilo(ax, "Puntuación Gold Watch (media de 6 componentes, de −1 a +1)")
    fig.tight_layout()
    fig.savefig(DOCS / "lectura.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    r = det.loc["2008":]
    axes[0].plot(r.index, r.regimen_r2, color=AZ, lw=1.6)
    axes[0].set_ylim(0, 1)
    estilo(axes[0], "Régimen: R² del oro frente a tipo real + dólar (104 semanas)")
    axes[1].plot(r.index, r.brecha_pct, color=AZ, lw=1.6)
    axes[1].axhline(0, color=INK2, lw=0.8)
    estilo(axes[1], "Brecha frente al modelo 2006-2021 (%): demanda que la macro no explica")
    for a in axes:
        a.axvline(pd.Timestamp("2022-03-01"), color=INK2, lw=1, ls="--")
    fig.tight_layout()
    fig.savefig(DOCS / "regimen.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, (eq, c) in eqs.items():
        ax.plot(eq.index, eq.values, color=c, lw=1.7)
        ax.annotate(k, (eq.index[-1], eq.iloc[-1]), xytext=(5, 0), textcoords="offset points", fontsize=8.5, color=INK, va="center")
    ax.set_yscale("log")
    estilo(ax, "Backtest: crecimiento de 1 USD con costes y efectivo remunerado (escala log)")
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.savefig(DOCS / "backtest.png", dpi=130)
    plt.close(fig)


def es(v, nd=1, signo=False):
    """Número en formato español: miles con punto, decimales con coma, menos tipográfico."""
    t = f"{v:{'+' if signo else ''},.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return t.replace("-", "−")


ETIQ = {"tendencia": "Tendencia (40 s)", "dolar": "Dólar amplio (13 s)", "tipo_real": "Tipo real 10a (13 s)",
        "posicion": "Posicionamiento (COT)", "flujos_etf": "Flujos ETF (GLD, 13 s)", "bancos_c": "Bancos centrales (FMI)"}


def lectura_txt(c, d):
    return {
        "tendencia": f"{es(d.vs_media40_pct, 1, True)}% vs media",
        "dolar": f"{es(d.dolar_13s_pct, 1, True)}%",
        "tipo_real": f"{es(d.tipo_real_13s_pp, 2, True)} pp · t beta {es(d.t_beta_real_bt)}" + ("" if d.t_beta_real_bt < -2 else " (no cuenta)"),
        "posicion": f"z {es(d.z_cot, 2, True)} · neto {es(d.mm_pct_oi, 0)}% del interés abierto",
        "flujos_etf": f"{es(d.gld_ton_13s, 0, True)} t · {es(d.gld_toneladas, 0)} t en GLD",
        "bancos_c": f"{es(d.bc_declarado_6m_t, 0, True)} t declaradas en 6 meses",
    }[c]


def viento(v):
    if pd.isna(v):
        return "sin dato", GRIS
    return ("▲ a favor", AZ) if v > 0 else ("▼ en contra", NAR) if v < 0 else ("· neutral", GRIS)


def html(s, det, bt, estado_fuentes, fecha_dato):
    u = s.dropna(subset=["puntuacion"]).iloc[-1]
    d = det.loc[u.name]
    pv, pc = viento(u.puntuacion)
    filas = ""
    for c in ETIQ:
        t, col = viento(u[c])
        filas += f"<tr><td>{ETIQ[c]}</td><td>{lectura_txt(c, d)}</td><td style='color:{col}'>{t}</td></tr>"
    reg_txt = "manda el tipo real" if d.regimen_t_real < -2 else "el tipo real no explica el oro"
    bt_rows = "".join(
        f"<tr><td>{k}</td><td>{es(v['cagr_pct'])}%</td><td>{es(v['max_dd_pct'])}%</td><td>{es(v['sharpe'], 2)}</td>"
        f"<td>{v['operaciones']}</td><td>{'' if v['acierto_pct'] is None else str(v['acierto_pct']) + '%'}</td>"
        f"<td>{'' if v['ganancia_perdida'] is None else es(v['ganancia_perdida'], 2)}</td></tr>" for k, v in bt.items())
    fuentes = " · ".join(f"{k}: {v}" for k, v in estado_fuentes.items())
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Gold Watch · fase del oro</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;color:{INK};max-width:980px;margin:32px auto;padding:0 18px;line-height:1.45}}
h1{{font-size:26px;margin:0}} .sub{{color:{INK2};margin:4px 0 22px}}
.hero{{display:flex;gap:28px;align-items:baseline;flex-wrap:wrap;margin:10px 0 22px}}
.big{{font-size:44px;font-weight:600}} table{{border-collapse:collapse;width:100%;margin:8px 0 22px;font-size:14.5px}}
td,th{{border-bottom:1px solid #e6e6e6;padding:8px 6px;text-align:left}} th{{color:{INK2};font-weight:500}}
img{{width:100%;margin:6px 0 18px}} .nota{{color:{INK2};font-size:13px}} h2{{font-size:18px;margin-top:28px}}
</style></head><body>
<h1>Gold Watch</h1><div class="sub">Panel de fase del oro · contexto, no señal de entrada · semana al {u.name.date()} · generado {gen}</div>
<div class="hero"><div><div class="nota">Puntuación (6 componentes)</div><div class="big" style="color:{pc}">{es(u.puntuacion, 2, True)}</div></div>
<div><div class="nota">Lectura</div><div class="big" style="color:{pc};font-size:28px">{pv}</div></div>
<div><div class="nota">Oro</div><div class="big" style="font-size:28px">{es(d.oro, 0)} $/oz</div></div></div>
<table><tr><th>Componente</th><th>Dato</th><th>Viento</th></tr>{filas}</table>
<h2>Régimen y brecha</h2>
<table><tr><td>Régimen (104 semanas)</td><td>R² {es(d.regimen_r2, 2)} · t dólar {es(d.regimen_t_dolar)} · t tipo real {es(d.regimen_t_real)}</td><td>{reg_txt}</td></tr>
<tr><td>Brecha frente al modelo 2006-2021</td><td>{es(d.brecha_pct, 0, True)}%</td><td>demanda que la macro no explica · no es señal de "caro"</td></tr></table>
<img src="lectura.png" alt="Oro y puntuación Gold Watch"><img src="regimen.png" alt="Régimen y brecha">
<h2>Backtest (desde 2009, semanal sobre GLD, coste 5 pb por cambio, efectivo a letras del Tesoro)</h2>
<table><tr><th>Estrategia</th><th>Rent./año</th><th>Caída máx.</th><th>Sharpe</th><th>Operaciones</th><th>Acierto</th><th>Ganancia/pérdida</th></tr>{bt_rows}</table>
<img src="backtest.png" alt="Backtest">
<p class="nota">Lo que hay que saber: la puntuación no predice la rentabilidad del oro (correlación con la rentabilidad a 1, 4 y 12 semanas ≈ 0; Sharpe indistinguible de señales aleatorias con la misma exposición). Sirve como contexto y para recortar caídas, a cambio de algo de rentabilidad. Reglas fijadas antes de ver resultados; código abierto.</p>
<p class="nota">Fuentes: SPDR Gold Trust, FRED (DFII10, DTWEXBGS, CPIAUCSL, DTB3), CFTC COT desagregado (088691), FMI (reservas de oro declaradas). Último dato de precio: {fecha_dato}. Estado de descarga: {fuentes}. Datos: <a href="gold_watch.json">gold_watch.json</a> · <a href="historico.csv">historico.csv</a></p>
<p class="nota">Rafa González Bautista · @rafauskiv · Cazadores del Profit. No es asesoramiento financiero.</p>
</body></html>"""
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    return u, d


def discord(u, d):
    url = os.environ.get("GOLDWATCH_DISCORD_WEBHOOK")
    if not url:
        return
    lin = "\n".join(f"{ETIQ[c]}: {viento(u[c])[0]} ({lectura_txt(c, d)})" for c in ETIQ)
    msg = (f"**Gold Watch · semana al {u.name.date()}**\nPuntuación: **{es(u.puntuacion, 2, True)}** ({viento(u.puntuacion)[0]})\n{lin}\n"
           f"Régimen: R² {es(d.regimen_r2, 2)} · t dólar {es(d.regimen_t_dolar)} · t real {es(d.regimen_t_real)} · Brecha {es(d.brecha_pct, 0, True)}%\n"
           f"_Contexto, no señal de entrada._")
    try:
        requests.post(url, json={"content": msg}, timeout=30).raise_for_status()
    except Exception as e:  # noqa: BLE001
        print(f"[aviso] Discord: {e}")


def main():
    estado = {}
    sp, estado["SPDR"] = cached("spdr", spdr)
    fr = {}
    for sid in ["DFII10", "DTWEXBGS", "CPIAUCSL", "DTB3"]:
        fr[sid], estado[sid] = cached(f"fred_{sid}", lambda sid=sid: fred(sid))
        time.sleep(1)
    mm, estado["CFTC"] = cached("cot", cot)
    piv, estado["FMI"] = cached("fmi", fmi)

    w, s, det, ret = calcular(sp, fr, mm, piv)
    # solo semanas cerradas: la vela del viernes que aún no ha llegado se descarta
    ult_dato = sp.index.max()
    cerradas = s.index[s.index <= ult_dato + pd.Timedelta(days=0)]
    s, det, ret = s.loc[cerradas], det.loc[cerradas], ret.loc[cerradas]

    ini = s.dropna(subset=["puntuacion"]).index[0]
    cash = (w.tb / 100 / 52).shift(1).fillna(0).loc[ini:s.index[-1]]
    r_ = ret.loc[ini:]
    bt, eqs = {}, {}
    for nombre, pos, c in [("Comprar y mantener", pd.Series(1.0, index=r_.index), GRIS),
                           ("Gold Watch (puntuación > 0)", (s.puntuacion.loc[ini:] > 0).astype(float), AZ),
                           ("Solo tendencia (40 s)", (s.tendencia.loc[ini:] > 0).astype(float), "#e5a23a")]:
        bt[nombre], eq = backtest(pos, r_, cash)
        eqs[nombre] = (eq, c)

    graficos(s, det, eqs)
    u, d = html(s, det, bt, estado, ult_dato.date())
    # sin series en bruto de SPDR (sus condiciones prohíben redistribuirlas): solo derivados
    hist = det.drop(columns=["oro", "gld", "gld_toneladas"]).join(s.add_prefix("s_")).loc["2006":]
    hist.round(4).to_csv(DOCS / "historico.csv")
    out = {"semana": str(u.name.date()), "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "puntuacion": round(float(u.puntuacion), 3),
           "componentes": {c: (None if pd.isna(u[c]) else int(u[c])) for c in ETIQ},
           "detalle": {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in d.items()},
           "backtest": bt, "fuentes": estado}
    (DOCS / "gold_watch.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    discord(u, d)
    print(json.dumps({k: out[k] for k in ("semana", "puntuacion", "componentes")}, ensure_ascii=False))
    print("backtest:", json.dumps(bt, ensure_ascii=False))


if __name__ == "__main__":
    main()
