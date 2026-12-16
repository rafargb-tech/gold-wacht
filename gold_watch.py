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
UA = {"User-Agent": "GoldWatch (+https://github.com/rafargb-tech/gold-wacht)"}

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


def _spdr_archivo(prod):
    r = get(f"https://api.spdrgoldshares.com/api/v1/historical-archive?product={prod}&exchange=NYSE&lang=en")
    df = pd.read_excel(io.BytesIO(r.content), sheet_name=f"US {prod.upper()} Historical Archive")
    df["date"] = pd.to_datetime(df["Date"], format="%d-%b-%Y", errors="coerce")
    return df.dropna(subset=["date"]).set_index("date").sort_index()


def spdr():
    """GLD (precio, onzas por participación, toneladas) + toneladas de GLDM (desde 2018)."""
    df = _spdr_archivo("gld")
    out = pd.DataFrame({
        "gld": pd.to_numeric(df["Closing Price"], errors="coerce"),
        "oz_sh": pd.to_numeric(df["Ounces of Gold per Share"], errors="coerce"),
        "ton_gld": pd.to_numeric(df["Tonnes of Gold"], errors="coerce"),
    })
    m = _spdr_archivo("gldm")
    ton_gldm = pd.to_numeric(m["Tonnes of Gold"], errors="coerce")
    out["ton_gldm"] = ton_gldm.reindex(out.index).ffill().fillna(0.0)   # antes de 2018 no existía
    out["ton"] = out.ton_gld + out.ton_gldm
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
VERSION = "1.3"

# Marca SoyRGB: negro + naranja→rojo. Datos: verde a favor / rojo en contra (validado CVD) + forma (▲▼●).
BG, PANEL, LINEA = "#0D0D0F", "#16161A", "#2A2A30"
TXT, SUB = "#EDEDED", "#9A9AA3"
NARANJA, ROJO = "#EF7E49", "#D31E21"
FAVOR, CONTRA, NEUTRO = "#2FB383", "#E04440", "#8A8A92"

from matplotlib import font_manager as _fm  # noqa: E402
for _f in (BASE / "fonts").glob("*.ttf"):
    _fm.fontManager.addfont(str(_f))
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "figure.facecolor": BG, "axes.facecolor": BG,
    "savefig.facecolor": BG, "text.color": TXT, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
    "axes.edgecolor": LINEA, "font.size": 10,
})


def estilo(ax, titulo=None):
    if titulo:
        ax.set_title(titulo, loc="left", fontsize=11, color=TXT, fontfamily=["Space Grotesk", "Inter"])
    ax.grid(axis="y", color=LINEA, lw=0.8)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    for sp_ in ("left", "bottom"):
        ax.spines[sp_].set_color(LINEA)
    ax.tick_params(colors=SUB, labelsize=9)


def _cols(v):
    return np.where(v > 0, FAVOR, np.where(v < 0, CONTRA, NEUTRO))


def graficos(s, det, eqs):
    h = s.dropna(subset=["puntuacion"]).loc["2016":]
    d = det.loc[h.index]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    ax = axes[0]
    ax.plot(d.index, d.oro, color="#55555C", lw=1.1, zorder=1)
    for cond, mk, c in [(h.puntuacion > 0, "^", FAVOR), (h.puntuacion < 0, "v", CONTRA), (h.puntuacion == 0, "o", NEUTRO)]:
        ax.scatter(d.index[cond], d.oro[cond], marker=mk, s=16, color=c, edgecolor=BG, lw=0.4, zorder=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1000, 1500, 2000, 3000, 4000, 5000, 7000]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    estilo(ax)
    ax.text(0.01, 0.95, "Oro (USD/oz, escala log)", transform=ax.transAxes, color=SUB, fontsize=9, va="top")
    ax = axes[1]
    ax.bar(h.index, h.puntuacion, width=6, color=_cols(h.puntuacion))
    ax.axhline(0, color=SUB, lw=0.8)
    ax.set_ylim(-1.05, 1.05)
    estilo(ax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: es(v, 1)))
    ax.text(0.01, 0.97, "Puntuación (−1 a +1)", transform=ax.transAxes, color=SUB, fontsize=9, va="top")
    fig.tight_layout()
    fig.savefig(DOCS / "lectura.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    r = det.loc["2008":]
    axes[0].plot(r.index, r.regimen_r2, color=NARANJA, lw=1.8)
    axes[0].set_ylim(0, 1)
    axes[1].plot(r.index, r.brecha_pct, color=NARANJA, lw=1.8)
    axes[1].axhline(0, color=SUB, lw=0.8)
    for a, t in zip(axes, ["R² del régimen (0 a 1)", "Brecha frente al modelo (%)"]):
        estilo(a)
        a.axvline(pd.Timestamp("2022-03-01"), color=SUB, lw=1, ls="--")
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: es(v, 1 if v < 2 else 0)))
        a.text(0.01, 0.95, t, transform=a.transAxes, color=SUB, fontsize=9, va="top")
    axes[0].annotate("mar-2022", (pd.Timestamp("2022-03-01"), 0.92), xytext=(5, 0), textcoords="offset points",
                     color=SUB, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(DOCS / "regimen.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, (eq, c) in eqs.items():
        ax.plot(eq.index, eq.values, color=c, lw=1.9)
        ax.annotate(k, (eq.index[-1], eq.iloc[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9,
                    color=TXT, va="center")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.75, 1, 1.5, 2, 3, 4, 6]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: es(v, 2 if v < 1 else 1)))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    estilo(ax)
    fig.tight_layout(rect=(0, 0, 0.8, 1))
    fig.savefig(DOCS / "backtest.png", dpi=140)
    plt.close(fig)


def es(v, nd=1, signo=False):
    """Número en formato español: miles con punto, decimales con coma, menos tipográfico."""
    t = f"{v:{'+' if signo else ''},.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return t.replace("-", "−")


ETIQ = {"tendencia": "Tendencia (40 s)", "dolar": "Dólar amplio (13 s)", "tipo_real": "Tipo real 10a (13 s)",
        "posicion": "Posicionamiento (COT)", "flujos_etf": "Flujos ETF (GLD + GLDM, 13 s)", "bancos_c": "Bancos centrales (FMI)"}

AYUDA = {
    "puntuacion": "Media de los 6 componentes, de −1 a +1. Por encima de 0, viento a favor; por debajo, en contra. "
                  "Es contexto: el backtest muestra que no predice la rentabilidad del oro.",
    "tendencia": "Precio de GLD frente a su media de 40 semanas (≈200 sesiones). Por encima, a favor; por debajo, en contra.",
    "dolar": "Dólar amplio de la Fed (FRED DTWEXBGS), cambio en 13 semanas con 1 semana de retraso de publicación. "
             "Si el dólar baja, a favor; si sube, en contra.",
    "tipo_real": "Tipo real a 10 años (bonos TIPS, FRED DFII10), cambio en 13 semanas. Solo cuenta si en los últimos "
                 "2 años el oro ha reaccionado de verdad al tipo real (t de la beta por debajo de −2). Desde 2022 casi nunca.",
    "posicion": "Posición neta de los fondos (managed money) en el COT de la CFTC, en % del interés abierto. "
                "z-score de 3 años: por encima de +1,5 está saturado (en contra); por debajo de −1,5, limpio (a favor).",
    "flujos_etf": "Toneladas de oro en los ETFs GLD y GLDM de SPDR (GLDM desde 2018), cambio en 13 semanas con 1 semana de retraso. Entradas, a favor; salidas, en contra. No es el total mundial de ETFs, que solo publica el WGC.",
    "bancos_c": "Compras de oro declaradas al FMI por los bancos centrales (2 meses de retraso). Suma de 6 meses frente a "
                "su media de 5 años. Ojo: desde 2022 solo se declara un tercio de lo que estima el WGC.",
    "oficial": "Media de los 6 componentes, de −1 a +1, al último cierre semanal (viernes): por encima de 0, viento a "
               "favor; por debajo, en contra. Es la lectura que usa el backtest. Contexto: no predice la rentabilidad del oro.",
    "provisional": "Lectura provisional: las mismas reglas con los datos disponibles hoy (precio del último cierre diario). "
                   "Puede cambiar hasta el cierre del viernes, cuando pasa a ser la oficial. El COT y el FMI no cambian a diario.",
    "regimen": "Regresión de 104 semanas: rentabilidad semanal del oro frente a cambios del tipo real y del dólar. "
               "R² = cuánto explican juntos (0 a 1). t = fuerza de cada efecto; por debajo de −2 es significativo.",
    "brecha": "Cuánto se separa el oro (deflactado por IPC) de lo que justificarían tipo real y dólar según el modelo "
              "2006-2021. Desde 2022 la explica sobre todo la compra de bancos centrales. No es una señal de 'caro'.",
    "g_lectura": "Arriba: precio semanal del oro; cada punto lleva el color y la forma de la lectura de esa semana "
                 "(▲ verde a favor, ▼ rojo en contra, ● gris neutral). Abajo: la puntuación semana a semana.",
    "g_regimen": "Arriba: R² móvil del régimen (cuánto explican tipo real y dólar). Abajo: brecha frente al modelo. "
                 "La línea discontinua marca marzo de 2022, cuando se rompe la relación clásica.",
    "g_backtest": "Qué habría pasado con 1 USD desde 2009 siguiendo cada regla: invertido en GLD cuando la regla está a "
                  "favor y en letras del Tesoro si no. Incluye 5 pb de coste por cada cambio. Escala logarítmica.",
    "t_backtest": "Rent./año: rentabilidad anual compuesta. Caída máx.: peor caída desde máximos. Sharpe: rentabilidad "
                  "extra por unidad de riesgo. Acierto: % de operaciones ganadoras. Ganancia/pérdida: ganancia media "
                  "frente a pérdida media.",
}


def info(clave):
    return f'<span class="i" tabindex="0" aria-label="{AYUDA[clave]}">i<span class="tip">{AYUDA[clave]}</span></span>'


def lectura_txt(c, d):
    return {
        "tendencia": f"{es(d.vs_media40_pct, 1, True)}% vs media",
        "dolar": f"{es(d.dolar_13s_pct, 1, True)}%",
        "tipo_real": f"{es(d.tipo_real_13s_pp, 2, True)} pp · t beta {es(d.t_beta_real_bt)}" + ("" if d.t_beta_real_bt < -2 else " (no cuenta)"),
        "posicion": f"z {es(d.z_cot, 2, True)} · neto {es(d.mm_pct_oi, 0)}% del interés abierto",
        "flujos_etf": f"{es(d.gld_ton_13s, 0, True)} t · {es(d.gld_toneladas, 0)} t en GLD + GLDM",
        "bancos_c": f"{es(d.bc_declarado_6m_t, 0, True)} t declaradas en 6 meses",
    }[c]


def viento(v):
    if pd.isna(v):
        return "sin dato", NEUTRO
    return ("▲ a favor", FAVOR) if v > 0 else ("▼ en contra", CONTRA) if v < 0 else ("● neutral", NEUTRO)


def html(s, det, bt, estado_fuentes, fecha_dato, prov=None, oro_hoy=None):
    u = s.dropna(subset=["puntuacion"]).iloc[-1]
    d = det.loc[u.name]
    pv, pc = viento(u.puntuacion)
    filas = ""
    for c in ETIQ:
        t, col = viento(u[c])
        tp, cp = viento(prov[0][c]) if prov is not None else ("—", NEUTRO)
        filas += (f"<tr><td>{ETIQ[c]} {info(c)}</td><td class='num'>{lectura_txt(c, d)}</td>"
                  f"<td style='color:{col}'>{t}</td><td style='color:{cp}'>{tp}</td></tr>")
    if prov is not None:
        pu, pd_ = prov
        ppv, ppc = viento(pu.puntuacion)
        card_prov = (f"<div class='card'><div class='lbl'>Provisional · datos al {fecha_dato} {info('provisional')}</div>"
                     f"<div class='big' style='color:{ppc}'>{es(pu.puntuacion, 2, True)}</div>"
                     f"<div class='mini' style='color:{ppc}'>{ppv}</div></div>")
    else:
        card_prov = (f"<div class='card'><div class='lbl'>Provisional {info('provisional')}</div>"
                     f"<div class='mid' style='color:{SUB}'>= oficial</div><div class='mini'>semana recién cerrada</div></div>")
    oro_val, oro_fecha = oro_hoy if oro_hoy is not None else (d.oro, u.name.date())
    reg_txt = "manda el tipo real" if d.regimen_t_real < -2 else "el tipo real no explica el oro"
    bt_rows = "".join(
        f"<tr><td>{k}</td><td class='num'>{es(v['cagr_pct'])}%</td><td class='num'>{es(v['max_dd_pct'])}%</td>"
        f"<td class='num'>{es(v['sharpe'], 2)}</td><td class='num'>{v['operaciones']}</td>"
        f"<td class='num'>{'' if v['acierto_pct'] is None or v['operaciones'] < 2 else str(v['acierto_pct']) + '%'}</td>"
        f"<td class='num'>{'' if v['ganancia_perdida'] is None else es(v['ganancia_perdida'], 2)}</td></tr>"
        for k, v in bt.items())
    fuentes = " · ".join(f"{k}: {v}" for k, v in estado_fuentes.items())
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gold Watch · fase del oro · SoyRGB</title><link rel="icon" href="favicon.png">
<meta property="og:title" content="Gold Watch · fase del oro"><meta property="og:image" content="lectura.png">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
:root{{--bg:{BG};--panel:{PANEL};--linea:{LINEA};--txt:{TXT};--sub:{SUB};--nar:{NARANJA};--rojo:{ROJO}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--txt);font-family:Inter,system-ui,sans-serif;line-height:1.5}}
.franja{{height:4px;background:linear-gradient(90deg,var(--nar),var(--rojo))}}
.wrap{{max-width:1000px;margin:0 auto;padding:26px 20px 40px}}
header{{display:flex;align-items:center;gap:14px;flex-wrap:wrap}} header img{{width:46px;height:46px}}
h1{{font-family:'Space Grotesk',Inter,sans-serif;font-size:28px;margin:0;letter-spacing:-.3px}}
.ver{{font-family:'JetBrains Mono',monospace;font-size:12px;color:var(--nar);border:1px solid var(--nar);border-radius:999px;padding:1px 9px}}
.sub{{color:var(--sub);font-size:13.5px;margin:6px 0 22px}}
.hero{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:20px}}
.card{{background:var(--panel);border:1px solid var(--linea);border-radius:12px;padding:14px 16px}}
.lbl{{color:var(--sub);font-size:12.5px;display:flex;align-items:center;gap:6px}}
.big{{font-family:'JetBrains Mono',monospace;font-size:40px;font-weight:600;line-height:1.15}}
.mid{{font-family:'Space Grotesk',Inter,sans-serif;font-size:26px;font-weight:700;line-height:1.3}}
.mini{{font-size:13.5px;color:var(--sub);margin-top:2px}}
h2{{font-family:'Space Grotesk',Inter,sans-serif;font-size:19px;margin:30px 0 8px;display:flex;align-items:center;gap:8px}}
table{{border-collapse:collapse;width:100%;font-size:14.5px;background:var(--panel);border:1px solid var(--linea);border-radius:12px;overflow:visible}}
td,th{{border-bottom:1px solid var(--linea);padding:9px 12px;text-align:left}} tr:last-child td{{border-bottom:0}}
th{{color:var(--sub);font-weight:500;font-size:12.5px}} .num{{font-family:'JetBrains Mono',monospace;font-size:13.5px}}
img.g{{width:100%;border:1px solid var(--linea);border-radius:12px;margin:4px 0 6px}}
.nota{{color:var(--sub);font-size:12.5px}} a{{color:var(--nar)}}
.i{{position:relative;display:inline-flex;align-items:center;justify-content:center;width:17px;height:17px;border-radius:50%;
  border:1px solid var(--sub);color:var(--sub);font:600 11px/1 'Space Grotesk',sans-serif;cursor:help;flex:none;vertical-align:middle}}
.i:hover,.i:focus{{border-color:var(--nar);color:var(--nar);outline:none}}
.tip{{display:none;position:absolute;z-index:10;left:50%;top:24px;transform:translateX(-50%);width:300px;max-width:80vw;
  background:#222228;color:var(--txt);border:1px solid var(--linea);border-left:3px solid var(--nar);border-radius:8px;
  padding:10px 12px;font:400 12.8px/1.45 Inter,sans-serif;text-align:left;box-shadow:0 8px 24px rgba(0,0,0,.5)}}
.i:hover .tip,.i:focus .tip{{display:block}}
footer{{margin-top:30px;padding-top:14px;border-top:1px solid var(--linea);display:flex;gap:12px;align-items:center;flex-wrap:wrap}}
footer img{{width:26px;height:26px}}
</style></head><body><div class="franja"></div><div class="wrap">
<header><img src="logo.png" alt="SoyRGB"><h1>Gold Watch</h1><span class="ver">v{VERSION}</span></header>
<div class="sub">Panel de fase del oro · contexto, no señal de entrada · se actualiza cada día hábil tras el cierre de Nueva York · actualizado {gen}</div>
<div class="hero">
<div class="card"><div class="lbl">Oficial · cierre del {u.name.date()} {info('oficial')}</div><div class="big" style="color:{pc}">{es(u.puntuacion, 2, True)}</div><div class="mini" style="color:{pc}">{pv}</div></div>
{card_prov}
<div class="card"><div class="lbl">Oro · cierre del {oro_fecha}</div><div class="mid" style="font-family:'JetBrains Mono',monospace">{es(oro_val, 0)} $/oz</div><div class="mini">{es(100 * (oro_val / d.oro - 1), 1, True)}% desde el viernes</div></div>
</div>
<table><tr><th>Componente</th><th>Dato (cierre semanal)</th><th>Oficial</th><th>Hoy (provisional)</th></tr>{filas}</table>
<h2>Régimen y brecha</h2>
<table><tr><td>Régimen (104 semanas) {info('regimen')}</td><td class="num">R² {es(d.regimen_r2, 2)} · t dólar {es(d.regimen_t_dolar)} · t tipo real {es(d.regimen_t_real)}</td><td>{reg_txt}</td></tr>
<tr><td>Brecha frente al modelo 2006-2021 {info('brecha')}</td><td class="num">{es(d.brecha_pct, 0, True)}%</td><td>demanda que la macro no explica</td></tr></table>
<h2>Oro y lectura semanal {info('g_lectura')}</h2><img class="g" src="lectura.png" alt="Oro y puntuación Gold Watch">
<h2>Régimen y brecha en el tiempo {info('g_regimen')}</h2><img class="g" src="regimen.png" alt="Régimen y brecha">
<h2>Backtest desde 2009 {info('t_backtest')}</h2>
<table><tr><th>Estrategia</th><th>Rent./año</th><th>Caída máx.</th><th>Sharpe</th><th>Operaciones</th><th>Acierto</th><th>Ganancia/pérdida</th></tr>{bt_rows}</table>
<h2>Crecimiento de 1 USD {info('g_backtest')}</h2><img class="g" src="backtest.png" alt="Backtest">
<p class="nota">Lo que hay que saber: la puntuación no predice la rentabilidad del oro (correlación con la rentabilidad a 1, 4 y 12 semanas ≈ 0; Sharpe indistinguible de señales aleatorias con la misma exposición). Sirve como contexto y para recortar caídas, a cambio de algo de rentabilidad. Reglas fijadas antes de ver resultados; código abierto.</p>
<p class="nota">Fuentes: SPDR (GLD y GLDM), FRED (DFII10, DTWEXBGS, CPIAUCSL, DTB3), CFTC COT desagregado (088691), FMI (reservas de oro declaradas). Último dato de precio: {fecha_dato}. Estado de descarga: {fuentes}. Datos: <a href="gold_watch.json">gold_watch.json</a> · <a href="historico.csv">historico.csv</a></p>
<footer><img src="logo.png" alt=""><span class="nota">Gold Watch v{VERSION} · Rafa González Bautista · @rafauskiv · soyrgb.com · No es asesoramiento financiero.</span></footer>
</div></body></html>"""
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    return u, d


def discord(u, d):
    url = os.environ.get("GOLDWATCH_DISCORD_WEBHOOK")
    if not url:
        return
    lin = "\n".join(f"{ETIQ[c]}: {viento(u[c])[0]} ({lectura_txt(c, d)})" for c in ETIQ)
    msg = (f"**Gold Watch v{VERSION} · semana al {u.name.date()}**\nPuntuación: **{es(u.puntuacion, 2, True)}** ({viento(u.puntuacion)[0]})\n{lin}\n"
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
    ult_dato = sp.index.max()
    oro_hoy = (float(sp.oro.dropna().iloc[-1]), sp.oro.dropna().index[-1].date())
    # semana en curso (sin cerrar): lectura provisional con los datos de hoy
    abiertas = s.index[s.index > ult_dato]
    prov = None
    if len(abiertas) and pd.notna(s.loc[abiertas[0], "puntuacion"]):
        prov = (s.loc[abiertas[0]], det.loc[abiertas[0]])
    # oficial y backtest: solo semanas cerradas
    cerradas = s.index[s.index <= ult_dato]
    s, det, ret = s.loc[cerradas], det.loc[cerradas], ret.loc[cerradas]

    ini = s.dropna(subset=["puntuacion"]).index[0]
    cash = (w.tb / 100 / 52).shift(1).fillna(0).loc[ini:s.index[-1]]
    r_ = ret.loc[ini:]
    bt, eqs = {}, {}
    for nombre, pos, c in [("Comprar y mantener", pd.Series(1.0, index=r_.index), NEUTRO),
                           ("Gold Watch (puntuación > 0)", (s.puntuacion.loc[ini:] > 0).astype(float), NARANJA),
                           ("Solo tendencia (40 s)", (s.tendencia.loc[ini:] > 0).astype(float), "#5B8DEF")]:
        bt[nombre], eq = backtest(pos, r_, cash)
        eqs[nombre] = (eq, c)

    # los gráficos solo cambian con cada cierre semanal: no se regeneran a diario (repositorio más ligero)
    previo = DOCS / "gold_watch.json"
    try:
        pj = json.loads(previo.read_text(encoding="utf-8")) if previo.exists() else {}
    except ValueError:
        pj = {}
    pngs = all((DOCS / f).exists() for f in ("lectura.png", "regimen.png", "backtest.png"))
    if not (pngs and pj.get("semana") == str(s.index[-1].date()) and pj.get("version") == VERSION):
        graficos(s, det, eqs)
    u, d = html(s, det, bt, estado, ult_dato.date(), prov, oro_hoy)
    # sin series en bruto de SPDR (sus condiciones prohíben redistribuirlas): solo derivados
    hist = det.drop(columns=["oro", "gld", "gld_toneladas"]).join(s.add_prefix("s_")).loc["2006":]
    hist.round(4).to_csv(DOCS / "historico.csv")
    out = {"version": VERSION, "semana": str(u.name.date()), "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "puntuacion": round(float(u.puntuacion), 3),
           "componentes": {c: (None if pd.isna(u[c]) else int(u[c])) for c in ETIQ},
           "detalle": {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in d.items()},
           "provisional": None if prov is None else {
               "datos_al": str(ult_dato.date()), "puntuacion": round(float(prov[0].puntuacion), 3),
               "componentes": {c: (None if pd.isna(prov[0][c]) else int(prov[0][c])) for c in ETIQ}},
           "oro_ultimo_cierre": {"fecha": str(oro_hoy[1]), "usd_oz": round(oro_hoy[0], 2)},
           "backtest": bt, "fuentes": estado}
    (DOCS / "gold_watch.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if datetime.now(timezone.utc).weekday() == 5:   # Discord solo con la lectura oficial del sábado
        discord(u, d)
    print(json.dumps({k: out[k] for k in ("semana", "puntuacion", "componentes")}, ensure_ascii=False))
    print("backtest:", json.dumps(bt, ensure_ascii=False))


if __name__ == "__main__":
    main()
