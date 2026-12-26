"""Fase 5: predecir el cierre de Pinnacle desde la apertura y medir el CLV que daría.

    python scripts/fase5_movimiento.py ajuste       # 2014/15–2016/17: elige L2 → seleccion_fase5.json
    python scripts/fase5_movimiento.py evaluacion   # 2017/18–2024/25 → docs/fase5-resultados.md

Opción `--registro RUTA`: registro de experimentos alternativo. El oficial
(`experiments/registro.jsonl`) exige `src/` y `scripts/` commiteados; antes del commit se usa uno
provisional, y tras el commit se repite contra el oficial.

- **Ajuste.** Rejilla fijada antes de mirar (`movimiento.LAMBDAS`) para cada variante
  (`movimiento.VARIANTS`). Cada temporada de 2014/15–2016/17 se predice con un modelo entrenado en
  2013/14…S−1. Regla: menor KL medio frente al cierre de Pinnacle sin margen (potencia).
- **Evaluación.** Las variantes elegidas, por ventanas en 2017/18–2024/25: (1) cuánto del movimiento
  apertura → cierre explican (KL frente al cierre, Δ frente a «no se mueve»); (2) log loss del
  resultado frente a la apertura y el cierre; (3) CLV de apuestas planas a la apertura cuando
  p̂_cierre · cuota − 1 supera un umbral fijado de antemano (0, 2 % y 5 %), a la cuota de Pinnacle y,
  como cota superior no ejecutable, a la máxima del mercado. Control sin modelo: p̂_cierre = apertura.

2025/26 no se lee. La caché de variables de apertura es la de la fase 4 (`data/processed/`, fuera de git).
"""

from __future__ import annotations

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import clv as cl
from src import experiments as ex
from src import features as ft
from src import margin as mg
from src import metrics as mt
from src import movimiento as mv
from src import referencias as rf
from src.dixon_coles import DixonColes
from src.ratings import Elo, PiRating

RAW = ROOT / "data" / "raw" / "football-data"
SEL2 = ROOT / "experiments" / "seleccion.json"
SELECTION = ROOT / "experiments" / "seleccion_fase5.json"
REPORT = ROOT / "docs" / "fase5-resultados.md"
CACHE = ROOT / "data" / "processed"
DC_FROM = pd.Timestamp("2013-07-01")
TUNE_SEASONS = rf.TUNING[1:]  # 2013/14 solo entrena
THRESHOLDS = (0.0, 0.02, 0.05)  # fijados antes de mirar (los de la fase 4)
BOOKS = {"pinnacle": "pin_open", "max": "max_open"}
NAMES = {"apertura": "Apertura de Pinnacle (no se mueve)", "media": "Media del mercado en la apertura",
         "mercado": "Movimiento: mercado", "mercado_modelo": "Movimiento: mercado + modelo",
         "cierre": "Cierre de Pinnacle (oráculo)"}  # fmt: skip


def opening_features(df, n_jobs) -> pd.DataFrame:
    """Caché de variables con ancla de apertura (la misma que la fase 4)."""
    sel = json.loads(SEL2.read_text())["seleccion"]
    path = CACHE / f"fase4_X_apertura_{ex.data_hash(df)}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    t = time.time()
    X = ft.build(df, "apertura", elo=Elo(**sel["elo"]["parametros"]), pi=PiRating(**sel["pi"]["parametros"]),
                 dc=DixonColes(**sel["dixon_coles"]["parametros"]), dc_from=DC_FROM, n_jobs=n_jobs)  # fmt: skip
    print(f"variables de apertura: {X.shape[1]} columnas ({time.time() - t:.0f} s)", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    X.to_pickle(path)
    return X


def rnd(v):
    return [round(float(x), 6) for x in v] if isinstance(v, (list, tuple)) else round(float(v), 6)


def common_rows(df, preds: dict[str, np.ndarray], seasons) -> np.ndarray:
    ok = df["season"].isin(seasons).to_numpy().copy()
    for p in preds.values():
        ok &= np.isfinite(p).all(axis=1)
    return ok


# ----------------------------------------------------------------------------- ajuste


def run_tuning(df, X, registro: Path) -> None:
    h = ex.data_hash(df[df["season"] <= rf.TUNING[-1]])
    p_close = np.full((len(df), 3), np.nan)
    has = df[[f"pin_close_{s}" for s in mv.SIDES]].gt(1).all(axis=1).to_numpy()
    p_close[has] = mv.close_probs(df[has])
    preds = {}
    for v in mv.VARIANTS:
        F = mv.features(df, v, X)
        for lam in mv.LAMBDAS:
            preds[(v, lam)] = mv.walk_forward(df, F, TUNE_SEASONS, lam)[0].to_numpy(float)
    p_open = np.full((len(df), 3), np.nan)
    p_open[mv.usable(df, mv.features(df, "mercado"))] = mv.open_probs(df[mv.usable(df, mv.features(df, "mercado"))])
    ok = common_rows(df, preds | {"apertura": p_open, "cierre": p_close}, TUNE_SEASONS)
    base = float(mv.kl(p_close[ok], p_open[ok]).mean())
    ex.log("mov_apertura", "ajuste", {}, {"kl": rnd(base), "n": int(ok.sum())}, h, path=registro,
           notes=f"fase 5; referencia sin movimiento; {TUNE_SEASONS[0]}–{TUNE_SEASONS[-1]}")  # fmt: skip
    print(f"apertura (no se mueve): KL {base:.6f}  n={ok.sum()}")
    scores = {}
    for (v, lam), p in preds.items():
        k = float(mv.kl(p_close[ok], p[ok]).mean())
        scores[(v, lam)] = k
        ex.log(f"mov_{v}", "ajuste", {"l2": lam}, {"kl": rnd(k), "kl_explicado": rnd(1 - k / base), "n": int(ok.sum())},
               h, path=registro, notes=f"fase 5; ajuste {TUNE_SEASONS[0]}–{TUNE_SEASONS[-1]}")  # fmt: skip
        print(f"{v:15s} l2={lam:g}: KL {k:.6f} ({1 - k / base:+.1%} del movimiento)")
    sel = {v: min((lam for vv, lam in scores if vv == v), key=lambda lam, v=v: scores[(v, lam)]) for v in mv.VARIANTS}
    SELECTION.write_text(json.dumps({
        "regla": "mínimo KL medio frente al cierre de Pinnacle (potencia) en 2014/15–2016/17",
        "hash_datos": h, "fecha": date.today().isoformat(), "kl_apertura": rnd(base),
        "kl": {f"{v}|{lam:g}": rnd(k) for (v, lam), k in scores.items()},
        "seleccion": {v: {"l2": lam} for v, lam in sel.items()},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # fmt: skip
    print(f"Elegido: {sel} → {SELECTION.relative_to(ROOT)}")


# ----------------------------------------------------------------------------- evaluación


def ci(m, k):
    return f"{m[k]:+.5f} [{m[k + '_ic'][0]:+.5f}, {m[k + '_ic'][1]:+.5f}]"


def run_evaluation(df, X, registro: Path, n_boot: int) -> None:
    sel = json.loads(SELECTION.read_text())["seleccion"]
    h = ex.data_hash(df)
    ev = rf.EVALUATION
    preds, coefs = {}, {}
    for v in mv.VARIANTS:
        p, c = mv.walk_forward(df, mv.features(df, v, X), ev, sel[v]["l2"])
        preds[v], coefs[v] = p.to_numpy(float), c
    ok_open = mv.usable(df, mv.features(df, "mercado"))
    p_open = np.full((len(df), 3), np.nan)
    p_open[ok_open] = mv.open_probs(df[ok_open])
    has_c = df[[f"pin_close_{s}" for s in mv.SIDES]].gt(1).all(axis=1).to_numpy()
    p_close = np.full((len(df), 3), np.nan)
    p_close[has_c] = mv.close_probs(df[has_c])
    p_avg = mg.normalize(df[[f"avg_open_{s}" for s in mv.SIDES]].to_numpy(float), mv.METHOD)
    allp = {"apertura": p_open, "media": p_avg, **preds, "cierre": p_close}
    ok = common_rows(df, allp, ev)
    sub = df[ok]
    week = sub["date"].dt.strftime("%G-%V").to_numpy()
    y = mt.outcome_index(sub["result"])
    pc = p_close[ok]

    # (1) movimiento y (2) resultado
    series = {}
    for k, p in allp.items():
        series[f"{k}|kl"] = mv.kl(pc, p[ok])
        series[f"{k}|logloss"] = mt.log_loss(p[ok], y)
    for k in allp:
        series[f"{k}|d_kl_apertura"] = series[f"{k}|kl"] - series["apertura|kl"]
        series[f"{k}|d_ll_cierre"] = series[f"{k}|logloss"] - series["cierre|logloss"]
        series[f"{k}|d_ll_apertura"] = series[f"{k}|logloss"] - series["apertura|logloss"]
    b = mt.cluster_bootstrap(series, week, n_boot=n_boot)
    res = {k: {} for k in allp}
    for key, row in b.iterrows():
        name, met = key.split("|")
        res[name][met], res[name][met + "_ic"] = row["media"], [row["ic_inf"], row["ic_sup"]]
    base = res["apertura"]["kl"]
    for k in allp:
        res[k]["explicado"] = 1 - res[k]["kl"] / base
        res[k]["ece"] = mt.ece(allp[k][ok], y)
        if k in ("apertura", "cierre"):
            continue
        ex.log(f"mov_{k}", "evaluacion", {"l2": sel[k]["l2"]} if k in sel else {},
               {m: rnd(res[k][m]) for m in res[k]} | {"n": int(ok.sum()), "semanas": len(set(week))}, h,
               path=registro, notes=f"fase 5; evaluación {ev[0]}–{ev[-1]}; movimiento y log loss")  # fmt: skip

    by_season = []
    for s in ev:
        m = (sub["season"] == s).to_numpy()
        row = {"Temporada": s, "N": int(m.sum()), "KL apertura": series["apertura|kl"][m].mean()}
        for v in mv.VARIANTS:
            row[NAMES[v] + " (% explicado)"] = 1 - series[f"{v}|kl"][m].mean() / row["KL apertura"]
        row["Media del mercado (% explicado)"] = 1 - series["media|kl"][m].mean() / row["KL apertura"]
        by_season.append(row)

    # (3) CLV
    anchor = ft.opening_anchor(sub["date"])
    snaps = pd.concat([cl.history_snapshots(sub, anchor),
                       cl.history_snapshots(sub, anchor, open_prefix="max_open", close_prefix="max_close", book="max")],
                      ignore_index=True)  # fmt: skip
    dec = anchor.dt.tz_localize("UTC").to_numpy()
    wk = dict(zip(sub["match_id"], week, strict=True))
    result = dict(zip(sub["match_id"], sub["result"].map({"H": "home", "D": "draw", "A": "away"}), strict=True))
    clv_rows = []
    for v in ("apertura", *mv.VARIANTS, "cierre"):
        p = pd.DataFrame(allp[v][ok], index=sub["match_id"].to_numpy(), columns=mv.PROB)
        p["decision_utc"] = dec
        for book in BOOKS:
            for thr in THRESHOLDS:
                bets, _ = cl.simulate(snaps, p, bet_book=book, close_book="pinnacle", threshold=thr, method=mv.METHOD)
                won = (bets["outcome"] == bets["event_key"].map(result)).to_numpy()
                s = cl.summarize(bets, bets["event_key"].map(wk).to_numpy(), n_boot=n_boot, won=won)
                s |= {"modelo": v, "casa": book, "umbral": thr}
                clv_rows.append(s)
                if v != "cierre":  # el oráculo es un control de la tubería, no una variante
                    ex.log(f"clv_mov_{v}", "evaluacion", {"umbral": thr, "casa": book, "normalizacion_cierre": mv.METHOD},
                           {k: rnd(s[k]) for k in s if k in ("n", "semanas", "clv_pos", "ev_medio", "clv_ev", "clv_ev_ic",
                                                             "roi", "roi_ic")}, h, path=registro,
                           notes="fase 5; CLV histórico, apuestas planas a la apertura")  # fmt: skip
                print(f"CLV {v:15s} {book:8s} u={thr}: n={s['n']} clv={s.get('clv_ev', float('nan')):+.4f}", flush=True)

    write_report(res, by_season, clv_rows, coefs, sel, int(ok.sum()), len(set(week)), h, registro)


def write_report(res, by_season, clv_rows, coefs, sel, n, weeks, h, registro) -> None:
    order = ["apertura", "media", *mv.VARIANTS, "cierre"]
    t1 = ["| Predicción del cierre | KL frente al cierre (×10³) | Δ KL vs apertura (×10³) [IC 95 %] | % del movimiento explicado |",
          "|---|---|---|---|"]  # fmt: skip
    for k in order:
        r = res[k]
        d = (f"{r['d_kl_apertura'] * 1e3:+.4f} [{r['d_kl_apertura_ic'][0] * 1e3:+.4f}, {r['d_kl_apertura_ic'][1] * 1e3:+.4f}]"
             if k != "apertura" else "—")  # fmt: skip
        t1.append(f"| {NAMES[k]} | {r['kl'] * 1e3:.4f} | {d} | {r['explicado']:.1%} |")
    t2 = ["| Modelo | Log loss | Δ vs cierre [IC 95 %] | Δ vs apertura [IC 95 %] | ECE |", "|---|---|---|---|---|"]
    for k in order:
        r = res[k]
        t2.append(f"| {NAMES[k]} | {r['logloss']:.5f} | {ci(r, 'd_ll_cierre') if k != 'cierre' else '—'} | "
                  f"{ci(r, 'd_ll_apertura') if k != 'apertura' else '—'} | {r['ece']:.4f} |")  # fmt: skip
    t3 = ["| Temporada | N | KL apertura (×10³) | " + " | ".join(k for k in by_season[0] if "%" in k) + " |",
          "|---|---|---|" + "---|" * sum("%" in k for k in by_season[0])]  # fmt: skip
    for r in by_season:
        t3.append(f"| {r['Temporada']} | {r['N']} | {r['KL apertura'] * 1e3:.4f} | "
                  + " | ".join(f"{r[k]:.1%}" for k in r if "%" in k) + " |")  # fmt: skip
    t4 = ["| Modelo | Cuota tomada | Umbral | Apuestas | CLV [IC 95 %] | % CLV > 0 | ROI plano [IC 95 %] |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for s in clv_rows:
        casa = "Pinnacle" if s["casa"] == "pinnacle" else "máxima (no ejecutable)"
        if s["n"] == 0:
            t4.append(f"| {NAMES[s['modelo']]} | {casa} | {s['umbral']:.0%} | 0 | — | — | — |")
            continue
        t4.append(f"| {NAMES[s['modelo']]} | {casa} | {s['umbral']:.0%} | {s['n']} | "
                  f"{s['clv_ev']:+.2%} [{s['clv_ev_ic'][0]:+.2%}, {s['clv_ev_ic'][1]:+.2%}] | {s['clv_pos']:.0%} | "
                  f"{s['roi']:+.1%} [{s['roi_ic'][0]:+.1%}, {s['roi_ic'][1]:+.1%}] |")  # fmt: skip
    last = rf.EVALUATION[-1]
    t5 = []
    for v in mv.VARIANTS:
        t5.append(f"**{NAMES[v]}** (L2 = {sel[v]['l2']:g}; variables estandarizadas, columna del empate = 0):\n")
        c = coefs[v][last]
        t5 += ["| Variable | Local | Visitante |", "|---|---|---|"]
        t5 += [f"| `{i}` | {r['local']:+.4f} | {r['visitante']:+.4f} |" for i, r in c.iterrows()]
        t5.append("")
    rows = len(ex.read(registro)) if registro.exists() else 0
    text = f"""# Fase 5: predecir el cierre desde la apertura (resultados generados)

Generado con `scripts/fase5_movimiento.py evaluacion` el {date.today().isoformat()}. Solo agregados.
Hash de los datos: `{h}`. Registro: `{registro.relative_to(ROOT)}` ({rows} filas). Lectura en
[`movimiento.md`](movimiento.md).

Evaluación {rf.EVALUATION[0]}–{last}: {n} partidos con todas las predicciones, {weeks} semanas. Cada
temporada se predice con un modelo entrenado en {mv.TRAIN_FROM}…S−1. Cierre y apertura sin margen con
potencia. IC 95 % por bootstrap de semanas.

## 1. ¿Cuánto del movimiento apertura → cierre se anticipa?

KL(cierre ‖ predicción) medio: 0 sería clavar el cierre. «% explicado» = 1 − KL / KL de la apertura.

{chr(10).join(t1)}

Por temporada:

{chr(10).join(t3)}

## 2. Log loss del resultado

{chr(10).join(t2)}

## 3. CLV de apuestas simuladas a la apertura

Una apuesta plana por partido al resultado de mayor p̂_cierre · cuota − 1, si supera el umbral. CLV
frente al cierre de Pinnacle sin margen (potencia). La cuota máxima del mercado es una cota superior:
mezcla muchas casas, varias sin licencia en España, y puede llevar cuotas obsoletas. El cierre como
predicción es un control de la tubería (fuga deliberada): debe dar CLV positivo.

{chr(10).join(t4)}

## 4. Coeficientes del último modelo ({last})

{chr(10).join(t5)}
"""
    REPORT.write_text(text, encoding="utf-8")
    print(f"Informe en {REPORT.relative_to(ROOT)}")


def main(argv=None) -> int:
    from threadpoolctl import threadpool_limits

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modo", choices=["ajuste", "evaluacion"])
    ap.add_argument("--datos", type=Path, default=RAW)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--registro", type=Path, default=ex.REGISTRY)
    args = ap.parse_args(argv)
    registro = args.registro.resolve()
    with threadpool_limits(1, user_api="blas"):
        df = rf.load_history(args.datos)
        X = opening_features(df, args.jobs)
        if len(X) != len(df):
            raise ValueError("La caché de variables no corresponde a estos datos")
        print(f"{len(df)} partidos, {df['season'].min()} → {df['season'].max()}")
        if args.modo == "ajuste":
            run_tuning(df, X, registro)
        else:
            run_evaluation(df, X, registro, args.boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
