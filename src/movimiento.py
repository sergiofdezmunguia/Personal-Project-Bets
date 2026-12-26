"""Fase 5: predecir el cierre de Pinnacle desde la instantánea de apertura (escalón 6 del plan).

La pregunta deja de ser «¿quién gana el partido?» y pasa a ser «¿hacia dónde se moverá la cuota?».
Si un modelo anticipa el cierre, apostar a la apertura cuando p̂_cierre · cuota − 1 > umbral da CLV
positivo aunque el modelo no gane al cierre en log loss.

Modelo: softmax con desplazamiento y etiquetas blandas,

    p̂_cierre = softmax(log p_apertura + b + Z·W),

donde p_apertura es la apertura de Pinnacle sin margen (potencia, la normalización de referencia
desde la fase 4), Z son variables conocidas en la apertura y el objetivo es la probabilidad de cierre
sin margen (entropía cruzada con etiqueta blanda = KL + constante). La columna del empate se fija a 0
(la softmax es invariante a sumar lo mismo a las tres clases). Con W = 0 y b = 0 el modelo es la
apertura: «el mercado no se mueve».

Variables (todas de la instantánea de apertura, que football-data recoge a la vez para todas las
casas, el martes o el viernes por la tarde):

- `mercado`: desacuerdo de la media y del máximo del mercado con Pinnacle, como log-cociente
  local/empate y visitante/empate: log(o_b,empate / o_b,c) − log(o_pin,empate / o_pin,c). No depende
  de cómo se reparta el margen.
- `mercado_modelo`: lo anterior más el desacuerdo de Dixon-Coles (ancla de apertura) con Pinnacle en
  la misma escala, y Elo y pi (diferencias), de la caché de variables de las fases 3 y 4.

Ninguna variable usa columnas de cierre (`*_close_*`). Hay test de mutación.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src import margin as mg

PROB = ["p_home", "p_draw", "p_away"]
SIDES = ("home", "draw", "away")
TRAIN_FROM = "2013/14"  # como la fase 3: Dixon-Coles empieza en 2013/14
METHOD = "potencia"  # normalización de referencia (fase 4, seleccion_fase4.json)
VARIANTS = ("mercado", "mercado_modelo")
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1)  # rejilla fijada antes de mirar


def _odds(df: pd.DataFrame, prefix: str) -> np.ndarray:
    return df[[f"{prefix}_{s}" for s in SIDES]].to_numpy(float, copy=True)


def _log_ratios(odds: np.ndarray) -> np.ndarray:
    """log(o_empate / o_c) = log(q_c / q_empate) para c = local y visitante: log-cociente de
    probabilidades implícitas frente al empate (invariante a un margen proporcional)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(odds[:, [1]] / odds[:, [0, 2]])


def open_probs(df: pd.DataFrame, method: str = METHOD) -> np.ndarray:
    return mg.normalize(_odds(df, "pin_open"), method)


def close_probs(df: pd.DataFrame, method: str = METHOD) -> np.ndarray:
    return mg.normalize(_odds(df, "pin_close"), method)


def features(df: pd.DataFrame, variant: str, X: pd.DataFrame | None = None) -> pd.DataFrame:
    """Variables de la apertura. `X` es la caché de variables de apertura de la fase 4 (misma fila
    que `df`); solo hace falta para `mercado_modelo`."""
    pin = _log_ratios(_odds(df, "pin_open"))
    out = {}
    for book in ("avg_open", "max_open"):
        d = _log_ratios(_odds(df, book)) - pin
        out[f"{book}_vs_pin_home"], out[f"{book}_vs_pin_away"] = d[:, 0], d[:, 1]
    if variant == "mercado_modelo":
        if X is None:
            raise ValueError("mercado_modelo necesita la caché de variables de apertura")
        dc = X[["dc_home", "dc_draw", "dc_away"]].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.log(dc[:, [0, 2]] / dc[:, [1]]) - pin  # pin = log(p_c / p_empate) de Pinnacle
        out["dc_vs_pin_home"], out["dc_vs_pin_away"] = d[:, 0], d[:, 1]
        out["elo_diff"] = X["elo_diff"].to_numpy(float)
        out["pi_diff"] = X["pi_diff"].to_numpy(float)
    elif variant != "mercado":
        raise ValueError(f"Variante desconocida: {variant}")
    return pd.DataFrame(out, index=df.index)


class OffsetSoftmaxSoft:
    """softmax(log p0 + b + Z·W) ajustada a etiquetas blandas con L2 en W (no en b).

    Las variables se estandarizan con la media y la desviación del entrenamiento."""

    def __init__(self, l2: float = 1e-3):
        self.l2 = l2

    @staticmethod
    def _probs(logit0: np.ndarray, Z: np.ndarray, theta: np.ndarray) -> np.ndarray:
        k = Z.shape[1]
        W = theta[: 2 * k].reshape(k, 2)
        b = theta[2 * k :]
        eta = logit0.copy()
        eta[:, [0, 2]] += Z @ W + b
        eta -= eta.max(axis=1, keepdims=True)
        e = np.exp(eta)
        return e / e.sum(axis=1, keepdims=True)

    def _loss_grad(self, theta, logit0, Z, T):
        P = self._probs(logit0, Z, theta)
        n, k = Z.shape
        loss = -(T * np.log(np.clip(P, 1e-15, None))).sum() / n
        R = (P - T)[:, [0, 2]] / n  # derivada respecto a eta de local y visitante
        gW = Z.T @ R
        gb = R.sum(axis=0)
        W = theta[: 2 * k]
        loss += self.l2 * (W @ W)
        grad = np.concatenate([gW.ravel() + 2 * self.l2 * W, gb])
        return loss, grad

    def fit(self, p_open: np.ndarray, Z: np.ndarray, p_close: np.ndarray) -> OffsetSoftmaxSoft:
        self.mu_ = Z.mean(axis=0)
        self.sd_ = Z.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        Zs = (Z - self.mu_) / self.sd_
        theta0 = np.zeros(2 * Z.shape[1] + 2)
        res = minimize(self._loss_grad, theta0, args=(np.log(p_open), Zs, p_close), jac=True,
                       method="L-BFGS-B", options={"maxiter": 500})  # fmt: skip
        self.theta_ = res.x
        return self

    def predict(self, p_open: np.ndarray, Z: np.ndarray) -> np.ndarray:
        return self._probs(np.log(p_open), (Z - self.mu_) / self.sd_, self.theta_)

    def coefficients(self, names: list[str]) -> pd.DataFrame:
        k = len(names)
        W = self.theta_[: 2 * k].reshape(k, 2)
        return pd.DataFrame(W, index=names, columns=["local", "visitante"])


def usable(df: pd.DataFrame, F: pd.DataFrame) -> np.ndarray:
    """Filas con apertura y variables completas (el cierre solo se exige para entrenar)."""
    ok = np.isfinite(_odds(df, "pin_open")).all(axis=1) & (_odds(df, "pin_open") > 1).all(axis=1)
    return ok & np.isfinite(F.to_numpy(float)).all(axis=1)


def walk_forward(df: pd.DataFrame, F: pd.DataFrame, seasons: list[str], l2: float,
                 method: str = METHOD) -> tuple[pd.DataFrame, dict]:  # fmt: skip
    """Para cada temporada S de `seasons`, entrena con TRAIN_FROM…S−1 y predice S.

    Devuelve las probabilidades de cierre previstas (NaN fuera de `seasons` o sin variables) y los
    coeficientes de cada ventana. El cierre de S nunca entra: solo se usa como objetivo de las
    temporadas anteriores."""
    out = pd.DataFrame(np.nan, index=df.index, columns=PROB)
    ok = usable(df, F)
    has_close = np.isfinite(_odds(df, "pin_close")).all(axis=1) & (_odds(df, "pin_close") > 1).all(axis=1)
    p0 = np.full((len(df), 3), np.nan)
    p0[ok] = open_probs(df[ok], method)
    coefs = {}
    for s in seasons:
        tr = ok & has_close & (df["season"] >= TRAIN_FROM).to_numpy() & (df["season"] < s).to_numpy()
        te = ok & (df["season"] == s).to_numpy()
        if not tr.any() or not te.any():
            continue
        pc = close_probs(df[tr], method)
        m = OffsetSoftmaxSoft(l2).fit(p0[tr], F.to_numpy(float)[tr], pc)
        out.loc[te, PROB] = m.predict(p0[te], F.to_numpy(float)[te])
        coefs[s] = m.coefficients(list(F.columns))
    return out, coefs


def kl(p_true: np.ndarray, p_hat: np.ndarray) -> np.ndarray:
    """KL(p_true ‖ p_hat) por fila: lo que le falta a p_hat para ser el cierre."""
    pt = np.clip(p_true, 1e-15, None)
    return (pt * (np.log(pt) - np.log(np.clip(p_hat, 1e-15, None)))).sum(axis=1)
