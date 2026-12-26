# Fase 5: predecir el cierre desde la apertura (resultados generados)

Generado con `scripts/fase5_movimiento.py evaluacion` el 2026-12-23. Solo agregados.
Hash de los datos: `3e3b9ea6a34b8bf2`. Registro: `experiments/registro_provisional_fase5.jsonl` (51 filas). Lectura en
[`movimiento.md`](movimiento.md).

Evaluación 2017/18–2024/25: 26660 partidos con todas las predicciones, 350 semanas. Cada
temporada se predice con un modelo entrenado en 2013/14…S−1. Cierre y apertura sin margen con
potencia. IC 95 % por bootstrap de semanas.

## 1. ¿Cuánto del movimiento apertura → cierre se anticipa?

KL(cierre ‖ predicción) medio: 0 sería clavar el cierre. «% explicado» = 1 − KL / KL de la apertura.

| Predicción del cierre | KL frente al cierre (×10³) | Δ KL vs apertura (×10³) [IC 95 %] | % del movimiento explicado |
|---|---|---|---|
| Apertura de Pinnacle (no se mueve) | 2.9854 | — | 0.0% |
| Media del mercado en la apertura | 3.0289 | +0.0435 [+0.0293, +0.0572] | -1.5% |
| Movimiento: mercado | 2.9631 | -0.0223 [-0.0277, -0.0170] | 0.7% |
| Movimiento: mercado + modelo | 2.9574 | -0.0280 [-0.0355, -0.0204] | 0.9% |
| Cierre de Pinnacle (oráculo) | 0.0000 | -2.9854 [-3.1127, -2.8747] | 100.0% |

Por temporada:

| Temporada | N | KL apertura (×10³) | Movimiento: mercado (% explicado) | Movimiento: mercado + modelo (% explicado) | Media del mercado (% explicado) |
|---|---|---|---|---|---|
| 2017/18 | 3377 | 2.6552 | 1.5% | 1.6% | 0.3% |
| 2018/19 | 3368 | 2.7456 | 1.4% | 1.8% | 1.1% |
| 2019/20 | 3124 | 3.1511 | 0.9% | 1.1% | -0.8% |
| 2020/21 | 3376 | 3.4647 | 0.7% | 0.6% | -0.1% |
| 2021/22 | 3389 | 3.2438 | -0.1% | 0.2% | -2.0% |
| 2022/23 | 3392 | 2.9034 | 0.3% | 0.3% | -4.0% |
| 2023/24 | 3316 | 2.6175 | 0.4% | 0.4% | -4.8% |
| 2024/25 | 3318 | 3.1088 | 1.0% | 1.6% | -1.6% |

## 2. Log loss del resultado

| Modelo | Log loss | Δ vs cierre [IC 95 %] | Δ vs apertura [IC 95 %] | ECE |
|---|---|---|---|---|
| Apertura de Pinnacle (no se mueve) | 0.99704 | +0.00280 [+0.00180, +0.00378] | — | 0.0059 |
| Media del mercado en la apertura | 0.99722 | +0.00299 [+0.00197, +0.00394] | +0.00019 [-0.00003, +0.00039] | 0.0075 |
| Movimiento: mercado | 0.99711 | +0.00287 [+0.00188, +0.00384] | +0.00008 [-0.00001, +0.00015] | 0.0065 |
| Movimiento: mercado + modelo | 0.99715 | +0.00292 [+0.00192, +0.00390] | +0.00012 [+0.00001, +0.00022] | 0.0063 |
| Cierre de Pinnacle (oráculo) | 0.99424 | — | -0.00280 [-0.00378, -0.00180] | 0.0053 |

## 3. CLV de apuestas simuladas a la apertura

Una apuesta plana por partido al resultado de mayor p̂_cierre · cuota − 1, si supera el umbral. CLV
frente al cierre de Pinnacle sin margen (potencia). La cuota máxima del mercado es una cota superior:
mezcla muchas casas, varias sin licencia en España, y puede llevar cuotas obsoletas. El cierre como
predicción es un control de la tubería (fuga deliberada): debe dar CLV positivo.

| Modelo | Cuota tomada | Umbral | Apuestas | CLV [IC 95 %] | % CLV > 0 | ROI plano [IC 95 %] |
|---|---|---|---|---|---|---|
| Apertura de Pinnacle (no se mueve) | Pinnacle | 0% | 0 | — | — | — |
| Apertura de Pinnacle (no se mueve) | Pinnacle | 2% | 0 | — | — | — |
| Apertura de Pinnacle (no se mueve) | Pinnacle | 5% | 0 | — | — | — |
| Apertura de Pinnacle (no se mueve) | máxima (no ejecutable) | 0% | 20469 | +1.45% [+1.32%, +1.58%] | 60% | +0.6% [-1.4%, +2.4%] |
| Apertura de Pinnacle (no se mueve) | máxima (no ejecutable) | 2% | 7675 | +2.81% [+2.58%, +3.05%] | 66% | +1.7% [-2.1%, +5.7%] |
| Apertura de Pinnacle (no se mueve) | máxima (no ejecutable) | 5% | 1559 | +5.10% [+4.37%, +5.85%] | 70% | +0.3% [-11.2%, +12.3%] |
| Movimiento: mercado | Pinnacle | 0% | 12 | +0.44% [-5.07%, +7.51%] | 25% | -36.2% [-100.0%, +58.6%] |
| Movimiento: mercado | Pinnacle | 2% | 0 | — | — | — |
| Movimiento: mercado | Pinnacle | 5% | 0 | — | — | — |
| Movimiento: mercado | máxima (no ejecutable) | 0% | 18644 | +1.63% [+1.49%, +1.75%] | 61% | -0.4% [-2.4%, +1.7%] |
| Movimiento: mercado | máxima (no ejecutable) | 2% | 5451 | +3.37% [+3.09%, +3.67%] | 68% | +1.8% [-3.0%, +6.8%] |
| Movimiento: mercado | máxima (no ejecutable) | 5% | 913 | +6.59% [+5.63%, +7.59%] | 74% | +11.1% [-6.6%, +29.0%] |
| Movimiento: mercado + modelo | Pinnacle | 0% | 84 | -0.41% [-2.40%, +1.37%] | 45% | +8.3% [-18.7%, +36.3%] |
| Movimiento: mercado + modelo | Pinnacle | 2% | 0 | — | — | — |
| Movimiento: mercado + modelo | Pinnacle | 5% | 0 | — | — | — |
| Movimiento: mercado + modelo | máxima (no ejecutable) | 0% | 18925 | +1.58% [+1.45%, +1.70%] | 60% | -0.2% [-2.1%, +1.8%] |
| Movimiento: mercado + modelo | máxima (no ejecutable) | 2% | 5548 | +3.39% [+3.10%, +3.67%] | 69% | +3.7% [-0.8%, +8.2%] |
| Movimiento: mercado + modelo | máxima (no ejecutable) | 5% | 884 | +6.96% [+5.94%, +7.96%] | 76% | +6.7% [-9.4%, +24.8%] |
| Cierre de Pinnacle (oráculo) | Pinnacle | 0% | 20170 | +5.58% [+5.45%, +5.73%] | 100% | +5.0% [+2.9%, +7.2%] |
| Cierre de Pinnacle (oráculo) | Pinnacle | 2% | 14374 | +7.44% [+7.28%, +7.60%] | 100% | +7.0% [+4.3%, +9.8%] |
| Cierre de Pinnacle (oráculo) | Pinnacle | 5% | 7947 | +10.73% [+10.53%, +10.94%] | 100% | +11.6% [+7.6%, +15.6%] |
| Cierre de Pinnacle (oráculo) | máxima (no ejecutable) | 0% | 25728 | +7.13% [+6.99%, +7.30%] | 100% | +6.1% [+4.0%, +8.2%] |
| Cierre de Pinnacle (oráculo) | máxima (no ejecutable) | 2% | 21663 | +8.26% [+8.11%, +8.43%] | 100% | +7.3% [+5.0%, +9.6%] |
| Cierre de Pinnacle (oráculo) | máxima (no ejecutable) | 5% | 13566 | +11.11% [+10.92%, +11.32%] | 100% | +9.8% [+6.6%, +12.9%] |

## 4. Coeficientes del último modelo (2024/25)

**Movimiento: mercado** (L2 = 0.0001; variables estandarizadas, columna del empate = 0):

| Variable | Local | Visitante |
|---|---|---|
| `avg_open_vs_pin_home` | +0.0080 | +0.0075 |
| `avg_open_vs_pin_away` | +0.0016 | +0.0161 |
| `max_open_vs_pin_home` | +0.0031 | -0.0028 |
| `max_open_vs_pin_away` | -0.0016 | +0.0019 |

**Movimiento: mercado + modelo** (L2 = 0.001; variables estandarizadas, columna del empate = 0):

| Variable | Local | Visitante |
|---|---|---|
| `avg_open_vs_pin_home` | +0.0036 | +0.0026 |
| `avg_open_vs_pin_away` | +0.0035 | +0.0181 |
| `max_open_vs_pin_home` | +0.0050 | +0.0006 |
| `max_open_vs_pin_away` | -0.0032 | -0.0008 |
| `dc_vs_pin_home` | +0.0085 | +0.0061 |
| `dc_vs_pin_away` | +0.0032 | +0.0058 |
| `elo_diff` | -0.0054 | +0.0082 |
| `pi_diff` | +0.0029 | -0.0158 |

