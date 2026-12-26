# Fase 5: ¿se puede anticipar hacia dónde se mueve la cuota?

Escalón 6 del plan y recomendación de la auditoría de la fase 4: si ningún modelo gana al cierre,
la pregunta útil es si alguno **anticipa el movimiento apertura → cierre**. Eso bastaría para tener
CLV positivo apostando a la apertura. Cifras completas en [`fase5-resultados.md`](fase5-resultados.md).

**Estado: provisional.** El código está sin commitear, así que el registro oficial lo rechaza y
las filas están en `experiments/registro_provisional_fase5.jsonl`. Tras el commit hay que repetir
`ajuste` y `evaluacion` contra el registro oficial. Pendiente de pasar por `backtest-auditor`.

## Planteamiento

- **Objetivo:** la probabilidad de cierre de Pinnacle sin margen (potencia), no el resultado.
- **Modelo:** softmax con desplazamiento, `p̂_cierre = softmax(log p_apertura + b + Z·W)`, ajustada a
  etiquetas blandas (`src/movimiento.py`). Con W = 0 y b = 0 es «el mercado no se mueve». Es lineal
  a propósito: con un movimiento tan ruidoso, un modelo flexible solo añadiría varianza y más
  variantes al recuento.
- **Variables, todas de la instantánea de apertura** (football-data recoge todas las casas a la vez,
  martes o viernes por la tarde):
  - `mercado`: desacuerdo de la media y de la máxima del mercado con Pinnacle, en log-cociente frente
    al empate. No depende de cómo se reparta el margen.
  - `mercado_modelo`: lo anterior más el desacuerdo de Dixon-Coles con Pinnacle y Elo y pi (caché de
    variables con ancla de apertura de la fase 4).
- **Temporadas:** como la fase 3. Ajuste de L2 en 2014/15–2016/17 (rejilla de 4 valores fijada antes
  de mirar; regla: menor KL frente al cierre). Evaluación por ventanas en 2017/18–2024/25 con un
  modelo por temporada entrenado en 2013/14…S−1. 2025/26 no se lee.
- **Antifuga** (`tests/test_movimiento.py`, 11 tests): alterar las cuotas de cierre no cambia ninguna
  variable; un mutante que usa el cierre como variable falla esa comprobación; alterar el cierre de
  la temporada evaluada o de las siguientes no cambia sus predicciones, y el de las anteriores sí.
  Hallazgo al escribirlos: multiplicar todo el cierre por un mismo factor **no** detecta la fuga,
  porque los log-cocientes no lo ven. La mutación tiene que ser distinta por resultado.

## Resultado (2017/18–2024/25, 26.660 partidos, 350 semanas)

1. **El movimiento es casi imprevisible con información pública de la apertura.** Los modelos
   reducen la distancia al cierre de forma significativa, pero mínima: un 0,7 % (`mercado`) y un
   0,9 % (`mercado_modelo`) del KL entre apertura y cierre, con el IC lejos de 0. Por temporadas, de
   −0,1 % a 1,8 %, y más alto en 2017/18–2018/19, como el residuo de la fase 4.
2. **La media del mercado no adelanta a Pinnacle: lo empeora** (−1,5 %, y −4 % a −5 % en
   2022/23–2023/24). Pinnacle lidera y las casas recreativas van detrás.
3. **Acercarse un poco al cierre no mejora el log loss del resultado.** `mercado_modelo` queda
   +0,00012 [+0,00001, +0,00022] peor que la apertura. No es una deriva media: los términos b son
   ≈ −0,005 y, solos, dejan el log loss igual que la apertura. La causa está sin aislar. Lo que se
   anticipa del movimiento es tan poco que no aporta información útil sobre el resultado.
4. **CLV a la cuota de Pinnacle: no hay apuestas.** El movimiento previsto casi nunca supera el
   margen (12 y 84 apuestas con umbral 0; ninguna con 2 % o 5 %). Es el mismo muro que tenían los
   residuos de la fase 4.
5. **El único CLV positivo viene de comparar precios, no del modelo.** Apostando a la cuota máxima
   del mercado **sin ningún modelo** (p̂ = apertura de Pinnacle), el CLV es +1,45 % [+1,32 %,
   +1,58 %] en 20.469 apuestas. El ROI es +0,6 % [−1,4 %, +2,4 %], indistinguible de 0. Los modelos
   lo suben poco y en otras apuestas (+1,63 % en 18.644), sin comparación emparejada. **No es
   ejecutable:** la máxima combina decenas de casas, muchas sin licencia en España, y en el 25 % de
   los partidos sus cuotas suman menos de 1, un arbitraje que delata cuotas obsoletas o erróneas.
6. **Control de la tubería:** con el cierre como predicción (fuga deliberada), el CLV sale +5,6 %
   con un 100 % de apuestas con CLV positivo. La tubería detecta valor cuando existe.

**Conclusión:** la apertura de Pinnacle ya contiene casi toda la información pública que tenemos.
Lo que mueve la cuota después (alineaciones, lesiones, dinero informado) no está en estos datos. La
puerta de la fase 4 (≥ 1.000 apuestas con el IC del CLV > 0 en un operador legal) sigue lejos.

## Qué podría venir después (decisión de Sergio)

- **Comparar precios solo en casas con licencia DGOJ.** bet365, bwin y William Hill tienen columnas
  propias de apertura y cierre en los CSV de football-data (`B365*`, `BW*`, `WH*`); sus licencias
  están por verificar. Hoy `src/football_data.py` no las carga. Es la versión
  ejecutable del punto 5, y pregunta si comparar precios en casas legales da CLV.
- **Prueba final en 2025/26, una sola vez**, con el modelo de la fase 3 congelado. Cierra la
  historia del portfolio. Pinnacle de cierre solo cubre ~50 % de esa temporada: la referencia
  tendría que ser Betfair Exchange o la parte con Pinnacle, y hay que fijarla **antes** de abrirla.
- **Dar el proyecto por cerrado como resultado negativo** bien medido y pulir el README.
