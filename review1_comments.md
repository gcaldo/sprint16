# Review 1 comments

Source: `forecast_es_review1.ipynb` (Dot, iteration 1).

Legend from the review: red = must fix to approve; yellow = optional improvement; green = done well.

Responses for items already handled are in the table. The M2 / M3 / M5 plan is in the section after the tables. Those three items stay open until that plan is implemented.

## Must fix

| ID | Location | Reviewer comment | Response |
|----|----------|------------------|----------|
| M1 | Opening summary | Debes corregir para aprobar: la conclusión del análisis califica la serie como estable a pesar de su clara tendencia ascendente y de residuos cada vez más dispersos. | Rewrote the EDA remarks as a factual description. “Stable” had been meant for the repeating seasonal shape. The series mean rises from March to August, and the decomposition residual widens in August, so the series is non-stationary and the residual is not white noise. |
| M2 | Opening summary | Debes corregir para aprobar: es necesario probar y comparar distintos hiperparámetros en los modelos, no una única configuración fija por modelo. | Planned, not implemented. Short chronological grid for RandomForest and GradientBoosting. See “M2 / M3 / M5 solution”. |
| M3 | Opening summary | Debes corregir para aprobar: la elección del modelo final debe basarse en los datos de validación, no en las métricas del conjunto de prueba. | Planned, not implemented. Choose the forecast from validation scores. The test set scores the selected models once. See “M2 / M3 / M5 solution”. |
| M4 | After EDA remarks (cell 17) | Señalas una tendencia al alza (el panel de tendencia sube de ~50 a ~170) y aun así llamas al proceso 'estable'. Una media cambiante implica no estacionariedad, y los residuos de agosto se ensanchan, por lo que no son ruido blanco. Revisa la estacionariedad y haz que tu conclusión coincida con los gráficos. | Same correction as M1. The 168-hour trend starts near 50 and ends near 162. Monthly residual standard deviation stays near 20 through June and rises in August. The remarks now state the changing mean and the wider August residual spread. |
| M5 | After section 8 trees (cell 33) | Cada modelo usa una única configuración fija (`TREE_CONSTRAINTS`), y la validación solo compara RandomForest con GradientBoosting; no se varía ningún hiperparámetro. Hay que probar y comparar distintos hiperparámetros en un segmento de validación cronológico. Revisa la búsqueda de hiperparámetros e informa qué valores funcionan mejor. | Same plan as M2. The validation table will show every grid row and name the winning values. See “M2 / M3 / M5 solution”. |
| M6 | After section 9 evaluation (cell 36) | Eliges LinearRegression usando el MAD en horas pico y la máxima subestimación del conjunto de prueba; `keep_linear_as_core` incluso lanza un error si los números de prueba no coinciden. El conjunto de prueba solo debe dar una puntuación final e imparcial; elegir con él hace que esa puntuación sea optimista. ¿Qué datos podrían guiar esta elección en su lugar? | Same plan as M3. The choice will use the last 10% of train. `keep_linear_as_core` will stop reading test metrics. See “M2 / M3 / M5 solution”. |

## Improvement suggestion

| ID | Location | Reviewer comment | Response |
|----|----------|------------------|----------|
| I1 | After title (cell 2) | Elimina las referencias a `uml/activity.puml` y `forecast.py`; el lector no puede verlos. Indica en su lugar el objetivo de RMSE ≤ 48. | Planned, not applied. In the title cell of `forecast.ipynb` and `forecast_es.ipynb`, remove the sentences that point to `uml/activity.puml` and `forecast.py`. Keep the activity order. Add one sentence that the contractual goal is test RMSE ≤ 48. English replacement for the two removed sentences: “The contractual goal is test RMSE ≤ 48 on the chronological final 10% of hours.” Spanish replacement: “El objetivo contractual es RMSE ≤ 48 en el último 10 % cronológico de las horas.” |
| I2 | After setup (cell 5) | Elimina las funciones auxiliares sin usar, como `write_decision_log` y `_run_body`, y lee `/datasets/taxi.csv`; una configuración más simple es más fácil de seguir. | Ignored. `write_decision_log` and `_run_body` are for our own pipeline record. We will not make a separate notebook version for this comment alone. The notebook keeps reading `datasets/taxi.csv` from the project root. |
| I3 | After section 6 baselines (cell 25) | Los errores al cuadrado hacen que los grandes fallos en horas pico pesen mucho en el RMSE, así que reformula esta afirmación; imprime el RMSE de entrenamiento en lugar de escribirlo directamente en el código. | Planned, not applied. We do not accept the claim that peak failures dominate RMSE. On train, volume peaks are about 13% of hours and DummySeasonal ordinary hours still hold 65% of squared error. The section 6 remarks will drop every dominance sentence, including “dominated by the bulk of ordinary hours” and “peak hours contribute little to RMSE.” They will state only the shortfall we can measure: RMSE is one average over all hours, so an RMSE inside 48 does not bound a single bad hour. DummySeasonal test RMSE is 39.59 and one test hour is still under-forecast by 175. Linear test RMSE is 35.26 and one test hour is still under-forecast by 147. Peak-hour MAD and max under-forecast report those misses. The baseline cell will print DummySeasonal train RMSE. If the remarks quote peak-hour MAD, that number will be printed too: the old 46.86 is stale after the fit-window cutoff, and the current train peak MAD is 37.43. The 175 under-forecast is unchanged. |
| I4 | After section 6 baselines (cell 27) | Las horas pico incluyen filas donde el error propio de cada modelo supera 50, por lo que los modelos se evalúan en horas distintas. Define los picos solo por volumen. | Accepted, not applied yet. Peak-hour MAD will use volume only: an hour is a peak when its volume is at least the fit-window cutoff. The `|error| > 50` clause leaves `evaluate`, so every model is scored on the same hours. This is step 1 of the M2 / M3 / M5 solution. The staffing override may still flag the next hour when the previous absolute residual exceeds 50. That mask is a staffing rule, not the peak-hour score. |
| I5 | After section 9 closing remarks (cell 38) | Indica desde el principio el RMSE final de prueba (35.26) frente al límite de 48; la mayor parte de este texto trata sobre anulaciones de personal que la tarea no pide. | Accepted and applied. The section 9 closing remarks now open with the final test RMSE, 35.26, against the limit of 48. The core-model remarks follow. The override remarks stay, and they come after that. |

## General comments

| ID | Location | Reviewer comment | Response |
|----|----------|------------------|----------|
| G1 | Opening summary | Aspectos positivos: remuestreo limpio, variables de rezago sin fuga de datos, una división cronológica del 10 % y diagnósticos de residuos más allá del RMSE; tu RMSE de prueba de 35.26 es inferior a 48. | |
| G2 | Opening summary | Trabaja en estos tres puntos (M1–M3) y tu sólida base te llevará a superar la siguiente ronda. | |
| G3 | Opening summary | Siguiente paso: revisar los comentarios del notebook, actualizar el código y reenviar el proyecto. | |
| G4 | After load (cell 10) | Validar las columnas, los nulos y la cuadrícula completa de 10 minutos al cargar permite detectar problemas de datos de forma temprana. | |
| G5 | After resample (cell 13) | Sumar (no promediar) el número de pedidos por hora es lo correcto para una variable de conteo. | |
| G6 | After features (cell 20) | `shift(1)` antes de `rolling(24)` mantiene la hora objetivo fuera de su propia ventana, evitando la fuga de datos. | |
| G7 | After chronological split (cell 23) | Tomar el último 10 % en orden temporal, sin mezclar los datos, evita filtrar el futuro en el entrenamiento. | |
| G8 | After linear residual plots (cell 30) | Graficar los residuos más allá del RMSE reveló una dispersión creciente y sesgo, un buen hábito de validación. | |
| G9 | After RMSE gate (cell 41) | La comprobación explícita del RMSE de prueba frente a 48, con un mensaje claro de aprobado/fallido, verifica el requisito clave. | |

## M2 / M3 / M5 solution

Status: agreed plan. Not implemented yet, except the scoring cutoff already taken from the pre-validation fit window (D18).

### Seven steps

1. Fix the peak-hour definition so a peak is volume only. Every model is then scored on the same hours.
2. Keep the chronological splits. The last 10% of the hourly series is test. The last 10% of train is validation. The fit window is the earlier part of train.
3. Declare a small grid for RandomForest and GradientBoosting. LinearRegression stays one unregularized model. The four dummies stay untrained baselines.
4. Fit every candidate on the fit window only: the dummies, LinearRegression, and each RandomForest and GradientBoosting grid row. Score all of them on the validation slice.
5. Select from those validation scores. Pick the winning RandomForest settings, the winning GradientBoosting settings, and the model that will be reported as the forecast.
6. Refit the selected models on the full train set.
7. Evaluate those refit models on the test set once. The RMSE gate uses that test score.

Validation scores must come from models that never saw the validation hours. Fitting on all of train and then scoring validation is not a holdout. The test set stays closed until after selection.

### Selection rule

Write the rule down before reading the validation table. Rank candidates by validation peak-hour MAD, then validation RMSE, then validation max positive residual. The lowest row is the reported forecast. Residual fan, curvature, and skew stay recorded warnings. They do not choose the model, and they are not rechecked against the test set.

The validation table shows every candidate. The test table reports the selected forecast, the validation-winning RandomForest and GradientBoosting configurations, and the dummy baselines. Grid rows that lost stay on the validation table only.

### Working grid

Current locked settings stay inside the grid, so the search can keep them or replace them. Other tree settings stay at the current `TREE_CONSTRAINTS` values. `random_state` stays 42. The search is a manual loop on the chronological validation slice. Default shuffled cross-validation is not used.

| Model | Varied settings | Fixed settings |
|---|---|---|
| RandomForest | `max_depth` 4, 6, 8; `min_samples_leaf` 10, 20, 40 | `n_estimators` 200, `max_features` sqrt |
| GradientBoosting | `max_depth` 2, 3, 4; `learning_rate` 0.05, 0.08, 0.10 | `n_estimators` 150, `min_samples_leaf` 20, `subsample` 0.8 |
| LinearRegression | none | unregularized OLS |
| Dummies | none | median, lag-1, lag-24, lag-168 |

That is 9 RandomForest rows and 9 GradientBoosting rows.

### Design changes required

Already in place:

- The scoring peak cutoff is the 90th percentile of hourly orders on the pre-validation fit window. This run’s cutoff is 122. The full-series 90th percentile of 143 is descriptive only. See D18.

Still required:

- Peak-hour definition. `evaluate` currently marks a peak when volume is at least the cutoff **or** that model’s absolute error exceeds 50. The error clause has to go. Peak-hour MAD then uses the same hours for every model: hours whose volume is at least the fit-window cutoff. I4 is this same change.
- Model choice. `keep_linear_as_core` currently keeps LinearRegression only when its test-set peak-hour MAD and max under-forecast are not worse than the other scored models, and it raises if that check fails. That check has to move to the validation ranking above. The test set reports the selected forecast. It does not reopen the choice.
- Search scope. `select_tree` currently fits one fixed RandomForest and one fixed GradientBoosting. It has to fit the grid, print every validation row, and name the winning values.
- Fit window versus full train. Candidates used for selection are fit on the fit window. After selection, the selected models are refit on all of train before the test score.
- What the test set is allowed to see. Today every model, and Linear+lag1, is scored on test before the core choice. After this plan, test scoring happens after selection, and only for the models named above.
- Written record. Scope item 4 still says the core model is kept from test-set secondaries. D2 still describes peaks as top-10% volume or absolute residual above 50. D14 still describes one fixed tree setting per family. D17 still keeps linear from test-set secondaries. Those entries need new decision-log rows once the code changes. The notebook text that chooses the core model from the test table has to match the validation choice.
- Staffing override. The override mask still flags an hour when the previous hour’s absolute residual exceeds 50. That rule is about whether to trust the next forecast. It is not the peak-hour score. It stays unless a later decision removes it. The peak-hour metric itself will not use that error cutoff.

### What this plan does not change yet

Hyperparameter search, validation-based model choice, and the volume-only peak definition are still code changes. Until those land, M2, M3, M5, and M6 remain open.
