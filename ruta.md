# Project Charter: Credit Default Risk Scoring & Explainability

> **Rol de supervisión:** Asesoría y auditoría técnica. El proyecto se desarrolla de forma autónoma y se valida por checkpoints al cierre de cada sprint.

---

## 1. Definición del Proyecto

* **Nombre sugerido:** *Credit Default Risk Scoring & Explainability* (Scoring de Riesgo Crediticio e Interpretabilidad).
* **Contexto de negocio:** Una institución financiera necesita mejorar su proceso de originación de crédito. Aprobar a clientes de alto riesgo genera pérdidas por morosidad (*default*), mientras que rechazar a buenos pagadores representa costo de oportunidad (intereses perdidos).
* **Objetivo principal:** Construir un análisis exploratorio profundo y un modelo predictivo *end-to-end* en JupyterLab capaz de estimar la probabilidad de que un solicitante sufra un impago grave en los próximos 2 años, traduciendo los resultados en **reglas de decisión e insights accionables** para negocio.
* **Fuente y alcance de datos:** Dataset **Give Me Some Credit** de Kaggle, trabajando exclusivamente con **`cs-training.csv`** (150,000 registros etiquetados con 1 variable objetivo y 10 variables predictoras). Como **`cs-test.csv`** no incluye la etiqueta objetivo para evaluar métricas localmente, las particiones de entrenamiento y evaluación se crearán a partir de `cs-training.csv`.
* **Stack esperado:** Python, JupyterLab, Pandas, NumPy, Matplotlib/Seaborn, Scikit-learn (más XGBoost/LightGBM si se decide comparar ensambles) y SHAP para interpretabilidad.
* **Criterio de éxito del portafolio:** No gana el proyecto que saque 0.01 más de métrica, sino el que demuestre **rigor en la limpieza**, **prevención de fugas de datos**, **criterio financiero en la elección de métricas/umbral** y **claridad ejecutiva en el `README.md`**.

### Diccionario de variables

| Variable | Rol | Descripción |
| :--- | :--- | :--- |
| `SeriousDlqin2yrs` | Objetivo (`0`/`1`) | El cliente cayó en mora de 90 días o más en los últimos 2 años. |
| `RevolvingUtilizationOfUnsecuredLines` | Predictora | Saldo total en tarjetas y líneas personales sin garantía dividido entre el límite total. |
| `age` | Predictora | Edad del solicitante en años. |
| `NumberOfTime30-59DaysPastDueNotWorse` | Predictora | Veces con atraso de 30–59 días (sin empeorar) en los últimos 2 años. |
| `DebtRatio` | Predictora | Pagos mensuales de deuda, pensión y gastos de vida divididos entre el ingreso bruto mensual. |
| `MonthlyIncome` | Predictora | Ingreso mensual reportado. |
| `NumberOfOpenCreditLinesAndLoans` | Predictora | Número de créditos y líneas abiertas (préstamos a plazo, tarjetas, etc.). |
| `NumberOfTimes90DaysLate` | Predictora | Veces con atraso de 90 días o más. |
| `NumberRealEstateLoansOrLines` | Predictora | Préstamos hipotecarios e inmobiliarios activos. |
| `NumberOfTime60-89DaysPastDueNotWorse` | Predictora | Veces con atraso de 60–89 días (sin empeorar) en los últimos 2 años. |
| `NumberOfDependents` | Predictora | Dependientes económicos del solicitante (sin incluirse a sí mismo). |

---

## 2. Estructura Recomendada del Repositorio

```text
credit-default-risk-scoring/
├── data/               # cs-training.csv (o enlace a Kaggle si prefieres no subirlo)
├── notebooks/          # Notebooks numerados por fase
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda_business_insights.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_modeling_shap.ipynb
├── img/                # Gráficas clave exportadas en PNG (para README y portafolio)
├── .gitignore          # Ignorar .ipynb_checkpoints/, venv/, __pycache__/, .env
├── requirements.txt    # Librerías usadas
└── README.md           # Resumen ejecutivo del proyecto
```

---

## 3. Hoja de Ruta por Sprints

| Sprint | Fase | Entregable principal | Checkpoint de supervisión |
| :--- | :--- | :--- | :--- |
| **Sprint 0** | Setup y Arquitectura | Repo Git inicializado + estructura + entorno | Estructura limpia y `.gitignore` correcto |
| **Sprint 1** | Calidad y Limpieza | `01_data_cleaning.ipynb` | Auditoría de reglas de limpieza e imputación |
| **Sprint 2** | Análisis Exploratorio (EDA) | `02_eda_business_insights.ipynb` + gráficas en `img/` | Validación de hallazgos e hipótesis de riesgo |
| **Sprint 3** | Preprocesamiento y Features | Pipeline / `03_feature_engineering.ipynb` | Revisión anti-*data leakage* y split |
| **Sprint 4** | Modelado y Explicabilidad | `04_modeling_shap.ipynb` | Auditoría de métricas, umbral y SHAP |
| **Sprint 5** | Cierre y Portafolio | `README.md` ejecutivo + push final + tarjeta web | Verificación final de veracidad de conclusiones |

---

### Sprint 0 — Setup, Entorno y Arquitectura del Repositorio
* **Objetivo:** Preparar un entorno reproducible antes de tocar una sola fila de datos.
* **Entregables (*Definition of Done*):**
  * [ ] Repositorio local y remoto en GitHub con ramas o commits ordenados.
  * [ ] Carpetas `data/`, `notebooks/`, `img/` (y opcionalmente `src/`).
  * [ ] Entorno virtual aislado.
  * [ ] `requirements.txt` inicial.
  * [ ] `.gitignore` (incluyendo `.ipynb_checkpoints/`, entornos virtuales y caché).
  * [ ] `README.md` borrador con el planteamiento del problema.

### Sprint 1 — Auditoría de Calidad y Limpieza de Datos
* **Objetivo:** Entender qué trae realmente el archivo crudo, documentar cada defecto y decidir (con justificación) cómo tratarlo sin borrar información valiosa a ciegas.
* **Entregables:**
  * [ ] Notebook `01_data_cleaning.ipynb`.
  * [ ] Dataset limpio/auditable (o función de limpieza documentada).
* **Preguntas a responder con los datos:**
  1. ¿El CSV incluye alguna columna índice o identificador innecesario al cargarlo? ¿Los tipos de datos coinciden con el diccionario?
  2. ¿Existen filas duplicadas? Si las hay, ¿podrían ser personas distintas con el mismo perfil o errores reales de registro? ¿Qué impacto tiene conservarlas vs. eliminarlas?
  3. ¿Qué variables tienen valores nulos y qué porcentaje representan sobre el total? **Pregunta clave:** ¿la ausencia de dato es aleatoria o el índice de impago (`SeriousDlqin2yrs`) cambia según si el dato falta o no?
  4. ¿Hay valores físicamente imposibles, inconsistentes o sospechosos de ser códigos de error/centinelas en `age`, en los tres conteos de morosidad histórica o en `NumberOfDependents`?
  5. En `RevolvingUtilizationOfUnsecuredLines` y `DebtRatio`, ¿tienen sentido los valores máximos? ¿Qué ocurre con `DebtRatio` en los registros donde `MonthlyIncome` es nulo o cero?
  6. ¿Por qué imputarías una variable con mediana, cero, una categoría/bandera indicadora o eliminando registros? ¿Qué sesgo introduce cada opción?

### Sprint 2 — Análisis Exploratorio de Datos (EDA)
* **Objetivo:** Descubrir patrones reales de morosidad antes de entrenar ningún algoritmo y generar visualizaciones listas para negocio.
* **Entregables:**
  * [ ] Notebook `02_eda_business_insights.ipynb`.
  * [ ] 2 o 3 gráficas exportadas a `img/` (con títulos claros, ejes legibles y formato limpio).
* **Preguntas a responder con los datos:**
  1. ¿Cuál es la distribución exacta de `SeriousDlqin2yrs`? Dado ese balance, ¿por qué un modelo ingenuo podría lograr una exactitud (*Accuracy*) altísima siendo completamente inútil?
  2. ¿Cómo cambia la tasa de morosidad según la edad (`age`) y según tramos de `MonthlyIncome`? ¿El riesgo es lineal o existen curvas/tramos críticos?
  3. ¿Cuál es el comportamiento del impago a medida que aumenta `RevolvingUtilizationOfUnsecuredLines`? ¿Existe algún punto de quiebre claro?
  4. ¿Qué relación hay entre la cantidad de líneas de crédito abiertas (`NumberOfOpenCreditLinesAndLoans` / préstamos inmobiliarios) y la mora? ¿Tener más productos abiertos siempre significa más riesgo o hay perfiles "saludables"?
  5. Al analizar la matriz de correlación y las relaciones entre los tres conteos de atraso (`30-59`, `60-89` y `90+` días), ¿qué redundancias o riesgos de multicolinealidad observas?
  6. Si hoy tuvieras que escribir **una sola regla manual** (*if/else*) sin machine learning para detectar clientes riesgosos, ¿qué variable y corte usarías? (Referencia intuitiva).

### Sprint 3 — Ingeniería de Variables y Preparación para Modelado
* **Objetivo:** Transformar los datos respetando la separación estricta entre entrenamiento y prueba para no inflar resultados artificialmente.
* **Entregables:**
  * [ ] Notebook `03_feature_engineering.ipynb` (o pipeline reproducible).
  * [ ] Particiones de datos estratificadas listas para modelado.
  * [ ] Nuevas variables justificadas por criterio financiero.
* **Preguntas a responder con los datos:**
  1. ¿En qué momento exacto haces el `train/test split` respecto a la imputación de nulos, el recorte de *outliers* y el escalado? ¿Por qué el orden cambia la honestidad del experimento?
  2. ¿Conviene usar un *split* estratificado? ¿Qué pasaría si haces un *split* aleatorio simple?
  3. ¿Qué variables derivadas (*features* de negocio) puedes crear combinando las columnas existentes? (Ej.: consolidar historial de atrasos, crear banderas de ausencia de dato, ratios de carga financiera por dependiente o indicadores de concentración de deuda).
  4. ¿Tu métrica mejora al mantener variables en bruto o al aplicar transformaciones (como logaritmos o *clipping* para colas extremas) pensando en modelos lineales frente a modelos basados en árboles?

### Sprint 4 — Modelado, Evaluación y Explicabilidad
* **Objetivo:** Construir un modelo base comprensible, compararlo contra al menos una alternativa más potente, elegir el umbral operativo y explicar el *porqué* de las predicciones.
* **Entregables:**
  * [ ] Notebook `04_modeling_shap.ipynb`.
  * [ ] Tabla comparativa de modelos y curvas de evaluación.
  * [ ] Análisis de umbral de decisión y gráficas de explicabilidad (SHAP o equivalente).
* **Preguntas a responder con los datos:**
  1. ¿Cuál es el rendimiento de tu modelo base (ej. Regresión Logística) frente a un modelo más complejo (ej. Random Forest o XGBoost/LightGBM) usando validación cruzada estratificada?
  2. ¿Por qué evaluar con **ROC-AUC** y **PR-AUC** (*Precision-Recall*) es más revelador aquí que mirar solo *Accuracy* o *F1* con el umbral por defecto (`0.50`)?
  3. ¿Hay señales de sobreajuste (*overfitting*) comparando el desempeño en *train* contra *validation/test*?
  4. Desde el punto de vista del banco, ¿qué cuesta más dinero: un **Falso Negativo** (prestarle a alguien que cae en mora) o un **Falso Positivo** (rechazar a un buen pagador)? Si mueves el umbral de decisión, ¿qué compromiso eliges y por qué?
  5. Según SHAP (o coeficientes/importancias), ¿cuáles son las 3–5 variables que más empujan el riesgo al alza y a la baja? ¿Coinciden con lo que viste en el EDA o hay alguna sorpresa?
  6. Tomando un cliente real del set de prueba clasificado como alto riesgo y uno de bajo riesgo, ¿cómo le explicarías a un oficial de crédito en lenguaje no técnico por qué el modelo tomó esa decisión?

### Sprint 5 — Documentación Ejecutiva y Publicación en Portafolio
* **Objetivo:** Empaquetar el proyecto para que un reclutador entienda tu valor en menos de 60 segundos.
* **Entregables:**
  * [ ] Ejecución limpia de todos los notebooks (`Kernel -> Restart Kernel and Run All Cells` sin errores ni salidas gigantes).
  * [ ] `README.md` final con: problema de negocio, stack, hallazgos cuantificados, gráficas incrustadas de `img/`, comparación de modelos, limitaciones honestas del dataset y recomendaciones accionables.
  * [ ] Push limpio a GitHub.
  * [ ] Actualización de la tarjeta correspondiente en el portafolio web (y enlaces opcionales a `nbviewer` / Colab).
* **Preguntas finales de cierre:**
  1. ¿Cuáles son las **limitaciones reales** de estos datos y de tu modelo si un banco quisiera ponerlo en producción mañana? (Ej.: antigüedad del dataset, variables ausentes como estabilidad laboral o monto del préstamo, sesgo de registros faltantes).
  2. Si tuvieras una versión `2.0`, ¿qué siguiente paso técnico o de negocio implementarías? (Ej.: *scorecard* en puntos estilo FICO con WOE/IV, monitoreo de *data drift* o API).

---

## 4. Protocolo de Revisiones

Para cada checkpoint o al finalizar un sprint, comparte:
1. **Hallazgos o conclusiones en viñetas** (con los números exactos obtenidos).
2. **Decisiones tomadas y justificación** (ej. tratamiento de valores atípicos o elección de métrica/umbral).
3. **Capturas, salidas resumidas o métricas clave** para auditar cálculos y descartar fugas de datos o sesgos.