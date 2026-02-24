README — EDA World Indicators (2000–2018)

1) Objetivo
- Construir un mini-proyecto de EDA (Pandas) reproducible para el dataset "world_indicators_data.csv":
  limpieza, creación de características (features) y visualizaciones.

2) Dataset
- Fuente: Kaggle (Exploring World Economies: Global Currency Data)
- Archivo: data/raw/world_indicators_data.csv (separador "|")
- Ventana temporal: 2000–2018
- Entidad: país-año (panel)

Variables clave (input)
- Categóricas: country_name, country_code, region, incomegroup
- Numéricas: GDP, GDP per capita, esperanza de vida, mortalidad infantil, % internet,
  natalidad, mortalidad, densidad, desempleo

3) Preguntas (guion del EDA) + hipótesis
Q1) Riqueza vs salud
- H1: A mayor GDP per capita (log_gdp_pc), mayor esperanza de vida.
- H2: A mayor GDP per capita (log_gdp_pc), menor mortalidad infantil.

Q2) Mejora en esperanza de vida
- H3: Entre 2000–2018 algunos países presentan mejoras muy destacadas (outliers).

Q3) Brecha regional (GDP per capita)
- H4: Hay países que se separan mucho de la media de su región (gdp_pc_region_gap),
      tanto por arriba como por abajo.

Q4) Digitalización
- H5: El % de uso de Internet crece de forma sostenida y el crecimiento anual (internet_yoy_pp)
      tiende a desacelerar en países cercanos a la saturación.

Q5) Demografía
- H6: El crecimiento natural (natalidad - mortalidad) suele ser mayor en países de menores ingresos
      y menor (o negativo) en países de altos ingresos.

4) Data issues & fixes (criterio: “máxima honestidad”)
- Valores faltantes: interpolación lineal SOLO dentro de cada país (limit_area='inside').
  -> No se imputan bordes (inicio/fin) porque implicaría extrapolar.
  -> No se imputan valores entre países/regiones.
- Países con series 100% vacías en variables core: se eliminan para evitar NaNs “imposibles”.
- Nota: debido a la imputación honesta, algunas variables pueden quedar vacías en el último año (caso típico de borde).
  Las visualizaciones seleccionan automáticamente el año más reciente con suficiente cobertura cuando el año preferido falla.

5) Pipeline (responsabilidades claras)
raw -> cleaning -> features -> export (CSV)

- src/io.py: lectura/escritura
- src/cleaning.py: limpieza + filtro 2000–2018 + imputación + filtro de países inválidos
- src/features.py: construcción de features
- src/viz.py: funciones de gráficos (NO leen archivos; solo grafican si les pasas un DataFrame)
- main.py: pipeline corto end-to-end -> genera el CSV procesado
- make_figures.py: carga el CSV procesado y genera:
  - figuras en reports/figures/*.png
  - resumen en reports/summary.txt

6) Features creadas
- natural_increase_per_1000 = birth_rate - death_rate
- log_gdp_pc = log(1 + gdp_per_capita)
- gdp_pc_yoy_pct = variación % anual de gdp_per_capita
- internet_yoy_pp = variación anual en puntos porcentuales del % internet
- lifeexp_change_since_first = cambio vs el primer año disponible por país
- gdp_pc_region_gap = gdp_pc - media regional (mismo año)
- gdp_pc_roll3 = media móvil 3 años de gdp_pc

7) Conclusiones (snapshot de la última ejecución)
Estos resultados se generan al ejecutar:
- python make_figures.py
y quedan documentados en reports/summary.txt.

(Nota: el “año usado” puede no ser 2018 si la cobertura es insuficiente; se elige automáticamente el más reciente viable.)

Ejemplos típicos de salida:
- Riqueza vs salud:
  * Pearson r(log_gdp_pc, life_expectancy) alto y positivo (mejor salud con mayor renta)
  * Pearson r(log_gdp_pc, infant_mortality) alto en negativo (menos mortalidad con mayor renta)

- Mejora en esperanza de vida (top/bottom):
  * Países con mayores mejoras desde su primer año disponible (outliers positivos)
  * Algunos casos con empeoramiento (outliers negativos, posibles conflictos/crisis/rupturas)

- Brecha regional GDP pc:
  * Outliers positivos: países muy por encima de su media regional
  * Outliers negativos: países por debajo de su media regional

- Digitalización:
  * % Internet crece y el YoY (p.p.) tiende a bajar cuando se acerca a saturación.

- Demografía:
  * IncomeGroups altos tienden a valores bajos/negativos en crecimiento natural.
  * IncomeGroups bajos tienden a crecimiento natural alto.

8) Estructura del proyecto
project/
├── main.py
├── make_figures.py
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── eda.ipynb
├── reports/
│   ├── figures/
├── src/
│   ├── __init__.py
│   ├── init.py
│   ├── io.py
│   ├── cleaning.py
│   ├── features.py
│   ├── viz.py
│   └── utils.py
├── README.txt
└── requirements.txt

9) Cómo ejecutar
1) Instalar dependencias:
   pip install -r requirements.txt
   (si vas a usar el notebook: pip install jupyter)

2) Ejecutar pipeline (genera CSV procesado):
   python main.py

   - CSV: data/processed/world_indicators_2000_2018_features.csv

3) Generar visualizaciones + resumen (PNGs + summary):
   python make_figures.py

   - Figuras: reports/figures/*.png

4) Notebook (EDA interactivo):
   Abrir notebooks/eda.ipynb
   - El notebook carga el CSV procesado y puede ejecutar el guion completo usando src/viz.py.