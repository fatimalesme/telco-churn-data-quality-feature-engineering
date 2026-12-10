# Telco Customer Churn: Data Quality, Bias Audit & Feature Engineering

Análisis exploratorio de datos (EDA), auditoría de sesgos previos al modelado, detección de *Target Leakage* e ingeniería de características sobre el dataset público **Telco Customer Churn** (7.043 clientes), orientado a preparar datos fiables para modelos de predicción de abandono.

## Objetivo del proyecto
Evaluar la idoneidad y calidad de los datos históricos de clientes de telecomunicaciones antes de entrenar modelos supervisados, mitigando riesgos de fuga de información temporal y documentando disparidades demográficas.

## Hallazgos principales y pipeline aplicado
* **Calidad de datos (EDA):** Detección de 11 valores nulos ocultos bajo cadenas vacías en `TotalCharges` (correspondientes a altas recientes con `tenure = 0`) e imputación fundamentada en lógica de negocio.
* **Auditoría de Sesgos (Bias):** Evaluación previa al entrenamiento sobre la faceta `SeniorCitizen`, detectando desequilibrio muestral (`CI = 0.6757`) y una brecha de 18,08 puntos porcentuales en la tasa histórica de abandono (`DPL = -0.1808`, `JS = 0.0188`).
* **Detección de Target Leakage:** Auditoría mediante `ROC-AUC` univariante y control de disponibilidad temporal (`tenure` con `AUC = 0.7414` validado frente a variables posteriores al evento de baja).
* **Ingeniería de características:**
  1. Selección y limpieza de identificadores (`customerID`) y variables auxiliares.
  2. Conversión de tipos (`float64`) y codificación binaria (`1/0`).
  3. Creación de la variable derivada `NumServiciosExtra` (0 a 6 servicios contratados), demostrando que el abandono cae del **45,76%** (1 servicio) al **5,28%** (6 servicios).

## Tecnologías utilizadas
* **Lenguaje:** Python 3
* **Librerías:** Pandas, NumPy, Scikit-learn, SciPy, Matplotlib, Seaborn
* **Entorno:** Jupyter Notebook / Google Colab

## Contenido del repositorio
* `Reto_UF2_IA_FatimaLesme.ipynb`: Notebook completo con el código reproducible, métricas y visualizaciones.
* `telco_churn_preparado.csv`: Dataset depurado y listo para la fase de modelado.
* `Informe_EDA_Feature_Engineering_Telco_Churn.pdf`: Memoria técnica con la interpretación detallada de cada métrica y decisión de negocio.
