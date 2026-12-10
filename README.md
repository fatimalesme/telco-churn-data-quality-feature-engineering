# Telco Customer Churn: EDA y preparación de datos

Proyecto práctico de análisis exploratorio, control de calidad de datos e ingeniería de características realizado en Python sobre el dataset público **Telco Customer Churn** (7.043 registros). 

El objetivo es dejar el conjunto de datos limpio, auditado y listo para entrenar modelos que predigan el abandono de clientes (*churn*), evitando fugas de información y documentando posibles sesgos previos.

## Qué he hecho en este análisis

* **Limpieza y calidad de datos:** Al revisar los tipos de variables, detecté que `TotalCharges` estaba guardada como texto porque tenía 11 espacios en blanco ocultos. Al cruzarlos, comprobé que eran clientes recién dados de alta (`tenure = 0`) sin primera factura acumulada, así que convertí la columna a numérico e imputé esos casos con 0.
* **Revisión de sesgos previos (Bias):** Analicé la variable `SeniorCitizen` respecto al abandono antes de modelar. Los clientes mayores representan el 16,2% de la muestra (`CI = 0.6757`), pero tienen una tasa de baja del 41,68% frente al 23,61% del resto (`DPL = -0.1808`), un dato relevante a vigilar cuando se entrenen modelos.
* **Control de Target Leakage:** Evalué el `ROC-AUC` individual de las variables numéricas y comprobé su disponibilidad temporal antes del cierre de facturación, descartando identificadores (`customerID`) y simulando variables posteriores al evento de baja para validar el filtro de fuga.
* **Ingeniería de características:** Además de limpiar tipos y codificar variables binarias (`1/0`), creé la variable `NumServiciosExtra` sumando los servicios adicionales contratados por cliente (de 0 a 6). Al cruzarla con el target, se ve que quienes solo tienen 1 servicio extra abandonan en un 45,76%, mientras que con 6 servicios la baja cae al 5,28%.

## Archivos del repositorio

* `Reto_UF2_IA_FatimaLesme.ipynb`: notebook de Jupyter con todo el código, gráficos y comprobaciones paso a paso.
* `telco_churn_preparado.csv`: dataset final tras la limpieza y transformación.
* `Informe_EDA_Feature_Engineering_Telco_Churn.pdf`: documento con la interpretación detallada de cada métrica y decisión tomada.

## Herramientas

Python, Pandas, NumPy, Scikit-learn, SciPy, Matplotlib y Seaborn.
