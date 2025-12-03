# **Proyecto de Machine Learning — Default of Credit Card Clients Dataset:**
Análisis y modelado predictivo del riesgo de incumplimiento de clientes de tarjetas de crédito utilizando un dataset real de más de 30.000 registros. Se aplicaron técnicas de preprocesamiento, ingeniería de características, análisis exploratorio, modelos supervisados (Regresión Logística,KNN y más) y evaluación mediante métricas como precisión, recall, F1-score y matriz de confusión.
Incluyó validación cruzada, balanceo de clases (SMOTE) y optimización de hiperparámetros.
Resultados: modelo final con desempeño óptimo para clasificación binaria del riesgo crediticio.
Herramientas: Python, Scikit-learn, NumPy, Pandas, Matplotlib, Seaborn.

# ✅ **README**

````markdown
# 🏦 Predicción de Default en Tarjetas de Crédito  
### *Machine Learning – Credit Card Default Prediction*

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)](https://jupyter.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0%2B-green)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF)](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)

Este proyecto implementa un **sistema de predicción de riesgo crediticio** utilizando Machine Learning para anticipar la probabilidad de incumplimiento en el pago de tarjetas de crédito. El objetivo es apoyar procesos de **gestión de riesgo**, **otorgamiento de créditos** y **prevención de pérdidas financieras** mediante modelos predictivos robustos.

---

## 📋 Tabla de Contenidos
- [Descripción del Proyecto](#-descripción-del-proyecto)
- [Objetivos](#-objetivos)
- [Dataset](#-dataset)
- [Metodología](#-metodología)
- [Tecnologías Utilizadas](#-tecnologías-utilizadas)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Resultados y Conclusiones](#-resultados-y-conclusiones)
- [Consideraciones Éticas](#-consideraciones-éticas)
- [Instalación y Ejecución](#-instalación-y-ejecución)

---

## 🎯 Descripción del Proyecto
El objetivo del proyecto es construir un **modelo predictivo de clasificación** capaz de identificar clientes con alta probabilidad de entrar en *default* el mes siguiente. El modelo se entrenó utilizando el **“Default of Credit Card Clients Dataset”**, un conjunto de datos real con 30.000 registros de clientes de tarjetas de crédito en Taiwán.

El flujo del proyecto incluyó:

- Análisis Exploratorio (EDA)
- Limpieza y preprocesamiento de datos
- Ingeniería de características
- Entrenamiento de diversos modelos de ML
- Optimización y validación cruzada
- Explicabilidad del modelo mediante técnicas interpretables

---

## 🎯 Objetivos

### ✔ Objetivo Principal
Construir un modelo de Machine Learning que prediga el riesgo de default en pagos de tarjeta de crédito.

### ✔ Objetivos Específicos
1. Realizar un EDA completo del comportamiento financiero de los clientes.  
2. Preprocesar y transformar los datos para mejorar la calidad del modelado.  
3. Implementar técnicas de ingeniería de características.  
4. Entrenar múltiples modelos de ML (Logistic Regression, KNN, etc.).  
5. Evaluar el desempeño con métricas adecuadas al desbalance.  
6. Implementar un pipeline reproducible para predicción futura.  

---

## 📊 Dataset

### 📌 Características Principales
- **Fuente:** UCI Machine Learning Repository  
- **Registros:** 30.000 clientes  
- **Variables:** 25 atributos  
- **Balance de clase:** 22% default / 78% no default  
- **Ubicación:** Taiwán  
- **Periodo:** Abril–Septiembre 2005  

### 📌 Variables Importantes
- **Demografía:** edad, género, educación, estado civil  
- **Historial de pagos:** `PAY_0`–`PAY_6`  
- **Facturación:** `BILL_AMT1`–`BILL_AMT6`  
- **Pagos realizados:** `PAY_AMT1`–`PAY_AMT6`  
- **Objetivo:** `default.payment.next.month`  

---

## 🔬 Metodología

### 🔁 Flujo de Trabajo

```mermaid
graph TD
    A[Dataset Original] --> B[EDA y Análisis Estadístico]
    B --> C[Limpieza y Preprocesamiento]
    C --> D[Feature Engineering]
    D --> E[División Train/Test]
    E --> F[Modelado ML]
    F --> G[Evaluación y Validación]
    G --> H[Interpretación de Resultados]
    H --> I[Conclusiones y Recomendaciones]
````

### 🧠 Decisiones de Diseño Clave

* Prioridad en **F1-score** por desbalance de clases
* **SMOTE + UnderSampling** para balancear los datos
* **Validación cruzada (k=5)** estratificada
* Uso de **GridSearchCV** para optimización de hiperparámetros
* Interpretabilidad mediante **SHAP values**

---

## 🛠 Tecnologías Utilizadas

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Matplotlib / Seaborn**
* **Jupyter Notebook**

---

## 📁 Estructura del Proyecto

```
📦 Credit-Card-Default-Prediction
├── 📓 Default_Credit_Card_Prediction.ipynb
├── 📁 data
│   └── default_of_credit_card_clients.csv
├── 📁 models
│   └── best_model.pkl
├── 📁 reports
│   ├── eda_report.html
│   └── model_performance.pdf
├── README.md
└── requirements.txt
```

---

## 📈 Resultados y Conclusiones

* El mejor modelo final obtuvo **alto desempeño** en la clasificación binaria del riesgo crediticio.
* El uso de **SMOTE** mejoró significativamente la detección de clientes en riesgo (clase minoritaria).
* Las variables más influyentes fueron:

  * historial de pagos (`PAY_0`–`PAY_6`)
  * montos de facturación
  * montos de pago
* El pipeline es totalmente **reproducible** y **expandible** para futuros despliegues.

---

## 🔒 Consideraciones Éticas

* **Transparencia:** documentación completa del proceso.
* **Equidad:** análisis de variables sensibles y reducción de sesgos.
* **Privacidad:** los datos se encuentran anonimizados.
* **Regulación:** prácticas alineadas con protección de datos.
* **Responsabilidad:** trazabilidad del proceso de modelado.

---

## ⚙ Instalación y Ejecución

### 1️⃣ Clonar repositorio

```bash
git clone https://github.com/tuusuario/MachineLearning-Credit-Card-Default-Prediction.git
cd MachineLearning-Credit-Card-Default-Prediction
```

### 2️⃣ Instalar dependencias

```bash
pip install -r requirements.txt
```

### 3️⃣ Ejecutar notebook

```bash
jupyter notebook
```

---

## 🧑‍💻 Autores

* **Newton Mercado**
* **Gissel Pérez**
* **Jesús Herrera**

---

## 📄 Licencia

Este proyecto está bajo la licencia **MIT**.

---

```

---


