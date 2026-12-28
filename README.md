
# OLIST CUSTOMER INTELLIGENCE

## Sistema predictivo de insatisfacción del cliente mediante Machine Learning

### 1. Descripción del proyecto

El proyecto desarrolla un sistema de aprendizaje automático orientado a identificar pedidos de comercio electrónico con mayor probabilidad de recibir una reseña negativa.

Se utiliza información comercial, logística, temporal y geográfica del conjunto de datos Brazilian E-Commerce Public Dataset by Olist.

El resultado es un prototipo académico que permite comparar algoritmos de clasificación y utilizar un modelo Random Forest para estimar la probabilidad de una reseña negativa.

### 2. Problema abordado

En el comercio electrónico, las experiencias negativas de los clientes pueden estar relacionadas con factores como retrasos en las entregas, costos de envío, características de los pedidos y condiciones del proceso de compra.

El proyecto busca identificar patrones asociados con las reseñas negativas y desarrollar un modelo que permita estimar su probabilidad.

### 3. Objetivo general

Desarrollar un sistema predictivo mediante técnicas de aprendizaje automático para identificar pedidos con mayor probabilidad de recibir reseñas negativas, utilizando información comercial y logística del comercio electrónico Olist.

### 4. Fuente de datos

Brazilian E-Commerce Public Dataset by Olist.

El conjunto de datos contiene información relacionada con:

- Clientes.
- Pedidos.
- Productos.
- Vendedores.
- Pagos.
- Reseñas.
- Ubicaciones geográficas.

Los datos corresponden a un contexto histórico del comercio electrónico brasileño, principalmente entre 2016 y 2018.

### 5. Variable objetivo

La variable objetivo se denomina `low_review`.

Se construye a partir de la puntuación de las reseñas:

- 1 y 2: reseña negativa.
- 3, 4 y 5: reseña no negativa.

La predicción se plantea para pedidos que ya fueron entregados y todavía no cuentan con una reseña publicada.

### 6. Algoritmos implementados

Se entrenaron y compararon tres algoritmos:

1. Regresión logística.
2. Random Forest.
3. Red neuronal multicapa MLP.

### 7. Resultados de validación cruzada

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Regresión logística | 0.7461 | 0.3003 | 0.5448 | 0.3872 | 0.7124 | 0.4074 |
| Random Forest | 0.8781 | 0.6064 | 0.4914 | 0.5429 | 0.7764 | 0.5295 |
| Red neuronal MLP | 0.8857 | 0.7249 | 0.3619 | 0.4824 | 0.7599 | 0.5060 |

Random Forest fue seleccionado como modelo candidato debido a que obtuvo el mayor PR-AUC y F1-score promedio en la validación cruzada.

### 8. Evaluación final

Resultados de Random Forest sobre el conjunto de prueba:

- Accuracy: 0.8752.
- Precision: 0.5743.
- Recall: 0.4936.
- F1-score: 0.5309.
- ROC-AUC: 0.7740.
- PR-AUC: 0.5175.

### 9. Tecnologías utilizadas

- Python.
- Pandas.
- NumPy.
- Scikit-learn.
- Joblib.
- Streamlit.
- Plotly.
- Google Colab.

### 10. Estructura del proyecto

- `app.py`: aplicación interactiva.
- `requirements.txt`: dependencias.
- `modelo_random_forest.pkl`: modelo entrenado.
- `variables_predictoras.pkl`: variables de entrada.
- `resultados_modelos.csv`: resultados de evaluación.
- `resultados_validacion.csv`: resultados de validación cruzada.
- `notebook/`: análisis, preparación y entrenamiento.

### 11. Instalación y ejecución

Instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

Ejecutar la aplicación:

```bash
python -m streamlit run app.py
```

### 12. Limitaciones

- Los datos representan un periodo histórico y no necesariamente el comportamiento actual del comercio electrónico.
- La variable objetivo se construye únicamente para pedidos con reseñas registradas.
- Existe un posible sesgo de selección asociado a los clientes que deciden publicar reseñas.
- Los resultados identifican asociaciones estadísticas, no relaciones causales.
- El sistema constituye un prototipo académico de apoyo a la toma de decisiones.

### 13. Conclusión

El proyecto demuestra la aplicación de técnicas de aprendizaje automático para abordar un problema de clasificación en comercio electrónico.

La comparación de tres algoritmos permitió seleccionar Random Forest como modelo candidato. Su implementación mediante Streamlit facilita la interacción con el sistema y la consulta de probabilidades estimadas.

Las predicciones deben interpretarse como estimaciones estadísticas y no como garantías sobre la experiencia real de los clientes.
