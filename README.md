# Clasificador de ingresos · Censo UCI

App de ejemplo de la materia **Implementación de modelos de aprendizaje automático**.
Estima si una persona gana más de USD 50 mil al año a partir de datos del censo de EE.UU. de 1994.

## Cómo está hecha

1. El modelo (pipeline de scikit-learn: preprocesamiento + `GradientBoostingClassifier`) se entrena en Colab.
2. Se empaqueta con **MLflow** (`mlflow.sklearn.save_model`) en la carpeta `model/`.
3. La app (`app.py`, con **Streamlit**) carga el paquete con `mlflow.pyfunc.load_model` y expone:
   - un formulario para predecir un caso,
   - la carga de un CSV para predecir un lote.

## Versión del modelo

| Campo | Valor |
|---|---|
| Versión | 1.0.0 |
| Fecha de entrenamiento | 2026-12-04 |
| Accuracy (prueba) | 0.702 |
| F1 macro (prueba) | 0.696 |
| Python | 3.12.13 |

## Ejecutarla en una computadora

```bash
pip install -r requirements.txt
streamlit run app.py
```

Usar Python 3.12.13 (la misma versión con la que se guardó el modelo).

## Publicarla

Repositorio público en GitHub → [share.streamlit.io](https://share.streamlit.io) → *Create app* →
archivo principal `app.py` → en *Advanced settings* elegir Python 3.12.
