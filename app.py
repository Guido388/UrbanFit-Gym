"""Aplicación Streamlit para predicción con un modelo de gimnasio empaquetado con MLflow."""

import json
from pathlib import Path

import mlflow
import pandas as pd
import streamlit as st


# ============================================================
# RUTAS
# ============================================================

CARPETA = Path(__file__).parent


# ============================================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================================

st.set_page_config(
    page_title="Predicción de clientes · Gimnasio",
    page_icon="🏋️",
    layout="wide",
)


# ============================================================
# ETIQUETAS PARA MOSTRAR EN LA APP
# Las columnas reales del modelo NO se modifican
# ============================================================

ETIQUETAS = {
    "Age": "Edad",
    "Gender": "Género",
    "Membership_Type": "Tipo de membresía",
    "Membership_Duration_Months": "Duración de la membresía (meses)",
    "Attendance_Frequency_Per_Week": "Asistencia semanal",
    "Last_Checkin_Days_Ago": "Días desde el último check-in",
    "Monthly_Fee": "Cuota mensual",
    "Payment_Delay_Count": "Cantidad de retrasos en pagos",
    "Customer_Satisfaction_Score": "Puntuación de satisfacción",
    "Workout_Sessions_Completed": "Sesiones de entrenamiento completadas",
    "Personal_Trainer": "Entrenador personal",
    "Group_Class_Participation": "Participación en clases grupales",
    "BMI": "Índice de masa corporal (BMI)",
    "Distance_From_Gym_km": "Distancia al gimnasio (km)",
    "App_Usage_Hours": "Horas de uso de la aplicación",
    "Renewal_Count": "Cantidad de renovaciones",
    "Goal_Type": "Objetivo de entrenamiento",
    "UPI_Payment_Usage": "Uso de pago UPI",
}


# ============================================================
# COLUMNAS NUMÉRICAS QUE SE MOSTRARÁN CON DECIMALES
# ============================================================

NUMERICAS_DECIMALES = {
    "Age",
    "Attendance_Frequency_Per_Week",
    "Monthly_Fee",
    "Customer_Satisfaction_Score",
    "BMI",
    "Distance_From_Gym_km",
    "App_Usage_Hours",
}


# ============================================================
# TIPOS ESPERADOS POR LA FIRMA DEL MODELO MLFLOW
# ============================================================

COLUMNAS_FLOAT = [
    "Age",
    "Attendance_Frequency_Per_Week",
    "Monthly_Fee",
    "Customer_Satisfaction_Score",
    "BMI",
    "Distance_From_Gym_km",
    "App_Usage_Hours",
]

COLUMNAS_INT = [
    "Membership_Duration_Months",
    "Last_Checkin_Days_Ago",
    "Payment_Delay_Count",
    "Workout_Sessions_Completed",
    "Group_Class_Participation",
    "Renewal_Count",
]

COLUMNAS_STRING = [
    "Gender",
    "Membership_Type",
    "Personal_Trainer",
    "Goal_Type",
    "UPI_Payment_Usage",
]


# ============================================================
# CARGA DEL MODELO Y DE LA CONFIGURACIÓN
# ============================================================

@st.cache_resource
def cargar_modelo():
    return mlflow.pyfunc.load_model(
        str(CARPETA / "model")
    )


@st.cache_data
def cargar_config():
    with open(
        CARPETA / "app_config.json",
        encoding="utf-8"
    ) as f:
        return json.load(f)


modelo = cargar_modelo()
cfg = cargar_config()

COLUMNAS = cfg["columnas"]


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def mostrar_resultado(prediccion):
    st.success(
        f"Predicción del modelo: **{prediccion}**"
    )


def ajustar_tipos(df):
    """
    Convierte las columnas del DataFrame a los tipos
    esperados por la firma del modelo MLflow.
    """

    df = df.copy()

    # Variables float64
    for col in COLUMNAS_FLOAT:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).astype("float64")

    # Variables int64
    for col in COLUMNAS_INT:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        ).astype("int64")

    # Variables categóricas/string
    for col in COLUMNAS_STRING:
        df[col] = (
            df[col]
            .astype("string")
            .astype(str)
        )

    return df


def construir_plantilla():
    """
    Construye una fila con los valores por defecto
    definidos en app_config.json.
    """

    plantilla = pd.DataFrame([
        {
            c: (
                cfg["categoricas"][c]["default"]
                if c in cfg["categoricas"]
                else cfg["numericas"][c]["default"]
            )
            for c in COLUMNAS
        }
    ])

    # Ajustamos también los tipos de la plantilla.
    plantilla = ajustar_tipos(plantilla)

    return plantilla


# ============================================================
# BARRA LATERAL
# ============================================================

with st.sidebar:

    st.header("Ficha del modelo")

    st.write(
        f"**Versión:** {cfg['version_modelo']}"
    )

    st.write(
        f"**Entrenado:** {cfg['fecha_entrenamiento']}"
    )

    st.write(
        f"**Algoritmo:** {cfg['algoritmo']}"
    )

    st.write(
        "**Métricas en el conjunto de prueba:**"
    )

    st.json(
        cfg["metricas_prueba"]
    )

    st.caption(
        "Aplicación de predicción basada en el "
        "modelo entrenado con datos de clientes "
        "del gimnasio."
    )


# ============================================================
# ENCABEZADO
# ============================================================

st.title(
    "🏋️ Predicción de clientes del gimnasio"
)

st.write(
    "Introduce las características de un cliente "
    "para obtener la predicción generada por el modelo."
)


# ============================================================
# PESTAÑAS
# ============================================================

tab_caso, tab_lote = st.tabs([
    "Un caso",
    "Lote (CSV)"
])


# ============================================================
# PREDICCIÓN INDIVIDUAL
# ============================================================

with tab_caso:

    st.subheader(
        "Datos del cliente"
    )

    with st.form("formulario"):

        col_izq, col_der = st.columns(2)

        caso = {}

        for i, col in enumerate(COLUMNAS):

            destino = (
                col_izq
                if i % 2 == 0
                else col_der
            )

            etiqueta = ETIQUETAS.get(
                col,
                col
            )

            # ================================================
            # VARIABLES CATEGÓRICAS
            # ================================================

            if col in cfg["categoricas"]:

                info = cfg["categoricas"][col]

                opciones = info["opciones"]
                valor_default = info["default"]

                try:
                    indice_default = opciones.index(
                        valor_default
                    )
                except ValueError:
                    indice_default = 0

                caso[col] = destino.selectbox(
                    etiqueta,
                    opciones,
                    index=indice_default,
                    key=f"input_{col}",
                )

            # ================================================
            # VARIABLES NUMÉRICAS
            # ================================================

            else:

                info = cfg["numericas"][col]

                if col in NUMERICAS_DECIMALES:

                    caso[col] = destino.number_input(
                        etiqueta,
                        min_value=float(info["min"]),
                        max_value=float(info["max"]),
                        value=float(info["default"]),
                        step=0.1,
                        key=f"input_{col}",
                    )

                else:

                    caso[col] = destino.number_input(
                        etiqueta,
                        min_value=int(info["min"]),
                        max_value=int(info["max"]),
                        value=int(info["default"]),
                        step=1,
                        key=f"input_{col}",
                    )

        enviado = st.form_submit_button(
            "Predecir",
            type="primary",
            key="predecir",
        )


    # ========================================================
    # EJECUTAR PREDICCIÓN
    # ========================================================

    if enviado:

        try:

            # -----------------------------------------------
            # Construir DataFrame
            # -----------------------------------------------

            entrada = pd.DataFrame(
                [caso]
            )[COLUMNAS]


            # -----------------------------------------------
            # Ajustar tipos según firma MLflow
            # -----------------------------------------------

            entrada = ajustar_tipos(
                entrada
            )


            # -----------------------------------------------
            # Realizar predicción
            # -----------------------------------------------

            prediccion = modelo.predict(
                entrada
            )[0]


            # -----------------------------------------------
            # Mostrar resultado
            # -----------------------------------------------

            mostrar_resultado(
                prediccion
            )


            # -----------------------------------------------
            # Mostrar datos enviados
            # -----------------------------------------------

            with st.expander(
                "Ver los datos enviados al modelo"
            ):

                st.dataframe(
                    entrada,
                    hide_index=True,
                    use_container_width=True,
                )


                # Mostrar tipos para comprobación
                st.write(
                    "**Tipos enviados al modelo:**"
                )

                tipos = pd.DataFrame({
                    "Variable": entrada.columns,
                    "Tipo": [
                        str(entrada[c].dtype)
                        for c in entrada.columns
                    ],
                })

                st.dataframe(
                    tipos,
                    hide_index=True,
                    use_container_width=True,
                )


        except Exception as error:

            st.error(
                "No se pudo generar la predicción: "
                f"{error}"
            )


# ============================================================
# PREDICCIÓN POR LOTE
# ============================================================

with tab_lote:

    st.subheader(
        "Predicción por lote"
    )

    st.write(
        "Carga un archivo CSV que contenga las "
        "mismas columnas utilizadas durante el "
        "entrenamiento."
    )


    # ========================================================
    # PLANTILLA CSV
    # ========================================================

    plantilla = construir_plantilla()

    st.download_button(
        "Descargar plantilla CSV",
        plantilla.to_csv(index=False),
        file_name="plantilla_gimnasio.csv",
        mime="text/csv",
    )


    # ========================================================
    # CARGA DEL CSV
    # ========================================================

    archivo = st.file_uploader(
        "Archivo CSV",
        type="csv",
    )


    if archivo is not None:

        try:

            lote = pd.read_csv(
                archivo
            )

        except Exception as error:

            st.error(
                "No se pudo leer el archivo CSV: "
                f"{error}"
            )

        else:

            # ================================================
            # VALIDAR COLUMNAS
            # ================================================

            faltantes = [
                c
                for c in COLUMNAS
                if c not in lote.columns
            ]


            if faltantes:

                st.error(
                    "Faltan las siguientes columnas: "
                    + ", ".join(faltantes)
                )

            else:

                try:

                    # ----------------------------------------
                    # Seleccionar únicamente las columnas
                    # que utiliza el modelo
                    # ----------------------------------------

                    datos_modelo = (
                        lote[COLUMNAS]
                        .copy()
                    )


                    # ----------------------------------------
                    # Ajustar tipos según firma MLflow
                    # ----------------------------------------

                    datos_modelo = ajustar_tipos(
                        datos_modelo
                    )


                    # ----------------------------------------
                    # Predicción
                    # ----------------------------------------

                    predicciones = modelo.predict(
                        datos_modelo
                    )


                    # ----------------------------------------
                    # Añadir resultado
                    # ----------------------------------------

                    lote["prediccion"] = (
                        predicciones
                    )


                except Exception as error:

                    st.error(
                        "El modelo rechazó los datos: "
                        f"{error}"
                    )


                else:

                    # ========================================
                    # RESULTADOS
                    # ========================================

                    st.success(
                        f"Se generaron "
                        f"{len(lote):,} predicciones."
                    )


                    # ========================================
                    # DISTRIBUCIÓN
                    # ========================================

                    st.subheader(
                        "Distribución de predicciones"
                    )

                    conteo = (
                        lote["prediccion"]
                        .astype(str)
                        .value_counts()
                    )

                    st.bar_chart(
                        conteo
                    )


                    # ========================================
                    # VISTA PREVIA
                    # ========================================

                    st.subheader(
                        "Vista previa"
                    )

                    st.dataframe(
                        lote.head(100),
                        hide_index=True,
                        use_container_width=True,
                    )


                    # ========================================
                    # DESCARGA
                    # ========================================

                    st.download_button(
                        "Descargar predicciones",
                        lote.to_csv(index=False),
                        file_name="predicciones_gimnasio.csv",
                        mime="text/csv",
                    )
