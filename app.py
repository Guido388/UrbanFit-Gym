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
# VARIABLES QUE EL USUARIO INTRODUCE CON DECIMALES
# ============================================================
#
# IMPORTANTE:
# Age, Attendance_Frequency_Per_Week,
# Customer_Satisfaction_Score y App_Usage_Hours
# NO aparecen aquí porque queremos mostrarlas como enteros.
#
# Antes de enviar los datos al modelo se convierten al tipo
# requerido por la firma de MLflow.
# ============================================================

NUMERICAS_DECIMALES = {
    "Monthly_Fee",
    "BMI",
    "Distance_From_Gym_km",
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
# CARGA DEL MODELO
# ============================================================

@st.cache_resource
def cargar_modelo():

    return mlflow.pyfunc.load_model(
        str(CARPETA / "model")
    )


# ============================================================
# CARGA DE CONFIGURACIÓN
# ============================================================

@st.cache_data
def cargar_config():

    with open(
        CARPETA / "app_config.json",
        encoding="utf-8",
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
    que espera la firma del modelo MLflow.

    Algunas variables se muestran como enteros en la interfaz,
    pero MLflow las espera como float64.
    """

    df = df.copy()

    # --------------------------------------------------------
    # FLOAT64
    # --------------------------------------------------------

    for col in COLUMNAS_FLOAT:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        ).astype("float64")


    # --------------------------------------------------------
    # INT64
    # --------------------------------------------------------

    for col in COLUMNAS_INT:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        ).astype("int64")


    # --------------------------------------------------------
    # STRING
    # --------------------------------------------------------

    for col in COLUMNAS_STRING:

        df[col] = df[col].astype(str)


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

    plantilla = ajustar_tipos(
        plantilla
    )

    return plantilla


# ============================================================
# BARRA LATERAL
# ============================================================

with st.sidebar:

    st.header(
        "Ficha del modelo"
    )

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
        "Aplicación de predicción basada en el modelo "
        "entrenado con datos de clientes del gimnasio."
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
    "Lote (CSV)",
])


# ============================================================
# PREDICCIÓN INDIVIDUAL
# ============================================================

with tab_caso:

    st.subheader(
        "Datos del cliente"
    )

    with st.form(
        "formulario"
    ):

        col_izq, col_der = st.columns(2)

        caso = {}


        # ====================================================
        # CREACIÓN DE LOS CAMPOS DEL FORMULARIO
        # ====================================================

        for i, col in enumerate(COLUMNAS):

            destino = (
                col_izq
                if i % 2 == 0
                else col_der
            )

            etiqueta = ETIQUETAS.get(
                col,
                col,
            )


            # ------------------------------------------------
            # VARIABLES CATEGÓRICAS
            # ------------------------------------------------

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


            # ------------------------------------------------
            # VARIABLES NUMÉRICAS
            # ------------------------------------------------

            else:

                info = cfg["numericas"][col]


                # --------------------------------------------
                # DECIMALES VISIBLES
                # --------------------------------------------

                if col in NUMERICAS_DECIMALES:

                    caso[col] = destino.number_input(
                        etiqueta,
                        min_value=float(info["min"]),
                        max_value=float(info["max"]),
                        value=float(info["default"]),
                        step=0.1,
                        key=f"input_{col}",
                    )


                # --------------------------------------------
                # ENTEROS VISIBLES
                # --------------------------------------------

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
    # EJECUTAR PREDICCIÓN INDIVIDUAL
    # ========================================================

    if enviado:

        try:

            # ------------------------------------------------
            # CREAR DATAFRAME
            # ------------------------------------------------

            entrada = pd.DataFrame(
                [caso]
            )


            # ------------------------------------------------
            # MANTENER EXACTAMENTE EL MISMO ORDEN
            # DEL ENTRENAMIENTO
            # ------------------------------------------------

            entrada = entrada[
                COLUMNAS
            ]


            # ------------------------------------------------
            # CONVERTIR A LOS TIPOS REQUERIDOS
            # POR LA FIRMA MLFLOW
            # ------------------------------------------------

            entrada = ajustar_tipos(
                entrada
            )


            # ------------------------------------------------
            # PREDICCIÓN
            # ------------------------------------------------

            prediccion = modelo.predict(
                entrada
            )[0]


            # ------------------------------------------------
            # RESULTADO
            # ------------------------------------------------

            mostrar_resultado(
                prediccion
            )


            # ------------------------------------------------
            # INSPECCIÓN DE DATOS
            # ------------------------------------------------

            with st.expander(
                "Ver los datos enviados al modelo"
            ):

                st.dataframe(
                    entrada,
                    hide_index=True,
                    use_container_width=True,
                )


                # --------------------------------------------
                # TIPOS DE DATOS
                # Útil para verificar la firma MLflow
                # --------------------------------------------

                tipos = pd.DataFrame({
                    "Variable": entrada.columns,
                    "Tipo enviado": [
                        str(entrada[c].dtype)
                        for c in entrada.columns
                    ],
                })

                st.write(
                    "**Tipos enviados al modelo:**"
                )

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
        "Carga un archivo CSV que contenga las mismas "
        "columnas utilizadas durante el entrenamiento."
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
    # CARGA DEL ARCHIVO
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

            # =================================================
            # VALIDACIÓN DE COLUMNAS
            # =================================================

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

                    # -----------------------------------------
                    # SELECCIONAR COLUMNAS DEL MODELO
                    # -----------------------------------------

                    datos_modelo = (
                        lote[COLUMNAS]
                        .copy()
                    )


                    # -----------------------------------------
                    # AJUSTAR TIPOS A LA FIRMA MLFLOW
                    # -----------------------------------------

                    datos_modelo = ajustar_tipos(
                        datos_modelo
                    )


                    # -----------------------------------------
                    # GENERAR PREDICCIONES
                    # -----------------------------------------

                    predicciones = modelo.predict(
                        datos_modelo
                    )


                    # -----------------------------------------
                    # GUARDAR PREDICCIONES
                    # -----------------------------------------

                    lote[
                        "prediccion"
                    ] = predicciones


                except Exception as error:

                    st.error(
                        "El modelo rechazó los datos: "
                        f"{error}"
                    )


                else:

                    # =========================================
                    # RESULTADOS
                    # =========================================

                    st.success(
                        f"Se generaron "
                        f"{len(lote):,} predicciones."
                    )


                    # =========================================
                    # DISTRIBUCIÓN
                    # =========================================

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


                    # =========================================
                    # VISTA PREVIA
                    # =========================================

                    st.subheader(
                        "Vista previa"
                    )

                    st.dataframe(
                        lote.head(100),
                        hide_index=True,
                        use_container_width=True,
                    )


                    # =========================================
                    # DESCARGA
                    # =========================================

                    st.download_button(
                        "Descargar predicciones",
                        lote.to_csv(index=False),
                        file_name="predicciones_gimnasio.csv",
                        mime="text/csv",
                    )
