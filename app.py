"""Aplicación Streamlit para predicción de abandono de socios."""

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
    page_title="Predicción de abandono · Gimnasio",
    page_icon="🏋️",
    layout="wide",
)


# ============================================================
# ETIQUETAS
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
# VARIABLES QUE SE MUESTRAN CON DECIMALES EN EL FORMULARIO
# ============================================================

NUMERICAS_DECIMALES = {
    "Monthly_Fee",
    "BMI",
    "Distance_From_Gym_km",
}


# ============================================================
# TIPOS ESPERADOS POR LA FIRMA DEL MODELO MLFLOW
# ============================================================
#
# Aunque algunas de estas variables se introduzcan como
# enteros en el formulario, MLflow espera float64.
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
    """
    Convierte la predicción numérica del modelo
    en un mensaje comprensible para el usuario.

    0 = el socio permanecerá
    1 = el socio abandonará
    """

    prediccion = int(prediccion)

    if prediccion == 0:

        st.success(
            "✅ El socio va a permanecer en el gimnasio."
        )

    elif prediccion == 1:

        st.error(
            "⚠️ El socio va a abandonar el gimnasio."
        )

    else:

        st.warning(
            f"Predicción no reconocida: {prediccion}"
        )


def ajustar_tipos(df):
    """
    Convierte las columnas del DataFrame a los tipos
    esperados por la firma del modelo MLflow.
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
        "Predicción de permanencia o abandono "
        "de socios del gimnasio."
    )


# ============================================================
# ENCABEZADO
# ============================================================

st.title(
    "🏋️ Predicción de permanencia de socios"
)

st.write(
    "Introduce las características del socio para estimar "
    "si permanecerá o abandonará el gimnasio."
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
        "Datos del socio"
    )

    with st.form(
        "formulario"
    ):

        col_izq, col_der = st.columns(2)

        caso = {}


        # ====================================================
        # CREAR CAMPOS DEL FORMULARIO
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
                # VARIABLES CON DECIMALES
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
                # VARIABLES ENTERAS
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
    # EJECUTAR PREDICCIÓN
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
            # MISMO ORDEN DE COLUMNAS DEL ENTRENAMIENTO
            # ------------------------------------------------

            entrada = entrada[
                COLUMNAS
            ]


            # ------------------------------------------------
            # AJUSTAR TIPOS A LA FIRMA MLFLOW
            # ------------------------------------------------

            entrada = ajustar_tipos(
                entrada
            )


            # ------------------------------------------------
            # REALIZAR PREDICCIÓN
            # ------------------------------------------------

            prediccion = modelo.predict(
                entrada
            )[0]


            # ------------------------------------------------
            # MOSTRAR RESULTADO
            # ------------------------------------------------

            mostrar_resultado(
                prediccion
            )


            # ------------------------------------------------
            # MOSTRAR DATOS ENVIADOS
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
        "Carga un archivo CSV con las mismas columnas "
        "utilizadas durante el entrenamiento."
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
                    # AJUSTAR TIPOS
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
                    # GUARDAR PREDICCIÓN NUMÉRICA
                    # -----------------------------------------

                    lote[
                        "prediccion"
                    ] = predicciones


                    # -----------------------------------------
                    # CREAR INTERPRETACIÓN
                    # -----------------------------------------

                    lote[
                        "resultado"
                    ] = (
                        lote["prediccion"]
                        .map({
                            0: "Permanecerá",
                            1: "Abandonará",
                        })
                    )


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
                        lote["resultado"]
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
