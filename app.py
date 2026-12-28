import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# 1. CONFIGURACION GENERAL
# ============================================================
st.set_page_config(
    page_title="Olist Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NAVY = "#14283F"
TEAL = "#13B8A6"
TEAL_DARK = "#087F8C"
GOLD = "#E5A33D"
TEXT = "#26384A"
MUTED = "#718096"

# Resultados de validación cruzada obtenidos en el notebook.
# Se muestran aquí para que el Dashboard sea independiente de
# la ubicación de los archivos CSV de resultados.
VALIDACION = pd.DataFrame([
    {
        "Modelo": "Regresión logística",
        "Accuracy": 0.7461,
        "Precision": 0.3003,
        "Recall": 0.5448,
        "F1": 0.3872,
        "ROC-AUC": 0.7124,
        "PR-AUC": 0.4074,
    },
    {
        "Modelo": "Random Forest",
        "Accuracy": 0.8781,
        "Precision": 0.6064,
        "Recall": 0.4914,
        "F1": 0.5429,
        "ROC-AUC": 0.7764,
        "PR-AUC": 0.5295,
    },
    {
        "Modelo": "Red neuronal MLP",
        "Accuracy": 0.8857,
        "Precision": 0.7249,
        "Recall": 0.3619,
        "F1": 0.4824,
        "ROC-AUC": 0.7599,
        "PR-AUC": 0.5060,
    },
])

# Distribución de clases observada en el notebook.
DISTRIBUCION_CLASES = pd.DataFrame([
    {"Conjunto": "Entrenamiento", "Clase": "Reseña no negativa", "Porcentaje": 85.27},
    {"Conjunto": "Entrenamiento", "Clase": "Reseña negativa", "Porcentaje": 14.73},
    {"Conjunto": "Prueba", "Clase": "Reseña no negativa", "Porcentaje": 85.69},
    {"Conjunto": "Prueba", "Clase": "Reseña negativa", "Porcentaje": 14.31},
])

# Matriz de confusión del conjunto de prueba (clase positiva = reseña negativa).
MATRIZ_CONFUSION = [[15887, 1034], [1431, 1395]]

# ============================================================
# 2. ESTILOS VISUALES
# ============================================================
st.markdown(
    """
    <style>
    .stApp { background-color: #F3F6FA; }
    .block-container { max-width: 1500px; padding-top: 1.5rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: #14283F !important; font-weight: 750 !important; }
    [data-testid="stSidebar"] { background-color: #14283F; }
    [data-testid="stSidebar"] * { color: white; }
    .stButton > button, .stFormSubmitButton > button {
        background-color: #087F8C; color: white !important; border: none;
        border-radius: 10px; min-height: 45px; font-weight: 700;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background-color: #13B8A6; color: white !important; border: none;
    }
    [data-testid="stMetric"] {
        background-color: white; border: 1px solid #E4EAF0;
        border-radius: 14px; padding: 18px;
        box-shadow: 0 3px 12px rgba(20,40,63,0.05);
    }
    [data-testid="stForm"] {
        background-color: white; border: 1px solid #E4EAF0;
        border-radius: 14px; padding: 22px;
    }
    [data-testid="stAlert"] { border-radius: 10px; }
    hr { border-color: #DCE5ED; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 3. CARGA DE MODELO, VARIABLES Y RESULTADOS
# ============================================================
# El modelo se conserva en GitHub Releases porque supera el límite
# de carga directa de archivos del repositorio.
URL_MODELO = (
    "https://github.com/luisabanis-del/"
    "ACA1-OLIST-CUSTOMER-INTELLIGENCE/releases/latest/download/"
    "modelo_random_forest.pkl"
)

@st.cache_resource
def cargar_modelo():
    # Primero intenta utilizar una copia local, si existe.
    ruta_local = os.path.join(BASE_DIR, "modelo_random_forest.pkl")

    if os.path.isfile(ruta_local):
        return joblib.load(ruta_local)

    # En Streamlit Cloud descarga el artefacto publicado en el último Release.
    import tempfile
    import urllib.request

    carpeta_cache = os.path.join(tempfile.gettempdir(), "olist_customer_intelligence")
    os.makedirs(carpeta_cache, exist_ok=True)
    ruta_cache = os.path.join(carpeta_cache, "modelo_random_forest.pkl")

    if not os.path.isfile(ruta_cache) or os.path.getsize(ruta_cache) == 0:
        ruta_temporal = ruta_cache + ".part"
        try:
            request = urllib.request.Request(
                URL_MODELO,
                headers={"User-Agent": "Olist-Customer-Intelligence-Streamlit"}
            )
            with urllib.request.urlopen(request, timeout=180) as respuesta:
                with open(ruta_temporal, "wb") as destino:
                    while True:
                        bloque = respuesta.read(1024 * 1024)
                        if not bloque:
                            break
                        destino.write(bloque)

            if not os.path.isfile(ruta_temporal) or os.path.getsize(ruta_temporal) == 0:
                raise RuntimeError("La descarga del modelo terminó sin generar un archivo válido.")

            os.replace(ruta_temporal, ruta_cache)

        except Exception as error:
            if os.path.exists(ruta_temporal):
                os.remove(ruta_temporal)
            raise RuntimeError(
                "No fue posible descargar modelo_random_forest.pkl desde GitHub Releases. "
                "Verifica que el archivo esté adjunto al Release más reciente y que su nombre "
                "sea exactamente modelo_random_forest.pkl."
            ) from error

    return joblib.load(ruta_cache)


@st.cache_data
def cargar_variables():
    ruta = os.path.join(BASE_DIR, "variables_predictoras.pkl")
    if not os.path.isfile(ruta):
        raise FileNotFoundError(f"No se encuentra el archivo: {ruta}")
    resultado = joblib.load(ruta)
    if isinstance(resultado, pd.DataFrame):
        resultado = resultado.columns.tolist()
    elif isinstance(resultado, pd.Series):
        resultado = resultado.tolist()
    elif hasattr(resultado, "tolist"):
        resultado = resultado.tolist()
    return list(resultado)


@st.cache_data
def cargar_csv(nombre):
    ruta = os.path.join(BASE_DIR, nombre)
    if not os.path.isfile(ruta):
        raise FileNotFoundError(f"No se encuentra el archivo: {ruta}")
    return pd.read_csv(ruta)


try:
    modelo = cargar_modelo()
    variables = cargar_variables()
except Exception as error:
    st.error("No fue posible cargar el modelo o las variables predictoras.")
    st.exception(error)
    st.stop()

variables_esperadas = [
    "total_items",
    "total_freight",
    "total_price",
    "unique_sellers",
    "unique_products",
    "total_payment",
    "payment_installments",
    "payment_methods",
    "delivery_days",
    "estimated_delivery_days",
    "delivery_delay_days",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "customer_state",
]

if variables != variables_esperadas:
    st.error("Las variables_predictoras.pkl no coinciden con el esquema esperado de 15 variables.")
    st.write("Variables cargadas:", variables)
    st.write("Variables esperadas:", variables_esperadas)
    st.stop()

# ============================================================
# 4. FUNCIONES AUXILIARES
# ============================================================
def mostrar_kpi(titulo, valor, ayuda):
    with st.container(border=True):
        st.caption(titulo)
        st.subheader(str(valor))
        st.caption(ayuda)


def mostrar_encabezado(titulo, descripcion):
    st.title(titulo)
    st.caption(descripcion)
    st.divider()


def configurar_grafico(fig, altura=360):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": "Arial", "color": TEXT},
        margin={"l": 35, "r": 25, "t": 55, "b": 35},
        height=altura,
        legend_title_text="",
    )
    return fig


# ============================================================
# 5. BARRA LATERAL Y NAVEGACION
# ============================================================
st.sidebar.title("OLIST")
st.sidebar.caption("CUSTOMER INTELLIGENCE")
st.sidebar.divider()
st.sidebar.subheader("NAVEGACIÓN")

opcion = st.sidebar.radio(
    "Selecciona un módulo",
    ["Dashboard", "Predicción", "Evaluación de modelos", "Información del proyecto"],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.markdown("**MODELO ACTIVO**")
st.sidebar.info("Random Forest")
st.sidebar.markdown("**VARIABLE OBJETIVO**")
st.sidebar.caption("Reseña negativa (low_review = 1)")
st.sidebar.divider()
st.sidebar.caption("ACA 1 | Aprendizaje Automático y Redes Neuronales")

# ============================================================
# 6. ENCABEZADO GENERAL
# ============================================================
st.title("OLIST CUSTOMER INTELLIGENCE")
st.subheader("Sistema predictivo de insatisfacción del cliente")
st.caption("Machine Learning | E-Commerce Analytics | Análisis predictivo")
st.divider()

# ============================================================
# 7. DASHBOARD CON VISUALIZACIONES
# ============================================================
if opcion == "Dashboard":
    mostrar_encabezado(
        "Panel de control",
        "Resumen ejecutivo, comparación de algoritmos y resultados del sistema predictivo.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        mostrar_kpi("MODELO SELECCIONADO", "Random Forest", "Modelo candidato")
    with c2:
        mostrar_kpi("PR-AUC", "0.5295", "Promedio de validación cruzada")
    with c3:
        mostrar_kpi("ALGORITMOS", "3", "Modelos evaluados")
    with c4:
        mostrar_kpi("VARIABLES", len(variables), "Variables predictoras")

    st.write("")
    c1, c2 = st.columns([1.35, 1])
    with c1:
        with st.container(border=True):
            st.subheader("Objetivo del proyecto")
            st.write(
                "Desarrollar un sistema predictivo capaz de identificar pedidos con mayor "
                "probabilidad de recibir una reseña negativa, utilizando información comercial, "
                "temporal y logística del proceso de compra. La solución busca apoyar la "
                "priorización de acciones de seguimiento al cliente."
            )
    with c2:
        with st.container(border=True):
            st.subheader("Modelo predictivo")
            st.markdown("## 🌳 Random Forest")
            st.success("Modelo candidato seleccionado")
            st.caption("PR-AUC promedio en validación cruzada: 0.5295")

    st.divider()
    st.subheader("Comparación del desempeño de los modelos")
    st.caption("Resultados promedio de validación cruzada de cinco particiones.")

    metricas_principales = VALIDACION.melt(
        id_vars="Modelo",
        value_vars=["Accuracy", "Precision", "Recall", "F1"],
        var_name="Métrica",
        value_name="Valor",
    )
    fig_modelos = px.bar(
        metricas_principales,
        x="Métrica",
        y="Valor",
        color="Modelo",
        barmode="group",
        text_auto=".2f",
        color_discrete_map={
            "Regresión logística": NAVY,
            "Random Forest": TEAL_DARK,
            "Red neuronal MLP": GOLD,
        },
        category_orders={"Métrica": ["Accuracy", "Precision", "Recall", "F1"]},
    )
    fig_modelos.update_yaxes(range=[0, 1], title="Valor de la métrica")
    fig_modelos.update_xaxes(title="")
    configurar_grafico(fig_modelos, 390)
    st.plotly_chart(fig_modelos, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Métricas de discriminación")
            datos_auc = VALIDACION.melt(
                id_vars="Modelo",
                value_vars=["ROC-AUC", "PR-AUC"],
                var_name="Métrica",
                value_name="Valor",
            )
            fig_auc = px.bar(
                datos_auc,
                x="Modelo",
                y="Valor",
                color="Métrica",
                barmode="group",
                text_auto=".3f",
                color_discrete_sequence=[NAVY, TEAL],
            )
            fig_auc.update_yaxes(range=[0, 1], title="Valor")
            fig_auc.update_xaxes(title="", tickangle=-12)
            configurar_grafico(fig_auc, 350)
            st.plotly_chart(fig_auc, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.subheader("Distribución de la variable objetivo")
            fig_clases = px.bar(
                DISTRIBUCION_CLASES,
                x="Conjunto",
                y="Porcentaje",
                color="Clase",
                barmode="stack",
                text=DISTRIBUCION_CLASES["Porcentaje"].map(lambda x: f"{x:.2f}%"),
                color_discrete_map={
                    "Reseña no negativa": NAVY,
                    "Reseña negativa": TEAL,
                },
            )
            fig_clases.update_yaxes(range=[0, 100], title="Porcentaje (%)")
            fig_clases.update_xaxes(title="")
            configurar_grafico(fig_clases, 350)
            st.plotly_chart(fig_clases, use_container_width=True)
            st.caption("La clase negativa representa aproximadamente el 14 % de los registros.")

    st.divider()
    st.subheader("Matriz de confusión — Random Forest")
    st.caption("Evaluación sobre el conjunto de prueba. La clase positiva corresponde a reseña negativa.")
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=MATRIZ_CONFUSION,
            x=["Predicción no negativa", "Predicción negativa"],
            y=["Real no negativa", "Real negativa"],
            colorscale=[[0, "#E8F3F5"], [1, NAVY]],
            text=MATRIZ_CONFUSION,
            texttemplate="%{text:,}",
            textfont={"size": 16, "color": TEXT},
            hovertemplate="Real: %{y}<br>Predicción: %{x}<br>Registros: %{z:,}<extra></extra>",
            showscale=True,
        )
    )
    fig_cm.update_layout(
        height=390,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"l": 20, "r": 20, "t": 35, "b": 50},
        xaxis_title="Predicción del modelo",
        yaxis_title="Valor real",
        font={"family": "Arial", "color": TEXT},
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    st.info(
        "Random Forest obtuvo el mayor PR-AUC promedio (0.5295) y el mayor F1-score "
        "(0.5429) en validación cruzada. La selección se realizó con datos de entrenamiento; "
        "el conjunto de prueba se reservó para la evaluación final."
    )

    st.subheader("Arquitectura de la solución")
    a1, a2, a3 = st.columns(3)
    with a1:
        with st.container(border=True):
            st.markdown("### 01. Datos")
            st.write("Integración, limpieza y preparación de información de clientes, pedidos, pagos, productos y entregas.")
    with a2:
        with st.container(border=True):
            st.markdown("### 02. Modelado")
            st.write("Entrenamiento y comparación de regresión logística, Random Forest y red neuronal MLP.")
    with a3:
        with st.container(border=True):
            st.markdown("### 03. Predicción")
            st.write("Estimación de la probabilidad de recibir una reseña negativa mediante el modelo seleccionado.")

    st.warning(
        "El modelo fue entrenado con pedidos que tienen reseñas registradas. "
        "Sus predicciones no representan necesariamente la satisfacción de todos los compradores."
    )

# ============================================================
# 8. MODULO DE PREDICCION
# ============================================================
elif opcion == "Predicción":
    mostrar_encabezado(
        "Predicción de insatisfacción",
        "Introduce las características de un pedido para estimar la probabilidad de recibir una reseña negativa.",
    )
    st.info("Los valores iniciales son ilustrativos. Utiliza valores coherentes entre sí.")

    with st.form("formulario_prediccion"):
        st.subheader("Información comercial")
        c1, c2, c3 = st.columns(3)

        with c1:
            total_items = st.number_input("Cantidad de artículos", min_value=1, max_value=100, value=1, step=1)
            total_price = st.number_input("Precio total del pedido", min_value=0.0, value=100.0, step=10.0)
        with c2:
            total_freight = st.number_input("Costo total de envío", min_value=0.0, value=15.0, step=1.0)
            unique_sellers = st.number_input("Vendedores diferentes", min_value=1, value=1, step=1)
        with c3:
            unique_products = st.number_input("Productos diferentes", min_value=1, value=1, step=1)
            total_payment = st.number_input("Valor total del pago", min_value=0.0, value=115.0, step=10.0)

        c1, c2 = st.columns(2)
        with c1:
            payment_installments = st.number_input("Número de cuotas", min_value=1, value=1, step=1)
        with c2:
            payment_methods = st.number_input("Cantidad de métodos de pago", min_value=1, value=1, step=1)

        st.divider()
        st.subheader("Información logística")
        c1, c2, c3 = st.columns(3)
        with c1:
            delivery_days = st.number_input("Días reales de entrega", min_value=0.0, value=10.0, step=1.0)
        with c2:
            estimated_delivery_days = st.number_input("Días estimados de entrega", min_value=0.0, value=15.0, step=1.0)
        with c3:
            delivery_delay_days = delivery_days - estimated_delivery_days
            st.metric("Diferencia respecto a fecha estimada", f"{delivery_delay_days:+.1f} días")
            if delivery_delay_days > 0:
                st.warning("El pedido presenta retraso.")
            elif delivery_delay_days < 0:
                st.success("El pedido llegó antes de lo estimado.")
            else:
                st.info("El pedido llegó en la fecha estimada.")

        st.divider()
        st.subheader("Información temporal")
        c1, c2, c3 = st.columns(3)
        with c1:
            purchase_month = st.selectbox("Mes de compra", list(range(1, 13)), index=5)
        with c2:
            dias = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
            purchase_weekday = st.selectbox("Día de la semana", list(range(7)), format_func=lambda x: dias[x])
        with c3:
            purchase_hour = st.slider("Hora de compra", 0, 23, 12)

        st.divider()
        st.subheader("Información geográfica")
        estados_brasil = [
            "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA",
            "MG", "MS", "MT", "PA", "PB", "PE", "PI", "PR", "RJ", "RN",
            "RO", "RR", "RS", "SC", "SE", "SP", "TO",
        ]
        customer_state = st.selectbox("Estado del cliente", estados_brasil)

        st.write("")
        enviar = st.form_submit_button("ANALIZAR PEDIDO Y GENERAR PREDICCIÓN", use_container_width=True)

    if enviar:
        entrada = pd.DataFrame([{
            "total_items": total_items,
            "total_freight": total_freight,
            "total_price": total_price,
            "unique_sellers": unique_sellers,
            "unique_products": unique_products,
            "total_payment": total_payment,
            "payment_installments": payment_installments,
            "payment_methods": payment_methods,
            "delivery_days": delivery_days,
            "estimated_delivery_days": estimated_delivery_days,
            "delivery_delay_days": delivery_delay_days,
            "purchase_month": purchase_month,
            "purchase_weekday": purchase_weekday,
            "purchase_hour": purchase_hour,
            "customer_state": customer_state,
        }])

        try:
            entrada = entrada[variables]
            probabilidades = modelo.predict_proba(entrada)
            clases = list(modelo.classes_)
            if 1 not in clases:
                raise ValueError("El modelo cargado no contiene la clase positiva 1.")
            indice_positivo = clases.index(1)
            probabilidad = float(probabilidades[0, indice_positivo])
            prediccion = modelo.predict(entrada)[0]

            st.divider()
            st.subheader("Resultado del análisis")
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Probabilidad de reseña negativa", f"{probabilidad * 100:.2f}%")
                st.progress(probabilidad)
                figura = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probabilidad * 100,
                    number={"suffix": "%"},
                    title={"text": "Probabilidad estimada"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": TEAL_DARK},
                        "steps": [{"range": [0, 100], "color": "#E5F2F2"}],
                    },
                ))
                figura.update_layout(height=300, margin={"l": 20, "r": 20, "t": 60, "b": 20})
                st.plotly_chart(figura, use_container_width=True)
            with c2:
                st.subheader("Clasificación")
                if prediccion == 1:
                    st.error("POSIBLE RESEÑA NEGATIVA")
                    st.write("El modelo asignó el pedido a la clase de reseñas negativas.")
                else:
                    st.success("POSIBLE RESEÑA NO NEGATIVA")
                    st.write("El modelo asignó el pedido a la clase de reseñas no negativas.")
                st.metric("Probabilidad calculada", f"{probabilidad * 100:.2f}%")
                st.info("La clasificación utiliza el umbral predeterminado del modelo.")

            with st.expander("Consultar variables utilizadas"):
                st.dataframe(entrada, use_container_width=True)
            st.warning("La estimación es una probabilidad estadística; no garantiza la opinión real del cliente.")
        except Exception as error:
            st.error("No fue posible realizar la predicción.")
            st.exception(error)

# ============================================================
# 9. EVALUACION DE MODELOS
# ============================================================
elif opcion == "Evaluación de modelos":
    mostrar_encabezado(
        "Evaluación de modelos",
        "Comparación del desempeño de los algoritmos implementados.",
    )
    try:
        resultados = cargar_csv("resultados_modelos.csv")
        validacion = cargar_csv("resultados_validacion.csv")

        st.subheader("Resultados de clasificación")
        st.dataframe(resultados.round(4), use_container_width=True, hide_index=True)

        metricas = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
        disponibles = [col for col in metricas if col in resultados.columns]
        if "Modelo" in resultados.columns and disponibles:
            datos = resultados.melt(
                id_vars="Modelo",
                value_vars=disponibles,
                var_name="Métrica",
                value_name="Valor",
            )
            figura = px.bar(
                datos,
                x="Métrica",
                y="Valor",
                color="Modelo",
                barmode="group",
                text_auto=".3f",
                color_discrete_sequence=[NAVY, TEAL, GOLD],
            )
            figura.update_yaxes(range=[0, 1], title="Valor de la métrica")
            configurar_grafico(figura)
            st.subheader("Comparación gráfica")
            st.plotly_chart(figura, use_container_width=True)

        st.divider()
        st.subheader("Resultados de validación cruzada")
        st.dataframe(validacion.round(4), use_container_width=True, hide_index=True)
        st.info("Random Forest obtuvo el mayor PR-AUC promedio en validación cruzada: 0.5295.")
    except Exception as error:
        st.error("No fue posible cargar los resultados. Verifica que los dos archivos CSV estén en la misma carpeta que app.py.")
        st.exception(error)

# ============================================================
# 10. INFORMACION DEL PROYECTO
# ============================================================
elif opcion == "Información del proyecto":
    mostrar_encabezado(
        "Información del proyecto",
        "Descripción, metodología, tecnologías y limitaciones.",
    )
    with st.container(border=True):
        st.subheader("Descripción general")
        st.write(
            "El proyecto desarrolla un sistema predictivo de apoyo a la gestión de la "
            "experiencia del cliente en comercio electrónico, utilizando técnicas de "
            "aprendizaje automático para identificar pedidos con mayor probabilidad "
            "de recibir una reseña negativa."
        )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Fuente de datos")
            st.write(
                "Brazilian E-Commerce Public Dataset by Olist. Conjunto histórico "
                "de comercio electrónico de Brasil, con información de pedidos, "
                "clientes, pagos, productos, vendedores y reseñas."
            )
    with c2:
        with st.container(border=True):
            st.subheader("Algoritmos implementados")
            st.markdown("1. Regresión logística.\n2. Random Forest.\n3. Red neuronal multicapa MLP.")

    st.divider()
    st.subheader("Metodología")
    etapas = [
        "Integración de fuentes de datos",
        "Limpieza y transformación",
        "Ingeniería de características",
        "Entrenamiento de tres algoritmos",
        "Validación cruzada",
        "Comparación de métricas",
        "Selección del modelo candidato",
        "Implementación de la aplicación",
    ]
    for numero, etapa in enumerate(etapas, start=1):
        st.write(f"**{numero:02d}.** {etapa}")

    st.divider()
    st.subheader("Limitaciones metodológicas")
    st.warning(
        "- El conjunto de datos corresponde principalmente al periodo histórico 2016–2018.\n"
        "- La variable objetivo solo se construye para pedidos con reseñas registradas.\n"
        "- Los resultados no representan necesariamente la satisfacción de compradores que no publicaron reseñas.\n"
        "- Las asociaciones identificadas no demuestran causalidad.\n"
        "- Las predicciones deben utilizarse como apoyo a la toma de decisiones y no como decisiones automáticas."
    )
    st.subheader("Tecnologías utilizadas")
    c1, c2, c3, c4 = st.columns(4)
    c1.info("Python")
    c2.info("Scikit-learn")
    c3.info("Pandas")
    c4.info("Streamlit")

# ============================================================
# 11. PIE DE PAGINA
# ============================================================
st.divider()
st.caption(
    "OLIST CUSTOMER INTELLIGENCE | "
    "ACA 1 - Aprendizaje Automático y Redes Neuronales | "
    "Prototipo académico"
)
