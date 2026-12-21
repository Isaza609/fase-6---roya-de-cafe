"""Piloto del semáforo de la roya del café (Fase 6 de CRISP-DM).  Uso: streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from semaforo import CORTE_AMARILLO, CORTE_ROJO, ICONO, MENSAJE, color

MODELO = Path(__file__).parent / "modelo"
NOMBRES = {"cCLRI": "Roya de hoy", "hGrowth": "Crecimiento de la planta", "shade": "Sombra",
           "management": "Manejo alto", "b_tendencia": "Tendencia de la roya",
           "b_pendiente": "Pendiente de la roya", "b_cp_reciente": "Cambio brusco reciente",
           "b_desvio": "Distancia a la tendencia"}
CLIMA = {"tMin": "Temperatura mínima", "tAvg": "Temperatura media", "tMax": "Temperatura máxima",
         "tAmp": "Amplitud térmica", "hMin": "Humedad mínima", "hAvg": "Humedad media",
         "pre": "Lluvia", "rDay": "Días con lluvia"}

st.set_page_config(page_title="Semáforo de la roya del café", page_icon="☕", layout="wide")


@st.cache_resource
def cargar():
    booster = xgb.Booster()
    booster.load_model(MODELO / "modelo.json")
    meta = json.loads((MODELO / "metadatos.json").read_text(encoding="utf-8"))
    return booster, meta, pd.read_csv(MODELO / "casos_prueba.csv", encoding="utf-8")


BOOSTER, META, CASOS = cargar()
COLS = META["entradas"]


def nombre(c):
    if c in NOMBRES:
        return NOMBRES[c]
    base = c.rstrip("0123456789-")
    return f"{CLIMA[base]}, días {c[len(base):].replace('-', ' a ')} antes"


def predecir(X):
    """Roya a 28 días: roya de hoy más el cambio que estima el modelo, entre 0 y 100."""
    cambio = BOOSTER.predict(xgb.DMatrix(X[COLS].to_numpy(dtype=float)))
    return np.clip(X["cCLRI"].to_numpy(dtype=float) + cambio, 0, 100)


def contribuciones(X):
    """Puntos que cada entrada suma o resta al cambio (valores SHAP de XGBoost)."""
    c = BOOSTER.predict(xgb.DMatrix(X[COLS].to_numpy(dtype=float)), pred_contribs=True)[0][:-1]
    return pd.DataFrame({"Entrada": [nombre(k) for k in COLS], "Puntos": c})


def aviso():
    st.info("Piloto académico de apoyo al técnico. En la prueba reduce el error "
               f"{META['reportado']['mejora_mae']:.1%} frente a suponer que la roya sigue igual. Los cortes del semáforo son una "
               "propuesta para revisar con el técnico.")


def inicio():
    st.title("☕ Semáforo de la roya del café")
    st.write("Estima qué porcentaje de hojas tendrá roya dentro de 28 días, a partir de la roya de hoy, el clima "
             "de los 14 días anteriores y el estado del cultivo, y lo traduce a un color para decidir.")
    for col, c, rango in zip(st.columns(3), ICONO,
                             (f"Menos de {CORTE_AMARILLO} %", f"De {CORTE_AMARILLO} a {CORTE_ROJO} %",
                              f"{CORTE_ROJO} % o más")):
        with col.container(border=True):
            st.subheader(f"{ICONO[c]} {c.capitalize()}")
            st.write(f"**{rango}**  \n{MENSAJE[c]}")
    aviso()


def resultados():
    st.title("Resultados en la prueba")
    st.caption("96 mediciones de 24 fechas que el modelo no vio al entrenar. La persistencia supone que la roya "
               "dentro de 28 días será igual a la de hoy.")
    m, p, sm, sp = META["modelo"], META["persistencia"], META["semaforo_modelo"], META["semaforo_persistencia"]
    a, b, c, d = st.columns(4)
    a.metric("Error medio (MAE)", f"{META['reportado']['MAE']:.2f}")
    a.caption(f"Persistencia: {p['MAE']:.2f}")
    b.metric("Mejora", f"{META['reportado']['mejora_mae']:.1%}")
    b.caption("Frente a la persistencia")
    c.metric("Color correcto", f"{sm['aciertos'] / sm['total']:.1%}")
    c.caption(f"Persistencia: {sp['aciertos'] / sp['total']:.1%}")
    d.metric("Rojos anunciados", f"{sm['rojos_anunciados']} de {sm['rojos_reales']}")
    d.caption(f"Persistencia: {sp['rojos_anunciados']}")
    st.caption(f"El error medio y la mejora son los reportados en las fases 4 y 5. La copia del modelo que usa esta "
               f"aplicación se reentrenó en {META['versiones']['sistema']} con los mismos datos y parámetros, y da "
               f"{m['MAE']:.2f} puntos ({META['mejora_mae']:.1%}). Los colores coinciden con los reportados.")

    trts = sorted(CASOS["trt"].unique())
    trt = st.selectbox("Tratamiento (luz · manejo)", trts,
                       index=trts.index("Sombra · alto") if "Sombra · alto" in trts else 0)
    g = CASOS[CASOS["trt"] == trt].rename(columns={"real": "Roya medida", "prediccion": "Modelo",
                                                   "cCLRI": "Persistencia"})
    largo = g.melt("date_id", ["Roya medida", "Modelo", "Persistencia"], "Serie", "Roya (%)")
    st.altair_chart(alt.Chart(largo).mark_line(point=True).encode(
        x=alt.X("date_id:Q", title="Orden de la fecha de medición", scale=alt.Scale(zero=False)),
        y=alt.Y("Roya (%):Q", title="Roya 28 días después (%)"),
        color=alt.Color("Serie:N", scale=alt.Scale(domain=["Roya medida", "Modelo", "Persistencia"],
                                                   range=["#3B2A20", "#C2571A", "#9A9A9A"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["date_id", "Serie", alt.Tooltip("Roya (%):Q", format=".1f")]).properties(height=380),
        width="stretch")
    st.caption("El modelo parte de la roya de hoy y la corrige con el clima de los 14 días previos y el estado del cultivo.")


# Caso que abre la página: hoy amarillo, el modelo anuncia rojo y lo medido fue rojo.
CASO_INICIAL = (109, "Sombra · alto")


def prediccion():
    st.title("Predicción de un caso")
    st.write("Se parte de una medición real del periodo de prueba, porque el modelo usa 35 entradas. Después se "
             "pueden cambiar las principales para ver cómo responde.")
    a, b = st.columns(2)
    fechas = sorted(CASOS["date_id"].unique())
    fecha = a.selectbox("Fecha de medición (orden en la serie)", fechas,
                        index=fechas.index(CASO_INICIAL[0]) if CASO_INICIAL[0] in fechas else 0)
    trts = sorted(CASOS.loc[CASOS["date_id"] == fecha, "trt"])
    trt = b.selectbox("Tratamiento (luz · manejo)", trts,
                      index=trts.index(CASO_INICIAL[1]) if CASO_INICIAL[1] in trts else 0)
    caso = CASOS[(CASOS["date_id"] == fecha) & (CASOS["trt"] == trt)]
    X = caso[COLS].copy()
    hoy0 = float(X["cCLRI"].iloc[0])
    clave = f"{fecha}-{trt}"
    a, b, c = st.columns(3)
    hoy = a.slider("Roya de hoy (% de hojas)", 0.0, 100.0, hoy0, 0.5, key=f"r{clave}")
    grados = b.slider("Cambio en las temperaturas mínimas (°C)", -3.0, 3.0, 0.0, 0.5, key=f"t{clave}")
    crece = c.toggle("Ganó hojas", bool(X["hGrowth"].iloc[0]), key=f"h{clave}",
                     help="La planta ganó hojas en las últimas dos semanas")

    X["cCLRI"], X["hGrowth"] = hoy, int(crece)
    X["b_desvio"] += hoy - hoy0           # la tendencia se mantiene; cambia la distancia a ella
    for k in [k for k in COLS if k.startswith("tMin")]:
        X[k] += grados
    igual = hoy == hoy0 and grados == 0 and crece == bool(caso["hGrowth"].iloc[0])

    valor = float(predecir(X)[0])
    luz = color(valor)
    a, b = st.columns(2)
    with a.container(border=True):
        st.metric("Roya estimada dentro de 28 días", f"{valor:.1f} %", f"{valor - hoy:+.1f} puntos frente a hoy",
                  delta_color="inverse")
        st.subheader(f"{ICONO[luz]} {luz.capitalize()}: {MENSAJE[luz]}")
        st.caption(f"Error medio en la prueba: {META['modelo']['MAE']:.0f} puntos. El color puede cambiar "
                   "dentro de ese margen.")
    with b.container(border=True):
        real = float(caso["real"].iloc[0])
        st.metric("Persistencia (la roya sigue igual)", f"{hoy:.1f} %")
        st.write(f"{ICONO[color(hoy)]} {color(hoy).capitalize()}")
        if igual:
            st.write(f"Lo que se midió en realidad: **{real:.1f} %** {ICONO[color(real)]}")
        else:
            st.caption("Es un escenario modificado, así que no hay una medición real para comparar.")
    fuera = [nombre(k) for k in COLS
             if not META["rango_entrenamiento"][k][0] <= float(X[k].iloc[0]) <= META["rango_entrenamiento"][k][1]]
    if fuera:
        st.info("Fuera del rango de entrenamiento (estimación menos confiable): " + "; ".join(fuera))

    st.subheader("Qué empuja la estimación")
    con = contribuciones(X)
    con = con.reindex(con["Puntos"].abs().sort_values(ascending=False).index).head(8)
    st.altair_chart(alt.Chart(con).mark_bar().encode(
        x=alt.X("Puntos:Q", title="Puntos que suma o resta al cambio de la roya"),
        y=alt.Y("Entrada:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.condition("datum.Puntos > 0", alt.value("#C2571A"), alt.value("#3E7D5A")),
        tooltip=["Entrada", alt.Tooltip("Puntos:Q", format="+.2f")]), width="stretch")
    st.caption("Muestra lo que usa el modelo; no prueba causas.")
    aviso()


def masiva():
    st.title("Predicción con un archivo")
    st.write("Se sube un CSV con las 35 entradas del modelo, una fila por medición. La plantilla trae un ejemplo.")
    plantilla = CASOS[COLS].head(4).to_csv(index=False).encode("utf-8-sig")
    st.download_button("Descargar la plantilla", plantilla, "plantilla_roya.csv", "text/csv")
    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is None:
        return
    try:
        datos = pd.read_csv(archivo)
    except (ValueError, UnicodeDecodeError) as e:
        st.error(f"No se pudo leer el archivo: {e}")
        return
    faltan = [c for c in COLS if c not in datos.columns]
    if faltan:
        st.error("Faltan columnas: " + ", ".join(faltan))
        return
    X = datos[COLS].apply(pd.to_numeric, errors="coerce")
    malas = X.isna().any(axis=1) | ~X["cCLRI"].between(0, 100)
    if malas.any():
        st.warning(f"Se omiten {int(malas.sum())} filas con datos vacíos, no numéricos o con roya fuera de 0 a 100.")
    if malas.all():
        return
    sal = datos.loc[~malas].copy()
    sal["roya_28_dias"] = predecir(X[~malas]).round(1)
    sal["semaforo"] = sal["roya_28_dias"].map(color)
    sal["mensaje"] = sal["semaforo"].map(MENSAJE)
    nuevas = ["roya_28_dias", "semaforo", "mensaje"]
    st.dataframe(sal[nuevas + [c for c in sal.columns if c not in nuevas]], width="stretch", hide_index=True)
    st.download_button("Descargar los resultados", sal.to_csv(index=False).encode("utf-8-sig"),
                       "resultados_roya.csv", "text/csv")
    aviso()


def acerca():
    st.title("Acerca del piloto")
    st.markdown(f"""
**Datos.** Lasso, E., Corrales, D. C., Avelino, J., de Melo Virginio Filho, E., & Corrales, J. C. (2020).
*Discovering weather periods and crop properties favorable for coffee rust incidence from feature selection
approaches*. Computers and Electronics in Agriculture, 176, 105640.
https://doi.org/10.1016/j.compag.2020.105640. Conjunto de datos en Mendeley Data, V1, licencia CC BY 4.0:
https://doi.org/10.17632/wpy54dw6t7.1

**Modelo.** XGBoost que estima el cambio de la roya en 28 días y lo suma a la de hoy. Se entrenó con las fechas
1 a 86 y se probó con las fechas 88 a 111. Usa variables de tendencia calculadas con Rbeast.

**Resultados en la prueba**
- Reduce el error medio {META['reportado']['mejora_mae']:.1%} frente a la persistencia (MAE {META['reportado']['MAE']:.2f}
  frente a {META['persistencia']['MAE']:.2f}). Gana en 19 de las 24 fechas; intervalo de confianza del 95 % de la
  mejora: 2.7 % a 11.7 %; prueba de Wilcoxon, p = 0.0014.
- Acierta el color del semáforo en el {META['semaforo_modelo']['aciertos'] / META['semaforo_modelo']['total']:.1%} de los
  casos y anuncia {META['semaforo_modelo']['rojos_anunciados']} de los {META['semaforo_modelo']['rojos_reales']} meses en rojo.

**Alcance**
- Herramienta de apoyo para el técnico, que la usa junto con lo que observa en campo.
- Los datos son de Turrialba (Costa Rica); para otra región, como el Cauca, se reentrena con datos locales.
- Los cortes del semáforo son una propuesta para revisar con el técnico.

**Proyecto.** Curso Aprendizaje de máquina en bioinformática, Maestría, Universidad del Cauca. Metodología CRISP-DM.
""")


st.navigation([
    st.Page(inicio, title="Inicio", icon="🏠", default=True),
    st.Page(resultados, title="Resultados", icon="📊"),
    st.Page(prediccion, title="Predicción", icon="🎯"),
    st.Page(masiva, title="Predicción con archivo", icon="📁"),
    st.Page(acerca, title="Acerca", icon="ℹ️"),
]).run()
