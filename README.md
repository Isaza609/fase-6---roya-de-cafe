# Semáforo de la roya del café

Fase 6 (despliegue) de un proyecto CRISP-DM del curso Aprendizaje de máquina en bioinformática, Universidad del Cauca.
La aplicación estima la incidencia de roya a 28 días y la traduce a un semáforo: verde < 15 %, amarillo 15–30 %, rojo ≥ 30 %.

Es un piloto académico de apoyo al técnico, no una alerta automática. En la prueba, el error medio (MAE) es 12.05
frente a 12.95 de la persistencia: mejora 6.9 % y no alcanza la meta del 20 %.

## Cómo ejecutarlo (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-entrenar.txt
.venv\Scripts\python entrenar.py
.venv\Scripts\python -m streamlit run app.py
```

`entrenar.py` reentrena el modelo con los hiperparámetros elegidos en la Fase 4 y solo lo guarda si queda a
menos de 0.1 puntos del MAE y el RMSE reportados y da los mismos aciertos del semáforo. XGBoost cambia un poco según el
sistema y el número de hilos: en Windows da un MAE de 12.00 y el reportado es 12.05.

## Archivos

| Archivo | Contenido |
|---|---|
| `app.py` | Aplicación de Streamlit |
| `semaforo.py` | Cortes y mensajes del semáforo |
| `entrenar.py` | Preparación de los datos, entrenamiento y comprobación |
| `datos/` | `CLRI_4D.csv` y `CLRI_14D.csv` (originales) y `f4_rbeast.csv` (variables de tendencia, calculadas en la Fase 4) |
| `modelo/` | Modelo entrenado, metadatos y casos de prueba; lo genera `entrenar.py` |

Las variables de Rbeast se leen de un archivo porque la librería no da exactamente lo mismo en cada corrida.

## Datos

Lasso, E., de Melo Virginio Filho, E., & Corrales, J. C. (2021). *Subsets according time windows for Coffee Leaf Rust
Incidence modeling*. Mendeley Data, V1. https://doi.org/10.17632/wpy54dw6t7.1. Licencia CC BY 4.0.
`f4_rbeast.csv` y `modelo/casos_prueba.csv` se derivan de esos datos.

Artículo: Lasso et al. (2020). Computers and Electronics in Agriculture, 176, 105640. https://doi.org/10.1016/j.compag.2020.105640
