"""Reentrena el modelo elegido en la Fase 4 y comprueba que reproduce las cifras reportadas.

No busca hiperparámetros: usa los que se eligieron con la validación temporal.
Uso:  python entrenar.py
Escribe en modelo/: modelo.json (XGBoost), metadatos.json y casos_prueba.csv.
"""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor

from semaforo import color

RAIZ = Path(__file__).parent
DATOS = RAIZ / "datos"
MODELO = RAIZ / "modelo"

SEED = 42
UMBRAL_REDUNDANCIA = 0.8
HIPERPARAMETROS = {"n_estimators": 500, "max_depth": 13, "learning_rate": 0.001,
                   "subsample": 0.95, "colsample_bytree": 0.7}
CULTIVO = ["hGrowth", "cCLRI", "shade", "management"]
RBEAST = ["b_tendencia", "b_pendiente", "b_cp_reciente", "b_desvio"]
OBJETIVO = "pCLRI"
# Cifras de las fases 4 y 5 (cuaderno ejecutado en Linux). Con los mismos datos, semilla e hiperparámetros,
# XGBoost cambia un poco según el sistema y el número de hilos, por eso se acepta una diferencia pequeña.
REPORTADO = {"MAE": 12.05, "RMSE": 16.40, "mejora_mae": 0.069}
TOLERANCIA = 0.1


def preparar():
    """Repite la preparación de la Fase 3 sobre las ventanas de 4 días."""
    d14 = pd.read_csv(DATOS / "CLRI_14D.csv")
    d4 = pd.read_csv(DATOS / "CLRI_4D.csv")
    # Los dos archivos tienen las mismas filas en el mismo orden
    assert d14[CULTIVO + [OBJETIVO]].equals(d4[CULTIVO + [OBJETIVO]])
    clima14 = [c for c in d14.columns if c not in CULTIVO + [OBJETIVO]]
    d4["date_id"] = d14[clima14].ne(d14[clima14].shift()).any(axis=1).cumsum()
    d4["trt"] = (d4["shade"].map({1: "Sombra", 0: "Sol"}) + " · "
                 + d4["management"].map({1: "alto", 0: "medio"}))
    d4 = d4[d4["date_id"] != 87]          # mes copiado (Fase 3, 7.1)
    entradas = [c for c in d4.columns if c not in [OBJETIVO, "date_id", "trt"]]
    clima = [c for c in entradas if c not in CULTIVO]
    entradas = clima + CULTIVO + RBEAST   # mismo orden que el cuaderno
    d4 = d4.merge(pd.read_csv(DATOS / "f4_rbeast.csv"), on=["trt", "date_id"], how="left")
    assert d4[RBEAST].notna().all().all()
    train = d4[d4["date_id"] <= 86].reset_index(drop=True)
    test = d4[d4["date_id"] >= 88].reset_index(drop=True)
    assert (len(train), len(test)) == (342, 96)
    return train, test, entradas


def seleccionar_atributos(X, y, umbral):
    """Quita atributos redundantes; conserva de cada grupo el más relacionado con y (Spearman)."""
    relevancia = X.corrwith(y, method="spearman").abs().sort_values(ascending=False)
    C = X.corr().abs()
    elegidos = []
    for c in relevancia.index:
        if all(C.loc[c, e] <= umbral for e in elegidos):
            elegidos.append(c)
    return elegidos


def metricas(real, pred):
    e = np.asarray(real) - np.asarray(pred)
    r = np.asarray(real)
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ((r - r.mean()) ** 2).sum())}


def resumen_semaforo(real, pred):
    r, p = [color(v) for v in real], [color(v) for v in pred]
    return {"aciertos": sum(a == b for a, b in zip(r, p)), "total": len(r),
            "rojos_reales": r.count("rojo"),
            "rojos_anunciados": sum(a == b == "rojo" for a, b in zip(r, p)),
            "falsas_alarmas_rojas": sum(b == "rojo" and a != "rojo" for a, b in zip(r, p))}


def main():
    train, test, entradas = preparar()
    cols = seleccionar_atributos(train[entradas], train[OBJETIVO], UMBRAL_REDUNDANCIA)
    modelo = XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0, **HIPERPARAMETROS)
    # El modelo aprende el cambio de la roya; después se suma a la roya de hoy
    modelo.fit(train[cols].to_numpy(), (train[OBJETIVO] - train["cCLRI"]).to_numpy())
    pred = np.clip(modelo.predict(test[cols].to_numpy()) + test["cCLRI"].to_numpy(), 0, 100)

    m_mod, m_per = metricas(test[OBJETIVO], pred), metricas(test[OBJETIVO], test["cCLRI"])
    s_mod, s_per = resumen_semaforo(test[OBJETIVO], pred), resumen_semaforo(test[OBJETIVO], test["cCLRI"])
    print(f"Entradas: {len(cols)}")
    print("Modelo      :", {k: round(v, 3) for k, v in m_mod.items()}, s_mod)
    print("Persistencia:", {k: round(v, 3) for k, v in m_per.items()}, s_per)

    # Cifras reportadas en las fases 4 y 5. Si se alejan, no se guarda nada.
    revisiones = {
        "35 entradas": len(cols) == 35,
        f"MAE del modelo 12.05 ± {TOLERANCIA}": abs(m_mod["MAE"] - REPORTADO["MAE"]) <= TOLERANCIA,
        f"RMSE del modelo 16.40 ± {TOLERANCIA}": abs(m_mod["RMSE"] - REPORTADO["RMSE"]) <= TOLERANCIA,
        "MAE de la persistencia 12.95": round(m_per["MAE"], 2) == 12.95,
        "semáforo: 68 de 96 colores correctos": s_mod["aciertos"] == 68,
        "semáforo: 46 de 57 rojos anunciados": (s_mod["rojos_anunciados"], s_mod["rojos_reales"]) == (46, 57),
    }
    for nombre, ok in revisiones.items():
        print("OK   " if ok else "FALLA", nombre)
    if not all(revisiones.values()):
        raise SystemExit("El modelo no reproduce las cifras reportadas; no se guardó.")

    MODELO.mkdir(exist_ok=True)
    modelo.get_booster().save_model(MODELO / "modelo.json")
    casos = test[["date_id", "trt"] + cols].copy()
    casos["real"], casos["prediccion"] = test[OBJETIVO], pred
    casos.to_csv(MODELO / "casos_prueba.csv", index=False, encoding="utf-8")
    meta = {"entradas": cols, "hiperparametros": HIPERPARAMETROS, "semilla": SEED,
            "rango_entrenamiento": {c: [float(train[c].min()), float(train[c].max())] for c in cols},
            "reportado": REPORTADO, "modelo": m_mod, "persistencia": m_per,
            "mejora_mae": 1 - m_mod["MAE"] / m_per["MAE"],
            "semaforo_modelo": s_mod, "semaforo_persistencia": s_per,
            "versiones": {"sistema": platform.system(), "python": platform.python_version(), "numpy": np.__version__,
                          "pandas": pd.__version__, "xgboost": xgboost.__version__}}
    (MODELO / "metadatos.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Guardado en modelo/")


if __name__ == "__main__":
    main()
