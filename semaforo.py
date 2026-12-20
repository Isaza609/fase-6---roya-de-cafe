"""Semáforo de la Fase 5. Los cortes son una propuesta, sin validar por un técnico."""
CORTE_AMARILLO = 15
CORTE_ROJO = 30

MENSAJE = {"verde": "Monitoreo normal", "amarillo": "Revisar y preparar el control", "rojo": "Controlar"}
ICONO = {"verde": "🟢", "amarillo": "🟡", "rojo": "🔴"}


def color(roya):
    if roya < CORTE_AMARILLO:
        return "verde"
    return "amarillo" if roya < CORTE_ROJO else "rojo"
