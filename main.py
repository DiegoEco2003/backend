from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ============================================================
# CONFIGURACIÓN DE LA API
# ============================================================

app = FastAPI(
    title="API de Tasación Automotriz",
    description=(
        "API que estima el valor de mercado de vehículos "
        "usados mediante un modelo de aprendizaje supervisado."
    ),
    version="1.0.0"
)


# ============================================================
# CONFIGURACIÓN CORS
# ============================================================

origenes_permitidos = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://127.0.0.1:3000",
    "http://localhost:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origenes_permitidos,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# UBICACIÓN Y CARGA DEL MODELO
# ============================================================

CARPETA_BACKEND = Path(__file__).resolve().parent

RUTA_MODELO = (
    CARPETA_BACKEND
    / "modelo_tasacion_automotriz.pkl"
)

if not RUTA_MODELO.exists():
    raise FileNotFoundError(
        "No se encontró el archivo"
        "'modelo_tasacion_automotriz.pkl' dentro de la "
        "carpeta del backend."
    )

try:
    artefacto_modelo = joblib.load(RUTA_MODELO)

    # Nuestro archivo generado en Colab contiene un diccionario
    # con el Pipeline dentro de la clave "pipeline".
    if (
        isinstance(artefacto_modelo, dict)
        and "pipeline" in artefacto_modelo
    ):
        modelo = artefacto_modelo["pipeline"]

        nombre_modelo = artefacto_modelo.get(
            "nombre_modelo",
            "Modelo supervisado"
        )

        metricas_prueba = artefacto_modelo.get(
            "metricas_prueba",
            {}
        )

    # Esta alternativa permite cargar también un Pipeline
    # guardado directamente, sin diccionario.
    elif hasattr(artefacto_modelo, "predict"):
        modelo = artefacto_modelo
        nombre_modelo = type(modelo).__name__
        metricas_prueba = {}

    else:
        raise ValueError(
            "El archivo existe, pero no contiene"
            "un modelo válido."
        )

except Exception as error:
    raise RuntimeError(
        "No fue posible cargar el modelo entrenado. "
        f"Detalle: {str(error)}"
    ) from error


# ============================================================
# DATOS QUE RECIBIRÁ LA API
# ============================================================

ANIO_ACTUAL = datetime.now().year


class VehiculoEntrada(BaseModel):
    brand: str = Field(
        ...,
        min_length=1,
        description="Marca del vehículo"
    )

    year: int = Field(
        ...,
        ge=1990,
        le=ANIO_ACTUAL,
        description="Año de fabricación"
    )

    km_driven: float = Field(
        ...,
        ge=0,
        description="Kilometraje recorrido"
    )

    fuel: str = Field(
        ...,
        min_length=1,
        description="Tipo de combustible"
    )

    seller_type: str = Field(
        ...,
        min_length=1,
        description="Tipo de vendedor"
    )

    transmission: str = Field(
        ...,
        min_length=1,
        description="Tipo de transmisión"
    )

    owner: str = Field(
        ...,
        min_length=1,
        description="Condición del propietario"
    )


# ============================================================
# RUTA PRINCIPAL
# ============================================================

@app.get("/")
def inicio():
    return {
        "estado": "activo",
        "mensaje": "API de Tasación Automotriz funcionando",
        "modelo": nombre_modelo,
        "documentacion": "/docs"
    }


# ============================================================
# RUTA PARA VERIFICAR EL SERVICIO
# ============================================================

@app.get("/salud")
def verificar_salud():
    return {
        "estado": "correcto",
        "modelo_cargado": True,
        "archivo_modelo": RUTA_MODELO.name,
        "modelo": nombre_modelo
    }


# ============================================================
# RUTA DE PREDICCIÓN
# ============================================================

@app.post("/predecir")
def predecir_precio(vehiculo: VehiculoEntrada):
    try:
        datos_vehiculo = pd.DataFrame([
            {
                "year": vehiculo.year,
                "km_driven": vehiculo.km_driven,
                "fuel": vehiculo.fuel.strip(),
                "seller_type": vehiculo.seller_type.strip(),
                "transmission": vehiculo.transmission.strip(),
                "owner": vehiculo.owner.strip(),
                "brand": vehiculo.brand.strip()
            }
        ])

        prediccion = modelo.predict(
            datos_vehiculo
        )

        precio_estimado = float(
            prediccion[0]
        )

        if not np.isfinite(precio_estimado):
            raise ValueError(
                "El modelo produjo un valor no válido."
            )

        # Evitar mostrar un precio negativo
        precio_estimado = max(
            0.0,
            precio_estimado
        )

        respuesta = {
            "correcto": True,
            "precio_estimado": round(
                precio_estimado,
                2
            ),
            "moneda": "INR",
            "modelo": nombre_modelo,
            "vehiculo": vehiculo.model_dump()
        }

        if metricas_prueba:
            respuesta["metricas_referencia"] = (
                metricas_prueba
            )

        return respuesta

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "No fue posible realizar la predicción. "
                f"Detalle técnico: {str(error)}"
            )
        ) from error