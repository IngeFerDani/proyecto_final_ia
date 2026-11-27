
from typing import Literal
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# configuracion base para todos los esquemas, evita campos extra y fuerza tipos exactos
class ModeloBase(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )



# modelos para el algoritmo genetico

# parametros que recibe el endpoint para evolucionar el mensaje
class GeneticoRequest(ModeloBase):
    mensaje_oculto: str
    tam_poblacion: int = Field(gt=10, le=500)
    max_generaciones: int = Field(gt=1, le=1000)
    prob_cruce: float = Field(ge=0.0, le=1.0)
    prob_mutacion: float = Field(ge=0.0, le=0.5)

# lo que devuelve la api al terminar de correr el genetico
class GeneticoResponse(ModeloBase):
    estado: Literal["exitoso"]
    mensaje_oculto_objetivo: str
    solucion_obtenida: str
    aptitud_alcanzada: int
    generaciones_ejecutadas: int
    convergencia: bool
    historial_fitness_max: list[int]


# modelos para el arbol de decision

# datos clinicos del paciente con rangos permitidos
class ArbolDecisionRequest(ModeloBase):
    edad: int = Field(ge=18, le=100)
    presion_sistolica: int = Field(ge=80, le=220)
    colesterol: int = Field(ge=100, le=500)
    frecuencia_max: int = Field(ge=60, le=220)
    angina_ejercicio: Literal[0, 1]


class PacienteEvaluado(ModeloBase):
    edad: int
    presion_sistolica: int
    colesterol: int
    frecuencia_max: int
    angina_ejercicio: Literal[0, 1]

# respuesta con la prediccion y nivel de riesgo calculado
class ArbolDecisionResponse(ModeloBase):
    estado: Literal["exitoso"]
    paciente_evaluado: PacienteEvaluado
    clase_predicha: Literal[0, 1]
    diagnostico_texto: str
    probabilidad_riesgo: float = Field(ge=0.0, le=1.0)
    nivel_riesgo: str


# modelos para clustering k-means

class ClusterRequest(ModeloBase):
    k_clusters: int = Field(ge=2, le=10)
    max_iteraciones: int = Field(gt=5, le=500)
    datos: list[list[float]] = Field(min_length=2)

# checa que no vengan filas vacias ni valores raros como NaN o infinito
    @field_validator("datos")
    @classmethod
    def validar_datos_finitos(cls, matriz):
        for fila in matriz:
            if len(fila) < 1:
                raise ValueError("Cada muestra debe contener al menos una característica.")

            for valor in fila:
                if not isfinite(valor):
                    raise ValueError("Los datos no pueden contener valores infinitos o NaN.")

        return matriz

# verifica que todas las filas tengan el mismo tamaño y alcance para formar los k grupos
    @model_validator(mode="after")
    def validar_matriz(self):
        dimensiones = len(self.datos[0])

        for fila in self.datos:
            if len(fila) != dimensiones:
                raise ValueError(
                    "Todas las muestras deben tener la misma cantidad de características."
                )

        if len(self.datos) < self.k_clusters:
            raise ValueError(
                "El número de muestras debe ser mayor o igual al número de clusters."
            )

        return self

# estructura de salida con los centroides y a que grupo quedo cada punto
class ClusterResponse(ModeloBase):
    estado: Literal["exitoso"]
    k_utilizado: int
    num_muestras: int
    centroides_finales: list[list[float]]
    etiquetas_asignadas: list[int]
    inercia_wcss: float = Field(ge=0.0)
