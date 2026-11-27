
from fastapi import FastAPI

from models import (
    GeneticoRequest,
    GeneticoResponse,
    ArbolDecisionRequest,
    ArbolDecisionResponse,
    ClusterRequest,
    ClusterResponse
)

from services import (
    algoritmo_genetico,
    predecir_riesgo,
    ejecutar_clustering
)


# ==========================================
# CONFIGURACION DE FASTAPI
# ==========================================

app = FastAPI(
    title="API RESTful de Inteligencia Artificial",
    description="API con tres algoritmos de Inteligencia Artificial: Genético, Árbol de Decisión y K-Means.",
    version="1.0.0"
)


# ==========================================
# ENDPOINT 1: ALGORITMO GENETICO
# ==========================================

@app.post(
    "/genetico",
    response_model=GeneticoResponse,
    tags=["Algoritmo Genético"]
)
def resolver_genetico(datos: GeneticoRequest):

    resultado = algoritmo_genetico(
        objetivo=datos.mensaje_oculto,
        tam_poblacion=datos.tam_poblacion,
        max_generaciones=datos.max_generaciones,
        prob_cruce=datos.prob_cruce,
        prob_mutacion=datos.prob_mutacion
    )

    return resultado


# ==========================================
# ENDPOINT 2: ARBOL DE DECISION
# ==========================================

@app.post(
    "/arbol_decision",
    response_model=ArbolDecisionResponse,
    tags=["Árbol de Decisión"]
)
def resolver_arbol_decision(datos: ArbolDecisionRequest):

    resultado = predecir_riesgo(datos)

    return resultado


# ==========================================
# ENDPOINT 3: K-MEANS
# ==========================================

@app.post(
    "/cluster",
    response_model=ClusterResponse,
    tags=["Clustering K-Means"]
)
def resolver_cluster(datos: ClusterRequest):

    resultado = ejecutar_clustering(
        datos=datos.datos,
        k_clusters=datos.k_clusters,
        max_iteraciones=datos.max_iteraciones
    )

    return resultado
