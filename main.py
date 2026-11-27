
from fastapi import FastAPI

# importamos los modelos para validar los datos que entran y salen
from models import (
    GeneticoRequest,
    GeneticoResponse,
    ArbolDecisionRequest,
    ArbolDecisionResponse,
    ClusterRequest,
    ClusterResponse
)
# funciones donde esta la logica de cada algoritmo
from services import (
    algoritmo_genetico,
    predecir_riesgo,
    ejecutar_clustering
)

# inicializamos la app de fastapi
app = FastAPI(
    title="API RESTful de Inteligencia Artificial",
    description="API con tres algoritmos de Inteligencia Artificial: Genético, Árbol de Decisión y K-Means.",
    version="1.0.0"
)


# ruta para correr el algoritmo genetico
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


# ruta para evaluar riesgo usando el arbol de decision 


@app.post(
    "/arbol_decision",
    response_model=ArbolDecisionResponse,
    tags=["Árbol de Decisión"]
)
def resolver_arbol_decision(datos: ArbolDecisionRequest):

    resultado = predecir_riesgo(datos)

    return resultado


# ruta para agrupar datos con k-means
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
