
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


# =====================================================
# 1. ALGORITMO GENETICO
# =====================================================

ALFABETO = "ABCDEFGHIJKLMNÑOPQRSTUVWXYZ0123456789 "


def crear_individuo(longitud, alfabeto, rng):
    """
    Genera una cadena aleatoria del tamaño del mensaje objetivo.
    """
    return "".join(rng.choice(alfabeto) for _ in range(longitud))


def crear_poblacion(tamano, longitud, alfabeto, rng):
    """
    Crea una población de individuos aleatorios.
    """
    return [
        crear_individuo(longitud, alfabeto, rng)
        for _ in range(tamano)
    ]


def evaluar_fitness(individuo, objetivo):
    """
    Calcula cuántos caracteres coinciden en la misma posición.
    """
    return sum(
        1 for s, t in zip(individuo, objetivo)
        if s == t
    )


def seleccion_torneo(poblacion, fitness_poblacion, rng, k=3):
    """
    Selecciona al mejor individuo mediante torneo.
    """
    seleccionados = rng.sample(
        range(len(poblacion)),
        min(k, len(poblacion))
    )

    mejor_indice = max(
        seleccionados,
        key=lambda i: fitness_poblacion[i]
    )

    return poblacion[mejor_indice]


def cruce_punto(padre1, padre2, prob_cruce, rng):
    """
    Combina dos padres mediante un punto de corte aleatorio.
    """
    if len(padre1) < 2 or rng.random() >= prob_cruce:
        return padre1, padre2

    punto_corte = rng.randint(1, len(padre1) - 1)

    hijo1 = padre1[:punto_corte] + padre2[punto_corte:]
    hijo2 = padre2[:punto_corte] + padre1[punto_corte:]

    return hijo1, hijo2


def mutacion(individuo, prob_mutacion, alfabeto, rng):
    """
    Modifica aleatoriamente los caracteres del individuo.
    """
    resultado = []

    for caracter in individuo:
        if rng.random() < prob_mutacion:
            resultado.append(rng.choice(alfabeto))
        else:
            resultado.append(caracter)

    return "".join(resultado)


def algoritmo_genetico(
    objetivo,
    tam_poblacion=150,
    max_generaciones=200,
    prob_cruce=0.85,
    prob_mutacion=0.01
):
    """
    Ejecuta el algoritmo genético para reconstruir
    el mensaje objetivo.
    """

    if not objetivo:
        raise ValueError("El mensaje objetivo no puede estar vacío.")

    rng = random.Random(42)

    # Agregar los caracteres del objetivo que no estén
    # incluidos en el alfabeto original.
    alfabeto = "".join(
        dict.fromkeys(ALFABETO + objetivo)
    )

    longitud = len(objetivo)

    poblacion = crear_poblacion(
        tam_poblacion,
        longitud,
        alfabeto,
        rng
    )

    historial_max = []
    solucion_obtenida = ""
    aptitud_alcanzada = 0
    convergencia = False
    generaciones_ejecutadas = 0

    for generacion in range(max_generaciones):

        fitness_poblacion = [
            evaluar_fitness(individuo, objetivo)
            for individuo in poblacion
        ]

        indice_mejor = fitness_poblacion.index(
            max(fitness_poblacion)
        )

        individuo_mejor = poblacion[indice_mejor]
        mejor_fitness = fitness_poblacion[indice_mejor]

        historial_max.append(mejor_fitness)

        solucion_obtenida = individuo_mejor
        aptitud_alcanzada = mejor_fitness
        generaciones_ejecutadas = generacion + 1

        # Criterio de parada
        if mejor_fitness == longitud:
            convergencia = True
            break

        # Elitismo: conservar al mejor individuo
        nueva_poblacion = [individuo_mejor]

        # Crear los nuevos individuos
        while len(nueva_poblacion) < tam_poblacion:

            padre1 = seleccion_torneo(
                poblacion,
                fitness_poblacion,
                rng
            )

            padre2 = seleccion_torneo(
                poblacion,
                fitness_poblacion,
                rng
            )

            hijo1, hijo2 = cruce_punto(
                padre1,
                padre2,
                prob_cruce,
                rng
            )

            hijo1 = mutacion(
                hijo1,
                prob_mutacion,
                alfabeto,
                rng
            )

            nueva_poblacion.append(hijo1)

            if len(nueva_poblacion) < tam_poblacion:

                hijo2 = mutacion(
                    hijo2,
                    prob_mutacion,
                    alfabeto,
                    rng
                )

                nueva_poblacion.append(hijo2)

        poblacion = nueva_poblacion

    return {
        "estado": "exitoso",
        "mensaje_oculto_objetivo": objetivo,
        "solucion_obtenida": solucion_obtenida,
        "aptitud_alcanzada": aptitud_alcanzada,
        "generaciones_ejecutadas": generaciones_ejecutadas,
        "convergencia": convergencia,
        "historial_fitness_max": historial_max
    }


# =====================================================
# 2. ARBOL DE DECISION - RIESGO CARDIACO
# =====================================================

# Ruta del archivo CSV dentro del proyecto
RUTA_DATASET = (
    Path(__file__).resolve().parent
    / "dataset_cardiaco_simulado.csv"
)

# Características utilizadas para entrenar el modelo
COLUMNAS_ENTRADA = [
    "Edad",
    "PresionSistolica",
    "Colesterol",
    "FrecuenciaMax",
    "AnginaEjercicio"
]

COLUMNA_OBJETIVO = "DiagnosticoCardiopatia"


def entrenar_arbol():
    """
    Carga el dataset y entrena el árbol de decisión podado
    siguiendo la práctica original.
    """

    if not RUTA_DATASET.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset: {RUTA_DATASET}"
        )

    df_cardio = pd.read_csv(RUTA_DATASET)

    columnas_requeridas = COLUMNAS_ENTRADA + [COLUMNA_OBJETIVO]

    faltantes = [
        columna for columna in columnas_requeridas
        if columna not in df_cardio.columns
    ]

    if faltantes:
        raise ValueError(
            f"Faltan columnas en el dataset: {faltantes}"
        )

    if df_cardio[columnas_requeridas].isnull().any().any():
        raise ValueError(
            "El dataset contiene valores vacíos."
        )

    X = df_cardio[COLUMNAS_ENTRADA]
    y = df_cardio[COLUMNA_OBJETIVO]

    # División de entrenamiento y pruebas
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=10
    )

    # Árbol de decisión podado de la práctica
    arbol = DecisionTreeClassifier(
        random_state=10,
        criterion="entropy",
        max_depth=3,
        min_samples_leaf=5
    )

    arbol.fit(X_train, y_train)

    return arbol


# Entrenar una sola vez al cargar los servicios
MODELO_ARBOL = entrenar_arbol()


def predecir_riesgo(paciente):
    """
    Predice el riesgo de afección cardiaca de un paciente.
    """

    datos = pd.DataFrame(
        [[
            paciente.edad,
            paciente.presion_sistolica,
            paciente.colesterol,
            paciente.frecuencia_max,
            paciente.angina_ejercicio
        ]],
        columns=COLUMNAS_ENTRADA
    )

    clase_predicha = int(
        MODELO_ARBOL.predict(datos)[0]
    )

    probabilidades = MODELO_ARBOL.predict_proba(datos)[0]

    indice_clase_positiva = list(
        MODELO_ARBOL.classes_
    ).index(1)

    probabilidad_riesgo = float(
        probabilidades[indice_clase_positiva]
    )

    if clase_predicha == 1:
        diagnostico = "Riesgo de Afección Cardiaca Detectado"
    else:
        diagnostico = "Sin Riesgo de Afección Cardiaca Detectado"

    if probabilidad_riesgo < 0.33:
        nivel_riesgo = "Bajo"
    elif probabilidad_riesgo < 0.66:
        nivel_riesgo = "Moderado"
    else:
        nivel_riesgo = "Alto"

    return {
        "estado": "exitoso",
        "paciente_evaluado": {
            "edad": paciente.edad,
            "presion_sistolica": paciente.presion_sistolica,
            "colesterol": paciente.colesterol,
            "frecuencia_max": paciente.frecuencia_max,
            "angina_ejercicio": paciente.angina_ejercicio
        },
        "clase_predicha": clase_predicha,
        "diagnostico_texto": diagnostico,
        "probabilidad_riesgo": probabilidad_riesgo,
        "nivel_riesgo": nivel_riesgo
    }


# =====================================================
# 3. K-MEANS - CLUSTERING
# =====================================================

def inicializacion_centroides(X, K, rng):
    """
    Selecciona K centroides aleatorios del espacio muestral.
    """

    indices_aleatorios = rng.choice(
        X.shape[0],
        K,
        replace=False
    )

    return X[indices_aleatorios].copy()


def calcular_distancia_euclidiana(a, b):
    """
    Calcula la distancia euclidiana entre dos puntos.
    """

    return np.sqrt(np.sum((a - b) ** 2))


def asignar_cluster(X, centroides):
    """
    Asigna cada punto al centroide más cercano.
    """

    distancias = np.linalg.norm(
        X[:, np.newaxis, :] - centroides[np.newaxis, :, :],
        axis=2
    )

    return np.argmin(distancias, axis=1)


def recalcular_centroides(X, etiquetas, K, rng):
    """
    Calcula nuevamente los centroides de cada cluster.
    Si un cluster queda vacío, selecciona un punto aleatorio.
    """

    N, D = X.shape

    nuevos_centroides = np.zeros((K, D))

    for k in range(K):

        puntos_cluster = X[etiquetas == k]

        if len(puntos_cluster) > 0:

            nuevos_centroides[k] = np.mean(
                puntos_cluster,
                axis=0
            )

        else:

            indice = rng.choice(N)

            nuevos_centroides[k] = X[indice]

    return nuevos_centroides


def calcular_inercia(X, centroides, etiquetas):
    """
    Calcula la inercia WCSS: suma de distancias
    cuadradas de los puntos a sus centroides.
    """

    inercia = 0.0

    for k in range(len(centroides)):

        puntos_cluster = X[etiquetas == k]

        if len(puntos_cluster) > 0:

            inercia += np.sum(
                (puntos_cluster - centroides[k]) ** 2
            )

    return float(inercia)


def kmeans(X, K, max_iter=100, tolerancia=1e-4):
    """
    Implementación manual del algoritmo K-Means.
    """

    rng = np.random.default_rng(20)

    # Inicialización de centroides
    centroides = inicializacion_centroides(
        X,
        K,
        rng
    )

    for iteracion in range(max_iter):

        # Asignación de clusters
        etiquetas = asignar_cluster(
            X,
            centroides
        )

        # Recalcular centroides
        nuevos_centroides = recalcular_centroides(
            X,
            etiquetas,
            K,
            rng
        )

        # Verificar convergencia
        desplazamiento = np.linalg.norm(
            nuevos_centroides - centroides
        )

        centroides = nuevos_centroides

        if desplazamiento <= tolerancia:
            break

    # Reasignar etiquetas usando los centroides finales
    etiquetas = asignar_cluster(
        X,
        centroides
    )

    # Calcular WCSS
    inercia = calcular_inercia(
        X,
        centroides,
        etiquetas
    )

    return centroides, etiquetas, inercia


def ejecutar_clustering(datos, k_clusters, max_iteraciones):
    """
    Ejecuta K-Means y prepara la respuesta JSON.
    """

    X = np.array(datos, dtype=float)

    centroides, etiquetas, inercia = kmeans(
        X,
        K=k_clusters,
        max_iter=max_iteraciones
    )

    return {
        "estado": "exitoso",
        "k_utilizado": k_clusters,
        "num_muestras": int(X.shape[0]),
        "centroides_finales": centroides.tolist(),
        "etiquetas_asignadas": etiquetas.tolist(),
        "inercia_wcss": inercia
    }
