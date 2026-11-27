
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


# algoritmo genetico

ALFABETO = "ABCDEFGHIJKLMNÑOPQRSTUVWXYZ0123456789 "


# arma una cadena aleatoria del tamaño del mensaje
def crear_individuo(longitud, alfabeto, rng):
    return "".join(rng.choice(alfabeto) for _ in range(longitud))

# genera la poblacion inicial de cadenas
def crear_poblacion(tamano, longitud, alfabeto, rng):
    return [
        crear_individuo(longitud, alfabeto, rng)
        for _ in range(tamano)
    ]

# cuenta cuantas letras le atinaron en la posicion exacta
def evaluar_fitness(individuo, objetivo):
    return sum(
        1 for s, t in zip(individuo, objetivo)
        if s == t
    )

# agarra k individuos al azar y se queda con el que tenga mejor fitness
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

# parte dos cadenas a la mitad desde un punto aleatorio y las cruza
def cruce_punto(padre1, padre2, prob_cruce, rng):
    if len(padre1) < 2 or rng.random() >= prob_cruce:
        return padre1, padre2

    punto_corte = rng.randint(1, len(padre1) - 1)

    hijo1 = padre1[:punto_corte] + padre2[punto_corte:]
    hijo2 = padre2[:punto_corte] + padre1[punto_corte:]

    return hijo1, hijo2

# cambia letras al azar segun la probabilidad de mutacion
def mutacion(individuo, prob_mutacion, alfabeto, rng):
    resultado = []

    for caracter in individuo:
        if rng.random() < prob_mutacion:
            resultado.append(rng.choice(alfabeto))
        else:
            resultado.append(caracter)

    return "".join(resultado)

# ciclo principal que evoluciona la poblacion hasta encontrar el mensaje
def algoritmo_genetico(
    objetivo,
    tam_poblacion=150,
    max_generaciones=200,
    prob_cruce=0.85,
    prob_mutacion=0.01
):

    if not objetivo:
        raise ValueError("El mensaje objetivo no puede estar vacío.")

    rng = random.Random(42)

    # agrega caracteres del objetivo si no venian en el alfabeto base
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

        # si ya coinciden todas las letras se detiene
        if mejor_fitness == longitud:
            convergencia = True
            break

        # elitismo para no perder al mejor de la generacion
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



# clustering k-means

# escoge k puntos al azar del dataset como centroides iniciales
def inicializacion_centroides(X, K, rng):

    indices_aleatorios = rng.choice(
        X.shape[0],
        K,
        replace=False
    )

    return X[indices_aleatorios].copy()


def calcular_distancia_euclidiana(a, b):

    return np.sqrt(np.sum((a - b) ** 2))

# calcula distancia de cada punto a los centroides y lo manda al mas cercano
def asignar_cluster(X, centroides):

    distancias = np.linalg.norm(
        X[:, np.newaxis, :] - centroides[np.newaxis, :, :],
        axis=2
    )

    return np.argmin(distancias, axis=1)

# mueve cada centroide al promedio de los puntos de su grupo
def recalcular_centroides(X, etiquetas, K, rng):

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

# suma de distancias al cuadrado para medir que tan compactos quedaron los grupos
def calcular_inercia(X, centroides, etiquetas):
   
    inercia = 0.0

    for k in range(len(centroides)):

        puntos_cluster = X[etiquetas == k]

        if len(puntos_cluster) > 0:

            inercia += np.sum(
                (puntos_cluster - centroides[k]) ** 2
            )

    return float(inercia)

# itera asignando grupos y moviendo centroides hasta que ya casi no cambien
def kmeans(X, K, max_iter=100, tolerancia=1e-4):

    rng = np.random.default_rng(20)

    # Inicialización de centroides
    centroides = inicializacion_centroides(
        X,
        K,
        rng
    )

    for iteracion in range(max_iter):

        
        etiquetas = asignar_cluster(
            X,
            centroides
        )

    
        nuevos_centroides = recalcular_centroides(
            X,
            etiquetas,
            K,
            rng
        )

        # revisa cuanto se movieron los centroides para ver si ya convergio
        desplazamiento = np.linalg.norm(
            nuevos_centroides - centroides
        )

        centroides = nuevos_centroides

        if desplazamiento <= tolerancia:
            break

    etiquetas = asignar_cluster(
        X,
        centroides
    )

    inercia = calcular_inercia(
        X,
        centroides,
        etiquetas
    )

    return centroides, etiquetas, inercia

# convierte los datos a matriz de numpy y arma la respuesta para la api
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
