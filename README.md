# Proyecto Final: API RESTful de Inteligencia Artificial con FastAPI

## 1. Descripción del proyecto

Este proyecto consiste en el desarrollo de un backend utilizando Python y FastAPI, que permite ejecutar tres algoritmos de Inteligencia Artificial mediante endpoints HTTP de tipo POST.

Los algoritmos implementados son:

1. **Algoritmo Genético:** búsqueda y reconstrucción de un mensaje oculto.
2. **Árbol de Decisión:** aprendizaje supervisado para la clasificación de riesgo cardíaco.
3. **K-Means:** aprendizaje no supervisado para la agrupación de datos mediante clusters.

## 2. Tecnologías utilizadas

- Python 3.10 o superior.
- FastAPI.
- Uvicorn.
- Pydantic.
- NumPy.
- Pandas.
- Scikit-learn.

## 3. Estructura del proyecto

```text
proyecto_final_ia/
│
├── main.py
├── models.py
├── services.py
├── dataset_cardiaco_simulado.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## 4. Instalación y configuración

### Requisitos previos

Tener instalado Python 3.10 o superior y Git.

### Clonar el repositorio

```bash
git clone https://github.com/IngeFerDani/proyecto_final_ia.git
```

Entrar a la carpeta:

```bash
cd proyecto_final_ia
```

### Crear el entorno virtual

```bash
python -m venv .venv
```

### Activar el entorno virtual

En Windows:

```powershell
.venv\Scripts\activate
```

### Instalar las dependencias

```bash
pip install -r requirements.txt
```

## 5. Ejecución del proyecto

Iniciar el servidor con Uvicorn:

```bash
uvicorn main:app --reload
```

La API estará disponible en:

```text
http://127.0.0.1:8000
```

La documentación interactiva de Swagger se encuentra en:

```text
http://localhost:8000/docs
```

Desde Swagger se pueden ejecutar y probar los tres endpoints.

## 6. Endpoints disponibles

### 6.1 Algoritmo Genético

**Método:** POST

**Ruta:** `/genetico`

Reconstruye un mensaje oculto mediante un algoritmo genético.

**Parámetros de entrada:**

| Parámetro | Tipo | Restricción |
|---|---|---|
| mensaje_oculto | string | Mensaje objetivo |
| tam_poblacion | integer | Mayor que 10 y máximo 500 |
| max_generaciones | integer | Mayor que 1 y máximo 1000 |
| prob_cruce | float | Entre 0 y 1 |
| prob_mutacion | float | Entre 0 y 0.5 |

**Ejemplo de petición JSON:**

```json
{
  "mensaje_oculto": "IA EVOLUTIVA 2026",
  "tam_poblacion": 150,
  "max_generaciones": 500,
  "prob_cruce": 0.85,
  "prob_mutacion": 0.02
}
```

**Respuesta esperada:**

Devuelve el mensaje reconstruido, la aptitud alcanzada, las generaciones ejecutadas, el estado de convergencia y el historial de fitness.

### 6.2 Árbol de Decisión

**Método:** POST

**Ruta:** `/arbol_decision`

Clasifica el riesgo de afección cardíaca mediante un modelo de aprendizaje supervisado entrenado con un conjunto de datos simulado.

**Parámetros de entrada:**

| Parámetro | Tipo | Restricción |
|---|---|---|
| edad | integer | 18 a 100 |
| presion_sistolica | integer | 80 a 220 |
| colesterol | integer | 100 a 500 |
| frecuencia_max | integer | 60 a 220 |
| angina_ejercicio | integer | 0 o 1 |

**Ejemplo de petición JSON:**

```json
{
  "edad": 55,
  "presion_sistolica": 145,
  "colesterol": 240,
  "frecuencia_max": 130,
  "angina_ejercicio": 1
}
```

**Respuesta obtenida en la prueba:**

```json
{
  "estado": "exitoso",
  "paciente_evaluado": {
    "edad": 55,
    "presion_sistolica": 145,
    "colesterol": 240,
    "frecuencia_max": 130,
    "angina_ejercicio": 1
  },
  "clase_predicha": 1,
  "diagnostico_texto": "Riesgo de Afección Cardiaca Detectado",
  "probabilidad_riesgo": 1,
  "nivel_riesgo": "Alto"
}
```

### 6.3 Clustering K-Means

**Método:** POST

**Ruta:** `/cluster`

Agrupa muestras de datos mediante el algoritmo K-Means, calculando los centroides finales y la inercia WCSS.

**Parámetros de entrada:**

| Parámetro | Tipo | Restricción |
|---|---|---|
| k_clusters | integer | 2 a 10 |
| max_iteraciones | integer | Mayor que 5 y máximo 500 |
| datos | List[List[float]] | Matriz de datos numéricos |

**Ejemplo de petición JSON:**

```json
{
  "k_clusters": 3,
  "max_iteraciones": 100,
  "datos": [
    [25.4, 60.1],
    [26.1, 59.8],
    [80.2, 15.3],
    [81.0, 14.8],
    [55.0, 48.9],
    [54.5, 49.2]
  ]
}
```

**Respuesta obtenida en la prueba:**

```json
{
  "estado": "exitoso",
  "k_utilizado": 3,
  "num_muestras": 6,
  "centroides_finales": [
    [80.6, 15.05],
    [54.75, 49.05],
    [25.75, 59.95]
  ],
  "etiquetas_asignadas": [2, 2, 0, 0, 1, 1],
  "inercia_wcss": 0.9050000000000022
}
```

## 7. Validación de datos

Los modelos Pydantic se encuentran centralizados en `models.py`.

La API valida los parámetros de entrada y rechaza las solicitudes que no cumplen las restricciones establecidas.

Cuando se envían datos incorrectos, FastAPI devuelve el código HTTP 422 (Unprocessable Entity).

Se realizaron pruebas de validación en los tres endpoints para comprobar el rechazo de datos fuera de los rangos permitidos y estructuras incorrectas.

## 8. Arquitectura del proyecto

El proyecto está organizado en tres archivos principales:

- **main.py:** inicializa FastAPI y declara los tres endpoints POST.
- **models.py:** contiene los modelos Pydantic para validar las solicitudes y estructurar las respuestas.
- **services.py:** contiene la lógica de los algoritmos genético, árbol de decisión y K-Means.

El archivo `dataset_cardiaco_simulado.csv` contiene los datos utilizados para entrenar el modelo de árbol de decisión.

## 9. Consideraciones

El conjunto de datos utilizado para la clasificación cardíaca es simulado. Los resultados tienen fines académicos y no representan diagnósticos médicos reales.

## 10. Integrantes
 - **Fernanda Daniela López Salado**
 - **David Cano Ortega**
 - **Tonny Eduardo Palacios Vidal**

