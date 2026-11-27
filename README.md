# Proyecto Final de Fundamentos de Inteligencia Artificial

## Descripción

Este proyecto consiste en el desarrollo e implementación de un backend utilizando Python y FastAPI, que permite ejecutar tres algoritmos de Inteligencia Artificial mediante endpoints HTTP de tipo POST.

Los algoritmos implementados son:

1. **Algoritmo Genético:** búsqueda y reconstrucción de un mensaje oculto.
2. **Árbol de Decisión:** clasificación supervisada para la evaluación de riesgo cardíaco.
3. **K-Means:** aprendizaje no supervisado para agrupar datos mediante clusters.

## Tecnologías utilizadas

- Python
- FastAPI
- Uvicorn
- Pydantic
- NumPy
- Pandas
- Scikit-learn

## Estructura del proyecto

```text
proyecto_final_ia/
│
├── main.py
├── models.py
├── services.py
├── dataset_cardiaco_simulado.csv
├── requirements.txt
└── README.md
```

## Instalación

1. Clonar el repositorio:

```bash
git git clone https://github.com/IngeFerDani/proyecto_final_ia.git
```

2. Entrar a la carpeta del proyecto:

```bash
cd proyecto_final_ia
```

3. Crear un entorno virtual:

```bash
python -m venv .venv
```

4. Activar el entorno virtual en Windows:

```powershell
.venv\Scripts\activate
```

5. Instalar las dependencias:

```bash
pip install -r requirements.txt
```

## Ejecución del proyecto

Iniciar el servidor con el siguiente comando:

```bash
uvicorn main:app --reload
```

La API estará disponible en:

```text
http://127.0.0.1:8000
```

La documentación interactiva de Swagger se encuentra en:

```text
http://127.0.0.1:8000/docs
```

## Endpoints disponibles

### 1. Algoritmo Genético

**Método:** POST

**Ruta:** `/genetico`

Permite reconstruir un mensaje oculto mediante un algoritmo genético.

Parámetros:

- `mensaje_oculto`: mensaje que se desea reconstruir.
- `tam_poblacion`: tamaño de la población.
- `max_generaciones`: número máximo de generaciones.
- `prob_cruce`: probabilidad de cruce.
- `prob_mutacion`: probabilidad de mutación.

Devuelve la solución obtenida, la aptitud alcanzada, las generaciones ejecutadas y el historial de fitness.

### 2. Árbol de Decisión

**Método:** POST

**Ruta:** `/arbol_decision`

Permite clasificar el riesgo de afección cardíaca mediante un modelo de aprendizaje supervisado entrenado con un conjunto de datos simulado.

Parámetros:

- `edad`: edad del paciente.
- `presion_sistolica`: presión arterial sistólica.
- `colesterol`: nivel de colesterol.
- `frecuencia_max`: frecuencia cardíaca máxima.
- `angina_ejercicio`: indicador de angina durante el ejercicio (0 o 1).

Devuelve la clase predicha, el diagnóstico textual, la probabilidad de riesgo y el nivel de riesgo.

### 3. K-Means

**Método:** POST

**Ruta:** `/cluster`

Permite agrupar muestras mediante el algoritmo de clustering K-Means.

Parámetros:

- `k_clusters`: cantidad de grupos.
- `max_iteraciones`: número máximo de iteraciones.
- `datos`: matriz de muestras con sus características numéricas.

Devuelve los centroides finales, las etiquetas asignadas y la inercia WCSS.

## Arquitectura

El proyecto está organizado en tres archivos principales:

- **main.py:** contiene la aplicación FastAPI y los tres endpoints POST.
- **models.py:** contiene los modelos Pydantic para validar las solicitudes y estructurar las respuestas.
- **services.py:** contiene la implementación y ejecución de los tres algoritmos de Inteligencia Artificial.

## Consideraciones

El conjunto de datos utilizado para el árbol de decisión es simulado. Por lo tanto, sus resultados tienen fines académicos y no representan diagnósticos médicos reales.