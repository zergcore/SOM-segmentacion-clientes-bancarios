# Mapa Auto-Organizado (SOM) para Segmentación de Clientes Bancarios

## Descripción

Este proyecto implementa un **Mapa Auto-Organizado (Self-Organizing Map)** desde cero utilizando NumPy para segmentar clientes del dataset UCI Bank Marketing. La red neuronal no supervisada proyecta 29 variables codificadas sobre una grilla 2D de 10×10 neuronas, permitiendo descubrir perfiles de clientes sin etiquetas previas. El entrenamiento se realiza en modo online durante 200 épocas con vecindad gaussiana y decaimiento exponencial, logrando una reducción del error de cuantificación del 29.12 %. No se utilizan librerías externas de SOM; toda la lógica está codificada con NumPy.

## Estructura del Proyecto

```
├── entrega/                           # Directorio principal de entregables
│   ├── codigo_fuente/                 # Scripts de Python y datos base
│   │   ├── preprocesamiento_som.py    # Carga, exploración, codificación y normalización
│   │   ├── entrenamiento_som.py       # Clase SelfOrganizingMap + bucle de entrenamiento
│   │   ├── visualizacion_som.py       # Planos de componentes, U-Matrix, overlay BMU
│   │   ├── bank-full.csv              # Dataset crudo principal (delimitado por punto y coma)
│   │   ├── bank.csv                   # Muestra pequeña del dataset crudo
│   │   └── bank-names.txt             # Documentación de los atributos del dataset
│   ├── representacion_datos/          # Archivos y datasets de preprocesamiento
│   │   ├── datos_entrada_originales.csv # 12 variables seleccionadas sin procesar
│   │   ├── datos_preprocesados.csv    # 29 variables codificadas + normalizadas
│   │   └── resumen_preprocesamiento.json # Parámetros del scaler + mapeos de codificación
│   ├── proceso_entrenamiento/         # Modelos entrenados y métricas
│   │   ├── tabla_error_cuantificacion.csv # Log del error de cuantificación en épocas
│   │   ├── datos_error_cuantificacion.csv # Mismo dato de métrica, en formato artefacto
│   │   ├── matriz_pesos_final.npy     # Matriz de pesos entrenada (10×10×29)
│   │   ├── pesos_intermedios.pkl      # Snapshots de pesos en diferentes épocas (0, 10...)
│   │   ├── som_entrenado.pkl          # Objeto SOM completamente serializado
│   │   ├── grafico_error_cuantificacion.png # Gráfico de convergencia del error
│   │   ├── evolucion_aprendizaje.png  # Evolución temporal del plano de pesos
│   │   ├── mapas_componentes.png      # Heatmaps des-normalizados (29 variables)
│   │   ├── datos_mapas_componentes.csv # Datos de matriz detrás de los planos
│   │   ├── u_matrix.png               # Matriz de Distancia Unificada (U-Matrix)
│   │   ├── u_matrix_con_bmu.png       # U-Matrix superpuesta con 10 BMUs etiquetados
│   │   ├── datos_u_matrix.csv         # Valores crudos de distancia entre neuronas
│   │   └── bmu_registros_seleccionados.csv # 10 registros topológicos seleccionados
│   └── datasets/                      # Archivos zip con backups originales del dataset UCI
```

## Requisitos

- **Python** 3.10 o superior
- Dependencias: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Uso

Ejecutar los scripts en el siguiente orden:

```bash
# 1. Preprocesamiento: carga, codifica y normaliza los datos
python codigo_fuente/preprocesamiento_som.py

# 2. Entrenamiento: construye y entrena el SOM (puede tardar varios minutos)
python codigo_fuente/entrenamiento_som.py

# 3. Visualización: genera planos de componentes, U-Matrix y overlay de BMUs
python codigo_fuente/visualizacion_som.py
```

> **Nota:** `codigo_fuente/entrenamiento_som.py` procesa 45,211 registros durante 200 épocas en modo online; la ejecución puede tardar varios minutos.

## Resultados

El SOM identificó **5 perfiles de clientes** diferenciados:

| #   | Perfil                   | Características principales                       |
| --- | ------------------------ | ------------------------------------------------- |
| 1   | Jóvenes solteros         | Edad baja, solteros, sin préstamos hipotecarios   |
| 2   | Casados con deuda        | Estado civil casado, préstamos personales activos |
| 3   | Financieramente estables | Saldo elevado, sin impago, nivel educativo alto   |
| 4   | Contactados previamente  | Múltiples contactos en campañas anteriores        |
| 5   | Obreros casados          | Ocupación blue-collar, casados, vivienda propia   |

### Planos de Componentes

![Planos de componentes des-normalizados](./proceso_entrenamiento/mapas_componentes.png)

### U-Matrix

![Matriz de Distancia Unificada](./proceso_entrenamiento/u_matrix.png)

### U-Matrix con BMUs

![U-Matrix con registros seleccionados](./proceso_entrenamiento/u_matrix_con_bmu.png)

## Dataset

- **Fuente:** [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)
- **Archivo:** `bank-full.csv` (45,211 registros, 17 variables)
- **Descripción:** Datos de campañas de marketing telefónico de una institución bancaria portuguesa. Incluye variables demográficas, económicas y de contacto.

## Semilla Aleatoria

Se utiliza la semilla `84498` en todos los procesos estocásticos (inicialización de pesos, selección de muestras) para garantizar la **reproducibilidad completa** de los resultados.

## Autor

**Zaidibeth Ramos**
Redes Neuronales Artificiales — Maestría en Ciencias de la Computación Mencion Inteligencia Artificial
03 de marzo de 2026
