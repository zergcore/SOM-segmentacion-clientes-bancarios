"""
=============================================================================
Entrenamiento del Mapa Auto-Organizado (SOM) desde Cero
=============================================================================
Autor: Zaidibeth Ramos
Fecha: 03 de Marzo 2026
Dataset: UCI Bank Marketing — datos preprocesados (29 características, 45,211 muestras)
Objetivo: Implementar y entrenar un SOM completamente desde cero usando
          solo NumPy para descubrir perfiles de clientes bancarios.
Semilla aleatoria: 84498
=============================================================================
"""

# --- Importación de librerías ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import time

# --- Configuración global ---
SEMILLA = 84498  # Semilla para reproducibilidad
np.random.seed(SEMILLA)

# =============================================================================
# PSEUDOCÓDIGO DEL ALGORITMO SOM (Mapa Auto-Organizado de Kohonen)
# =============================================================================
#
# 1. INICIALIZACIÓN:
#    - Crear una grilla 2D de M×N neuronas.
#    - Cada neurona tiene un vector de pesos W[i,j] de dimensión D (= num_features).
#    - Inicializar W aleatoriamente en [0, 1] con semilla fija.
#    - Precalcular las coordenadas (i, j) de cada neurona en la grilla.
#
# 2. PARA cada época t = 0, 1, ..., T-1:
#    a. Calcular la tasa de aprendizaje actual:
#       lr(t) = lr_0 * exp(-t / τ_lr)         [decaimiento exponencial]
#       ó lr(t) = lr_0 / (1 + t / τ_lr)       [decaimiento inverso]
#
#    b. Calcular el radio de vecindad actual:
#       σ(t) = σ_0 * exp(-t / τ_σ)            [decaimiento exponencial]
#
#    c. Barajar los datos aleatoriamente (con semilla reproducible).
#
#    d. PARA cada muestra x en los datos barajados:
#       i.   Encontrar la BMU (Best Matching Unit):
#            BMU = argmin_{i,j} ||x - W[i,j]||²
#
#       ii.  Calcular la influencia de vecindad para cada neurona (i,j):
#            h(i,j) = exp(-||pos(i,j) - pos(BMU)||² / (2 * σ(t)²))
#
#       iii. Actualizar los pesos de cada neurona:
#            W[i,j] = W[i,j] + lr(t) * h(i,j) * (x - W[i,j])
#
#    e. Cada 5 épocas, calcular el error de cuantificación:
#       QE = (1/N) * Σ ||x_n - W[BMU(x_n)]||
#
# 3. EXPORTAR: matriz de pesos, log de errores, gráfico de convergencia.
# =============================================================================


# ============================================================================
# === PASO 1: Implementación de la Clase SOM ===
# ============================================================================
print("=" * 80)
print("PASO 1: IMPLEMENTACIÓN DE LA CLASE SelfOrganizingMap")
print("=" * 80)


class SelfOrganizingMap:
    """
    Mapa Auto-Organizado (SOM) de Kohonen implementado desde cero.

    Un SOM es una red neuronal no supervisada que proyecta datos de alta
    dimensión sobre una grilla 2D de neuronas, preservando la topología
    del espacio de entrada. Cada neurona posee un vector de pesos que se
    ajusta iterativamente para representar regiones del espacio de datos.

    Fórmulas clave:
    ---------------
    - BMU: neurona cuyo vector de pesos es más cercano a la entrada x.
      BMU = argmin_{i,j} ||x - W[i,j]||²

    - Función de vecindad gaussiana:
      h(i,j,t) = exp( -d²_grilla / (2·σ(t)²) )
      donde d²_grilla = ||pos(i,j) - pos(BMU)||² (distancia en la grilla)

    - Actualización de pesos:
      W[i,j](t+1) = W[i,j](t) + α(t) · h(i,j,t) · (x - W[i,j](t))

    - Decaimiento exponencial:
      α(t) = α₀ · exp(-t / τ₁)
      σ(t) = σ₀ · exp(-t / τ₂)

    Parámetros
    ----------
    grid_rows : int
        Número de filas de la grilla 2D.
    grid_cols : int
        Número de columnas de la grilla 2D.
    input_dim : int
        Dimensión del espacio de entrada (número de características).
    seed : int
        Semilla para reproducibilidad de inicialización y barajado.
    """

    def __init__(self, grid_rows, grid_cols, input_dim, seed=84498):
        """
        Inicializa el SOM con pesos aleatorios uniformes en [0, 1].

        Crea la grilla de neuronas y precalcula las posiciones de cada
        neurona en coordenadas (fila, columna) para calcular distancias
        en la grilla de forma vectorizada.

        Parámetros
        ----------
        grid_rows : int
            Filas de la grilla.
        grid_cols : int
            Columnas de la grilla.
        input_dim : int
            Dimensión del vector de entrada.
        seed : int
            Semilla aleatoria para inicialización reproducible.
        """
        self.grid_rows = grid_rows        # M: filas de la grilla
        self.grid_cols = grid_cols         # N: columnas de la grilla
        self.input_dim = input_dim         # D: dimensión del espacio de entrada
        self.seed = seed                   # Semilla para reproducibilidad

        # Generador de números aleatorios con semilla fija
        self.rng = np.random.RandomState(seed)

        # Inicialización de la matriz de pesos: forma (M, N, D)
        # Cada neurona (i, j) tiene un vector de pesos de dimensión D
        # Valores aleatorios uniformes en [0, 1] para coincidir con el rango
        # de los datos normalizados
        self.weights = self.rng.uniform(0.0, 1.0, size=(grid_rows, grid_cols, input_dim))

        # Precálculo de las coordenadas de cada neurona en la grilla
        # Se usa meshgrid para crear matrices de posiciones (fila, columna)
        # Esto permite calcular distancias en la grilla de forma vectorizada
        rows_idx = np.arange(grid_rows)
        cols_idx = np.arange(grid_cols)
        # grid_positions[i, j] = [i, j] — posición de la neurona en la grilla
        self.grid_positions = np.array(
            np.meshgrid(rows_idx, cols_idx, indexing='ij')
        ).T.reshape(-1, 2)  # Forma: (M*N, 2) — lista plana de coordenadas

        # Registro de entrenamiento
        self.error_log = []  # Lista de tuplas (época, error_cuantificación)
        self.is_trained = False  # Bandera de estado de entrenamiento

        print(f"   SOM inicializado:")
        print(f"     Grilla: {grid_rows} × {grid_cols} = {grid_rows * grid_cols} neuronas")
        print(f"     Dimensión de entrada: {input_dim}")
        print(f"     Forma de la matriz de pesos: {self.weights.shape}")
        print(f"     Semilla: {seed}")

    def find_bmu(self, x):
        """
        Encuentra la Unidad de Mejor Coincidencia (BMU) para un vector de entrada.

        La BMU es la neurona cuyo vector de pesos tiene la menor distancia
        euclidiana al vector de entrada x:

            BMU = argmin_{i,j} ||x - W[i,j]||²

        Se calcula de forma vectorizada restando x de todos los pesos
        simultáneamente y tomando la norma al cuadrado.

        Parámetros
        ----------
        x : np.ndarray, forma (D,)
            Vector de entrada (una muestra del dataset).

        Retorna
        -------
        tuple (int, int)
            Coordenadas (fila, columna) de la BMU en la grilla.
        """
        # Calcular la distancia euclidiana al cuadrado de x a cada neurona
        # x tiene forma (D,), weights tiene forma (M, N, D)
        # La diferencia x - W[i,j] se calcula por broadcasting
        diferencias = self.weights - x  # Forma: (M, N, D)

        # Distancia euclidiana al cuadrado para cada neurona
        # Sumar a lo largo del eje de dimensiones (eje 2)
        distancias_sq = np.sum(diferencias ** 2, axis=2)  # Forma: (M, N)

        # Encontrar la posición del mínimo (neurona más cercana)
        # np.unravel_index convierte el índice plano a coordenadas 2D
        bmu_flat_idx = np.argmin(distancias_sq)
        bmu_row, bmu_col = np.unravel_index(bmu_flat_idx, distancias_sq.shape)

        return int(bmu_row), int(bmu_col)

    def _calcular_tasa_aprendizaje(self, epoch, max_epochs, initial_lr, modo="exponencial"):
        """
        Calcula la tasa de aprendizaje decaída para la época actual.

        Dos modos disponibles:
        - Exponencial: α(t) = α₀ · exp(-t / τ)
          donde τ = max_epochs / log(α₀) se calibra para que α decaiga
          suavemente a lo largo del entrenamiento.

        - Inverso: α(t) = α₀ / (1 + t / τ)
          decaimiento más lento, convergencia más gradual.

        Parámetros
        ----------
        epoch : int
            Época actual (0-indexed).
        max_epochs : int
            Número total de épocas de entrenamiento.
        initial_lr : float
            Tasa de aprendizaje inicial α₀.
        modo : str
            "exponencial" o "inverso".

        Retorna
        -------
        float
            Tasa de aprendizaje para la época actual.
        """
        if modo == "exponencial":
            # Constante de tiempo: el aprendizaje decae a ~0.01 al final
            tau = max_epochs / 10.0
            return initial_lr * np.exp(-epoch / tau)
        elif modo == "inverso":
            # Decaimiento hiperbólico inverso
            tau = max_epochs / 2.0
            return initial_lr / (1.0 + epoch / tau)
        else:
            raise ValueError(f"Modo de decaimiento no reconocido: {modo}")

    def _calcular_radio_vecindad(self, epoch, max_epochs, initial_radius):
        """
        Calcula el radio de vecindad σ(t) con decaimiento exponencial.

        El radio determina cuántas neuronas vecinas se ven afectadas por
        cada actualización. Comienza grande (todas las neuronas se mueven)
        y decae hasta 1 (solo la BMU y vecinos inmediatos se mueven):

            σ(t) = σ₀ · exp(-t / τ_σ)

        donde τ_σ = max_epochs / log(σ₀) se calibra para que el radio
        decaiga de σ₀ a ~1 al final del entrenamiento.

        Parámetros
        ----------
        epoch : int
            Época actual.
        max_epochs : int
            Número total de épocas.
        initial_radius : float
            Radio inicial σ₀ (típicamente max(grid_rows, grid_cols) / 2).

        Retorna
        -------
        float
            Radio de vecindad para la época actual (mínimo 1.0).
        """
        # Constante de tiempo para que σ decaiga de σ₀ a ~1
        tau_sigma = max_epochs / np.log(initial_radius)
        radio = initial_radius * np.exp(-epoch / tau_sigma)

        # El radio nunca baja de 1.0 para mantener al menos actualizaciones locales
        return max(radio, 1.0)

    def _calcular_vecindad_gaussiana(self, bmu, sigma):
        """
        Calcula la función de vecindad gaussiana para todas las neuronas.

        La función de vecindad determina la influencia de la actualización
        sobre cada neurona basándose en su distancia a la BMU en la grilla:

            h(i,j) = exp( -||pos(i,j) - pos(BMU)||² / (2·σ²) )

        Neuronas cercanas a la BMU tienen h ≈ 1 (máxima influencia).
        Neuronas lejanas tienen h ≈ 0 (mínima influencia).

        Parámetros
        ----------
        bmu : tuple (int, int)
            Coordenadas (fila, columna) de la BMU.
        sigma : float
            Radio de vecindad actual σ(t).

        Retorna
        -------
        np.ndarray, forma (M, N)
            Matriz de influencia de vecindad para cada neurona.
        """
        # Posición de la BMU como array
        bmu_pos = np.array([bmu[0], bmu[1]])

        # Distancia al cuadrado de cada neurona a la BMU en la grilla
        # grid_positions tiene forma (M*N, 2), bmu_pos tiene forma (2,)
        dist_sq = np.sum((self.grid_positions - bmu_pos) ** 2, axis=1)

        # Función gaussiana: h = exp(-d² / (2σ²))
        h = np.exp(-dist_sq / (2.0 * sigma ** 2))

        # Reshape a la forma de la grilla (M, N)
        return h.reshape(self.grid_rows, self.grid_cols)

    def update_weights(self, x, bmu, epoch, max_epochs, initial_lr, initial_radius,
                       modo_lr="exponencial"):
        """
        Actualiza los pesos de todas las neuronas del SOM para una muestra.

        Aplica la regla de aprendizaje competitivo de Kohonen:

            W[i,j](t+1) = W[i,j](t) + α(t) · h(i,j,t) · (x - W[i,j](t))

        donde:
        - α(t) es la tasa de aprendizaje decaída
        - h(i,j,t) es la función de vecindad gaussiana
        - (x - W[i,j]) es el vector de error

        Las neuronas cercanas a la BMU se mueven más hacia x,
        mientras que las lejanas apenas se modifican.

        Parámetros
        ----------
        x : np.ndarray, forma (D,)
            Vector de entrada actual.
        bmu : tuple (int, int)
            Coordenadas de la BMU.
        epoch : int
            Época actual.
        max_epochs : int
            Total de épocas.
        initial_lr : float
            Tasa de aprendizaje inicial.
        initial_radius : float
            Radio de vecindad inicial.
        modo_lr : str
            Modo de decaimiento de la tasa de aprendizaje.
        """
        # Calcular tasa de aprendizaje actual α(t)
        lr = self._calcular_tasa_aprendizaje(epoch, max_epochs, initial_lr, modo_lr)

        # Calcular radio de vecindad actual σ(t)
        sigma = self._calcular_radio_vecindad(epoch, max_epochs, initial_radius)

        # Calcular la influencia de vecindad gaussiana h(i,j) para cada neurona
        # Forma: (M, N) — un valor de influencia por neurona
        h = self._calcular_vecindad_gaussiana(bmu, sigma)

        # Expandir h para multiplicar con los vectores de pesos
        # De (M, N) a (M, N, 1) para broadcasting con (M, N, D)
        h_expanded = h[:, :, np.newaxis]

        # Calcular el error: diferencia entre la entrada y los pesos actuales
        # x tiene forma (D,), por broadcasting se resta de cada neurona
        error = x - self.weights  # Forma: (M, N, D)

        # Regla de actualización de Kohonen:
        # ΔW[i,j] = α(t) · h(i,j) · (x - W[i,j])
        self.weights += lr * h_expanded * error

    def quantization_error(self, data):
        """
        Calcula el error de cuantificación promedio del SOM.

        El error de cuantificación mide qué tan bien el SOM representa
        los datos de entrada. Se calcula como la distancia euclidiana
        promedio entre cada muestra y su BMU:

            QE = (1/N) · Σᵢ ||xᵢ - W[BMU(xᵢ)]||

        Un QE bajo indica que el SOM ha aprendido a representar bien
        la distribución de los datos.

        Parámetros
        ----------
        data : np.ndarray, forma (N, D)
            Matriz de datos de entrada.

        Retorna
        -------
        float
            Error de cuantificación promedio.
        """
        total_error = 0.0
        n_samples = data.shape[0]

        for i in range(n_samples):
            # Encontrar la BMU para la muestra i
            bmu_row, bmu_col = self.find_bmu(data[i])

            # Distancia euclidiana entre la muestra y su BMU
            dist = np.linalg.norm(data[i] - self.weights[bmu_row, bmu_col])
            total_error += dist

        # Promedio sobre todas las muestras
        return total_error / n_samples

    def train(self, data, max_epochs=200, initial_lr=0.5, initial_radius=None,
              modo_lr="exponencial", log_interval=5):
        """
        Entrena el SOM utilizando el modo online (secuencial).

        Algoritmo:
        ----------
        Para cada época t:
          1. Calcular α(t) y σ(t) con decaimiento exponencial
          2. Barajar las muestras aleatoriamente
          3. Para cada muestra x:
             a. Encontrar la BMU: argmin ||x - W[i,j]||²
             b. Actualizar pesos: W += α·h·(x - W)
          4. Cada 'log_interval' épocas, calcular y registrar QE

        Parámetros
        ----------
        data : np.ndarray, forma (N, D)
            Datos de entrenamiento normalizados.
        max_epochs : int
            Número total de épocas de entrenamiento.
        initial_lr : float
            Tasa de aprendizaje inicial α₀ (default: 0.5).
        initial_radius : float or None
            Radio de vecindad inicial σ₀. Si es None, se calcula como
            max(grid_rows, grid_cols) / 2.
        modo_lr : str
            "exponencial" o "inverso" para el decaimiento del learning rate.
        log_interval : int
            Cada cuántas épocas se registra el error de cuantificación.

        Retorna
        -------
        list of tuples
            Lista de (época, error_cuantificación) registrados durante
            el entrenamiento.
        """
        n_samples, n_features = data.shape

        # Radio inicial por defecto: la mitad de la dimensión mayor de la grilla
        if initial_radius is None:
            initial_radius = max(self.grid_rows, self.grid_cols) / 2.0

        print(f"\n   Configuración del entrenamiento:")
        print(f"     Épocas: {max_epochs}")
        print(f"     Tasa de aprendizaje inicial: {initial_lr}")
        print(f"     Radio de vecindad inicial: {initial_radius}")
        print(f"     Modo de decaimiento LR: {modo_lr}")
        print(f"     Muestras por época: {n_samples}")
        print(f"     Registro de error cada: {log_interval} épocas")
        print(f"     Total de actualizaciones: {max_epochs * n_samples:,}")
        print()

        # Reiniciar el registro de errores
        self.error_log = []
        
        # Registro de pesos intermedios
        self.intermediate_weights = {}
        self.epochs_to_save = [0, 10, 50, 100, max_epochs - 1]

        # Crear un generador separado para el barajado reproducible
        rng_shuffle = np.random.RandomState(self.seed)

        # --- Bucle principal de entrenamiento ---
        tiempo_inicio = time.time()

        for epoch in range(max_epochs):
            # Crear un arreglo de índices y barajarlo para esta época
            indices = np.arange(n_samples)
            rng_shuffle.shuffle(indices)

            # Iterar sobre todas las muestras en orden aleatorio (modo online)
            for idx in indices:
                x = data[idx]  # Muestra actual

                # Paso 1: Encontrar la BMU para esta muestra
                bmu = self.find_bmu(x)

                # Paso 2: Actualizar los pesos de todas las neuronas
                self.update_weights(x, bmu, epoch, max_epochs,
                                    initial_lr, initial_radius, modo_lr)

            # Registrar el error de cuantificación cada 'log_interval' épocas
            # También registrar en la primera y última época
            if epoch % log_interval == 0 or epoch == max_epochs - 1:
                qe = self.quantization_error(data)
                self.error_log.append((epoch, qe))

                # Calcular parámetros actuales para mostrar progreso
                lr_actual = self._calcular_tasa_aprendizaje(
                    epoch, max_epochs, initial_lr, modo_lr)
                sigma_actual = self._calcular_radio_vecindad(
                    epoch, max_epochs, initial_radius)
                tiempo_transcurrido = time.time() - tiempo_inicio

                print(f"   Época {epoch:>4d}/{max_epochs} | "
                      f"QE: {qe:.6f} | "
                      f"LR: {lr_actual:.6f} | "
                      f"σ: {sigma_actual:.4f} | "
                      f"Tiempo: {tiempo_transcurrido:.1f}s")

            # Guardar pesos intermedios
            if epoch in self.epochs_to_save:
                self.intermediate_weights[epoch] = self.weights.copy()

        # --- Resumen del entrenamiento ---
        tiempo_total = time.time() - tiempo_inicio
        self.is_trained = True

        print(f"\n    Entrenamiento completado:")
        print(f"     Tiempo total: {tiempo_total:.1f} segundos ({tiempo_total/60:.1f} minutos)")
        print(f"     QE inicial: {self.error_log[0][1]:.6f}")
        print(f"     QE final: {self.error_log[-1][1]:.6f}")
        print(f"     Reducción del QE: {(1 - self.error_log[-1][1]/self.error_log[0][1])*100:.2f}%")

        return self.error_log

    def get_bmu_map(self, data):
        """
        Asigna cada muestra a su BMU, retornando las coordenadas.

        Parámetros
        ----------
        data : np.ndarray, forma (N, D)
            Datos de entrada.

        Retorna
        -------
        np.ndarray, forma (N, 2)
            Coordenadas (fila, columna) de la BMU para cada muestra.
        """
        n_samples = data.shape[0]
        bmu_coords = np.zeros((n_samples, 2), dtype=int)

        for i in range(n_samples):
            bmu_coords[i] = self.find_bmu(data[i])

        return bmu_coords


print("\n Clase SelfOrganizingMap implementada exitosamente")
print("   Métodos disponibles:")
print("   • __init__()          — Inicialización con pesos aleatorios")
print("   • find_bmu()          — Búsqueda de la Unidad de Mejor Coincidencia")
print("   • update_weights()    — Actualización de pesos con vecindad gaussiana")
print("   • train()             — Bucle completo de entrenamiento online")
print("   • quantization_error()— Error de cuantificación promedio")
print("   • get_bmu_map()       — Mapeo de muestras a sus BMUs")


# ============================================================================
# === PASO 2: Entrenamiento del SOM ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 2: ENTRENAMIENTO DEL SOM")
print("=" * 80)

# --- 2a. Carga de datos preprocesados ---
print("\n--- Carga de datos preprocesados ---")
df_normalizado = pd.read_csv("../representacion_datos/datos_preprocesados.csv")
datos = df_normalizado.values  # Convertir a array NumPy
N_MUESTRAS, N_FEATURES = datos.shape
print(f"   Datos cargados: {N_MUESTRAS} muestras × {N_FEATURES} características")

# --- Justificación del tamaño de la grilla ---
# Heurística: grid_size ≈ 5 * sqrt(num_samples)
# 5 * sqrt(45211) ≈ 5 * 212.6 ≈ 1063 neuronas
# sqrt(1063) ≈ 32.6 → una grilla de 32×33 tendría 1056 neuronas
# Sin embargo, para un dataset de ~45K muestras con 29 características,
# una grilla de 10×10 = 100 neuronas es práctica y computacionalmente
# viable para el modo online. Grillas más grandes (20×20, 30×30) ofrecen
# mayor resolución pero requieren tiempos de entrenamiento prohibitivos
# en modo online. Se opta por 10×10 como balance entre resolución y
# tiempo de cómputo.
GRID_M = 10  # Filas de la grilla
GRID_N = 10  # Columnas de la grilla
TOTAL_EPOCHS = 200  # Épocas de entrenamiento
LR_INICIAL = 0.5  # Tasa de aprendizaje inicial
RADIO_INICIAL = None  # Se calculará como max(M, N) / 2 = 5.0

heuristica = 5 * np.sqrt(N_MUESTRAS)
print(f"\n--- Justificación del tamaño de grilla ---")
print(f"   Heurística: grid_size ≈ 5 × √N = 5 × √{N_MUESTRAS} = {heuristica:.0f} neuronas")
print(f"   Grilla ideal: √{heuristica:.0f} ≈ {np.sqrt(heuristica):.1f} × {np.sqrt(heuristica):.1f}")
print(f"   Grilla seleccionada: {GRID_M} × {GRID_N} = {GRID_M * GRID_N} neuronas")
print(f"   Nota: Se usa 10×10 como compromiso práctico entre resolución")
print(f"   topológica y viabilidad computacional del modo online.")
print(f"   En modo online, cada época procesa {N_MUESTRAS} actualizaciones")
print(f"   individuales × {TOTAL_EPOCHS} épocas = {N_MUESTRAS * TOTAL_EPOCHS:,} actualizaciones totales.")

# --- 2b. Instanciar y entrenar el SOM ---
print(f"\n--- Instanciación del SOM ---")
som = SelfOrganizingMap(
    grid_rows=GRID_M,
    grid_cols=GRID_N,
    input_dim=N_FEATURES,
    seed=SEMILLA
)

print(f"\n--- Inicio del entrenamiento ---")
print(f"   ⏳ Esto puede tomar varios minutos...\n")

# Entrenar el SOM (se registra el error cada 5 épocas)
error_log = som.train(
    data=datos,
    max_epochs=TOTAL_EPOCHS,
    initial_lr=LR_INICIAL,
    initial_radius=RADIO_INICIAL,
    modo_lr="exponencial",
    log_interval=5
)

# --- 2d. Mostrar la forma de la matriz de pesos y primeras neuronas ---
print(f"\n--- Matriz de pesos final ---")
print(f"   Forma: {som.weights.shape}")
print(f"   (Interpretación: {GRID_M}×{GRID_N} neuronas, cada una con {N_FEATURES} pesos)")

print(f"\n--- Muestra de pesos (primeras 3 neuronas) ---")
for i in range(3):
    pesos = som.weights[0, i, :]
    print(f"   Neurona (0, {i}): [{', '.join(f'{p:.4f}' for p in pesos[:6])}...]")


# ============================================================================
# === PASO 3: Tabla y Gráfico del Error de Cuantificación ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 3: TABLA Y GRÁFICO DEL ERROR DE CUANTIFICACIÓN")
print("=" * 80)

# --- 3a. Tabla formateada del error de cuantificación ---
print("\n--- Tabla de Error de Cuantificación ---")
print(f"   {'Época':>8s} | {'Error de Cuantificación':>25s}")
print(f"   {'-'*8} | {'-'*25}")
for epoch, qe in error_log:
    print(f"   {epoch:>8d} | {qe:>25.6f}")

# --- 3b. Guardar tabla como CSV ---
df_error = pd.DataFrame(error_log, columns=["Epoca", "Error_Cuantificacion"])
df_error.to_csv("../proceso_entrenamiento/tabla_error_cuantificacion.csv", index=False, encoding="utf-8")
print(f"\n Tabla guardada en '../proceso_entrenamiento/tabla_error_cuantificacion.csv'")

# --- 3c. Gráfico de convergencia ---
epocas = [e for e, _ in error_log]
errores = [qe for _, qe in error_log]

# Configuración de estilo del gráfico
plt.figure(figsize=(12, 6))
plt.style.use('default')

# Línea principal del error de cuantificación
plt.plot(epocas, errores, color='#2E86AB', linewidth=2.0,
         marker='o', markersize=3, markerfacecolor='#A23B72',
         markeredgecolor='#A23B72', label='Error de Cuantificación')

# Área sombreada bajo la curva para mejor visualización
plt.fill_between(epocas, errores, alpha=0.15, color='#2E86AB')

# Líneas de referencia: error inicial y final
plt.axhline(y=errores[0], color='#E74C3C', linestyle='--', alpha=0.5,
            label=f'QE Inicial: {errores[0]:.4f}')
plt.axhline(y=errores[-1], color='#27AE60', linestyle='--', alpha=0.5,
            label=f'QE Final: {errores[-1]:.4f}')

# Etiquetas y formato
plt.xlabel('Iteraciones (Épocas)', fontsize=13, fontweight='bold')
plt.ylabel('Error de Cuantificación', fontsize=13, fontweight='bold')
plt.title('Convergencia del Mapa Auto-Organizado (SOM)\nError de Cuantificación vs. Épocas de Entrenamiento',
          fontsize=14, fontweight='bold', pad=15)

# Cuadrícula y leyenda
plt.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
plt.legend(fontsize=11, loc='upper right', framealpha=0.9)

# Ajustar márgenes
plt.tight_layout()

# Guardar el gráfico en alta resolución (300 DPI)
plt.savefig('../proceso_entrenamiento/grafico_error_cuantificacion.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()

print(f" Gráfico guardado en '../proceso_entrenamiento/grafico_error_cuantificacion.png' (300 DPI)")


# ============================================================================
# === PASO 4: Exportación de Artefactos ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 4: EXPORTACIÓN DE ARTEFACTOS")
print("=" * 80)

# --- 4a. Guardar la matriz de pesos final ---
np.save("../proceso_entrenamiento/matriz_pesos_final.npy", som.weights)
print(f"\n Matriz de pesos guardada en '../proceso_entrenamiento/matriz_pesos_final.npy'")
print(f"   Forma: {som.weights.shape}")
print(f"   Tamaño en disco: {som.weights.nbytes / 1024:.1f} KB")

# --- 4b. Guardar el log de errores ---
df_error.to_csv("../proceso_entrenamiento/datos_error_cuantificacion.csv", index=False, encoding="utf-8")
print(f"\n Log de errores guardado en '../proceso_entrenamiento/datos_error_cuantificacion.csv'")
print(f"   Registros: {len(error_log)} puntos de datos")

# --- 4c. Guardar el objeto SOM entrenado con pickle ---
with open("../proceso_entrenamiento/som_entrenado.pkl", "wb") as f:
    pickle.dump(som, f)
print(f"\n Objeto SOM entrenado guardado en 'som_entrenado.pkl'")

# --- 4d. Guardar los pesos intermedios ---
with open("../proceso_entrenamiento/pesos_intermedios.pkl", "wb") as f:
    pickle.dump(som.intermediate_weights, f)
print(f"\n Diccionario de pesos intermedios guardado en '../proceso_entrenamiento/pesos_intermedios.pkl'")
print(f"   Épocas guardadas: {list(som.intermediate_weights.keys())}")

# --- Resumen final ---
print("\n" + "=" * 80)
print("RESUMEN FINAL DEL ENTRENAMIENTO")
print("=" * 80)
print(f"""
   SOM entrenado exitosamente:
     • Grilla: {GRID_M} × {GRID_N} = {GRID_M * GRID_N} neuronas
     • Dimensión de entrada: {N_FEATURES} características
     • Épocas: {TOTAL_EPOCHS}
     • QE inicial: {error_log[0][1]:.6f}
     • QE final: {error_log[-1][1]:.6f}
     • Reducción: {(1 - error_log[-1][1]/error_log[0][1]) * 100:.2f}%

   Archivos generados:
     1. matriz_pesos_final.npy             — Pesos del SOM ({som.weights.shape})
     2. tabla_error_cuantificacion.csv      — Tabla formateada de QE
     3. datos_error_cuantificacion.csv      — Datos del error para análisis
     4. grafico_error_cuantificacion.png    — Gráfico de convergencia (300 DPI)
     5. som_entrenado.pkl                   — Objeto SOM serializado
     6. pesos_intermedios.pkl               — Evolución de pesos intermedios

   Semilla utilizada: {SEMILLA}
""")

# ============================================================================
# === PASO 5: Visualización de la Evolución del Aprendizaje ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 5: VISUALIZACIÓN DE LA EVOLUCIÓN DEL APRENDIZAJE")
print("=" * 80)

def plot_learning_evolution(intermediate_weights, feature_idx, feature_name="Componente"):
    """
    Genera un gráfico de la evolución de un plano de componente a lo largo del tiempo.
    """
    epochs = sorted(list(intermediate_weights.keys()))
    n_epochs = len(epochs)
    
    fig, axes = plt.subplots(1, n_epochs, figsize=(4 * n_epochs, 4))
    
    for i, epoch in enumerate(epochs):
        weights_at_epoch = intermediate_weights[epoch]
        # Extraer el plano de la característica elegida
        component_plane = weights_at_epoch[:, :, feature_idx]
        
        ax = axes[i]
        im = ax.imshow(component_plane, cmap='viridis', aspect='auto')
        ax.set_title(f"Época {epoch}", fontsize=12, fontweight='bold')
        ax.axis('off')
        
    plt.suptitle(f"Evolución del Aprendizaje: {feature_name} desde Inicialización Aleatoria hasta Convergencia", 
                 fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig('evolucion_aprendizaje.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f" Gráfico de evolución guardado en 'evolucion_aprendizaje.png'")

plot_learning_evolution(som.intermediate_weights, feature_idx=0, feature_name="Plano de Componente: Edad (Age)")

print(f"\n El SOM está listo para la fase de visualización y análisis de clústeres.")
