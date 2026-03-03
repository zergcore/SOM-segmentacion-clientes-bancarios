"""
=============================================================================
Visualización del Mapa Auto-Organizado (SOM)
=============================================================================
Autor: Zaidibeth Ramos
Fecha: 03 de Marzo 2026
Objetivo: Generar las tres visualizaciones obligatorias del SOM entrenado:
          1. Mapas de Componentes (heatmaps por variable desnormalizados)
          2. U-Matrix (matriz de distancias unificada)
          3. Superposición de BMUs sobre la U-Matrix
          Todas las visualizaciones se derivan directamente de la matriz
          de pesos calculada por nuestro código — sin librerías SOM externas.
Semilla aleatoria: 84498
=============================================================================
"""

# --- Importación de librerías ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import pickle
import json

# --- Configuración global ---
SEMILLA = 84498
np.random.seed(SEMILLA)

# Configuración de matplotlib para alta calidad
plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
})


# ============================================================================
# === CARGA DE DATOS Y ARTEFACTOS PREVIOS ===
# ============================================================================
print("=" * 80)
print("CARGA DE DATOS Y ARTEFACTOS PREVIOS")
print("=" * 80)

# Cargar la matriz de pesos del SOM entrenado
weights = np.load("matriz_pesos_final.npy")
GRID_M, GRID_N, N_FEATURES = weights.shape
print(f"\n Matriz de pesos cargada: {weights.shape}")

# Cargar el resumen de preprocesamiento (contiene nombres y parámetros del scaler)
with open("resumen_preprocesamiento.json", "r", encoding="utf-8") as f:
    resumen = json.load(f)

# Extraer los nombres de las características
nombres_features = resumen["resultado_final"]["nombres_columnas"]
print(f" Nombres de características ({len(nombres_features)}): {nombres_features[:5]}...")

# Reconstruir los parámetros min/max del scaler desde el JSON
params_scaler = resumen["normalizacion"]["parametros_por_caracteristica"]
scaler_min = np.array([params_scaler[col]["min_original"] for col in nombres_features])
scaler_max = np.array([params_scaler[col]["max_original"] for col in nombres_features])
scaler_range = scaler_max - scaler_min
print(f" Parámetros del scaler reconstruidos (min/max por característica)")

# Cargar los datos normalizados para buscar BMUs
datos_normalizados = pd.read_csv("datos_preprocesados.csv").values
print(f" Datos normalizados cargados: {datos_normalizados.shape}")

# Cargar datos originales para seleccionar registros diversos
datos_originales = pd.read_csv("datos_entrada_originales.csv")
print(f" Datos originales cargados: {datos_originales.shape}")

def find_bmu(x, weights):
    """
    Encuentra la BMU (Best Matching Unit) para un vector de entrada.

    BMU = argmin_{i,j} ||x - W[i,j]||²

    Parámetros
    ----------
    x : np.ndarray, forma (D,)
        Vector de entrada normalizado.
    weights : np.ndarray, forma (M, N, D)
        Matriz de pesos del SOM.

    Retorna
    -------
    tuple (int, int)
        Coordenadas (fila, columna) de la BMU.
    """
    # Distancia euclidiana al cuadrado de x a cada neurona
    diferencias = weights - x
    distancias_sq = np.sum(diferencias ** 2, axis=2)
    bmu_flat = np.argmin(distancias_sq)
    return np.unravel_index(bmu_flat, distancias_sq.shape)

print(f" Función find_bmu definida (opera directamente sobre la matriz de pesos)")


def desnormalizar_slice(slice_norm, feature_idx):
    """
    Desnormaliza un slice de la matriz de pesos a escala real.

    Aplica la transformación inversa de MinMaxScaler:
        x_real = x_norm * (x_max - x_min) + x_min

    Parámetros
    ----------
    slice_norm : np.ndarray, forma (M, N)
        Slice normalizado del peso para una característica.
    feature_idx : int
        Índice de la característica en el vector de pesos.

    Retorna
    -------
    np.ndarray, forma (M, N)
        Slice desnormalizado con valores en escala real.
    """
    return slice_norm * scaler_range[feature_idx] + scaler_min[feature_idx]


# ============================================================================
# === PASO 1: Mapas de Componentes (Heatmaps por Variable) ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 1: MAPAS DE COMPONENTES (HEATMAPS POR VARIABLE)")
print("=" * 80)

# --- 1a-b. Extraer y desnormalizar cada slice de la matriz de pesos ---
# Para cada característica d, extraemos W[:, :, d] y lo desnormalizamos
slices_desnormalizados = {}
for d, nombre in enumerate(nombres_features):
    slice_norm = weights[:, :, d]  # Forma: (M, N) — pesos normalizados
    slice_real = desnormalizar_slice(slice_norm, d)  # Desnormalizar a escala real
    slices_desnormalizados[nombre] = slice_real

print(f"\n {len(slices_desnormalizados)} slices de componentes extraídos y desnormalizados")

# Nombres más legibles para los títulos de los mapas
# Mapeo de nombres técnicos a nombres descriptivos en español
nombres_legibles = {
    "age": "Edad (años)",
    "education": "Educación (nivel)",
    "default": "Mora crediticia",
    "balance": "Balance (EUR)",
    "housing": "Préstamo hipotecario",
    "loan": "Préstamo personal",
    "campaign": "Contactos campaña",
    "pdays": "Días últ. contacto",
    "previous": "Contactos previos",
    "job_admin.": "Trabajo: Admin.",
    "job_blue-collar": "Trabajo: Obrero",
    "job_entrepreneur": "Trabajo: Emprendedor",
    "job_housemaid": "Trabajo: Doméstico",
    "job_management": "Trabajo: Gerencia",
    "job_retired": "Trabajo: Jubilado",
    "job_self-employed": "Trabajo: Independ.",
    "job_services": "Trabajo: Servicios",
    "job_student": "Trabajo: Estudiante",
    "job_technician": "Trabajo: Técnico",
    "job_unemployed": "Trabajo: Desempleado",
    "job_unknown": "Trabajo: Desconocido",
    "marital_divorced": "Estado: Divorciado",
    "marital_married": "Estado: Casado",
    "marital_single": "Estado: Soltero",
    "poutcome_failure": "Result. prev.: Fracaso",
    "poutcome_other": "Result. prev.: Otro",
    "poutcome_success": "Result. prev.: Éxito",
    "poutcome_unknown": "Result. prev.: Descon.",
    "was_contacted_before": "Contactado antes",
}

# --- 1c. Crear la figura de subplots ---
n_cols_subplot = 4  # 4 columnas de subplots
n_rows_subplot = int(np.ceil(N_FEATURES / n_cols_subplot))  # Filas necesarias

fig, axes = plt.subplots(
    n_rows_subplot, n_cols_subplot,
    figsize=(20, n_rows_subplot * 3.8),
    constrained_layout=True
)
fig.suptitle(
    "Mapas de Componentes del SOM — Pesos Desnormalizados por Variable",
    fontsize=16, fontweight='bold', y=1.01
)

# Iterar sobre cada característica y crear su heatmap
for d, nombre in enumerate(nombres_features):
    fila = d // n_cols_subplot
    col = d % n_cols_subplot
    ax = axes[fila, col]

    slice_real = slices_desnormalizados[nombre]
    titulo = nombres_legibles.get(nombre, nombre)

    # Crear el heatmap con colormap viridis
    im = ax.imshow(slice_real, cmap='viridis', aspect='equal', interpolation='nearest')

    # Barra de color con escala real
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, shrink=0.85)
    cbar.ax.tick_params(labelsize=8)

    # Título y formato
    ax.set_title(titulo, fontsize=10, fontweight='bold', pad=5)
    ax.set_xlabel("Columna", fontsize=8)
    ax.set_ylabel("Fila", fontsize=8)
    ax.tick_params(axis='both', which='major', labelsize=7)

    # Mostrar coordenadas de la grilla
    ax.set_xticks(range(GRID_N))
    ax.set_yticks(range(GRID_M))

# Ocultar subplots vacíos (si N_FEATURES no es múltiplo de n_cols_subplot)
for d in range(N_FEATURES, n_rows_subplot * n_cols_subplot):
    fila = d // n_cols_subplot
    col = d % n_cols_subplot
    axes[fila, col].set_visible(False)

# --- 1d. Guardar la figura ---
plt.savefig("mapas_componentes.png", dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print(f" Figura guardada en 'mapas_componentes.png' (300 DPI)")

# --- 1e. Guardar datos de los mapas de componentes en CSV ---
filas_csv = []
for d, nombre in enumerate(nombres_features):
    slice_real = slices_desnormalizados[nombre]
    for i in range(GRID_M):
        for j in range(GRID_N):
            filas_csv.append({
                "neuron_row": i,
                "neuron_col": j,
                "feature_name": nombre,
                "denormalized_value": slice_real[i, j]
            })

df_componentes = pd.DataFrame(filas_csv)
df_componentes.to_csv("datos_mapas_componentes.csv", index=False, encoding="utf-8")
print(f" Datos de mapas de componentes guardados en 'datos_mapas_componentes.csv'")
print(f"   Registros: {len(df_componentes)} ({GRID_M}×{GRID_N} neuronas × {N_FEATURES} variables)")

print(f"\n Resumen Paso 1:")
print(f"   • {N_FEATURES} heatmaps generados con valores desnormalizados")
print(f"   • Colormap: viridis | Escala: valores reales")
print(f"   • Cada heatmap muestra cómo varía una variable en la grilla SOM")


# ============================================================================
# === PASO 2: U-Matrix (Matriz de Distancias Unificada) ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 2: U-MATRIX (MATRIZ DE DISTANCIAS UNIFICADA)")
print("=" * 80)

# --- 2a. Calcular la U-Matrix manualmente ---
# Para cada neurona (i, j), se calcula la distancia euclidiana promedio
# a sus vecinos directos (arriba, abajo, izquierda, derecha).
# Las neuronas en los bordes tienen menos vecinos.

u_matrix = np.zeros((GRID_M, GRID_N))

print("\n   Calculando distancias entre neuronas vecinas...")

for i in range(GRID_M):
    for j in range(GRID_N):
        # Vector de pesos de la neurona actual
        w_actual = weights[i, j, :]

        # Lista para acumular distancias a vecinos directos
        distancias_vecinos = []

        # Vecino arriba (i-1, j) — si existe
        if i > 0:
            dist = np.linalg.norm(w_actual - weights[i - 1, j, :])
            distancias_vecinos.append(dist)

        # Vecino abajo (i+1, j) — si existe
        if i < GRID_M - 1:
            dist = np.linalg.norm(w_actual - weights[i + 1, j, :])
            distancias_vecinos.append(dist)

        # Vecino izquierda (i, j-1) — si existe
        if j > 0:
            dist = np.linalg.norm(w_actual - weights[i, j - 1, :])
            distancias_vecinos.append(dist)

        # Vecino derecha (i, j+1) — si existe
        if j < GRID_N - 1:
            dist = np.linalg.norm(w_actual - weights[i, j + 1, :])
            distancias_vecinos.append(dist)

        # Distancia promedio a los vecinos
        u_matrix[i, j] = np.mean(distancias_vecinos)

print(f"    U-Matrix calculada: {u_matrix.shape}")
print(f"   Rango de distancias: [{u_matrix.min():.4f}, {u_matrix.max():.4f}]")
print(f"   Distancia promedio: {u_matrix.mean():.4f}")

# --- 2b-c. Crear el heatmap de la U-Matrix ---
fig, ax = plt.subplots(figsize=(9, 8))

# Usar colormap bone_r: valores ALTOS (bordes) = CLARO, valores BAJOS (núcleos) = OSCURO
im = ax.imshow(u_matrix, cmap='bone_r', aspect='equal', interpolation='nearest')

# Barra de color con etiqueta descriptiva
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, shrink=0.9)
cbar.set_label("Distancia Euclidiana Promedio", fontsize=12, fontweight='bold')
cbar.ax.tick_params(labelsize=10)

# Título y etiquetas
ax.set_title(
    "U-Matrix del Mapa Auto-Organizado (SOM)\n"
    "Distancia Promedio entre Neuronas Vecinas",
    fontsize=14, fontweight='bold', pad=15
)
ax.set_xlabel("Columna de la Grilla", fontsize=12, fontweight='bold')
ax.set_ylabel("Fila de la Grilla", fontsize=12, fontweight='bold')

# Ejes con coordenadas enteras
ax.set_xticks(range(GRID_N))
ax.set_yticks(range(GRID_M))
ax.tick_params(axis='both', which='major', labelsize=10)

# Anotar valores en cada celda para mayor claridad
for i in range(GRID_M):
    for j in range(GRID_N):
        valor = u_matrix[i, j]
        # Elegir color del texto según el fondo (claro u oscuro)
        color_texto = 'white' if valor < u_matrix.mean() else 'black'
        ax.text(j, i, f"{valor:.3f}", ha='center', va='center',
                fontsize=7.5, color=color_texto, fontweight='bold')

# --- 2d. Guardar la U-Matrix ---
plt.savefig("u_matrix.png", dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print(f"\n U-Matrix guardada en 'u_matrix.png' (300 DPI)")
print(f"   Colormap: bone_r (claro=alta distancia/borde, oscuro=baja distancia/núcleo)")

print(f"\n Resumen Paso 2:")
print(f"   • Zonas OSCURAS → neuronas similares entre sí → NÚCLEOS de clústeres")
print(f"   • Zonas CLARAS → neuronas muy diferentes entre sí → BORDES entre clústeres")


# ============================================================================
# === PASO 3: Superposición de BMUs sobre la U-Matrix ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 3: SUPERPOSICIÓN DE BMUs SOBRE LA U-MATRIX")
print("=" * 80)

# --- 3a. Seleccionar 10 registros diversos estratégicamente ---
# Criterios de selección:
# - 2-3 con balance extremo (muy alto y muy bajo/negativo)
# - 2-3 de diferentes grupos de edad (joven, medio, mayor)
# - 2-3 de diferentes tipos de trabajo
# - Diversidad en estado civil, educación y resultado previo

print("\n--- Selección estratégica de 10 registros diversos ---\n")

# Buscar registros representativos
# 1. Balance más alto
idx_max_balance = datos_originales['balance'].idxmax()
# 2. Balance más bajo (negativo)
idx_min_balance = datos_originales['balance'].idxmin()
# 3. Balance alto (percentil 95)
idx_balance_p95 = datos_originales.loc[
    (datos_originales['balance'] > datos_originales['balance'].quantile(0.94)) &
    (datos_originales['balance'] < datos_originales['balance'].quantile(0.96))
].index[0]

# 4. Joven (18-25 años) estudiante
idx_joven = datos_originales.loc[
    (datos_originales['age'] <= 25) & (datos_originales['job'] == 'student')
].index[0]
# 5. Mayor jubilado (>70)
idx_mayor = datos_originales.loc[
    (datos_originales['age'] >= 70) & (datos_originales['job'] == 'retired')
].index[0]
# 6. Edad media (35-45) obrero
idx_medio = datos_originales.loc[
    (datos_originales['age'].between(35, 45)) &
    (datos_originales['job'] == 'blue-collar') &
    (datos_originales['marital'] == 'married')
].index[0]

# 7. Gerente soltero con educación terciaria
idx_gerente = datos_originales.loc[
    (datos_originales['job'] == 'management') &
    (datos_originales['marital'] == 'single') &
    (datos_originales['education'] == 'tertiary')
].index[0]
# 8. Emprendedor con préstamo
idx_emprend = datos_originales.loc[
    (datos_originales['job'] == 'entrepreneur') &
    (datos_originales['loan'] == 'yes')
].index[0]
# 9. Desempleado con mora crediticia
idx_desempl = datos_originales.loc[
    (datos_originales['job'] == 'unemployed') &
    (datos_originales['default'] == 'yes')
].index[:1]
# Si no hay desempleados con mora, buscar cualquier persona con mora
if len(idx_desempl) == 0:
    idx_desempl = datos_originales.loc[
        (datos_originales['default'] == 'yes')
    ].index[0]
else:
    idx_desempl = idx_desempl[0]

# 10. Ama de casa divorciada con resultado previo exitoso
idx_exitoso = datos_originales.loc[
    (datos_originales['poutcome'] == 'success')
].index[0]

# Lista final de índices seleccionados
indices_seleccionados = [
    idx_max_balance,   # Balance máximo
    idx_min_balance,   # Balance mínimo
    idx_balance_p95,   # Balance alto (P95)
    idx_joven,         # Joven estudiante
    idx_mayor,         # Mayor jubilado
    idx_medio,         # Edad media, obrero
    idx_gerente,       # Gerente soltero
    idx_emprend,       # Emprendedor con préstamo
    idx_desempl,       # Con mora crediticia
    idx_exitoso,       # Resultado previo exitoso
]

# Eliminar duplicados manteniendo el orden (por si acaso)
indices_unicos = list(dict.fromkeys(indices_seleccionados))
# Si hay menos de 10, rellenar con registros adicionales diversos
if len(indices_unicos) < 10:
    # Buscar técnicos como relleno
    idx_extra = datos_originales.loc[
        (datos_originales['job'] == 'technician') &
        (datos_originales['housing'] == 'no') &
        (~datos_originales.index.isin(indices_unicos))
    ].index[:10 - len(indices_unicos)]
    indices_unicos.extend(idx_extra.tolist())
indices_seleccionados = indices_unicos[:10]

# Imprimir los registros seleccionados
print(f"{'Idx':>6s} | {'Edad':>4s} | {'Trabajo':<15s} | {'Estado Civil':<12s} | "
      f"{'Educación':<10s} | {'Balance':>8s} | {'Mora':>4s} | {'Result.Prev':<10s}")
print(f"{'-'*6} | {'-'*4} | {'-'*15} | {'-'*12} | {'-'*10} | {'-'*8} | {'-'*4} | {'-'*10}")

for idx in indices_seleccionados:
    row = datos_originales.iloc[idx]
    print(f"{idx:>6d} | {int(row['age']):>4d} | {row['job']:<15s} | {row['marital']:<12s} | "
          f"{row['education']:<10s} | {int(row['balance']):>8d} | {row['default']:>4s} | "
          f"{row['poutcome']:<10s}")

# --- 3b. Encontrar la BMU para cada registro seleccionado ---
print("\n--- BMUs de los registros seleccionados ---\n")
bmus_seleccionados = []

for idx in indices_seleccionados:
    x = datos_normalizados[idx]  # Vector normalizado
    bmu_row, bmu_col = find_bmu(x, weights)
    bmus_seleccionados.append((idx, bmu_row, bmu_col))

    row = datos_originales.iloc[idx]
    print(f"   Registro {idx:>5d}: BMU = ({bmu_row}, {bmu_col}) | "
          f"{row['job']}, edad={int(row['age'])}, balance={int(row['balance'])}")

# --- 3c. Crear la U-Matrix con BMUs superpuestos ---
fig, ax = plt.subplots(figsize=(12, 10))

# Dibujar la U-Matrix de fondo
im = ax.imshow(u_matrix, cmap='bone_r', aspect='equal', interpolation='nearest')

# Barra de color
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, shrink=0.85)
cbar.set_label("Distancia Euclidiana Promedio", fontsize=11, fontweight='bold')
cbar.ax.tick_params(labelsize=9)

# Valores numéricos en cada celda (más sutiles en esta versión)
for i in range(GRID_M):
    for j in range(GRID_N):
        valor = u_matrix[i, j]
        color_texto = 'white' if valor < u_matrix.mean() else 'black'
        ax.text(j, i, f"{valor:.3f}", ha='center', va='center',
                fontsize=6, color=color_texto, alpha=0.6)

# Colores para los marcadores de BMU (distintos para cada registro)
colores_marcadores = [
    '#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6',
    '#1ABC9C', '#E67E22', '#E91E63', '#00BCD4', '#FF5722'
]

# Superponer los BMUs como marcadores con texto descriptivo
for k, (idx, bmu_r, bmu_c) in enumerate(bmus_seleccionados):
    row = datos_originales.iloc[idx]
    color = colores_marcadores[k % len(colores_marcadores)]

    # Dibujar el marcador de dispersión
    ax.scatter(bmu_c, bmu_r, s=200, c=color, edgecolors='white',
               linewidths=2, zorder=5, marker='o')

    # Etiqueta descriptiva con información del registro
    etiqueta = (f"Reg {idx}: {row['job']}\n"
                f"edad={int(row['age'])}, bal={int(row['balance'])}")

    # Calcular offset para que las etiquetas no se superpongan
    # Alternar posición de la etiqueta según la ubicación en la grilla
    offset_x = 0.55 if bmu_c < GRID_N // 2 else -0.55
    offset_y = -0.55 if bmu_r < GRID_M // 2 else 0.55
    ha = 'left' if bmu_c < GRID_N // 2 else 'right'
    va = 'top' if bmu_r < GRID_M // 2 else 'bottom'

    ax.annotate(
        etiqueta,
        xy=(bmu_c, bmu_r),
        xytext=(bmu_c + offset_x, bmu_r + offset_y),
        fontsize=7,
        fontweight='bold',
        color='white',
        ha=ha,
        va=va,
        bbox=dict(
            boxstyle='round,pad=0.3',
            facecolor=color,
            edgecolor='white',
            alpha=0.88
        ),
        arrowprops=dict(
            arrowstyle='->', color=color, lw=1.5
        ),
        zorder=6
    )

# Título y formato
ax.set_title(
    "U-Matrix con Posiciones BMU de Registros Seleccionados\n"
    "Superposición de 10 Perfiles Diversos sobre el Mapa de Distancias",
    fontsize=14, fontweight='bold', pad=15
)
ax.set_xlabel("Columna de la Grilla", fontsize=12, fontweight='bold')
ax.set_ylabel("Fila de la Grilla", fontsize=12, fontweight='bold')
ax.set_xticks(range(GRID_N))
ax.set_yticks(range(GRID_M))
ax.tick_params(axis='both', which='major', labelsize=10)

# --- 3d. Guardar la figura ---
plt.savefig("u_matrix_con_bmu.png", dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print(f"\n U-Matrix con BMUs guardada en 'u_matrix_con_bmu.png' (300 DPI)")


# ============================================================================
# === PASO 4: Exportación de Datos ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 4: EXPORTACIÓN DE DATOS")
print("=" * 80)

# --- 4a. Guardar valores de la U-Matrix ---
filas_umatrix = []
for i in range(GRID_M):
    for j in range(GRID_N):
        filas_umatrix.append({
            "neuron_row": i,
            "neuron_col": j,
            "mean_distance": u_matrix[i, j]
        })

df_umatrix = pd.DataFrame(filas_umatrix)
df_umatrix.to_csv("datos_u_matrix.csv", index=False, encoding="utf-8")
print(f"\n Datos U-Matrix guardados en 'datos_u_matrix.csv'")
print(f"   Registros: {len(df_umatrix)} ({GRID_M}×{GRID_N} neuronas)")

# --- 4b. Guardar mapeo BMU de los 10 registros seleccionados ---
filas_bmu = []
for idx, bmu_r, bmu_c in bmus_seleccionados:
    row = datos_originales.iloc[idx]
    registro = {
        "record_index": idx,
        "bmu_row": bmu_r,
        "bmu_col": bmu_c,
    }
    # Agregar todas las características originales
    for col in datos_originales.columns:
        registro[col] = row[col]
    filas_bmu.append(registro)

df_bmu = pd.DataFrame(filas_bmu)
df_bmu.to_csv("bmu_registros_seleccionados.csv", index=False, encoding="utf-8")
print(f"\n BMU de registros seleccionados guardado en 'bmu_registros_seleccionados.csv'")
print(f"   Registros: {len(df_bmu)}")
print(f"\n   Contenido:")
print(df_bmu[['record_index', 'bmu_row', 'bmu_col', 'age', 'job', 'balance']].to_string(index=False))

# --- Resumen final ---
print("\n" + "=" * 80)
print("RESUMEN FINAL DE VISUALIZACIÓN")
print("=" * 80)
print(f"""
  📊 Visualizaciones generadas:

  1. mapas_componentes.png         — {N_FEATURES} heatmaps desnormalizados
     Muestra cómo se distribuye cada variable en la grilla SOM.
     Variables continuas (edad, balance) muestran gradientes claros.
     Variables binarias (one-hot) muestran zonas de especialización.

  2. u_matrix.png                  — Matriz de distancias unificada
     Zonas OSCURAS = neuronas similares (núcleos de clústeres).
     Zonas CLARAS = neuronas diferentes (bordes entre clústeres).
     Permite identificar visualmente cuántos grupos naturales existen.

  3. u_matrix_con_bmu.png          — U-Matrix + 10 BMUs superpuestos
     10 perfiles diversos mapeados sobre la topología del SOM.
     Permite ver dónde se ubican diferentes tipos de clientes.

   Archivos de datos:
     • datos_mapas_componentes.csv    — Valores desnormalizados por neurona/variable
     • datos_u_matrix.csv             — Distancias promedio de la U-Matrix
     • bmu_registros_seleccionados.csv — BMUs y datos de los 10 registros

   Todas las visualizaciones se derivan directamente de la matriz
     de pesos calculada por nuestro código — sin librerías SOM externas.
   Semilla utilizada: {SEMILLA}
""")
