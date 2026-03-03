"""
=============================================================================
Preprocesamiento de Datos — Segmentación de Clientes con SOM
=============================================================================
Autor: Zaidibeth Ramos
Fecha: 03 de Marzo 2026
Dataset: UCI Bank Marketing (bank-full.csv)
Objetivo: Preparar los datos del banco portugués para entrenar un Mapa
          Auto-Organizado (SOM) desde cero, orientado a descubrir perfiles
          de riesgo o inversión sin etiquetas predefinidas.
Semilla aleatoria: 84498
=============================================================================
"""

# --- Importación de librerías ---
import numpy as np
import pandas as pd
import json
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, OneHotEncoder

# --- Configuración global ---
SEMILLA = 84498  # Semilla para reproducibilidad en todas las operaciones aleatorias
np.random.seed(SEMILLA)

# ============================================================================
# === PASO 1: Carga e Inspección de los Datos ===
# ============================================================================
print("=" * 80)
print("PASO 1: CARGA E INSPECCIÓN DE LOS DATOS")
print("=" * 80)

# 1a. Carga del dataset desde el archivo CSV delimitado por punto y coma
df = pd.read_csv("bank-full.csv", sep=";")
print("\n Dataset cargado exitosamente desde 'bank-full.csv'")

# 1b. Inspección general del dataset
print("\n--- Dimensiones del dataset ---")
print(f"Filas: {df.shape[0]}, Columnas: {df.shape[1]}")

print("\n--- Tipos de datos por columna ---")
print(df.dtypes)

print("\n--- Primeras 5 filas del dataset ---")
print(df.head().to_string())

print("\n--- Estadísticas descriptivas (variables numéricas) ---")
print(df.describe().to_string())

print("\n--- Estadísticas descriptivas (variables categóricas) ---")
print(df.describe(include="str").to_string())

# 1c. Verificación de valores nulos
print("\n--- Verificación de valores nulos por columna ---")
nulos_por_columna = df.isnull().sum()
print(nulos_por_columna)
total_nulos = nulos_por_columna.sum()
print(f"\n Total de valores nulos en el dataset: {total_nulos}")
if total_nulos == 0:
    print("   Confirmado: No existen valores faltantes, consistente con la documentación UCI.")
else:
    print("   ADVERTENCIA: Se encontraron valores nulos inesperados.")

print("\n Resumen Paso 1:")
print(f"   • Dataset con {df.shape[0]} instancias y {df.shape[1]} variables")
print(f"   • {df.select_dtypes(include='number').shape[1]} variables numéricas, "
      f"{df.select_dtypes(include='str').shape[1]} variables categóricas")
print(f"   • Sin valores nulos confirmado")


# ============================================================================
# === PASO 2: Selección de Variables y Justificación ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 2: SELECCIÓN DE VARIABLES Y JUSTIFICACIÓN")
print("=" * 80)

# 2a. Definición de las 12 variables de perfil del cliente
variables_perfil = [
    "age",       # Edad del cliente (numérica)
    "job",       # Tipo de empleo (categórica nominal, 12 categorías)
    "marital",   # Estado civil (categórica nominal: married, divorced, single)
    "education", # Nivel educativo (categórica ordinal: primary < secondary < tertiary)
    "default",   # Tiene crédito en mora (binaria: yes/no)
    "balance",   # Balance promedio anual en EUR (numérica)
    "housing",   # Tiene préstamo hipotecario (binaria: yes/no)
    "loan",      # Tiene préstamo personal (binaria: yes/no)
    "campaign",  # Número de contactos durante esta campaña (numérica)
    "pdays",     # Días desde el último contacto previo (numérica, -1 = nunca)
    "previous",  # Contactos antes de esta campaña (numérica)
    "poutcome",  # Resultado de la campaña previa (categórica nominal)
]

# Variables excluidas del entrenamiento SOM
variables_excluidas = ["contact", "day", "month", "duration", "y"]

print("\n--- Variables seleccionadas para el perfil del cliente (12) ---")
for i, var in enumerate(variables_perfil, 1):
    dtype = df[var].dtype
    print(f"   {i:2d}. {var:<15s} (tipo: {dtype})")

print(f"\n--- Variables excluidas del entrenamiento SOM ({len(variables_excluidas)}) ---")
for var in variables_excluidas:
    print(f"   ✗ {var}")

# 2b. Justificación de exclusión
justificacion = """
JUSTIFICACIÓN DE EXCLUSIÓN DE VARIABLES:
Las variables 'contact' (tipo de comunicación), 'day' (día del mes del último
contacto) y 'month' (mes del último contacto) se excluyen porque describen
aspectos logísticos y operativos de la campaña de marketing, no características
intrínsecas del perfil financiero del cliente. La variable 'duration' (duración
de la última llamada en segundos) se excluye porque, según la documentación UCI,
este atributo afecta significativamente la variable objetivo y solo se conoce
después de realizada la llamada, lo que lo hace inútil para un modelo predictivo
y sesgado para segmentación de perfiles previos al contacto. Finalmente, la
variable 'y' (si el cliente contrató un depósito a plazo) se excluye del
entrenamiento del SOM porque representa la variable objetivo supervisada; sin
embargo, se reserva para el análisis post-hoc de los clústeres descubiertos,
permitiendo evaluar si los perfiles no supervisados correlacionan con la
propensión a contratar productos financieros.
"""
print(justificacion)

# Selección del subconjunto de datos
df_seleccion = df[variables_perfil].copy()

# Guardamos también la variable 'y' para análisis posterior (NO para entrenamiento)
y_target = df["y"].copy()

print(f" Resumen Paso 2:")
print(f"   • {len(variables_perfil)} variables seleccionadas para el SOM")
print(f"   • {len(variables_excluidas)} variables excluidas (justificación documentada)")
print(f"   • Variable 'y' reservada para análisis post-hoc")
print(f"   • Forma del dataset seleccionado: {df_seleccion.shape}")


# ============================================================================
# === PASO 3: Codificación de Variables Categóricas ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 3: CODIFICACIÓN DE VARIABLES CATEGÓRICAS")
print("=" * 80)

# Creamos una copia para la transformación
df_codificado = df_seleccion.copy()

# Diccionario para almacenar los mapeos de codificación
mapeos_codificacion = {}

# -----------------------------------------------------------------------
# 3a. Codificación ordinal para 'education'
# Justificación: education tiene un orden natural (primary < secondary < tertiary)
# 'unknown' se codifica como el valor más bajo (0) ya que no se puede asumir nivel
# -----------------------------------------------------------------------
print("\n--- 3a. Codificación ordinal: education ---")
mapeo_education = {
    "unknown": 0,   # Desconocido → nivel más bajo por precaución
    "primary": 1,   # Educación primaria
    "secondary": 2, # Educación secundaria
    "tertiary": 3   # Educación terciaria/universitaria
}
df_codificado["education"] = df_codificado["education"].map(mapeo_education)
mapeos_codificacion["education"] = mapeo_education

print("   Mapeo aplicado:")
for categoria, valor in mapeo_education.items():
    print(f"     '{categoria}' → {valor}")
print(f"   Valores únicos resultantes: {sorted(df_codificado['education'].unique())}")

# Verificar que no quedaron NaN por categorías no mapeadas
assert df_codificado["education"].isnull().sum() == 0, \
    "ERROR: Existen valores NaN tras codificar 'education'"
print("   Sin valores NaN tras la codificación")

# -----------------------------------------------------------------------
# 3b. One-Hot Encoding para variables nominales (job, marital, poutcome)
# Justificación: estas variables no tienen orden natural, por lo que
# se representan como vectores binarios para evitar imponer ordinali-dad
# -----------------------------------------------------------------------
print("\n--- 3b. One-Hot Encoding: job, marital, poutcome ---")

variables_nominales = ["job", "marital", "poutcome"]

for var in variables_nominales:
    # Obtener valores únicos antes de codificar
    categorias = sorted(df_codificado[var].unique())
    print(f"\n   Variable '{var}' — Categorías ({len(categorias)}): {categorias}")

    # Crear dummies con prefijo descriptivo
    dummies = pd.get_dummies(df_codificado[var], prefix=var, dtype=int)

    # Almacenar el mapeo de categorías
    mapeos_codificacion[var] = categorias

    # Insertar las columnas dummy y eliminar la columna original
    df_codificado = pd.concat([df_codificado, dummies], axis=1)
    df_codificado.drop(columns=[var], inplace=True)

    print(f"   Columnas creadas ({len(dummies.columns)}): {list(dummies.columns)}")

# -----------------------------------------------------------------------
# 3c. Mapeo binario para variables yes/no (default, housing, loan)
# -----------------------------------------------------------------------
print("\n--- 3c. Mapeo binario: default, housing, loan ---")

variables_binarias = ["default", "housing", "loan"]
mapeo_binario = {"no": 0, "yes": 1}

for var in variables_binarias:
    # Valores antes del mapeo
    valores_antes = df_codificado[var].value_counts().to_dict()
    df_codificado[var] = df_codificado[var].map(mapeo_binario)
    mapeos_codificacion[var] = mapeo_binario

    print(f"   '{var}': {valores_antes} → mapeado a {{0, 1}}")

    # Verificar que no quedaron NaN
    assert df_codificado[var].isnull().sum() == 0, \
        f"ERROR: Valores NaN tras codificar '{var}'"

print("   Todas las variables binarias codificadas sin NaN")

# -----------------------------------------------------------------------
# 3d. Tratamiento especial de pdays (-1 = nunca contactado)
# Se crea una bandera binaria 'was_contacted_before' y se reemplaza -1 por 0
# -----------------------------------------------------------------------
print("\n--- 3d. Tratamiento de pdays (indicador de contacto previo) ---")

# Distribución original de pdays
conteo_menos_uno = (df_codificado["pdays"] == -1).sum()
conteo_contactados = (df_codificado["pdays"] >= 0).sum()
print(f"   Distribución original de pdays:")
print(f"     • pdays = -1 (nunca contactado):  {conteo_menos_uno} ({100*conteo_menos_uno/len(df_codificado):.1f}%)")
print(f"     • pdays >= 0 (contactado antes):  {conteo_contactados} ({100*conteo_contactados/len(df_codificado):.1f}%)")

# Crear la bandera binaria: 1 si fue contactado previamente, 0 si no
df_codificado["was_contacted_before"] = (df_codificado["pdays"] >= 0).astype(int)

# Reemplazar -1 por 0 en pdays (para que la escala sea coherente)
df_codificado.loc[df_codificado["pdays"] == -1, "pdays"] = 0

print(f"   Columna 'was_contacted_before' creada (1=contactado, 0=nunca)")
print(f"   Valores -1 en 'pdays' reemplazados por 0")
print(f"   Estadísticas de pdays después del tratamiento:")
print(f"     Min: {df_codificado['pdays'].min()}, Max: {df_codificado['pdays'].max()}, "
      f"Media: {df_codificado['pdays'].mean():.2f}")

# -----------------------------------------------------------------------
# 3e. Verificación del DataFrame codificado
# -----------------------------------------------------------------------
print("\n--- 3e. Verificación del DataFrame resultante ---")
print(f"\n   Forma del DataFrame codificado: {df_codificado.shape}")
print(f"   Columnas ({df_codificado.shape[1]}):")
for i, col in enumerate(df_codificado.columns, 1):
    print(f"     {i:2d}. {col:<30s} (dtype: {df_codificado[col].dtype})")

print(f"\n--- Primeras 5 filas del DataFrame codificado ---")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
print(df_codificado.head().to_string())

# Verificación final de NaN
nulos_total = df_codificado.isnull().sum().sum()
print(f"\n   Total de valores NaN en el DataFrame codificado: {nulos_total}")
assert nulos_total == 0, "ERROR CRÍTICO: Existen valores NaN en el DataFrame codificado"

print(f"\n Resumen Paso 3:")
print(f"   • education: codificación ordinal (4 niveles → 1 columna numérica)")
print(f"   • job: one-hot encoding (12 categorías → 12 columnas binarias)")
print(f"   • marital: one-hot encoding (3 categorías → 3 columnas binarias)")
print(f"   • poutcome: one-hot encoding (4 categorías → 4 columnas binarias)")
print(f"   • default, housing, loan: mapeo binario (yes/no → 1/0)")
print(f"   • pdays: tratamiento especial (-1 → 0) + bandera 'was_contacted_before'")
print(f"   • Forma final: {df_codificado.shape}")


# ============================================================================
# === PASO 4: Normalización Min-Max ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 4: NORMALIZACIÓN MIN-MAX [0, 1]")
print("=" * 80)

# 4a. Aplicar normalización Min-Max a todas las características
# El escalador transforma cada variable al rango [0, 1] usando la fórmula:
# x_norm = (x - x_min) / (x_max - x_min)
scaler = MinMaxScaler(feature_range=(0, 1))

# Guardar los nombres de las columnas antes de la transformación
nombres_columnas = df_codificado.columns.tolist()

# Ajustar y transformar los datos
datos_normalizados = scaler.fit_transform(df_codificado)

# Crear DataFrame normalizado con los mismos nombres de columna
df_normalizado = pd.DataFrame(datos_normalizados, columns=nombres_columnas)

print(f"\n Normalización Min-Max aplicada a {len(nombres_columnas)} características")
print(f"   Rango de todos los valores: [{datos_normalizados.min():.1f}, {datos_normalizados.max():.1f}]")

# 4b. El scaler queda almacenado para uso posterior (desnormalización de mapas de componentes)
print(f"\n--- Parámetros del scaler (min y max por característica, primeras 10) ---")
print(f"   {'Característica':<30s} {'Min original':>15s} {'Max original':>15s}")
print(f"   {'-'*30} {'-'*15} {'-'*15}")
for i, col in enumerate(nombres_columnas[:10]):
    print(f"   {col:<30s} {scaler.data_min_[i]:>15.2f} {scaler.data_max_[i]:>15.2f}")
if len(nombres_columnas) > 10:
    print(f"   ... ({len(nombres_columnas) - 10} características adicionales)")

# 4c. Mostrar primeras filas y estadísticas del DataFrame normalizado
print(f"\n--- Primeras 5 filas del DataFrame normalizado ---")
print(df_normalizado.head().to_string())

print(f"\n--- Estadísticas descriptivas del DataFrame normalizado ---")
print(df_normalizado.describe().to_string())

# Verificación: todos los valores deben estar en [0, 1]
assert df_normalizado.min().min() >= 0.0, "ERROR: Existen valores menores a 0"
assert df_normalizado.max().max() <= 1.0, "ERROR: Existen valores mayores a 1"
print(f"\n Verificación: todos los valores están en el rango [0, 1]")

print(f"\n Resumen Paso 4:")
print(f"   • Scaler MinMaxScaler ajustado y almacenado en variable 'scaler'")
print(f"   • {len(nombres_columnas)} características normalizadas al rango [0, 1]")
print(f"   • DataFrame normalizado listo para entrenamiento SOM")


# ============================================================================
# === PASO 5: Exportación de Archivos ===
# ============================================================================
print("\n" + "=" * 80)
print("PASO 5: EXPORTACIÓN DE ARCHIVOS")
print("=" * 80)

# 5a. Guardar datos originales seleccionados (sin codificar ni normalizar)
ruta_originales = "../representacion_datos/datos_entrada_originales.csv"
df_seleccion.to_csv(ruta_originales, index=False, encoding="utf-8")
print(f"\n Datos originales seleccionados guardados en '{ruta_originales}'")
print(f"   Forma: {df_seleccion.shape}")

# 5b. Guardar datos preprocesados y normalizados
ruta_preprocesados = "../representacion_datos/datos_preprocesados.csv"
df_normalizado.to_csv(ruta_preprocesados, index=False, encoding="utf-8")
print(f"\n Datos preprocesados y normalizados guardados en '{ruta_preprocesados}'")
print(f"   Forma: {df_normalizado.shape}")

# 5c. Crear y guardar resumen de preprocesamiento en JSON
resumen = {
    "descripcion": "Resumen del preprocesamiento de datos para SOM - Bank Marketing UCI",
    "semilla_aleatoria": SEMILLA,
    "dataset_original": {
        "archivo": "bank-full.csv",
        "filas": int(df.shape[0]),
        "columnas": int(df.shape[1]),
        "variables_totales": list(df.columns)
    },
    "variables_seleccionadas": variables_perfil,
    "variables_excluidas": {
        "lista": variables_excluidas,
        "justificacion": (
            "contact, day, month: aspectos operativos de la campaña, no del perfil del cliente. "
            "duration: solo se conoce post-llamada, sesga el análisis. "
            "y: variable objetivo supervisada, reservada para análisis post-hoc."
        )
    },
    "codificacion": {
        "ordinal": {
            "education": mapeo_education
        },
        "one_hot": {
            var: mapeos_codificacion[var] for var in variables_nominales
        },
        "binario": {
            var: mapeo_binario for var in variables_binarias
        },
        "tratamiento_especial": {
            "pdays": {
                "accion": "Valores -1 reemplazados por 0",
                "nueva_variable": "was_contacted_before (1=contactado, 0=nunca)"
            }
        }
    },
    "normalizacion": {
        "metodo": "MinMaxScaler [0, 1]",
        "parametros_por_caracteristica": {
            col: {
                "min_original": float(scaler.data_min_[i]),
                "max_original": float(scaler.data_max_[i]),
                "rango_original": float(scaler.data_range_[i])
            }
            for i, col in enumerate(nombres_columnas)
        }
    },
    "resultado_final": {
        "archivo_originales": ruta_originales,
        "archivo_preprocesados": ruta_preprocesados,
        "filas": int(df_normalizado.shape[0]),
        "columnas": int(df_normalizado.shape[1]),
        "nombres_columnas": nombres_columnas
    }
}

ruta_resumen = "../representacion_datos/resumen_preprocesamiento.json"
with open(ruta_resumen, "w", encoding="utf-8") as f:
    json.dump(resumen, f, ensure_ascii=False, indent=2)

print(f"\n Resumen de preprocesamiento guardado en '{ruta_resumen}'")
print(f"   Contiene: nombres de variables, mapeos de codificación, parámetros del scaler")

# -----------------------------------------------------------------------
# Resumen final completo
# -----------------------------------------------------------------------
print("\n" + "=" * 80)
print("RESUMEN FINAL DEL PREPROCESAMIENTO")
print("=" * 80)
print(f"""
  📁 Archivos generados:
     1. {ruta_originales}       — Datos originales (12 variables, {df_seleccion.shape[0]} filas)
     2. {ruta_preprocesados}    — Datos codificados y normalizados ({df_normalizado.shape[1]} variables, {df_normalizado.shape[0]} filas)
     3. {ruta_resumen}          — Diccionario JSON con mapeos y parámetros

  🔢 Transformaciones aplicadas:
     • 12 variables originales → {df_normalizado.shape[1]} características numéricas
     • Codificación ordinal: education (4 niveles)
     • One-Hot Encoding: job (12), marital (3), poutcome (4)
     • Mapeo binario: default, housing, loan
     • Tratamiento pdays: bandera was_contacted_before + reemplazo de -1
     • Normalización Min-Max al rango [0, 1]

   Los datos están listos para el entrenamiento del SOM.
   NO se entrenó ningún modelo en este script (conforme a las instrucciones).
   Semilla utilizada: {SEMILLA}
""")
