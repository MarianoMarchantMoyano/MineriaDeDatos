import pandas as pd

# Ruta del archivo CSV
file_path = 'data/student-por.csv'

# Cargar dataset
df = pd.read_csv(file_path)

# ===== Paso 1: Normalizar y renombrar columnas (antes de cualquier análisis) =====
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# Renombrar a los nombres "equivalentes" del enunciado (usar claves en minúsculas)
df.rename(columns={
    'sex': 'gender',
    'medu': 'mother_education',
    'fedu': 'father_education',
    'schoolsup': 'test_preparation_course',
    'famsize': 'lunch',
    'g1': 'math_score',
    'g2': 'reading_score',
    'g3': 'writing_score'
}, inplace=True)

# (opcional) Verificar nombres actuales
print("Columnas actuales:", df.columns.tolist())

# ===== Paso 2: Exploración básica =====
print("\n📊 Vista general del dataset:")
print(df.head())

print("\n🔍 Información general:")
print(df.info())

print("\n📈 Estadísticas descriptivas:")
print(df.describe())

# ===== Paso 3: Limpieza =====
print("\n❗ Valores nulos por columna:")
print(df.isnull().sum())
df = df.dropna()

# ===== Paso 4: Análisis básico (YA con nombres correctos) =====
print("\n🎓 Promedio de puntajes por género:")
print(df.groupby('gender')[['math_score', 'reading_score', 'writing_score']].mean())

print("\n🥗 Promedio por 'lunch' (usamos famsize como proxy socioeconómico):")
print(df.groupby('lunch')[['math_score', 'reading_score', 'writing_score']].mean())

print("\n📘 Efecto del curso de preparación (schoolsup → test_preparation_course):")
print(df.groupby('test_preparation_course')[['math_score', 'reading_score', 'writing_score']].mean())

# ===== Paso 5: Correlación entre puntajes =====
print("\n📊 Correlación entre puntajes:")
print(df[['math_score', 'reading_score', 'writing_score']].corr())

# ===== Paso 6: Preparación para modelo (One-Hot Encoding) =====
df_encoded = pd.get_dummies(df, drop_first=True)
print("\n🔧 Dataset transformado para modelo predictivo:")
print(df_encoded.head())

corr_matrix = df_encoded.corr(numeric_only=True)
print("\n📈 Correlación general (columna 'math_score'):")
print(corr_matrix['math_score'].sort_values(ascending=False))

# ===== Paso 7: Análisis adaptado al enunciado =====
df['parental_education'] = (df['mother_education'] + df['father_education']) / 2

print("\n🏫 Promedio de puntajes según educación de los padres:")
print(df.groupby('parental_education')[['math_score', 'reading_score', 'writing_score']].mean())

print("\n⏰ Efecto del tiempo de estudio (studytime) en las notas:")
print(df.groupby('studytime')[['math_score', 'reading_score', 'writing_score']].mean())

print("\n📋 Muestra del dataset adaptado (columnas del enunciado):")
summary = df[['gender', 'parental_education', 'lunch', 'test_preparation_course',
              'math_score', 'reading_score', 'writing_score']].head(10)
print(summary)
