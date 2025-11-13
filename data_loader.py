
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


@st.cache_data(show_spinner=False)
def load_data():
    """
    Carga y prepara los datos desde un archivo CSV
    
    Returns:
        tuple: (DataFrame procesado, nombre del archivo) o (None, None) si falla
    
    Proceso:
        1. Busca archivos CSV en la carpeta local
        2. Elimina duplicados
        3. Elimina valores nulos
        4. Retorna datos limpios
    """
    try:
        # Lista de nombres de archivo posibles
        file_names = [
            "Caso3-Deteccion de intrusiones.csv",
            "datos_intrusiones.csv",
            "intrusion_data.csv",
            "network_traffic.csv",
            "data.csv"
        ]
        
        data = None
        loaded_file = None
        
        # Intentar cargar cada archivo
        for file_name in file_names:
            try:
                data = pd.read_csv(file_name)
                loaded_file = file_name
                break
            except FileNotFoundError:
                continue
            except Exception as e:
                st.error(f"Error leyendo {file_name}: {e}")
                continue
        
        if data is None:
            return None, None
        
        # Limpieza básica de datos
        data_original = data.copy()
        initial_rows = len(data)
        
        # Eliminar duplicados
        data = data.drop_duplicates()
        duplicates_removed = initial_rows - len(data)
        
        # Eliminar valores nulos
        rows_before_null = len(data)
        data = data.dropna()
        nulls_removed = rows_before_null - len(data)
        
        # Logging de limpieza
        if duplicates_removed > 0:
            st.info(f"✓ Eliminados {duplicates_removed} registros duplicados")
        if nulls_removed > 0:
            st.info(f"✓ Eliminados {nulls_removed} registros con valores nulos")
        
        return data, loaded_file
        
    except Exception as e:
        st.error(f"❌ Error crítico al cargar datos: {e}")
        return None, None


@st.cache_data(show_spinner=False)
def preprocess_data(data):
    """
    Preprocesa los datos para Machine Learning
    
    Args:
        data: DataFrame con datos crudos
    
    Returns:
        tuple: (X, X_scaled, y_true, scaler, label_encoders) o (None, ...) si falla
    
    Proceso:
        1. Codifica variables categóricas
        2. Separa features (X) de etiquetas (y)
        3. Escala features con StandardScaler
        4. Retorna datos procesados
    """
    try:
        # Verificar columna 'label'
        if 'label' not in data.columns:
            st.error("❌ Columna 'label' no encontrada en el dataset")
            return None, None, None, None, None
        
        label_encoders = {}
        data_processed = data.copy()
        
        # Codificar variables categóricas
        categorical_cols = data_processed.select_dtypes(include=["object"]).columns
        for col in categorical_cols:
            if col != 'label':  # No codificar la etiqueta
                try:
                    le = LabelEncoder()
                    data_processed[col] = le.fit_transform(data_processed[col])
                    label_encoders[col] = le
                except Exception as e:
                    st.warning(f"⚠️ Error codificando columna '{col}': {e}")
                    continue
        
        # Separar características (X) de etiquetas (y)
        X = data_processed.drop(columns=['label'], errors='ignore')
        y_true = data_processed['label']
        
        # Verificar que y_true sea binario (0 o 1)
        unique_labels = y_true.unique()
        if len(unique_labels) > 2:
            st.warning(f"⚠️ Se detectaron {len(unique_labels)} clases. Convirtiendo a binario...")
            y_true = (y_true > 0).astype(int)
        
        # Escalado de características
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Información del preprocesamiento
        st.success(f"✓ Preprocesamiento completado: {X.shape[0]} muestras, {X.shape[1]} características")
        
        return X, X_scaled, y_true, scaler, label_encoders
        
    except Exception as e:
        st.error(f"❌ Error en preprocesamiento: {e}")
        return None, None, None, None, None


def validate_data(data):
    """
    Valida la integridad de los datos
    
    Args:
        data: DataFrame a validar
    
    Returns:
        bool: True si los datos son válidos, False en caso contrario
    """
    if data is None or data.empty:
        st.error("❌ El dataset está vacío")
        return False
    
    if len(data.columns) < 2:
        st.error("❌ El dataset debe tener al menos 2 columnas")
        return False
    
    if 'label' not in data.columns:
        st.error("❌ No se encontró la columna 'label'")
        return False
    
    return True
