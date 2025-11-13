import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import Callback
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    recall_score, f1_score, accuracy_score,
    precision_score, confusion_matrix
)
import streamlit as st


class StreamlitProgressCallback(Callback):
    """
    Callback personalizado para mostrar progreso del entrenamiento en Streamlit
    
    Explicación:
        Durante el entrenamiento de la red neuronal, este callback actualiza
        la interfaz de Streamlit en tiempo real con:
        - Barra de progreso
        - Métricas por época (loss, accuracy, val_loss, val_accuracy)
        - Almacenamiento de historia para gráficos posteriores
    """
    
    def __init__(self, epochs, progress_bar, status_text, metrics_placeholder):
        super().__init__()
        self.epochs = epochs
        self.progress_bar = progress_bar
        self.status_text = status_text
        self.metrics_placeholder = metrics_placeholder
        self.epoch_losses = []
        self.epoch_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
    
    def on_epoch_end(self, epoch, logs=None):
        """Actualizar interfaz al finalizar cada época"""
        progress = (epoch + 1) / self.epochs
        self.progress_bar.progress(progress)
        
        # Guardar métricas
        self.epoch_losses.append(logs.get('loss', 0))
        self.epoch_accuracies.append(logs.get('accuracy', 0))
        self.val_losses.append(logs.get('val_loss', 0))
        self.val_accuracies.append(logs.get('val_accuracy', 0))
        
        # Actualizar visualización
        self.status_text.markdown(f"""
        <div style="text-align: center; padding: 1rem;">
            <h3 style="color: #00d4ff; margin: 0;">
                <i class="fas fa-brain"></i> Época {epoch + 1}/{self.epochs}
            </h3>
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 1rem; margin-top: 1rem;">
                <div class="glass-card" style="padding: 1rem;">
                    <p style="color: #a0aec0; margin: 0; font-size: 0.85rem;">
                        <i class="fas fa-chart-line"></i> LOSS
                    </p>
                    <p style="color: #00d4ff; font-size: 1.5rem; margin: 0.5rem 0;">{logs.get('loss', 0):.4f}</p>
                    <p style="color: #6c5ce7; font-size: 0.75rem; margin: 0;">Entrenamiento</p>
                </div>
                <div class="glass-card" style="padding: 1rem;">
                    <p style="color: #a0aec0; margin: 0; font-size: 0.85rem;">
                        <i class="fas fa-bullseye"></i> ACCURACY
                    </p>
                    <p style="color: #00b894; font-size: 1.5rem; margin: 0.5rem 0;">{logs.get('accuracy', 0):.4f}</p>
                    <p style="color: #6c5ce7; font-size: 0.75rem; margin: 0;">Entrenamiento</p>
                </div>
                <div class="glass-card" style="padding: 1rem;">
                    <p style="color: #a0aec0; margin: 0; font-size: 0.85rem;">
                        <i class="fas fa-exclamation-triangle"></i> VAL LOSS
                    </p>
                    <p style="color: #ff3838; font-size: 1.5rem; margin: 0.5rem 0;">{logs.get('val_loss', 0):.4f}</p>
                    <p style="color: #fdcb6e; font-size: 0.75rem; margin: 0;">Validación</p>
                </div>
                <div class="glass-card" style="padding: 1rem;">
                    <p style="color: #a0aec0; margin: 0; font-size: 0.85rem;">
                        <i class="fas fa-check-circle"></i> VAL ACC
                    </p>
                    <p style="color: #6c5ce7; font-size: 1.5rem; margin: 0.5rem 0;">{logs.get('val_accuracy', 0):.4f}</p>
                    <p style="color: #fdcb6e; font-size: 0.75rem; margin: 0;">Validación</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


def create_neural_network_model(input_dim, hidden_layers=[64, 32], dropout_rate=0.3):
    """
    Crea arquitectura de red neuronal profunda
    
    Args:
        input_dim: Dimensión de entrada (número de características)
        hidden_layers: Lista con neuronas por capa oculta
        dropout_rate: Tasa de dropout para regularización
    
    Returns:
        Sequential: Modelo de Keras compilado
    
    Arquitectura:
        - Capas densas (fully connected) con activación ReLU
        - Batch Normalization para estabilizar entrenamiento
        - Dropout para prevenir overfitting
        - Capa de salida con sigmoid para clasificación binaria
    
    Explicación de componentes:
        - Dense: Capa completamente conectada
        - BatchNormalization: Normaliza activaciones entre capas
        - Dropout: Desactiva aleatoriamente neuronas durante entrenamiento
        - ReLU: f(x) = max(0, x) - evita vanishing gradient
        - Sigmoid: f(x) = 1/(1+e^-x) - output entre 0 y 1 para probabilidad
    """
    model = Sequential()
    
    # Primera capa oculta
    model.add(Dense(
        hidden_layers[0],
        activation='relu',
        input_shape=(input_dim,),
        kernel_initializer='he_normal'
    ))
    model.add(BatchNormalization())
    model.add(Dropout(dropout_rate))
    
    # Capas ocultas adicionales
    for neurons in hidden_layers[1:]:
        model.add(Dense(
            neurons,
            activation='relu',
            kernel_initializer='he_normal'
        ))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
    
    # Capa de salida
    model.add(Dense(1, activation='sigmoid'))
    
    return model


def train_neural_network(X_scaled, y_true, epochs=20, batch_size=64, learning_rate=0.001,
                        hidden_layers=[64, 32], dropout_rate=0.3,
                        progress_bar=None, status_text=None, metrics_placeholder=None):
    """
    Entrena red neuronal con seguimiento en tiempo real
    
    Args:
        X_scaled: Datos de entrada escalados
        y_true: Etiquetas verdaderas
        epochs: Número de épocas de entrenamiento
        batch_size: Tamaño del lote
        learning_rate: Tasa de aprendizaje
        hidden_layers: Arquitectura de capas ocultas
        dropout_rate: Tasa de dropout
        progress_bar: Barra de progreso de Streamlit
        status_text: Texto de estado de Streamlit
        metrics_placeholder: Placeholder para métricas
    
    Returns:
        tuple: (modelo, historia, X_test, y_test, y_pred, callback)
    
    Proceso de entrenamiento:
        1. División de datos: 80% entrenamiento, 20% test
        2. Creación del modelo con arquitectura especificada
        3. Compilación con optimizer Adam y loss binary crossentropy
        4. Entrenamiento con validación del 20% del training set
        5. Predicción en conjunto de prueba
    
    Métricas durante entrenamiento:
        - Loss: Binary Crossentropy - mide error de predicción
        - Accuracy: % de predicciones correctas
        - Val Loss: Loss en conjunto de validación
        - Val Accuracy: Accuracy en conjunto de validación
    """
    # División train/test estratificada
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_true,
        test_size=0.2,
        random_state=42,
        stratify=y_true
    )
    
    # Crear modelo
    model = create_neural_network_model(
        input_dim=X_train.shape[1],
        hidden_layers=hidden_layers,
        dropout_rate=dropout_rate
    )
    
    # Compilar modelo
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Callback para Streamlit
    callback = StreamlitProgressCallback(
        epochs=epochs,
        progress_bar=progress_bar,
        status_text=status_text,
        metrics_placeholder=metrics_placeholder
    )
    
    # Entrenar modelo
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,  # 20% de train para validación
        verbose=0,
        callbacks=[callback] if progress_bar else []
    )
    
    # Predicciones en test set
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).ravel()
    
    return model, history, X_test, y_test, y_pred, callback


def evaluate_neural_network(y_test, y_pred):
    """
    Evalúa el rendimiento de la red neuronal
    
    Args:
        y_test: Etiquetas verdaderas del test set
        y_pred: Predicciones del modelo
    
    Returns:
        tuple: (diccionario de métricas, matriz de confusión)
    
    Métricas explicadas:
        - Accuracy: Predicciones correctas sobre total
        - Precision: TP / (TP + FP) - exactitud al predecir anomalías
        - Recall: TP / (TP + FN) - capacidad de detectar todas las anomalías
        - F1-Score: 2*P*R / (P+R) - balance entre precision y recall
    
    Interpretación:
        - Alto Recall: Importante en seguridad, detecta más amenazas
        - Alta Precision: Reduce falsos positivos, menos falsas alarmas
        - F1-Score alto: Modelo balanceado entre ambas métricas
    """
    metrics = {
        'Modelo': 'Red Neuronal',
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0),
        'Silhouette': 0  # No aplica para supervisado
    }
    
    cm = confusion_matrix(y_test, y_pred)
    
    return metrics, cm


@st.cache_resource
def load_cached_model(model_path):
    """Cargar modelo guardado con caché"""
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except:
        return None


def save_model(model, model_path='nn_intrusion_model.h5'):
    """
    Guarda el modelo entrenado en disco
    
    Args:
        model: Modelo de Keras entrenado
        model_path: Ruta donde guardar el modelo
    
    Returns:
        bool: True si se guardó correctamente
    """
    try:
        model.save(model_path)
        return True
    except Exception as e:
        st.error(f"Error al guardar modelo: {e}")
        return False


def get_model_summary(model):
    """
    Obtiene resumen del modelo
    
    Args:
        model: Modelo de Keras
    
    Returns:
        dict: Información del modelo
    """
    summary_dict = {
        'total_params': model.count_params(),
        'trainable_params': sum([tf.size(w).numpy() for w in model.trainable_weights]),
        'layers': len(model.layers),
        'input_shape': model.input_shape,
        'output_shape': model.output_shape
    }
    return summary_dict
