
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (
    recall_score, f1_score, silhouette_score,
    precision_score, accuracy_score, confusion_matrix
)


def train_kmeans(X_scaled, n_clusters=2):
    """
    Entrena modelo K-Means para clustering
    
    Args:
        X_scaled: Datos escalados
        n_clusters: Número de clusters (default: 2 para binario)
    
    Returns:
        tuple: (modelo entrenado, etiquetas predichas)
    
    Explicación:
        K-Means agrupa los datos en clusters basándose en la distancia
        euclidiana. Los puntos se asignan al cluster más cercano.
        Útil para identificar patrones de tráfico normal vs anómalo.
    """
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,
        max_iter=300,
        algorithm='lloyd'
    )
    labels = kmeans.fit_predict(X_scaled)
    
    return kmeans, labels


def train_dbscan(X_scaled, eps=1.5, min_samples=5):
    """
    Entrena modelo DBSCAN para detección de outliers
    
    Args:
        X_scaled: Datos escalados
        eps: Radio máximo para vecindad
        min_samples: Puntos mínimos para formar un cluster denso
    
    Returns:
        tuple: (modelo entrenado, etiquetas binarias)
    
    Explicación:
        DBSCAN identifica clusters basándose en densidad. Los puntos
        que no pertenecen a ningún cluster (etiqueta -1) son considerados
        outliers/anomalías. Excelente para detectar intrusiones atípicas.
    """
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = dbscan.fit_predict(X_scaled)
    
    # Convertir etiquetas: -1 (outlier) = 1 (anomalía), resto = 0 (normal)
    labels_binary = np.where(labels == -1, 1, 0)
    
    return dbscan, labels_binary


def evaluate_model(y_true, y_pred, model_name):
    """
    Evalúa el rendimiento del modelo con múltiples métricas
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Etiquetas predichas
        model_name: Nombre del modelo
    
    Returns:
        tuple: (diccionario de métricas, matriz de confusión)
    
    Métricas explicadas:
        - Accuracy: % de predicciones correctas (TP+TN)/(Total)
        - Precision: De lo predicho como anomalía, cuánto es correcto (TP/(TP+FP))
        - Recall: De todas las anomalías reales, cuántas detectamos (TP/(TP+FN))
        - F1-Score: Media armónica de Precision y Recall (2*P*R)/(P+R)
        - Silhouette: Calidad del clustering (-1 a 1, mayor es mejor)
    """
    metrics = {
        'Modelo': model_name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'Silhouette': 0  # Se calculará después si aplica
    }
    
    # Matriz de confusión
    # [[TN, FP],
    #  [FN, TP]]
    cm = confusion_matrix(y_true, y_pred)
    
    return metrics, cm


def adjust_labels_by_recall(y_true, labels):
    """
    Ajusta las etiquetas si el recall es muy bajo (inversión de etiquetas)
    
    Args:
        y_true: Etiquetas verdaderas
        labels: Etiquetas predichas
    
    Returns:
        array: Etiquetas ajustadas
    
    Explicación:
        En clustering no supervisado, las etiquetas pueden estar invertidas
        (0 puede ser anomalía en vez de normal). Si el recall es < 0.5,
        invertimos las etiquetas para corregir esto.
    """
    if len(np.unique(labels)) == 2:
        current_recall = recall_score(y_true, labels, average='binary', zero_division=0)
        if current_recall < 0.5:
            labels = 1 - labels
    
    return labels


def get_cluster_statistics(X_scaled, labels):
    """
    Calcula estadísticas de los clusters formados
    
    Args:
        X_scaled: Datos escalados
        labels: Etiquetas de cluster
    
    Returns:
        dict: Estadísticas por cluster
    """
    unique_labels = np.unique(labels)
    statistics = {}
    
    for label in unique_labels:
        cluster_mask = labels == label
        cluster_size = np.sum(cluster_mask)
        cluster_data = X_scaled[cluster_mask]
        
        statistics[int(label)] = {
            'size': int(cluster_size),
            'percentage': float(cluster_size / len(labels) * 100),
            'mean': np.mean(cluster_data, axis=0).tolist() if len(cluster_data) > 0 else [],
            'std': np.std(cluster_data, axis=0).tolist() if len(cluster_data) > 0 else []
        }
    
    return statistics
