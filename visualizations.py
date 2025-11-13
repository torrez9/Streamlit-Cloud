
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.decomposition import PCA


def show_metric_card(label, value, icon="chart", delta=None):
    """
    Muestra una tarjeta de métrica con iconos profesionales
    
    Args:
        label: Nombre de la métrica
        value: Valor de la métrica
        icon: Tipo de icono (chart, target, search, bolt, etc.)
        delta: Cambio porcentual opcional
    
    Iconos disponibles:
        - chart: Gráfico de barras (métricas generales)
        - target: Precisión/exactitud
        - search: Búsqueda/detección
        - bolt: Velocidad/rendimiento
        - database: Datos/almacenamiento
        - shield: Seguridad
        - brain: IA/inteligencia
        - cpu: Procesamiento
    """
    icon_map = {
        "chart": '<i class="fas fa-chart-bar"></i>',
        "target": '<i class="fas fa-crosshairs"></i>',
        "search": '<i class="fas fa-search-plus"></i>',
        "bolt": '<i class="fas fa-bolt"></i>',
        "database": '<i class="fas fa-database"></i>',
        "network": '<i class="fas fa-network-wired"></i>',
        "shield": '<i class="fas fa-shield-alt"></i>',
        "cpu": '<i class="fas fa-microchip"></i>',
        "memory": '<i class="fas fa-memory"></i>',
        "alert": '<i class="fas fa-exclamation-triangle"></i>',
        "server": '<i class="fas fa-server"></i>',
        "brain": '<i class="fas fa-brain"></i>',
        "layer": '<i class="fas fa-layer-group"></i>',
        "check": '<i class="fas fa-check-circle"></i>'
    }
    
    icon_html = icon_map.get(icon, icon_map["chart"])
    
    delta_html = ""
    if delta:
        color = "#00b894" if delta > 0 else "#ff3838"
        arrow = '<i class="fas fa-arrow-up"></i>' if delta > 0 else '<i class="fas fa-arrow-down"></i>'
        delta_html = f'<p style="color: {color}; font-size: 0.9rem; margin: 0.5rem 0 0 0;">{arrow} {abs(delta):.2%}</p>'
    
    st.markdown(f"""
    <div class="glass-card" style="text-align: center;">
        <div class="tech-icon" style="margin: 0 auto 0.8rem auto;">
            {icon_html}
        </div>
        <p style="color: #a0aec0; font-size: 0.9rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;">{label}</p>
        <h2 style="margin: 0.5rem 0; font-size: 2.5rem; background: linear-gradient(90deg, #00d4ff, #6c5ce7); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{value}</h2>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


def show_success_message(title, message):
    """Muestra mensaje de éxito con icono profesional"""
    st.markdown(f"""
    <div class="glass-card" style="animation: scaleIn 0.5s ease-out; border-color: #00b894;">
        <div style="display: flex; align-items: center; gap: 1rem;">
            <div style="font-size: 2rem; color: #00b894;">
                <i class="fas fa-check-circle"></i>
            </div>
            <div>
                <h3 style="margin: 0; color: #00b894;">{title}</h3>
                <p style="margin: 0.5rem 0 0 0; color: #a0aec0;">{message}</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def show_metric_explanation(metric_name):
    """
    Muestra explicación detallada de una métrica
    
    Args:
        metric_name: Nombre de la métrica (accuracy, precision, recall, f1, silhouette)
    """
    explanations = {
        "accuracy": {
            "title": "Accuracy (Exactitud)",
            "formula": "Accuracy = (TP + TN) / (TP + TN + FP + FN)",
            "description": "Porcentaje de predicciones correctas sobre el total de predicciones.",
            "interpretation": "Un accuracy de 0.95 significa que el modelo acierta el 95% de las veces.",
            "when_use": "Útil cuando las clases están balanceadas. No es ideal si hay desbalanceo de clases.",
            "icon": "fas fa-crosshairs",
            "color": "#00d4ff"
        },
        "precision": {
            "title": "Precision (Precisión)",
            "formula": "Precision = TP / (TP + FP)",
            "description": "De todas las predicciones positivas, cuántas fueron correctas.",
            "interpretation": "Precision de 0.90 = el 90% de las amenazas detectadas son reales.",
            "when_use": "Importante cuando el costo de falsos positivos es alto (falsas alarmas).",
            "icon": "fas fa-bullseye",
            "color": "#6c5ce7"
        },
        "recall": {
            "title": "Recall (Sensibilidad)",
            "formula": "Recall = TP / (TP + FN)",
            "description": "De todas las amenazas reales, cuántas detectamos.",
            "interpretation": "Recall de 0.85 = detectamos el 85% de todas las amenazas reales.",
            "when_use": "Crítico en seguridad donde no detectar una amenaza es muy costoso.",
            "icon": "fas fa-search-plus",
            "color": "#00b894"
        },
        "f1": {
            "title": "F1-Score",
            "formula": "F1 = 2 × (Precision × Recall) / (Precision + Recall)",
            "description": "Media armónica entre Precision y Recall. Balance entre ambas métricas.",
            "interpretation": "F1 alto (>0.80) indica buen balance entre precisión y detección.",
            "when_use": "Métrica preferida cuando necesitas balance entre precision y recall.",
            "icon": "fas fa-bolt",
            "color": "#fdcb6e"
        },
        "silhouette": {
            "title": "Silhouette Score",
            "formula": "s = (b - a) / max(a, b)",
            "description": "Mide qué tan bien definidos están los clusters. Rango: -1 a 1.",
            "interpretation": "Valores cercanos a 1 = clusters bien separados. Cerca de 0 = clusters solapados.",
            "when_use": "Para evaluar calidad de clustering en modelos no supervisados (K-Means, DBSCAN).",
            "icon": "fas fa-chart-area",
            "color": "#ff3838"
        }
    }
    
    if metric_name.lower() in explanations:
        info = explanations[metric_name.lower()]
        st.markdown(f"""
        <div class="glass-card" style="border-left: 4px solid {info['color']};">
            <div style="display: flex; align-items: center; gap: 1rem; margin-bottom: 1rem;">
                <div class="tech-icon" style="background: {info['color']}; width: 45px; height: 45px; font-size: 20px;">
                    <i class="{info['icon']}"></i>
                </div>
                <h3 style="margin: 0; color: {info['color']};">{info['title']}</h3>
            </div>
            <p style="color: #a0aec0; margin-bottom: 0.5rem;"><strong>Fórmula:</strong></p>
            <code style="background: rgba(255,255,255,0.1); padding: 0.5rem; display: block; border-radius: 6px; margin-bottom: 1rem;">{info['formula']}</code>
            <p style="color: #a0aec0; margin-bottom: 0.5rem;"><strong>Descripción:</strong></p>
            <p style="color: white; margin-bottom: 1rem;">{info['description']}</p>
            <p style="color: #a0aec0; margin-bottom: 0.5rem;"><strong>Interpretación:</strong></p>
            <p style="color: white; margin-bottom: 1rem;">{info['interpretation']}</p>
            <p style="color: #a0aec0; margin-bottom: 0.5rem;"><strong>Cuándo usar:</strong></p>
            <p style="color: white; margin: 0;">{info['when_use']}</p>
        </div>
        """, unsafe_allow_html=True)


def plot_confusion_matrix_modern(cm, model_name):
    """
    Matriz de confusión moderna con Plotly
    
    Args:
        cm: Matriz de confusión 2x2
        model_name: Nombre del modelo
    
    Returns:
        Figure: Gráfico de Plotly
    
    Explicación:
        La matriz de confusión muestra:
        - TN (True Negative): Normal predicho correctamente
        - FP (False Positive): Normal predicho como anomalía (Falsa alarma)
        - FN (False Negative): Anomalía no detectada (Peligroso)
        - TP (True Positive): Anomalía detectada correctamente
    """
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Normal', 'Anómalo'],
        y=['Normal', 'Anómalo'],
        colorscale=[[0, '#1a1d29'], [0.5, '#00d4ff'], [1, '#6c5ce7']],
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 20, "color": "white"},
        showscale=True,
        colorbar=dict(
            title=dict(text="Cantidad"),
            thickness=20,
            len=0.7
        )
    ))
    
    fig.update_layout(
        title=f'Matriz de Confusión - {model_name}',
        xaxis_title='Predicción',
        yaxis_title='Real',
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white', size=12),
        title_font=dict(size=18, color='#00d4ff')
    )
    
    return fig


def plot_metrics_comparison_modern(results_df):
    """
    Comparación de métricas entre modelos
    
    Args:
        results_df: DataFrame con métricas de todos los modelos
    
    Returns:
        Figure: Gráfico de barras agrupadas
    """
    fig = go.Figure()
    
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#00d4ff', '#6c5ce7', '#00b894', '#fdcb6e']
    
    for i, metric in enumerate(metrics_to_plot):
        fig.add_trace(go.Bar(
            name=metric,
            x=results_df['Modelo'],
            y=results_df[metric],
            marker=dict(
                color=colors[i],
                line=dict(color='rgba(0,0,0,0)', width=0)
            ),
            text=results_df[metric].round(3),
            textposition='outside',
            textfont=dict(size=14, color='white')
        ))
    
    fig.update_layout(
        title="Comparación de Métricas por Modelo",
        xaxis_title="Modelos",
        yaxis_title="Puntuación",
        barmode='group',
        height=500,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        title_font=dict(size=20, color='#00d4ff'),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        xaxis=dict(showgrid=False, color='white'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)', color='white')
    )
    
    return fig


def plot_anomaly_distribution_modern(labels, model_name):
    """
    Distribución de anomalías detectadas
    
    Args:
        labels: Etiquetas predichas
        model_name: Nombre del modelo
    
    Returns:
        Figure: Gráfico de dona
    """
    unique, counts = np.unique(labels, return_counts=True)
    
    fig = go.Figure(data=[go.Pie(
        labels=['Normal', 'Anómalo'],
        values=counts,
        hole=0.4,
        marker=dict(
            colors=['#00b894', '#ff3838'],
            line=dict(color='#1a1d29', width=2)
        ),
        textinfo='label+percent+value',
        textfont=dict(size=14, color='white'),
        hovertemplate='<b>%{label}</b><br>Cantidad: %{value}<br>Porcentaje: %{percent}<extra></extra>'
    )])
    
    fig.update_layout(
        title=f'Distribución de Tráfico - {model_name}',
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        title_font=dict(size=18, color='#00d4ff'),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5
        )
    )
    
    return fig


def plot_feature_importance_modern(X, feature_names=None):
    """
    Visualiza importancia de características
    
    Args:
        X: Datos escalados
        feature_names: Nombres de las características
    
    Returns:
        Figure: Gráfico de barras horizontales
    
    Explicación:
        La importancia se calcula como la varianza de cada característica.
        Mayor varianza = mayor información = más importante para el modelo.
    """
    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
    
    explained_vars = np.var(X, axis=0)
    total_var = np.sum(explained_vars)
    importance = explained_vars / total_var
    
    idx = np.argsort(importance)[-10:][::-1]
    top_features = [feature_names[i] for i in idx]
    top_importance = importance[idx]
    
    fig = go.Figure(data=[go.Bar(
        x=top_importance,
        y=top_features,
        orientation='h',
        marker=dict(
            color=top_importance,
            colorscale=[[0, '#6c5ce7'], [1, '#00d4ff']],
            line=dict(color='rgba(0,0,0,0)', width=0)
        ),
        text=[f'{val:.4f}' for val in top_importance],
        textposition='outside',
        textfont=dict(color='white')
    )])
    
    fig.update_layout(
        title='Top 10 Características Más Importantes',
        xaxis_title='Importancia Relativa',
        yaxis_title='Características',
        height=500,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        title_font=dict(size=18, color='#00d4ff'),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)', color='white'),
        yaxis=dict(showgrid=False, color='white')
    )
    
    return fig


def plot_pca_visualization(X_scaled, y_true):
    """
    Visualización PCA 2D de los datos
    
    Args:
        X_scaled: Datos escalados
        y_true: Etiquetas verdaderas
    
    Returns:
        Figure: Scatter plot 2D
    
    Explicación:
        PCA reduce dimensionalidad proyectando datos en 2D manteniendo
        máxima varianza. Permite visualizar separación de clases.
    """
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    fig = go.Figure()
    
    for label, color, name in [(0, '#00b894', 'Normal'), (1, '#ff3838', 'Anómalo')]:
        mask = y_true == label
        fig.add_trace(go.Scatter(
            x=X_pca[mask, 0],
            y=X_pca[mask, 1],
            mode='markers',
            name=name,
            marker=dict(
                color=color,
                size=8,
                opacity=0.7,
                line=dict(color='white', width=0.5)
            ),
            hovertemplate=f'<b>{name}</b><br>PC1: %{{x:.2f}}<br>PC2: %{{y:.2f}}<extra></extra>'
        ))
    
    variance_explained = pca.explained_variance_ratio_.sum()
    
    fig.update_layout(
        title=f'Visualización PCA - Varianza Explicada: {variance_explained:.2%}',
        xaxis_title=f'PC1 ({pca.explained_variance_ratio_[0]:.2%})',
        yaxis_title=f'PC2 ({pca.explained_variance_ratio_[1]:.2%})',
        height=500,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        title_font=dict(size=18, color='#00d4ff'),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)', zeroline=True,
                   zerolinecolor='rgba(255,255,255,0.3)', color='white'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)', zeroline=True,
                   zerolinecolor='rgba(255,255,255,0.3)', color='white')
    )
    
    return fig
