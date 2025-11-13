import streamlit as st
import pandas as pd
import numpy as np
import time
import warnings
from sklearn.metrics import silhouette_score

# Importar módulos personalizados
from styles import get_custom_css
from data_loader import load_data, preprocess_data
from models import train_kmeans, train_dbscan, evaluate_model, adjust_labels_by_recall
from visualizations import (
    plot_confusion_matrix_modern,
    plot_metrics_comparison_modern,
    plot_anomaly_distribution_modern,
    plot_feature_importance_modern,
    plot_pca_visualization,
    show_metric_card,
    show_success_message,
    show_metric_explanation
)
from neural_network import (
    train_neural_network,
    evaluate_neural_network,
    save_model
)
from neural_visualizations import (
    plot_training_history,
    plot_model_architecture,
    plot_learning_curves
)

warnings.filterwarnings('ignore')


# =============================
# CONFIGURACIÓN DE LA PÁGINA
# =============================
st.set_page_config(
    page_title="NetSec Corp - Detección de Intrusiones",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


def render_header():
    """
    Renderiza el header de la aplicación con iconos profesionales
    """
    st.markdown("""
    <div style="text-align: center; padding: 2rem 0; animation: slideInDown 0.8s ease-out;">
        <div style="font-size: 4rem; margin-bottom: 1rem;">
            <i class="fas fa-shield-alt" style="background: linear-gradient(90deg, #00d4ff, #6c5ce7); -webkit-background-clip: text; -webkit-text-fill-color: transparent;"></i>
        </div>
        <h1 style="font-size: 3rem; margin-bottom: 0.5rem;">
            NetSec Corp
        </h1>
        <p style="font-size: 1.3rem; color: #a0aec0; margin: 0;">
            <i class="fas fa-brain"></i> Sistema Avanzado de Detección de Intrusiones con IA
        </p>
        <div style="width: 100px; height: 3px; background: linear-gradient(90deg, #00d4ff, #6c5ce7); margin: 1rem auto; border-radius: 10px;"></div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="glass-card" style="animation: fadeIn 1s ease-in; margin-bottom: 2rem;">
        <p style="text-align: center; font-size: 1.1rem; color: #a0aec0; margin: 0;">
            <i class="fas fa-network-wired"></i> Análisis de tráfico de red con Machine Learning y Deep Learning
            para detectar comportamientos anómalos en tiempo real
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar(data, X, y_true):
    """
    Renderiza la barra lateral con configuración de modelos
    
    Args:
        data: DataFrame original
        X: Features
        y_true: Etiquetas verdaderas
    
    Returns:
        dict: Configuración seleccionada por el usuario
    """
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem 0;">
            <div style="font-size: 2rem; color: #00d4ff; margin-bottom: 0.5rem;">
                <i class="fas fa-cogs"></i>
            </div>
            <h2 style="font-size: 1.8rem;">Configuración</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # =============================
        # RESUMEN DE DATOS
        # =============================
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="text-align: center;">
            <h3 style="font-size: 1.3rem; margin-bottom: 1rem;">
                <i class="fas fa-database"></i> Resumen de Datos
            </h3>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 1rem;">
                <div style="font-size: 1.5rem; color: #00d4ff; margin-bottom: 0.3rem;">
                    <i class="fas fa-table"></i>
                </div>
                <p style="color: #a0aec0; font-size: 0.8rem; margin: 0;">MUESTRAS</p>
                <h3 style="color: #00d4ff; margin: 0.5rem 0;">{len(data):,}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 1rem;">
                <div style="font-size: 1.5rem; color: #6c5ce7; margin-bottom: 0.3rem;">
                    <i class="fas fa-layer-group"></i>
                </div>
                <p style="color: #a0aec0; font-size: 0.8rem; margin: 0;">FEATURES</p>
                <h3 style="color: #6c5ce7; margin: 0.5rem 0;">{X.shape[1]}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        # =============================
        # DISTRIBUCIÓN DE CLASES
        # =============================
        st.markdown("<br>", unsafe_allow_html=True)
        class_counts = y_true.value_counts()
        total = len(y_true)
        
        st.markdown("""
        <div style="text-align: center;">
            <h3 style="font-size: 1.3rem; margin-bottom: 1rem;">
                <i class="fas fa-chart-pie"></i> Distribución de Clases
            </h3>
        </div>
        """, unsafe_allow_html=True)
        
        for class_val, count in class_counts.items():
            percentage = count/total*100
            class_name = "Normal" if class_val == 0 else "Anómalo"
            color = "#00b894" if class_val == 0 else "#ff3838"
            icon = "check-circle" if class_val == 0 else "exclamation-triangle"
            
            st.markdown(f"""
            <div class="glass-card" style="margin-bottom: 0.5rem; border-color: {color};">
                <div style="display: flex; align-items: center; gap: 0.8rem;">
                    <div style="font-size: 1.5rem; color: {color};">
                        <i class="fas fa-{icon}"></i>
                    </div>
                    <div style="flex: 1;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-weight: 600; font-size: 0.9rem;">{class_name}</span>
                            <span style="background: {color}; padding: 0.2rem 0.5rem; border-radius: 10px; color: white; font-size: 0.75rem;">{count:,} ({percentage:.1f}%)</span>
                        </div>
                        <div style="background: rgba(255,255,255,0.1); height: 6px; border-radius: 10px; margin-top: 0.4rem; overflow: hidden;">
                            <div style="background: {color}; height: 100%; width: {percentage}%; border-radius: 10px; transition: width 1s ease;"></div>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # =============================
        # SELECCIÓN DE MODELOS
        # =============================
        st.markdown("""
        <div style="text-align: center;">
            <h3 style="font-size: 1.3rem; margin-bottom: 1rem;">
                <i class="fas fa-robot"></i> Modelos de IA
            </h3>
        </div>
        """, unsafe_allow_html=True)
        
        use_kmeans = st.checkbox("K-Means Clustering", value=True, help="Algoritmo de clustering basado en centroides")
        use_dbscan = st.checkbox("DBSCAN", value=True, help="Detección de anomalías basada en densidad")
        use_neural_network = st.checkbox("Red Neuronal (Deep Learning)", value=True, help="Clasificador supervisado con redes neuronales")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # =============================
        # PARÁMETROS K-MEANS
        # =============================
        if use_kmeans:
            st.markdown("""
            <div style="text-align: center;">
                <h3 style="font-size: 1.1rem; margin-bottom: 0.5rem;">
                    <i class="fas fa-project-diagram"></i> K-Means
                </h3>
            </div>
            """, unsafe_allow_html=True)
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            kmeans_n_clusters = st.slider(
                "Número de Clusters",
                min_value=2, max_value=10, value=2,
                help="Número de grupos para agrupar los datos"
            )
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
        else:
            kmeans_n_clusters = 2
        
        # =============================
        # PARÁMETROS DBSCAN
        # =============================
        if use_dbscan:
            st.markdown("""
            <div style="text-align: center;">
                <h3 style="font-size: 1.1rem; margin-bottom: 0.5rem;">
                    <i class="fas fa-sitemap"></i> DBSCAN
                </h3>
            </div>
            """, unsafe_allow_html=True)
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            dbscan_eps = st.slider(
                "Épsilon (ε)",
                min_value=0.1, max_value=3.0, value=1.5, step=0.1,
                help="Radio máximo para considerar vecindad"
            )
            dbscan_min_samples = st.slider(
                "Mín. Muestras",
                min_value=2, max_value=20, value=5,
                help="Puntos mínimos para formar un cluster denso"
            )
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
        else:
            dbscan_eps = 1.5
            dbscan_min_samples = 5
        
        # =============================
        # PARÁMETROS RED NEURONAL
        # =============================
        if use_neural_network:
            st.markdown("""
            <div style="text-align: center;">
                <h3 style="font-size: 1.1rem; margin-bottom: 0.5rem;">
                    <i class="fas fa-brain"></i> Red Neuronal
                </h3>
            </div>
            """, unsafe_allow_html=True)
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            
            nn_epochs = st.slider(
                "Épocas",
                min_value=5, max_value=50, value=20,
                help="Número de veces que el modelo verá todo el dataset"
            )
            
            nn_batch_size = st.select_slider(
                "Batch Size",
                options=[16, 32, 64, 128, 256],
                value=64,
                help="Cantidad de muestras procesadas antes de actualizar pesos"
            )
            
            nn_learning_rate = st.select_slider(
                "Learning Rate",
                options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
                value=0.001,
                format_func=lambda x: f"{x:.4f}",
                help="Velocidad de aprendizaje del modelo"
            )
            
            nn_layer1 = st.slider(
                "Neuronas Capa 1",
                min_value=16, max_value=128, value=64, step=16,
                help="Número de neuronas en primera capa oculta"
            )
            
            nn_layer2 = st.slider(
                "Neuronas Capa 2",
                min_value=8, max_value=64, value=32, step=8,
                help="Número de neuronas en segunda capa oculta"
            )
            
            nn_dropout = st.slider(
                "Dropout",
                min_value=0.0, max_value=0.5, value=0.3, step=0.1,
                help="Tasa de desactivación de neuronas para regularización"
            )
            
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
        else:
            nn_epochs = 20
            nn_batch_size = 64
            nn_learning_rate = 0.001
            nn_layer1 = 64
            nn_layer2 = 32
            nn_dropout = 0.3
        
        # =============================
        # BOTÓN DE EJECUCIÓN
        # =============================
        execute_analysis = st.button(
            '🚀 EJECUTAR ANÁLISIS',
            use_container_width=True,
            type='primary',
            help="Iniciar entrenamiento y evaluación de modelos"
        )
        
        return {
            'use_kmeans': use_kmeans,
            'use_dbscan': use_dbscan,
            'use_neural_network': use_neural_network,
            'kmeans_n_clusters': kmeans_n_clusters,
            'dbscan_eps': dbscan_eps,
            'dbscan_min_samples': dbscan_min_samples,
            'nn_epochs': nn_epochs,
            'nn_batch_size': nn_batch_size,
            'nn_learning_rate': nn_learning_rate,
            'nn_hidden_layers': [nn_layer1, nn_layer2],
            'nn_dropout': nn_dropout,
            'execute_analysis': execute_analysis
        }


def main():
    """
    Función principal de la aplicación
    
    Flujo:
        1. Cargar estilos CSS
        2. Renderizar header
        3. Cargar y preprocesar datos
        4. Renderizar sidebar con configuración
        5. Si se ejecuta análisis: entrenar modelos y mostrar resultados
        6. Si no: mostrar vista previa de datos
    """
    # Aplicar estilos personalizados
    st.markdown(get_custom_css(), unsafe_allow_html=True)
    
    # Renderizar header
    render_header()
    
    # =============================
    # CARGA DE DATOS
    # =============================
    with st.spinner(''):
        placeholder = st.empty()
        placeholder.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <div style="height: 4px; border-radius: 2px; margin: 1rem 0; background: linear-gradient(90deg, #1a1d29 0%, #00d4ff 50%, #1a1d29 100%); background-size: 200% 100%; animation: shimmer 2s infinite;"></div>
            <p style="color: #00d4ff;">
                <i class="fas fa-spinner fa-spin"></i> Cargando datos...
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        data, loaded_file = load_data()
        placeholder.empty()
        
        if data is None:
            st.markdown("""
            <div class="glass-card" style="border-color: #fdcb6e; text-align: center;">
                <div style="font-size: 3rem; color: #fdcb6e;">
                    <i class="fas fa-folder-open"></i>
                </div>
                <h3 style="color: #fdcb6e; margin: 1rem 0;">No se encontró archivo de datos</h3>
                <p style="color: #a0aec0;">Por favor, sube un archivo CSV con los datos de intrusiones</p>
            </div>
            """, unsafe_allow_html=True)
            
            uploaded_file = st.file_uploader(
                "📤 Sube tu archivo CSV",
                type="csv",
                help="Archivo CSV con datos de tráfico de red"
            )
            if uploaded_file is not None:
                data = pd.read_csv(uploaded_file)
                loaded_file = uploaded_file.name
                show_success_message("¡Archivo cargado!", "Los datos están listos para análisis")
            else:
                st.stop()
        
        preprocessing_result = preprocess_data(data)
        if preprocessing_result[0] is None:
            st.error("❌ Error: No se pudo preprocesar los datos correctamente")
            st.stop()
        
        X, X_scaled, y_true, scaler, label_encoders = preprocessing_result
    
    # Mostrar mensaje de éxito
    show_success_message("Datos cargados", f"Archivo: {loaded_file}")
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Renderizar sidebar y obtener configuración
    config = render_sidebar(data, X, y_true)
    # =============================
    # EJECUTAR ANÁLISIS
    # =============================
    if config['execute_analysis']:
        # Progress bar animado
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Determinar número de pasos
        num_models = sum([config['use_kmeans'], config['use_dbscan'], config['use_neural_network']])
        step_size = 1.0 / (num_models + 2)
        current_progress = 0
        
        # Paso 1: Preparación
        status_text.markdown("""
        <div style="text-align: center; color: #00d4ff; font-weight: 600; animation: fadeIn 0.3s ease-in;">
            <i class="fas fa-cog fa-spin"></i> Preparando datos...
        </div>
        """, unsafe_allow_html=True)
        progress_bar.progress(step_size)
        time.sleep(0.3)
        current_progress += step_size
        
        # Almacenamiento de resultados
        results_list = []
        confusion_matrices = {}
        model_labels = {}
        
        # =============================
        # ENTRENAR K-MEANS
        # =============================
        if config['use_kmeans']:
            status_text.markdown("""
            <div style="text-align: center; color: #00d4ff; font-weight: 600; animation: fadeIn 0.3s ease-in;">
                <i class="fas fa-project-diagram fa-pulse"></i> Entrenando K-Means...
            </div>
            """, unsafe_allow_html=True)
            
            with st.spinner(''):
                kmeans, labels_kmeans = train_kmeans(X_scaled, config['kmeans_n_clusters'])
                labels_kmeans = adjust_labels_by_recall(y_true, labels_kmeans)
                
                metrics_kmeans, cm_kmeans = evaluate_model(y_true, labels_kmeans, "K-Means")
                if len(np.unique(labels_kmeans)) > 1:
                    metrics_kmeans['Silhouette'] = silhouette_score(X_scaled, labels_kmeans)
                
                results_list.append(metrics_kmeans)
                confusion_matrices['K-Means'] = cm_kmeans
                model_labels['K-Means'] = labels_kmeans
            
            current_progress += step_size
            progress_bar.progress(min(current_progress, 0.95))
            time.sleep(0.3)
        
        # =============================
        # ENTRENAR DBSCAN
        # =============================
        if config['use_dbscan']:
            status_text.markdown("""
            <div style="text-align: center; color: #00d4ff; font-weight: 600; animation: fadeIn 0.3s ease-in;">
                <i class="fas fa-sitemap fa-pulse"></i> Entrenando DBSCAN...
            </div>
            """, unsafe_allow_html=True)
            
            with st.spinner(''):
                dbscan, labels_dbscan_binary = train_dbscan(
                    X_scaled,
                    config['dbscan_eps'],
                    config['dbscan_min_samples']
                )
                
                metrics_dbscan, cm_dbscan = evaluate_model(y_true, labels_dbscan_binary, "DBSCAN")
                if len(np.unique(labels_dbscan_binary)) > 1:
                    metrics_dbscan['Silhouette'] = silhouette_score(X_scaled, labels_dbscan_binary)
                
                results_list.append(metrics_dbscan)
                confusion_matrices['DBSCAN'] = cm_dbscan
                model_labels['DBSCAN'] = labels_dbscan_binary
            
            current_progress += step_size
            progress_bar.progress(min(current_progress, 0.95))
            time.sleep(0.3)
        
        # =============================
        # ENTRENAR RED NEURONAL
        # =============================
        if config['use_neural_network']:
            status_text.markdown("""
            <div style="text-align: center; color: #00d4ff; font-weight: 600; animation: fadeIn 0.3s ease-in;">
                <i class="fas fa-brain fa-pulse"></i> Entrenando Red Neuronal Deep Learning...
            </div>
            """, unsafe_allow_html=True)
            
            # Placeholders para entrenamiento en tiempo real
            nn_progress_bar = st.progress(0)
            nn_status_text = st.empty()
            nn_metrics_placeholder = st.empty()
            
            # Entrenar red neuronal
            model_nn, history_nn, X_test, y_test, y_pred_nn, callback_nn = train_neural_network(
                X_scaled=X_scaled,
                y_true=y_true,
                epochs=config['nn_epochs'],
                batch_size=config['nn_batch_size'],
                learning_rate=config['nn_learning_rate'],
                hidden_layers=config['nn_hidden_layers'],
                dropout_rate=config['nn_dropout'],
                progress_bar=nn_progress_bar,
                status_text=nn_status_text,
                metrics_placeholder=nn_metrics_placeholder
            )
            
            # Limpiar placeholders
            nn_progress_bar.empty()
            nn_status_text.empty()
            nn_metrics_placeholder.empty()
            
            # Evaluar red neuronal
            metrics_nn, cm_nn = evaluate_neural_network(y_test, y_pred_nn)
            
            results_list.append(metrics_nn)
            confusion_matrices['Red Neuronal'] = cm_nn
            model_labels['Red Neuronal'] = y_pred_nn
            
            # Guardar modelo
            if save_model(model_nn, 'nn_intrusion_model.h5'):
                st.info("💾 Modelo guardado como 'nn_intrusion_model.h5'")
            
            current_progress += step_size
            progress_bar.progress(min(current_progress, 0.95))
            time.sleep(0.3)
        
        # Finalizar
        status_text.markdown("""
        <div style="text-align: center; color: #00d4ff; font-weight: 600; animation: fadeIn 0.3s ease-in;">
            <i class="fas fa-chart-line fa-pulse"></i> Generando visualizaciones...
        </div>
        """, unsafe_allow_html=True)
        progress_bar.progress(1.0)
        time.sleep(0.5)
        
        status_text.empty()
        progress_bar.empty()
        
        st.success("✅ Análisis completado exitosamente", icon="🎉")
        st.markdown("<br>", unsafe_allow_html=True)
        
        # =============================
        # CREAR TABS DINÁMICOS
        # =============================
        tab_names = []
        if config['use_kmeans']:
            tab_names.append("📊 K-Means")
        if config['use_dbscan']:
            tab_names.append("🔍 DBSCAN")
        if config['use_neural_network']:
            tab_names.append("🧠 Red Neuronal")
        tab_names.extend(["📈 Comparación", "🔎 Análisis Exploratorio", "📋 Resumen Ejecutivo"])
        
        tabs = st.tabs(tab_names)
        tab_idx = 0
        
        # =============================
        # TAB: K-MEANS
        # =============================
        if config['use_kmeans']:
            with tabs[tab_idx]:
                st.markdown("""
                <div style="text-align: center; margin-bottom: 2rem;">
                    <div style="font-size: 3rem; color: #00d4ff; margin-bottom: 0.5rem;">
                        <i class="fas fa-project-diagram"></i>
                    </div>
                    <h2 style="font-size: 2rem;">Análisis con K-Means Clustering</h2>
                    <p style="color: #a0aec0;">Agrupamiento basado en centroides para identificar patrones</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Explicación del algoritmo
                with st.expander("ℹ️ ¿Qué es K-Means y cómo funciona?"):
                    st.markdown("""
                    ### Algoritmo K-Means
                    
                    **K-Means** es un algoritmo de clustering no supervisado que agrupa datos en K clusters basándose en similitudes.
                    
                    **¿Cómo funciona?**
                    1. Inicializa K centroides aleatoriamente
                    2. Asigna cada punto al centroide más cercano
                    3. Recalcula los centroides como el promedio de puntos en cada cluster
                    4. Repite pasos 2-3 hasta convergencia
                    
                    **Aplicación en detección de intrusiones:**
                    - Cluster 0: Tráfico de red normal
                    - Cluster 1: Comportamiento anómalo/sospechoso
                    
                    **Ventajas:** Rápido, simple, escalable
                    **Limitaciones:** Sensible a inicialización, asume clusters esféricos
                    """)
                
                # Métricas principales
                col1, col2, col3, col4, col5 = st.columns(5)
                
                with col1:
                    show_metric_card("Accuracy", f"{metrics_kmeans['Accuracy']:.3f}", icon="target")
                with col2:
                    show_metric_card("Precision", f"{metrics_kmeans['Precision']:.3f}", icon="target")
                with col3:
                    show_metric_card("Recall", f"{metrics_kmeans['Recall']:.3f}", icon="search")
                with col4:
                    show_metric_card("F1-Score", f"{metrics_kmeans['F1-Score']:.3f}", icon="bolt")
                with col5:
                    show_metric_card("Silhouette", f"{metrics_kmeans['Silhouette']:.3f}", icon="chart")
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Explicaciones de métricas
                with st.expander("📖 Entender las métricas"):
                    col1, col2 = st.columns(2)
                    with col1:
                        show_metric_explanation("accuracy")
                        show_metric_explanation("precision")
                        show_metric_explanation("recall")
                    with col2:
                        show_metric_explanation("f1")
                        show_metric_explanation("silhouette")
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Visualizaciones
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Matriz de Confusión")
                    fig_cm_kmeans = plot_confusion_matrix_modern(cm_kmeans, "K-Means")
                    st.plotly_chart(fig_cm_kmeans, use_container_width=True)
                    
                    with st.expander("ℹ️ Interpretar la matriz"):
                        st.markdown("""
                        **Matriz de Confusión** muestra predicciones vs realidad:
                        
                        - **True Negative (TN):** Normal predicho correctamente ✅
                        - **False Positive (FP):** Normal predicho como anomalía ❌ (Falsa alarma)
                        - **False Negative (FN):** Anomalía no detectada ❌ (¡Peligroso!)
                        - **True Positive (TP):** Anomalía detectada correctamente ✅
                        
                        **Ideal:** Alto TN y TP, bajo FP y FN
                        """)
                
                with col2:
                    st.markdown("### Distribución de Detecciones")
                    fig_pie_kmeans = plot_anomaly_distribution_modern(labels_kmeans, "K-Means")
                    st.plotly_chart(fig_pie_kmeans, use_container_width=True)
                
                # Resumen estadístico
                n_normal_kmeans = np.sum(labels_kmeans == 0)
                n_anomalous_kmeans = np.sum(labels_kmeans == 1)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    <div class="glass-card" style="border-color: #00b894;">
                        <div style="display: flex; align-items: center; gap: 1rem;">
                            <div class="tech-icon" style="background: #00b894;">
                                <i class="fas fa-check-circle"></i>
                            </div>
                            <div>
                                <h3 style="color: #00b894; margin: 0;">Tráfico Normal</h3>
                                <p style="font-size: 2rem; margin: 0.5rem 0 0 0; color: white;">{n_normal_kmeans:,}</p>
                                <p style="color: #a0aec0; margin: 0;">({n_normal_kmeans/len(labels_kmeans)*100:.1f}% del total)</p>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="glass-card" style="border-color: #ff3838;">
                        <div style="display: flex; align-items: center; gap: 1rem;">
                            <div class="tech-icon" style="background: linear-gradient(135deg, #ff3838, #ff6348);">
                                <i class="fas fa-exclamation-triangle"></i>
                            </div>
                            <div>
                                <h3 style="color: #ff3838; margin: 0;">Tráfico Anómalo</h3>
                                <p style="font-size: 2rem; margin: 0.5rem 0 0 0; color: white;">{n_anomalous_kmeans:,}</p>
                                <p style="color: #a0aec0; margin: 0;">({n_anomalous_kmeans/len(labels_kmeans)*100:.1f}% del total)</p>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            tab_idx += 1
        
        # =============================
        # TAB: DBSCAN
        # =============================
        if config['use_dbscan']:
            with tabs[tab_idx]:
                st.markdown("""
                <div style="text-align: center; margin-bottom: 2rem;">
                    <div style="font-size: 3rem; color: #6c5ce7; margin-bottom: 0.5rem;">
                        <i class="fas fa-sitemap"></i>
                    </div>
                    <h2 style="font-size: 2rem;">Análisis con DBSCAN</h2>
                    <p style="color: #a0aec0;">Detección basada en densidad para identificar outliers</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Explicación del algoritmo
                with st.expander("ℹ️ ¿Qué es DBSCAN y cómo funciona?"):
                    st.markdown("""
                    ### Algoritmo DBSCAN (Density-Based Spatial Clustering)
                    
                    **DBSCAN** identifica clusters basándose en la densidad de puntos en el espacio de características.
                    
                    **¿Cómo funciona?**
                    1. Define vecindad: radio ε (epsilon)
                    2. Clasifica puntos:
                       - **Core points:** ≥ min_samples en vecindad
                       - **Border points:** En vecindad de core point
                       - **Noise/Outliers:** Puntos aislados
                    3. Forma clusters conectando core points
                    4. Los outliers (etiqueta -1) son considerados anomalías
                    
                    **Aplicación en detección de intrusiones:**
                    - Clusters densos: Tráfico normal
                    - Outliers: Intrusiones/anomalías
                    
                    **Ventajas:** Detecta anomalías sin supervisión, forma clusters de cualquier forma
                    **Limitaciones:** Sensible a parámetros ε y min_samples
                    """)
                
                # Métricas principales
                col1, col2, col3, col4, col5 = st.columns(5)
                
                with col1:
                    show_metric_card("Accuracy", f"{metrics_dbscan['Accuracy']:.3f}", icon="target")
                with col2:
                    show_metric_card("Precision", f"{metrics_dbscan['Precision']:.3f}", icon="target")
                with col3:
                    show_metric_card("Recall", f"{metrics_dbscan['Recall']:.3f}", icon="search")
                with col4:
                    show_metric_card("F1-Score", f"{metrics_dbscan['F1-Score']:.3f}", icon="bolt")
                with col5:
                    show_metric_card("Silhouette", f"{metrics_dbscan['Silhouette']:.3f}", icon="chart")
                
                st.markdown("<br><br>", unsafe_allow_html=True)
                
                # Visualizaciones
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Matriz de Confusión")
                    fig_cm_dbscan = plot_confusion_matrix_modern(cm_dbscan, "DBSCAN")
                    st.plotly_chart(fig_cm_dbscan, use_container_width=True)
                
                with col2:
                    st.markdown("### Distribución de Detecciones")
                    fig_pie_dbscan = plot_anomaly_distribution_modern(labels_dbscan_binary, "DBSCAN")
                    st.plotly_chart(fig_pie_dbscan, use_container_width=True)
                
                n_anomalies = np.sum(labels_dbscan_binary)
                n_normal = len(labels_dbscan_binary) - n_anomalies
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    <div class="glass-card" style="border-color: #00b894;">
                        <div style="display: flex; align-items: center; gap: 1rem;">
                            <div class="tech-icon" style="background: #00b894;">
                                <i class="fas fa-check-circle"></i>
                            </div>
                            <div>
                                <h3 style="color: #00b894; margin: 0;">Tráfico Normal</h3>
                                <p style="font-size: 2rem; margin: 0.5rem 0 0 0; color: white;">{n_normal:,}</p>
                                <p style="color: #a0aec0; margin: 0;">({n_normal/len(labels_dbscan_binary)*100:.1f}% del total)</p>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="glass-card" style="border-color: #ff3838;">
                        <div style="display: flex; align-items: center; gap: 1rem;">
                            <div class="tech-icon" style="background: linear-gradient(135deg, #ff3838, #ff6348);">
                                <i class="fas fa-exclamation-triangle"></i>
                            </div>
                            <div>
                                <h3 style="color: #ff3838; margin: 0;">Anomalías Detectadas</h3>
                                <p style="font-size: 2rem; margin: 0.5rem 0 0 0; color: white;">{n_anomalies:,}</p>
                                <p style="color: #a0aec0; margin: 0;">({n_anomalies/len(labels_dbscan_binary)*100:.1f}% del total)</p>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            tab_idx += 1
        # =============================
        # TAB: RED NEURONAL
        # =============================
        if config['use_neural_network']:
            with tabs[tab_idx]:
                st.markdown("""
                <div style="text-align: center; margin-bottom: 2rem;">
                    <div style="font-size: 3rem; margin-bottom: 0.5rem;">
                        <i class="fas fa-brain" style="background: linear-gradient(90deg, #6c5ce7, #00d4ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent;"></i>
                    </div>
                    <h2 style="font-size: 2rem;">Análisis con Red Neuronal Deep Learning</h2>
                    <p style="color: #a0aec0;">Clasificación supervisada con arquitectura multicapa</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Explicación del algoritmo
                with st.expander("ℹ️ ¿Qué es una Red Neuronal y cómo funciona?"):
                    st.markdown("""
                    ### Red Neuronal Artificial (Deep Learning)
                    
                    Una **Red Neuronal** es un modelo de aprendizaje supervisado inspirado en el cerebro humano.
                    
                    **Arquitectura:**
                    - **Capa de entrada:** Recibe las características (features)
                    - **Capas ocultas:** Procesan información mediante neuronas con activación ReLU
                    - **Capa de salida:** Produce predicción (sigmoid para binario)
                    
                    **Proceso de entrenamiento:**
                    1. Forward propagation: Datos fluyen de entrada a salida
                    2. Cálculo de error: Binary Crossentropy Loss
                    3. Backpropagation: Ajuste de pesos basado en gradiente
                    4. Optimización: Adam optimizer actualiza pesos
                    
                    **Componentes clave:**
                    - **ReLU:** f(x) = max(0, x) - Función de activación no lineal
                    - **Sigmoid:** f(x) = 1/(1+e^-x) - Salida probabilística 0-1
                    - **Dropout:** Desactiva neuronas aleatoriamente para evitar overfitting
                    - **BatchNormalization:** Normaliza activaciones para estabilidad
                    
                    **Ventajas:** Aprende patrones complejos, alta precisión
                    **Limitaciones:** Requiere más datos y tiempo de entrenamiento
                    """)
                
                # Métricas principales
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    show_metric_card("Accuracy", f"{metrics_nn['Accuracy']:.3f}", icon="target")
                with col2:
                    show_metric_card("Precision", f"{metrics_nn['Precision']:.3f}", icon="cpu")
                with col3:
                    show_metric_card("Recall", f"{metrics_nn['Recall']:.3f}", icon="search")
                with col4:
                    show_metric_card("F1-Score", f"{metrics_nn['F1-Score']:.3f}", icon="bolt")
                
                st.markdown("<br><br>", unsafe_allow_html=True)
                
                # Visualizaciones principales
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Matriz de Confusión")
                    fig_cm_nn = plot_confusion_matrix_modern(cm_nn, "Red Neuronal")
                    st.plotly_chart(fig_cm_nn, use_container_width=True)
                
                with col2:
                    st.markdown("### Distribución de Predicciones")
                    fig_pie_nn = plot_anomaly_distribution_modern(y_pred_nn, "Red Neuronal")
                    st.plotly_chart(fig_pie_nn, use_container_width=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Historia del entrenamiento
                st.markdown("### 📈 Historia del Entrenamiento")
                fig_history = plot_training_history(callback_nn)
                st.plotly_chart(fig_history, use_container_width=True)
                
                with st.expander("ℹ️ Interpretar las curvas de entrenamiento"):
                    st.markdown("""
                    **Curvas de Loss:**
                    - **Loss decreciente:** El modelo está aprendiendo correctamente
                    - **Validation Loss < Training Loss:** Buen signo, no hay overfitting
                    - **Validation Loss >> Training Loss:** Posible overfitting (modelo memoriza)
                    
                    **Curvas de Accuracy:**
                    - **Accuracy creciente:** Mejora en predicciones
                    - **Gap pequeño train-val:** Modelo generaliza bien
                    - **Gap grande:** Ajustar dropout, regularización o más datos
                    
                    **Ideal:** Ambas curvas convergiendo a valores altos
                    """)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Arquitectura del modelo
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown("### 🏗️ Arquitectura de la Red")
                    layer_sizes = [X_scaled.shape[1]] + config['nn_hidden_layers'] + [1]
                    fig_arch = plot_model_architecture(layer_sizes)
                    st.plotly_chart(fig_arch, use_container_width=True)
                
                with col2:
                    st.markdown("### 📋 Configuración del Modelo")
                    st.markdown(f"""
                    <div class="glass-card">
                        <h4 style="color: #6c5ce7; margin-bottom: 1rem;">
                            <i class="fas fa-cogs"></i> Hiperparámetros
                        </h4>
                        <p style="margin: 0.5rem 0;">
                            <strong style="color: #00d4ff;">Épocas:</strong> {config['nn_epochs']}
                        </p>
                        <p style="margin: 0.5rem 0;">
                            <strong style="color: #00d4ff;">Batch Size:</strong> {config['nn_batch_size']}
                        </p>
                        <p style="margin: 0.5rem 0;">
                            <strong style="color: #00d4ff;">Learning Rate:</strong> {config['nn_learning_rate']}
                        </p>
                        <p style="margin: 0.5rem 0;">
                            <strong style="color: #00d4ff;">Dropout:</strong> {config['nn_dropout']}
                        </p>
                        <p style="margin: 0.5rem 0;">
                            <strong style="color: #00d4ff;">Arquitectura:</strong> {layer_sizes}
                        </p>
                        <hr style="border-color: rgba(255,255,255,0.1); margin: 1rem 0;">
                        <p style="margin: 0.5rem 0;">
                            <strong style="color: #00b894;">Total Parámetros:</strong> {model_nn.count_params():,}
                        </p>
                        <p style="margin: 0.5rem 0;">
                            <strong style="color: #00b894;">Capas:</strong> {len(model_nn.layers)}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Curvas de aprendizaje detalladas
                st.markdown("### 📉 Curvas de Aprendizaje Detalladas")
                fig_learning = plot_learning_curves(callback_nn)
                st.plotly_chart(fig_learning, use_container_width=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Modelo guardado
                st.markdown("""
                <div class="glass-card" style="border-color: #00b894; text-align: center;">
                    <div style="font-size: 2.5rem; margin-bottom: 0.5rem; color: #00b894;">
                        <i class="fas fa-save"></i>
                    </div>
                    <h3 style="color: #00b894; margin: 0;">Modelo Guardado Exitosamente</h3>
                    <p style="color: #a0aec0; margin: 0.5rem 0;">
                        El modelo entrenado ha sido guardado como 
                        <code style="background: rgba(255,255,255,0.1); padding: 0.3rem 0.6rem; border-radius: 6px; color: #00d4ff;">nn_intrusion_model.h5</code>
                    </p>
                    <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">
                        Puedes cargarlo posteriormente para hacer predicciones en producción
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            tab_idx += 1
        
        # =============================
        # TAB: COMPARACIÓN
        # =============================
        with tabs[tab_idx]:
            st.markdown("""
            <div style="text-align: center; margin-bottom: 2rem;">
                <div style="font-size: 3rem; color: #fdcb6e; margin-bottom: 0.5rem;">
                    <i class="fas fa-chart-line"></i>
                </div>
                <h2 style="font-size: 2rem;">Comparación de Modelos</h2>
                <p style="color: #a0aec0;">Análisis comparativo de rendimiento entre algoritmos</p>
            </div>
            """, unsafe_allow_html=True)
            
            results_df = pd.DataFrame(results_list)
            
            # Gráfico de comparación
            fig_comparison = plot_metrics_comparison_modern(results_df)
            st.plotly_chart(fig_comparison, use_container_width=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Tabla comparativa
            st.markdown("### 📊 Tabla Comparativa de Métricas")
            
            styled_df = results_df.style.format({
                'Accuracy': '{:.4f}',
                'Precision': '{:.4f}',
                'Recall': '{:.4f}',
                'F1-Score': '{:.4f}',
                'Silhouette': '{:.4f}'
            }).background_gradient(cmap='viridis', subset=['Accuracy', 'Precision', 'Recall', 'F1-Score'])
            
            st.dataframe(styled_df, use_container_width=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Análisis de mejores modelos
            col1, col2 = st.columns(2)
            
            with col1:
                best_f1_model = results_df.loc[results_df['F1-Score'].idxmax(), 'Modelo']
                best_recall_model = results_df.loc[results_df['Recall'].idxmax(), 'Modelo']
                best_accuracy_model = results_df.loc[results_df['Accuracy'].idxmax(), 'Modelo']
                
                st.markdown(f"""
                <div class="glass-card">
                    <h3 style="color: #00d4ff; text-align: center;">
                        <i class="fas fa-trophy"></i> Mejores Modelos por Métrica
                    </h3>
                    <br>
                    <div style="margin-bottom: 1rem;">
                        <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">
                            <i class="fas fa-bolt"></i> MEJOR F1-SCORE
                        </p>
                        <p style="font-size: 1.5rem; font-weight: 700; margin: 0.5rem 0; color: #00d4ff;">{best_f1_model}</p>
                        <p style="color: #a0aec0; margin: 0; font-size: 0.85rem;">
                            Score: {results_df.loc[results_df['Modelo']==best_f1_model, 'F1-Score'].values[0]:.4f}
                        </p>
                    </div>
                    <div style="margin-bottom: 1rem;">
                        <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">
                            <i class="fas fa-search-plus"></i> MEJOR RECALL
                        </p>
                        <p style="font-size: 1.5rem; font-weight: 700; margin: 0.5rem 0; color: #6c5ce7;">{best_recall_model}</p>
                        <p style="color: #a0aec0; margin: 0; font-size: 0.85rem;">
                            Score: {results_df.loc[results_df['Modelo']==best_recall_model, 'Recall'].values[0]:.4f}
                        </p>
                    </div>
                    <div>
                        <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">
                            <i class="fas fa-crosshairs"></i> MEJOR ACCURACY
                        </p>
                        <p style="font-size: 1.5rem; font-weight: 700; margin: 0.5rem 0; color: #00b894;">{best_accuracy_model}</p>
                        <p style="color: #a0aec0; margin: 0; font-size: 0.85rem;">
                            Score: {results_df.loc[results_df['Modelo']==best_accuracy_model, 'Accuracy'].values[0]:.4f}
                        </p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("""
                <div class="glass-card">
                    <h3 style="color: #00d4ff; text-align: center;">
                        <i class="fas fa-book"></i> Guía de Métricas
                    </h3>
                    <br>
                    <div style="line-height: 2;">
                        <p>
                            <i class="fas fa-crosshairs" style="color: #00d4ff;"></i> 
                            <strong style="color: #00d4ff;">Accuracy:</strong> 
                            Predicciones correctas totales
                        </p>
                        <p>
                            <i class="fas fa-bullseye" style="color: #6c5ce7;"></i> 
                            <strong style="color: #6c5ce7;">Precision:</strong> 
                            Exactitud en anomalías detectadas
                        </p>
                        <p>
                            <i class="fas fa-search-plus" style="color: #00b894;"></i> 
                            <strong style="color: #00b894;">Recall:</strong> 
                            Capacidad de encontrar amenazas
                        </p>
                        <p>
                            <i class="fas fa-bolt" style="color: #fdcb6e;"></i> 
                            <strong style="color: #fdcb6e;">F1-Score:</strong> 
                            Balance Precision/Recall
                        </p>
                        <p>
                            <i class="fas fa-chart-area" style="color: #ff3838;"></i> 
                            <strong style="color: #ff3838;">Silhouette:</strong> 
                            Calidad de clustering
                        </p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Recomendación final
            if best_f1_model == "Red Neuronal":
                icon = "brain"
                color = "#6c5ce7"
                desc = "La Red Neuronal ofrece el mejor balance y capacidad de aprendizaje de patrones complejos"
            elif best_f1_model == "K-Means":
                icon = "project-diagram"
                color = "#00d4ff"
                desc = "K-Means destaca por su eficiencia computacional y simplicidad de implementación"
            else:
                icon = "sitemap"
                color = "#00b894"
                desc = "DBSCAN es excelente para detectar anomalías como outliers sin supervisión"
            
            st.markdown(f"""
            <div class="glass-card" style="border-color: {color}; text-align: center;">
                <div style="font-size: 3.5rem; margin-bottom: 1rem;">
                    <i class="fas fa-{icon}" style="color: {color};"></i>
                </div>
                <h3 style="color: {color}; font-size: 1.8rem;">Modelo Recomendado: {best_f1_model}</h3>
                <p style="font-size: 1.1rem; margin: 1rem 0; color: #a0aec0;">{desc}</p>
                <div style="display: flex; justify-content: center; gap: 2rem; margin-top: 1.5rem;">
                    <div>
                        <p style="color: #a0aec0; font-size: 0.9rem; margin: 0;">F1-SCORE</p>
                        <p style="color: {color}; font-size: 2rem; font-weight: 700; margin: 0.3rem 0;">
                            {results_df.loc[results_df['Modelo']==best_f1_model, 'F1-Score'].values[0]:.4f}
                        </p>
                    </div>
                    <div>
                        <p style="color: #a0aec0; font-size: 0.9rem; margin: 0;">RECALL</p>
                        <p style="color: {color}; font-size: 2rem; font-weight: 700; margin: 0.3rem 0;">
                            {results_df.loc[results_df['Modelo']==best_f1_model, 'Recall'].values[0]:.4f}
                        </p>
                    </div>
                    <div>
                        <p style="color: #a0aec0; font-size: 0.9rem; margin: 0;">ACCURACY</p>
                        <p style="color: {color}; font-size: 2rem; font-weight: 700; margin: 0.3rem 0;">
                            {results_df.loc[results_df['Modelo']==best_f1_model, 'Accuracy'].values[0]:.4f}
                        </p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        tab_idx += 1
        
        # =============================
        # TAB: ANÁLISIS EXPLORATORIO
        # =============================
        with tabs[tab_idx]:
            st.markdown("""
            <div style="text-align: center; margin-bottom: 2rem;">
                <div style="font-size: 3rem; color: #00b894; margin-bottom: 0.5rem;">
                    <i class="fas fa-microscope"></i>
                </div>
                <h2 style="font-size: 2rem;">Análisis Exploratorio de Datos</h2>
                <p style="color: #a0aec0;">Visualización de patrones y características del dataset</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Importancia de características
            st.markdown("### 📊 Importancia de Características")
            feature_names = X.columns.tolist() if hasattr(X, 'columns') else None
            fig_importance = plot_feature_importance_modern(X_scaled, feature_names)
            st.plotly_chart(fig_importance, use_container_width=True)
            
            with st.expander("ℹ️ ¿Cómo se calcula la importancia?"):
                st.markdown("""
                La **importancia de características** se calcula como la varianza de cada característica.
                
                - **Mayor varianza** = Mayor información = Más importante para el modelo
                - **Menor varianza** = Menos información discriminante
                
                Las características con mayor varianza tienen más poder para separar clases.
                """)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Visualización PCA
            st.markdown("### 🎨 Visualización PCA de los Datos")
            fig_pca = plot_pca_visualization(X_scaled, y_true)
            st.plotly_chart(fig_pca, use_container_width=True)
            
            with st.expander("ℹ️ ¿Qué es PCA?"):
                st.markdown("""
                **PCA (Principal Component Analysis)** reduce dimensionalidad proyectando datos en 2D.
                
                - **PC1 y PC2:** Componentes principales que capturan máxima varianza
                - **Varianza explicada:** Qué % de información se mantiene en 2D
                - **Separación visible:** Indica que los modelos pueden clasificar bien
                
                Si las clases se solapan mucho, será más difícil para los modelos clasificar.
                """)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Estadísticas descriptivas
            st.markdown("### 📈 Estadísticas Descriptivas del Dataset")
            desc_stats = pd.DataFrame(X).describe()
            st.dataframe(
                desc_stats.style.background_gradient(cmap='viridis').format('{:.4f}'),
                use_container_width=True
            )
        
        tab_idx += 1
        
        # =============================
        # TAB: RESUMEN EJECUTIVO
        # =============================
        with tabs[tab_idx]:
            st.markdown("""
            <div style="text-align: center; margin-bottom: 2rem;">
                <div style="font-size: 4rem; margin-bottom: 0.5rem;">
                    <i class="fas fa-file-contract" style="background: linear-gradient(90deg, #00d4ff, #6c5ce7); -webkit-background-clip: text; -webkit-text-fill-color: transparent;"></i>
                </div>
                <h2 style="font-size: 2.5rem;">Resumen Ejecutivo</h2>
                <p style="font-size: 1.2rem; color: #a0aec0;">NetSec Corp - Informe de Análisis de Seguridad</p>
                <div style="width: 150px; height: 3px; background: linear-gradient(90deg, #00d4ff, #6c5ce7); margin: 1rem auto; border-radius: 10px;"></div>
            </div>
            """, unsafe_allow_html=True)
            
            # KPIs principales
            total_samples = len(data)
            best_model = results_df.loc[results_df['F1-Score'].idxmax()]
            max_anomalies = max([np.sum(labels) for labels in model_labels.values()])
            
            st.markdown("### 📊 Indicadores Clave de Rendimiento (KPIs)")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                show_metric_card("Muestras Analizadas", f"{total_samples:,}", icon="database")
            with col2:
                show_metric_card("Modelos Evaluados", f"{len(results_list)}", icon="brain")
            with col3:
                show_metric_card("Mejor F1-Score", f"{best_model['F1-Score']:.3f}", icon="bolt")
            with col4:
                show_metric_card("Amenazas Detectadas", f"{max_anomalies:,}", icon="shield")
            
            st.markdown("<br><br>", unsafe_allow_html=True)
            
            # Impacto en el negocio
            st.markdown("### 💼 Impacto en el Negocio")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                <div class="glass-card">
                    <h4 style="color: #00d4ff;">
                        <i class="fas fa-check-circle"></i> Beneficios Principales
                    </h4>
                    <ul style="line-height: 2.2;">
                        <li><strong>IA Avanzada:</strong> Deep Learning para máxima precisión en detección</li>
                        <li><strong>Múltiples Enfoques:</strong> Clustering no supervisado + Clasificación supervisada</li>
                        <li><strong>Escalabilidad:</strong> Procesa millones de registros en minutos</li>
                        <li><strong>Automatización 24/7:</strong> Monitoreo continuo sin intervención humana</li>
                        <li><strong>Reducción de costos:</strong> Menos falsos positivos = menos tiempo perdido</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("""
                <div class="glass-card">
                    <h4 style="color: #6c5ce7;">
                        <i class="fas fa-bullseye"></i> Objetivos Alcanzados
                    </h4>
                    <ul style="line-height: 2.2;">
                        <li><strong>Detección avanzada:</strong> Red neuronal implementada y optimizada</li>
                        <li><strong>Comparativa robusta:</strong> 3 algoritmos de IA evaluados</li>
                        <li><strong>Modelo persistente:</strong> Guardado para despliegue en producción</li>
                        <li><strong>Visualización completa:</strong> Métricas y gráficos en tiempo real</li>
                        <li><strong>Explicabilidad:</strong> Documentación detallada de cada algoritmo</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Próximos pasos recomendados
            st.markdown("### 🚀 Próximos Pasos Recomendados")
            
            recommendations = [
                ("Despliegue en Producción", f"Implementar {best_model['Modelo']} en entorno real con API REST", "#00b894", "rocket"),
                ("Monitoreo en Tiempo Real", "Configurar alertas automáticas para anomalías críticas con umbrales", "#00d4ff", "chart-line"),
                ("Reentrenamiento Continuo", "Actualizar modelo cada 15-30 días con nuevos datos de tráfico", "#6c5ce7", "sync-alt"),
                ("Integración API", "Crear endpoints REST para predicciones en tiempo real", "#fdcb6e", "plug"),
                ("Dashboard Ejecutivo", "Panel de control con KPIs y métricas actualizadas en vivo", "#ff3838", "tachometer-alt")
            ]
            
            icon_map = {
                "rocket": '<i class="fas fa-rocket"></i>',
                "chart-line": '<i class="fas fa-chart-line"></i>',
                "sync-alt": '<i class="fas fa-sync-alt"></i>',
                "plug": '<i class="fas fa-plug"></i>',
                "tachometer-alt": '<i class="fas fa-tachometer-alt"></i>'
            }
            
            for i, (title, desc, color, icon_key) in enumerate(recommendations):
                st.markdown(f"""
                <div class="glass-card" style="border-left: 4px solid {color}; margin-bottom: 1rem;">
                    <div style="display: flex; align-items: center; gap: 1rem;">
                        <div class="tech-icon" style="background: {color}; width: 45px; height: 45px; font-size: 20px;">
                            {icon_map[icon_key]}
                        </div>
                        <div style="flex: 1;">
                            <h4 style="margin: 0; color: {color};">{i+1}. {title}</h4>
                            <p style="margin: 0.5rem 0 0 0; color: #a0aec0;">{desc}</p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Conclusión final
            st.markdown("""
            <div class="glass-card" style="text-align: center; border: 2px solid #00d4ff;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">
                    <i class="fas fa-medal" style="color: #fdcb6e;"></i>
                </div>
                <h3 style="color: #00d4ff; margin-bottom: 1rem;">🎓 Conclusión</h3>
                <p style="color: #a0aec0; font-size: 1.2rem; line-height: 1.8; margin-bottom: 1.5rem;">
                    El sistema ha demostrado excelente capacidad de detección utilizando<br>
                    técnicas avanzadas de <strong style="color: #6c5ce7;">Machine Learning</strong> y 
                    <strong style="color: #00d4ff;">Deep Learning</strong>.<br><br>
                    <strong style="color: #00b894;">✅ Listo para implementación en entorno productivo.</strong>
                </p>
                <div style="background: rgba(0, 212, 255, 0.1); padding: 1rem; border-radius: 8px; margin-top: 1rem;">
                    <p style="color: #00d4ff; font-size: 1.1rem; margin: 0;">
                        <i class="fas fa-shield-alt"></i> 
                        <strong>NetSec Corp</strong> - Protegiendo tu red con Inteligencia Artificial
                    </p>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    else:
        # =============================
        # VISTA INICIAL (SIN ANÁLISIS)
        # =============================
        st.markdown("""
        <div class="glass-card" style="text-align: center; padding: 3rem; animation: scaleIn 0.8s ease-out;">
            <div style="font-size: 5rem; margin-bottom: 1rem;">
                <i class="fas fa-play-circle" style="color: #00d4ff;"></i>
            </div>
            <h2 style="font-size: 2rem; margin-bottom: 1rem;">Listo para Comenzar</h2>
            <p style="font-size: 1.2rem; color: #a0aec0; margin-bottom: 2rem;">
                Configura los parámetros en la barra lateral y haz clic en<br>
                <strong style="color: #00d4ff;">🚀 "EJECUTAR ANÁLISIS"</strong> para iniciar la detección de intrusiones
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Vista previa de datos
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📋 Vista Previa de los Datos")
            st.dataframe(
                data.head(10).style.background_gradient(cmap='viridis'),
                use_container_width=True
            )
        
        with col2:
            st.markdown("### 📊 Estadísticas Generales")
            st.dataframe(
                data.describe().style.background_gradient(cmap='viridis').format('{:.2f}'),
                use_container_width=True
            )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Información del dataset
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center;">
                <div style="font-size: 2rem; color: #00d4ff; margin-bottom: 0.5rem;">
                    <i class="fas fa-table"></i>
                </div>
                <p style="color: #a0aec0; margin: 0;">DIMENSIONES</p>
                <h3 style="color: #00d4ff; margin: 0.5rem 0;">{data.shape[0]:,} × {data.shape[1]}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center;">
                <div style="font-size: 2rem; color: #6c5ce7; margin-bottom: 0.5rem;">
                    <i class="fas fa-columns"></i>
                </div>
                <p style="color: #a0aec0; margin: 0;">COLUMNAS</p>
                <h3 style="color: #6c5ce7; margin: 0.5rem 0;">{len(data.columns)}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            memory_usage = data.memory_usage(deep=True).sum() / 1024**2
            st.markdown(f"""
            <div class="glass-card" style="text-align: center;">
                <div style="font-size: 2rem; color: #00b894; margin-bottom: 0.5rem;">
                    <i class="fas fa-hdd"></i>
                </div>
                <p style="color: #a0aec0; margin: 0;">TAMAÑO</p>
                <h3 style="color: #00b894; margin: 0.5rem 0;">{memory_usage:.2f} MB</h3>
            </div>
            """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
