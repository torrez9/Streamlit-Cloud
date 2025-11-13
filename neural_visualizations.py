
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


def plot_training_history(history_callback):
    """
    Gráfico de evolución del entrenamiento
    
    Args:
        history_callback: Callback con historia del entrenamiento
    
    Returns:
        Figure: Gráfico con Loss y Accuracy
    
    Explicación:
        - Loss decreciente = modelo aprendiendo correctamente
        - Gap entre train y val = posible overfitting
        - Accuracy creciente = mejora en predicciones
    """
    epochs = range(1, len(history_callback.epoch_losses) + 1)
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Evolución del Loss', 'Evolución del Accuracy'),
        horizontal_spacing=0.12
    )
    
    # Loss
    fig.add_trace(
        go.Scatter(
            x=list(epochs),
            y=history_callback.epoch_losses,
            mode='lines+markers',
            name='Training Loss',
            line=dict(color='#00d4ff', width=3),
            marker=dict(size=8)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=list(epochs),
            y=history_callback.val_losses,
            mode='lines+markers',
            name='Validation Loss',
            line=dict(color='#ff3838', width=3),
            marker=dict(size=8)
        ),
        row=1, col=1
    )
    
    # Accuracy
    fig.add_trace(
        go.Scatter(
            x=list(epochs),
            y=history_callback.epoch_accuracies,
            mode='lines+markers',
            name='Training Accuracy',
            line=dict(color='#00b894', width=3),
            marker=dict(size=8)
        ),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Scatter(
            x=list(epochs),
            y=history_callback.val_accuracies,
            mode='lines+markers',
            name='Validation Accuracy',
            line=dict(color='#6c5ce7', width=3),
            marker=dict(size=8)
        ),
        row=1, col=2
    )
    
    fig.update_xaxes(title_text="Época", row=1, col=1, showgrid=True,
                     gridcolor='rgba(255,255,255,0.1)', color='white')
    fig.update_xaxes(title_text="Época", row=1, col=2, showgrid=True,
                     gridcolor='rgba(255,255,255,0.1)', color='white')
    fig.update_yaxes(title_text="Loss", row=1, col=1, showgrid=True,
                     gridcolor='rgba(255,255,255,0.1)', color='white')
    fig.update_yaxes(title_text="Accuracy", row=1, col=2, showgrid=True,
                     gridcolor='rgba(255,255,255,0.1)', color='white')
    
    fig.update_layout(
        title="Historia del Entrenamiento - Red Neuronal",
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        title_font=dict(size=18, color='#00d4ff'),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.3,
            xanchor="center",
            x=0.5
        )
    )
    
    return fig


def plot_model_architecture(layer_sizes):
    """
    Visualización de arquitectura de red neuronal
    
    Args:
        layer_sizes: Lista con número de neuronas por capa
    
    Returns:
        Figure: Diagrama de la arquitectura
    
    Explicación:
        Muestra visualmente la estructura de la red:
        - Capa entrada (azul)
        - Capas ocultas (morado)
        - Capa salida (rojo)
        Las conexiones representan los pesos entre neuronas.
    """
    fig = go.Figure()
    
    max_neurons = max(layer_sizes)
    num_layers = len(layer_sizes)
    
    x_positions = np.linspace(0, 10, num_layers)
    
    for i, (x, neurons) in enumerate(zip(x_positions, layer_sizes)):
        y_positions = np.linspace(0, max_neurons, neurons)
        
        if i == 0:
            color = '#00d4ff'
            layer_name = f'Input<br>({neurons})'
        elif i == num_layers - 1:
            color = '#ff3838'
            layer_name = f'Output<br>({neurons})'
        else:
            color = '#6c5ce7'
            layer_name = f'Hidden {i}<br>({neurons})'
        
        fig.add_trace(go.Scatter(
            x=[x] * len(y_positions),
            y=y_positions,
            mode='markers',
            marker=dict(size=20, color=color, line=dict(color='white', width=2)),
            name=layer_name,
            hovertemplate=f'<b>{layer_name}</b><extra></extra>'
        ))
        
        if i < num_layers - 1:
            next_y = np.linspace(0, max_neurons, layer_sizes[i + 1])
            for y1 in y_positions:
                for y2 in next_y:
                    fig.add_trace(go.Scatter(
                        x=[x, x_positions[i + 1]],
                        y=[y1, y2],
                        mode='lines',
                        line=dict(color='rgba(255,255,255,0.1)', width=0.5),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
    
    fig.update_layout(
        title="Arquitectura de la Red Neuronal",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        height=500,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        title_font=dict(size=18, color='#00d4ff'),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
    )
    
    return fig


def plot_learning_curves(history_callback):
    """
    Curvas de aprendizaje con áreas sombreadas
    
    Args:
        history_callback: Callback con historia
    
    Returns:
        Figure: Curvas de loss con relleno
    """
    epochs = range(1, len(history_callback.epoch_losses) + 1)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=list(epochs),
        y=history_callback.epoch_losses,
        mode='lines',
        name='Training Loss',
        line=dict(color='#00d4ff', width=3),
        fill='tonexty',
        fillcolor='rgba(0, 212, 255, 0.1)'
    ))
    
    fig.add_trace(go.Scatter(
        x=list(epochs),
        y=history_callback.val_losses,
        mode='lines',
        name='Validation Loss',
        line=dict(color='#ff3838', width=3),
        fill='tonexty',
        fillcolor='rgba(255, 56, 56, 0.1)'
    ))
    
    fig.update_layout(
        title="Curvas de Aprendizaje (Loss)",
        xaxis_title="Época",
        yaxis_title="Loss",
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        title_font=dict(size=18, color='#00d4ff'),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)', color='white'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)', color='white')
    )
    
    return fig
