"""
Módulo para generar visualizaciones del entrenamiento y resultados.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_loss_curve(losses, path='outputs/loss_curve.png'):
    """
    Grafica la curva de pérdida por época.
    
    Args:
        losses: Lista con pérdidas promedio por época
        path: Ruta donde guardar la gráfica
    """
    plt.figure(figsize=(10, 6))
    plt.plot(losses, linewidth=2, color='#2E86AB')
    plt.xlabel('Época', fontsize=12)
    plt.ylabel('Pérdida Promedio (MSE)', fontsize=12)
    plt.title('Evolución de la Función de Pérdida durante el Entrenamiento', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Curva de pérdida guardada en: {path}")


def plot_decision_boundary(model, X, y, path='outputs/decision_boundary.png'):
    """
    Grafica la frontera de decisión del perceptrón en 2D.
    
    Muestra los datos de entrenamiento y la línea de decisión.
    
    Args:
        model: Modelo de perceptrón entrenado
        X: Datos de entrada (n_samples, 2)
        y: Etiquetas (n_samples,)
        path: Ruta donde guardar la gráfica
    """
    plt.figure(figsize=(10, 8))
    
    # Separar datos por clase
    X_class0 = X[y == 0]
    X_class1 = X[y == 1]
    
    # Graficar puntos de cada clase
    plt.scatter(X_class0[:, 0], X_class0[:, 1], 
                c='#E63946', s=100, alpha=0.7, edgecolors='black', 
                linewidths=1.5, label='Clase 0', marker='o')
    plt.scatter(X_class1[:, 0], X_class1[:, 1], 
                c='#06FFA5', s=100, alpha=0.7, edgecolors='black', 
                linewidths=1.5, label='Clase 1', marker='s')
    
    # Crear una malla para visualizar la frontera de decisión
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    
    # Predecir en cada punto de la malla
    Z = model.predict(xx.ravel(), yy.ravel())
    Z = Z.reshape(xx.shape)
    
    # Graficar la frontera de decisión como un contorno
    contour = plt.contourf(xx, yy, Z, levels=20, cmap='RdYlGn', alpha=0.4)
    plt.colorbar(contour, label='Probabilidad de Clase 1')
    
    # Línea de decisión (donde la predicción = 0.5)
    plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2.5, linestyles='--')
    
    plt.xlabel('Coordenada X', fontsize=12)
    plt.ylabel('Coordenada Y', fontsize=12)
    plt.title('Frontera de Decisión del Perceptrón', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Frontera de decisión guardada en: {path}")


def plot_sabana(model, x_min=-6, x_max=6, y_min=-6, y_max=6, 
                path='outputs/sabana_surface.png'):
    """
    Grafica la "sábana" o campo escalar de la salida de la neurona en 3D.
    
    Evalúa la red en una malla 2D y muestra la superficie de la función
    aprendida por el perceptrón.
    
    Args:
        model: Modelo de perceptrón entrenado
        x_min: Límite inferior del eje X
        x_max: Límite superior del eje X
        y_min: Límite inferior del eje Y
        y_max: Límite superior del eje Y
        path: Ruta donde guardar la gráfica
    """
    # Crear una malla de puntos en el espacio de entrada
    resolution = 100
    x_vals = np.linspace(x_min, x_max, resolution)
    y_vals = np.linspace(y_min, y_max, resolution)
    X_grid, Y_grid = np.meshgrid(x_vals, y_vals)
    
    # Evaluar el modelo en cada punto de la malla
    Z_grid = model.predict(X_grid.ravel(), Y_grid.ravel())
    Z_grid = Z_grid.reshape(X_grid.shape)
    
    # Crear figura 3D
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    # Graficar la superficie
    surf = ax.plot_surface(X_grid, Y_grid, Z_grid, 
                           cmap='viridis', 
                           alpha=0.8,
                           edgecolor='none',
                           antialiased=True)
    
    # Añadir barra de color
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Salida y_hat')
    
    # Etiquetas y título
    ax.set_xlabel('Coordenada X', fontsize=11, labelpad=10)
    ax.set_ylabel('Coordenada Y', fontsize=11, labelpad=10)
    ax.set_zlabel('Predicción ŷ', fontsize=11, labelpad=10)
    ax.set_title('Superficie de Salida del Perceptrón (Sábana)', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Ajustar vista
    ax.view_init(elev=25, azim=45)
    
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Sábana 3D guardada en: {path}")


def plot_all_diagnostics(model, X, y, losses, output_dir='outputs'):
    """
    Genera todas las gráficas de diagnóstico en un solo llamado.
    
    Args:
        model: Modelo entrenado
        X: Datos de entrada
        y: Etiquetas
        losses: Lista de pérdidas por época
        output_dir: Directorio de salida
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Generar cada gráfica
    plot_loss_curve(losses, f'{output_dir}/loss_curve.png')
    plot_decision_boundary(model, X, y, f'{output_dir}/decision_boundary.png')
    plot_sabana(model, path=f'{output_dir}/sabana_surface.png')
