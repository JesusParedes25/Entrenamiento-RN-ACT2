"""
Script principal de entrenamiento del perceptrón.

Carga datos, entrena el modelo y genera visualizaciones y reporte.
"""

import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Importar módulos propios
from perceptron import Perceptron
from plots import plot_all_diagnostics


def load_data(csv_path):
    """
    Carga y prepara los datos del CSV.
    
    Args:
        csv_path: Ruta al archivo CSV
    
    Returns:
        tuple: (X, y) donde X es (n, 2) y y es (n,)
    """
    print(f"\n{'='*60}")
    print(f"CARGANDO DATOS")
    print(f"{'='*60}")
    
    # Leer CSV
    df = pd.read_csv(csv_path)
    print(f"✓ Archivo cargado: {csv_path}")
    print(f"  - Forma del dataset: {df.shape}")
    print(f"  - Columnas: {list(df.columns)}")
    
    # Validar columnas requeridas
    if 'Coordenada_X' not in df.columns or 'Coordenada_Y' not in df.columns:
        raise ValueError("El CSV debe contener las columnas 'Coordenada_X' y 'Coordenada_Y'")
    
    # Extraer características
    X = df[['Coordenada_X', 'Coordenada_Y']].values
    
    # Extraer etiquetas
    if 'Equipo' in df.columns:
        y = df['Equipo'].values.astype(int)  # Convertir a enteros
        print(f"  - Usando columna 'Equipo' como etiqueta")
    else:
        # Si no existe la columna Equipo, inferir por hiperplano simple
        print(f"  - ADVERTENCIA: No se encontró columna 'Equipo'")
        print(f"  - Infiriendo clases: y = 1 si Coordenada_Y > Coordenada_X, else 0")
        y = (df['Coordenada_Y'] > df['Coordenada_X']).astype(int).values
    
    # Validar valores
    unique_classes = np.unique(y)
    print(f"  - Clases encontradas: {unique_classes}")
    print(f"  - Distribución: Clase 0={np.sum(y==0)}, Clase 1={np.sum(y==1)}")
    
    # Mostrar estadísticas
    print(f"\nEstadísticas de las coordenadas:")
    print(f"  Coordenada_X: min={X[:, 0].min():.2f}, max={X[:, 0].max():.2f}, mean={X[:, 0].mean():.2f}")
    print(f"  Coordenada_Y: min={X[:, 1].min():.2f}, max={X[:, 1].max():.2f}, mean={X[:, 1].mean():.2f}")
    
    return X, y


def train_perceptron(X, y, epochs=1000, lr=0.05, seed=42, verbose=True):
    """
    Entrena el perceptrón con los datos proporcionados.
    
    Args:
        X: Datos de entrada (n_samples, 2)
        y: Etiquetas (n_samples,)
        epochs: Número de épocas de entrenamiento
        lr: Tasa de aprendizaje
        seed: Semilla para reproducibilidad
        verbose: Si True, imprime progreso
    
    Returns:
        tuple: (modelo, lista_de_pérdidas)
    """
    print(f"\n{'='*60}")
    print(f"ENTRENAMIENTO DEL PERCEPTRÓN")
    print(f"{'='*60}")
    
    # Crear modelo
    model = Perceptron(learning_rate=lr, seed=seed)
    print(f"✓ Modelo inicializado")
    print(f"  - Pesos iniciales: w0={model.w0:.4f}, w1={model.w1:.4f}, w2={model.w2:.4f}")
    print(f"  - Tasa de aprendizaje: η = {lr}")
    print(f"  - Épocas: {epochs}")
    print(f"  - Modo: Entrenamiento online (patrón por patrón)")
    
    # Almacenar pérdidas por época
    epoch_losses = []
    
    # Número de muestras
    n_samples = len(X)
    
    # Entrenamiento
    print(f"\nIniciando entrenamiento...\n")
    
    for epoch in range(epochs):
        # Pérdida acumulada en esta época
        total_loss = 0.0
        
        # Entrenar con cada patrón (entrenamiento online/estocástico)
        for i in range(n_samples):
            x1, x2 = X[i]
            y_true = y[i]
            
            # Paso de entrenamiento
            loss = model.train_step(x1, x2, y_true)
            total_loss += loss
        
        # Pérdida promedio de la época
        avg_loss = total_loss / n_samples
        epoch_losses.append(avg_loss)
        
        # Imprimir progreso
        if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
            print(f"Época {epoch:4d}/{epochs} | Pérdida: {avg_loss:.6f} | "
                  f"w0={model.w0:.4f}, w1={model.w1:.4f}, w2={model.w2:.4f}")
    
    print(f"\n✓ Entrenamiento completado")
    print(f"  - Pérdida final: {epoch_losses[-1]:.6f}")
    print(f"  - Pesos finales: w0={model.w0:.4f}, w1={model.w1:.4f}, w2={model.w2:.4f}")
    
    return model, epoch_losses


def evaluate_model(model, X, y):
    """
    Evalúa el modelo en el conjunto de datos.
    
    Args:
        model: Modelo entrenado
        X: Datos de entrada
        y: Etiquetas verdaderas
    """
    print(f"\n{'='*60}")
    print(f"EVALUACIÓN DEL MODELO")
    print(f"{'='*60}")
    
    # Hacer predicciones
    y_pred = model.predict_class(X[:, 0], X[:, 1])
    
    # Calcular accuracy
    accuracy = np.mean(y_pred == y)
    print(f"✓ Accuracy: {accuracy*100:.2f}%")
    
    # Matriz de confusión manual
    tp = np.sum((y_pred == 1) & (y == 1))
    tn = np.sum((y_pred == 0) & (y == 0))
    fp = np.sum((y_pred == 1) & (y == 0))
    fn = np.sum((y_pred == 0) & (y == 1))
    
    print(f"\nMatriz de Confusión:")
    print(f"  True Positives:  {tp}")
    print(f"  True Negatives:  {tn}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")


def save_weights(model, path='outputs/pesos_finales.json'):
    """
    Guarda los pesos finales del modelo en formato JSON.
    
    Args:
        model: Modelo entrenado
        path: Ruta del archivo de salida
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    weights = model.get_weights()
    with open(path, 'w') as f:
        json.dump(weights, f, indent=4)
    
    print(f"\n✓ Pesos guardados en: {path}")


def generate_9_equations_data(X, y, model_initial):
    """
    Genera datos para las 9 ecuaciones de ajuste (3 patrones × 3 pesos).
    
    Args:
        X: Datos de entrada
        y: Etiquetas
        model_initial: Modelo con pesos iniciales
    
    Returns:
        dict: Información para generar las ecuaciones
    """
    # Seleccionar 3 patrones representativos (uno de clase 0, uno de clase 1, y uno más)
    idx_class0 = np.where(y == 0)[0]
    idx_class1 = np.where(y == 1)[0]
    
    # Tomar los primeros de cada clase y uno más
    if len(idx_class0) > 0 and len(idx_class1) > 1:
        selected_indices = [idx_class0[0], idx_class1[0], idx_class1[1]]
    else:
        selected_indices = [0, 1, 2]  # Fallback
    
    equations_data = []
    
    for idx in selected_indices:
        x1, x2 = X[idx]
        y_true = y[idx]
        
        # Forward pass
        z, y_hat = model_initial.forward(x1, x2)
        
        # Calcular derivadas
        sig_prime = model_initial.sigmoid_derivative(z)
        dE_dz = (y_hat - y_true) * sig_prime
        
        equations_data.append({
            'index': int(idx),
            'x1': float(x1),
            'x2': float(x2),
            'y_true': int(y_true),
            'z': float(z),
            'y_hat': float(y_hat),
            'sigmoid_prime': float(sig_prime),
            'dE_dz': float(dE_dz),
            'grad_w0': float(dE_dz * 1.0),
            'grad_w1': float(dE_dz * x1),
            'grad_w2': float(dE_dz * x2)
        })
    
    return equations_data


def main():
    """
    Función principal del script de entrenamiento.
    """
    # Argumentos de línea de comandos
    parser = argparse.ArgumentParser(description='Entrenamiento de perceptrón 2→1')
    parser.add_argument('--csv_path', type=str, default='Datos_XorLin2.csv',
                        help='Ruta al archivo CSV con los datos')
    parser.add_argument('--epochs', type=int, default=1000,
                        help='Número de épocas de entrenamiento')
    parser.add_argument('--lr', type=float, default=0.05,
                        help='Tasa de aprendizaje')
    parser.add_argument('--seed', type=int, default=42,
                        help='Semilla para reproducibilidad')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Directorio para guardar resultados')
    
    args = parser.parse_args()
    
    # Banner
    print("\n" + "="*60)
    print(" ENTRENAMIENTO DE RED NEURONAL 2→1 CON BACKPROPAGATION")
    print("="*60)
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Cargar datos
    X, y = load_data(args.csv_path)
    
    # 2. Crear modelo inicial para obtener las 9 ecuaciones
    model_initial = Perceptron(learning_rate=args.lr, seed=args.seed)
    equations_data = generate_9_equations_data(X, y, model_initial)
    
    # Guardar datos de ecuaciones
    equations_path = os.path.join(args.output_dir, 'ecuaciones_datos.json')
    with open(equations_path, 'w') as f:
        json.dump({
            'pesos_iniciales': model_initial.get_weights(),
            'patrones': equations_data,
            'learning_rate': args.lr
        }, f, indent=4)
    print(f"\n✓ Datos de las 9 ecuaciones guardados en: {equations_path}")
    
    # 3. Entrenar modelo
    model, losses = train_perceptron(X, y, epochs=args.epochs, lr=args.lr, seed=args.seed)
    
    # 4. Evaluar modelo
    evaluate_model(model, X, y)
    
    # 5. Guardar pesos finales
    save_weights(model, os.path.join(args.output_dir, 'pesos_finales.json'))
    
    # 6. Generar gráficas
    print(f"\n{'='*60}")
    print(f"GENERANDO VISUALIZACIONES")
    print(f"{'='*60}\n")
    plot_all_diagnostics(model, X, y, losses, args.output_dir)
    
    # 7. Mensaje final
    print(f"\n{'='*60}")
    print(f"✓ PROCESO COMPLETADO EXITOSAMENTE")
    print(f"{'='*60}")
    print(f"\nResultados guardados en: {args.output_dir}/")
    print(f"  - loss_curve.png")
    print(f"  - decision_boundary.png")
    print(f"  - sabana_surface.png")
    print(f"  - pesos_finales.json")
    print(f"  - ecuaciones_datos.json")
    print(f"\nPara ver el reporte completo, consulta: REPORTE_ACTIVIDAD.md\n")


if __name__ == "__main__":
    main()
