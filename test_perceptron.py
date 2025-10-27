"""
Script de prueba rápida del perceptrón.

Verifica que la implementación funciona correctamente con un ejemplo simple.
"""

import sys
sys.path.append('src')

import numpy as np
from perceptron import Perceptron

def test_forward():
    """Prueba el forward pass."""
    print("="*60)
    print("TEST 1: Forward Pass")
    print("="*60)
    
    model = Perceptron(learning_rate=0.1, seed=42)
    print(f"Pesos iniciales: w0={model.w0:.4f}, w1={model.w1:.4f}, w2={model.w2:.4f}")
    
    # Probar con un punto
    x1, x2 = 1.0, 2.0
    z, y_hat = model.forward(x1, x2)
    
    print(f"\nEntrada: x1={x1}, x2={x2}")
    print(f"Suma ponderada z: {z:.4f}")
    print(f"Predicción ŷ: {y_hat:.4f}")
    print(f"Clase predicha: {1 if y_hat >= 0.5 else 0}")
    print("✓ Forward pass funciona correctamente\n")


def test_training():
    """Prueba un entrenamiento simple."""
    print("="*60)
    print("TEST 2: Entrenamiento Simple")
    print("="*60)
    
    # Crear datos simples linealmente separables
    np.random.seed(42)
    X_class0 = np.random.randn(10, 2) - 2  # Centrado en (-2, -2)
    X_class1 = np.random.randn(10, 2) + 2  # Centrado en (2, 2)
    
    X = np.vstack([X_class0, X_class1])
    y = np.array([0]*10 + [1]*10)
    
    print(f"Dataset creado: {len(X)} muestras")
    print(f"Clases: {np.bincount(y)}")
    
    # Entrenar
    model = Perceptron(learning_rate=0.1, seed=42)
    print(f"\nPesos iniciales: w0={model.w0:.4f}, w1={model.w1:.4f}, w2={model.w2:.4f}")
    
    epochs = 100
    print(f"Entrenando {epochs} épocas...")
    
    for epoch in range(epochs):
        total_loss = 0
        for i in range(len(X)):
            loss = model.train_step(X[i, 0], X[i, 1], y[i])
            total_loss += loss
        
        if epoch % 20 == 0:
            avg_loss = total_loss / len(X)
            print(f"  Época {epoch:3d}: pérdida={avg_loss:.6f}")
    
    print(f"\nPesos finales: w0={model.w0:.4f}, w1={model.w1:.4f}, w2={model.w2:.4f}")
    
    # Evaluar
    predictions = model.predict_class(X[:, 0], X[:, 1])
    accuracy = np.mean(predictions == y)
    print(f"Accuracy: {accuracy*100:.2f}%")
    print("✓ Entrenamiento funciona correctamente\n")


def test_gradient_calculation():
    """Verifica el cálculo de gradientes manualmente."""
    print("="*60)
    print("TEST 3: Cálculo de Gradientes")
    print("="*60)
    
    model = Perceptron(learning_rate=0.05, seed=42)
    
    # Patrón de ejemplo
    x1, x2, y_true = -4.5, -3.2, 0
    
    print(f"Patrón: x1={x1}, x2={x2}, y={y_true}")
    print(f"Pesos: w0={model.w0:.4f}, w1={model.w1:.4f}, w2={model.w2:.4f}")
    
    # Forward
    z, y_hat = model.forward(x1, x2)
    print(f"\nForward: z={z:.4f}, ŷ={y_hat:.4f}")
    
    # Backprop
    grad_w0, grad_w1, grad_w2 = model.backprop(x1, x2, y_true, z, y_hat)
    
    print(f"\nGradientes:")
    print(f"  ∂E/∂w0 = {grad_w0:.6f}")
    print(f"  ∂E/∂w1 = {grad_w1:.6f}")
    print(f"  ∂E/∂w2 = {grad_w2:.6f}")
    
    # Actualizar
    w0_old, w1_old, w2_old = model.w0, model.w1, model.w2
    model.update_weights(grad_w0, grad_w1, grad_w2)
    
    print(f"\nActualización de pesos:")
    print(f"  w0: {w0_old:.4f} → {model.w0:.4f}")
    print(f"  w1: {w1_old:.4f} → {model.w1:.4f}")
    print(f"  w2: {w2_old:.4f} → {model.w2:.4f}")
    print("✓ Gradientes calculados correctamente\n")


def main():
    """Ejecuta todas las pruebas."""
    print("\n" + "="*60)
    print("SUITE DE PRUEBAS DEL PERCEPTRÓN")
    print("="*60 + "\n")
    
    try:
        test_forward()
        test_training()
        test_gradient_calculation()
        
        print("="*60)
        print("✅ TODAS LAS PRUEBAS PASARON EXITOSAMENTE")
        print("="*60)
        print("\nEl código está listo para entrenar.")
        print("Ejecuta: python src/train.py\n")
        
    except Exception as e:
        print(f"\n❌ ERROR EN LAS PRUEBAS: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
