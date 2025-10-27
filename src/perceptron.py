"""
Implementación de un perceptrón de una capa (2 entradas -> 1 salida)
con backpropagation usando únicamente NumPy.
"""

import numpy as np


class Perceptron:
    """
    Perceptrón simple con 2 neuronas de entrada y 1 de salida.
    
    Arquitectura: 2 -> 1
    - Activación: Sigmoide
    - Función de pérdida: Error Cuadrático Medio (MSE)
    """
    
    def __init__(self, learning_rate=0.05, seed=42):
        """
        Inicializa el perceptrón con pesos aleatorios pequeños.
        
        Args:
            learning_rate: Tasa de aprendizaje η (eta)
            seed: Semilla para reproducibilidad
        """
        np.random.seed(seed)
        self.lr = learning_rate
        
        # Inicializar pesos aleatorios pequeños en el rango [-0.5, 0.5]
        # w0: bias, w1: peso para x1, w2: peso para x2
        self.w0 = np.random.uniform(-0.5, 0.5)
        self.w1 = np.random.uniform(-0.5, 0.5)
        self.w2 = np.random.uniform(-0.5, 0.5)
        
        # Historial de pesos para análisis
        self.history = {
            'w0': [self.w0],
            'w1': [self.w1],
            'w2': [self.w2]
        }
    
    @staticmethod
    def sigmoid(z):
        """
        Función de activación sigmoide: σ(z) = 1 / (1 + e^(-z))
        
        Args:
            z: Entrada (puede ser escalar o array)
        
        Returns:
            Salida de la función sigmoide
        """
        # Clip para evitar overflow en exp
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))
    
    @staticmethod
    def sigmoid_derivative(z):
        """
        Derivada de la función sigmoide: σ'(z) = σ(z) * (1 - σ(z))
        
        Args:
            z: Entrada pre-activación
        
        Returns:
            Derivada de la sigmoide
        """
        sig = Perceptron.sigmoid(z)
        return sig * (1.0 - sig)
    
    def forward(self, x1, x2):
        """
        Propagación hacia adelante (forward pass).
        
        Calcula:
            z = w0 + w1*x1 + w2*x2
            y_hat = σ(z)
        
        Args:
            x1: Primera coordenada de entrada
            x2: Segunda coordenada de entrada
        
        Returns:
            tuple: (z, y_hat) donde z es la suma ponderada y y_hat la predicción
        """
        # Suma ponderada (combinación lineal)
        z = self.w0 + self.w1 * x1 + self.w2 * x2
        
        # Aplicar función de activación sigmoide
        y_hat = self.sigmoid(z)
        
        return z, y_hat
    
    def compute_loss(self, y_true, y_pred):
        """
        Calcula la función de pérdida MSE para un patrón.
        
        E = 0.5 * (y_true - y_pred)^2
        
        Args:
            y_true: Etiqueta real (0 o 1)
            y_pred: Predicción del modelo
        
        Returns:
            Error cuadrático para este patrón
        """
        return 0.5 * (y_true - y_pred) ** 2
    
    def backprop(self, x1, x2, y_true, z, y_hat):
        """
        Retropropagación (backpropagation) para calcular gradientes.
        
        Derivación:
            E = 0.5*(y - ŷ)²
            
            ∂E/∂ŷ = (ŷ - y)
            ∂ŷ/∂z = σ(z) * (1 - σ(z)) = σ'(z)
            ∂E/∂z = ∂E/∂ŷ * ∂ŷ/∂z = (ŷ - y) * σ'(z)
            
            Gradientes:
            ∂E/∂w0 = ∂E/∂z * ∂z/∂w0 = ∂E/∂z * 1
            ∂E/∂w1 = ∂E/∂z * ∂z/∂w1 = ∂E/∂z * x1
            ∂E/∂w2 = ∂E/∂z * ∂z/∂w2 = ∂E/∂z * x2
        
        Args:
            x1: Primera coordenada
            x2: Segunda coordenada
            y_true: Etiqueta real
            z: Suma ponderada (pre-activación)
            y_hat: Predicción (post-activación)
        
        Returns:
            tuple: (grad_w0, grad_w1, grad_w2) - Gradientes de la pérdida
        """
        # Calcular ∂E/∂z = (ŷ - y) * σ'(z)
        dE_dyhat = y_hat - y_true  # ∂E/∂ŷ
        dyhat_dz = self.sigmoid_derivative(z)  # σ'(z)
        dE_dz = dE_dyhat * dyhat_dz
        
        # Calcular gradientes para cada peso
        grad_w0 = dE_dz * 1.0   # ∂E/∂w0 = ∂E/∂z * 1
        grad_w1 = dE_dz * x1     # ∂E/∂w1 = ∂E/∂z * x1
        grad_w2 = dE_dz * x2     # ∂E/∂w2 = ∂E/∂z * x2
        
        return grad_w0, grad_w1, grad_w2
    
    def update_weights(self, grad_w0, grad_w1, grad_w2):
        """
        Actualiza los pesos usando descenso por gradiente.
        
        Regla de actualización:
            w_nuevo = w_viejo - η * ∂E/∂w
        
        Args:
            grad_w0: Gradiente respecto a w0 (bias)
            grad_w1: Gradiente respecto a w1
            grad_w2: Gradiente respecto a w2
        """
        # Aplicar descenso por gradiente
        self.w0 = self.w0 - self.lr * grad_w0
        self.w1 = self.w1 - self.lr * grad_w1
        self.w2 = self.w2 - self.lr * grad_w2
        
        # Guardar en historial
        self.history['w0'].append(self.w0)
        self.history['w1'].append(self.w1)
        self.history['w2'].append(self.w2)
    
    def train_step(self, x1, x2, y_true):
        """
        Realiza un paso completo de entrenamiento (forward + backprop + actualización).
        
        Args:
            x1: Primera coordenada
            x2: Segunda coordenada
            y_true: Etiqueta verdadera
        
        Returns:
            float: Pérdida para este patrón
        """
        # 1. Forward pass
        z, y_hat = self.forward(x1, x2)
        
        # 2. Calcular pérdida
        loss = self.compute_loss(y_true, y_hat)
        
        # 3. Backpropagation
        grad_w0, grad_w1, grad_w2 = self.backprop(x1, x2, y_true, z, y_hat)
        
        # 4. Actualizar pesos
        self.update_weights(grad_w0, grad_w1, grad_w2)
        
        return loss
    
    def predict(self, x1, x2):
        """
        Realiza una predicción sin entrenar.
        
        Args:
            x1: Primera coordenada (puede ser array)
            x2: Segunda coordenada (puede ser array)
        
        Returns:
            Predicción(es) en el rango [0, 1]
        """
        _, y_hat = self.forward(x1, x2)
        return y_hat
    
    def predict_class(self, x1, x2, threshold=0.5):
        """
        Predice la clase (0 o 1) según un umbral.
        
        Args:
            x1: Primera coordenada
            x2: Segunda coordenada
            threshold: Umbral para clasificación (por defecto 0.5)
        
        Returns:
            Clase predicha (0 o 1)
        """
        y_hat = self.predict(x1, x2)
        return (y_hat >= threshold).astype(int)
    
    def get_weights(self):
        """
        Retorna los pesos actuales del modelo.
        
        Returns:
            dict: Diccionario con w0, w1, w2
        """
        return {
            'w0': float(self.w0),
            'w1': float(self.w1),
            'w2': float(self.w2)
        }
