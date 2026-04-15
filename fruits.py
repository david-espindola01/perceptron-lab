import numpy as np

# ── Datos ──────────────────────────────────────────────────────────────────────
# Cada fila: [peso_g, azucar_brix]
# Etiqueta:   1 = dulce,  -1 = acida

X = np.array([
    [320, 18],   # Mango maduro
    [ 15, 14],   # Fresa dulce
    [  8, 16],   # Uva roja
    [900, 13],   # Pina madura
    [ 80,  3],   # Limon
    [ 90,  5],   # Maracuya
    [ 70,  6],   # Kiwi verde
    [ 50,  4],   # Tamarindo
], dtype=float)

y = np.array([1, 1, 1, 1, -1, -1, -1, -1])

nombres = [
    "Mango maduro", "Fresa", "Uva roja", "Pina madura",
    "Limon", "Maracuya", "Kiwi verde", "Tamarindo"
]

# ── Normalizar entradas al rango [0, 1] ────────────────────────────────────────
X_norm = X / X.max(axis=0)


# ── Perceptron ─────────────────────────────────────────────────────────────────
class Perceptron:
    def __init__(self, lr=0.3, max_epochs=100):
        self.lr = lr
        self.max_epochs = max_epochs
        self.w = None
        self.b = None

    def predict_one(self, x):
        z = np.dot(self.w, x) + self.b
        return 1 if z >= 0 else -1

    def train(self, X, y):
        n_features = X.shape[1]
        self.w = np.zeros(n_features)   # pesos iniciales en 0
        self.b = 0.0                    # bias inicial en 0

        print("=" * 55)
        print("ENTRENAMIENTO DEL PERCEPTRON")
        print("=" * 55)

        for epoch in range(1, self.max_epochs + 1):
            errors = 0

            for xi, yi in zip(X, y):
                pred = self.predict_one(xi)

                if pred != yi:
                    # Regla de actualizacion:
                    # w = w + lr * (real - pred) * x
                    # b = b + lr * (real - pred)
                    delta = self.lr * (yi - pred)
                    self.w += delta * xi
                    self.b += delta
                    errors += 1

            print(f"Epoca {epoch:3d} | Errores: {errors} | "
                  f"w1={self.w[0]:.4f}  w2={self.w[1]:.4f}  b={self.b:.4f}")

            if errors == 0:
                print(f"\nConvergio en {epoch} epocas.")
                break
        else:
            print("\nNo convergio en el maximo de epocas.")

        print("=" * 55)

    def evaluate(self, X, y, nombres):
        print("\nRESULTADOS FINALES")
        print("-" * 55)
        correctas = 0
        for xi, yi, nombre in zip(X, y, nombres):
            pred = self.predict_one(xi)
            etiq_real = "Dulce " if yi   ==  1 else "Acida "
            etiq_pred = "Dulce " if pred ==  1 else "Acida "
            ok = "OK" if pred == yi else "ERROR"
            print(f"  {nombre:<16} | Real: {etiq_real} | Pred: {etiq_pred} | {ok}")
            if pred == yi:
                correctas += 1
        precision = correctas / len(y) * 100
        print("-" * 55)
        print(f"Precision: {correctas}/{len(y)} = {precision:.1f}%")
        print("=" * 55)


# ── Ejecutar ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    modelo = Perceptron(lr=0.3, max_epochs=100)
    modelo.train(X_norm, y)
    modelo.evaluate(X_norm, y, nombres)

    # Predecir una fruta nueva
    print("\nPREDICCION: naranja (200g, 10 Brix)")

    naranja = np.array([200, 10], dtype=float) / X.max(axis=0)
    pred = modelo.predict_one(naranja)
    print(f"  Resultado: {'Dulce' if pred == 1 else 'Acida'}")