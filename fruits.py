import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

X_raw = np.array([
    [320, 18],
    [15, 14],
    [8, 16],
    [900, 13],
    [80, 3],
    [90, 5],
    [70, 6],
    [50, 4],
    [200, 10],
    [150, 9],
    [180, 15],
    [25, 13],
    [300, 8],
    [60, 11],
    [500, 12],
    [120, 7],
    [400, 4],
    [90, 2],
], dtype=float)

y = np.array([1, 1, 1, 1, -1, -1, -1, -1,
              1, 1, 1, 1, -1, -1, -1, -1, -1, -1])

nombres = [
    "Mango", "Fresa", "Uva", "Piña", "Limón", "Maracuyá", "Kiwi", "Tamarindo",
    "Naranja", "Mandarina", "Durazno", "Cereza",
    "Pomelo", "Ciruela", "Pera", "Guayaba", "Guanabana", "Lima",
]

dulce_patch = mpatches.Patch(color='#3B6D11', label='Dulce')
acida_patch = mpatches.Patch(color='#A32D2D', label='Ácida')

rng = np.random.default_rng(42)

def stratified_split(X, y, nombres, test_size=0.25):
    clases = np.unique(y)
    idx_train, idx_test = [], []
    for c in clases:
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        n_test_c = max(1, round(len(idx_c) * test_size))
        idx_test.extend(idx_c[:n_test_c])
        idx_train.extend(idx_c[n_test_c:])
    return (X[idx_train], X[idx_test],
            y[idx_train], y[idx_test],
            [nombres[i] for i in idx_train],
            [nombres[i] for i in idx_test])

class Perceptron:

    def __init__(self, lr=0.3, max_epochs=200):
        self.lr = lr
        self.max_epochs = max_epochs
        self.w = None
        self.b = None
        self.X_max = None
        self.historia = []

    def _activacion(self, z):
        return 1 if z >= 0 else -1

    def predict(self, X):
        X_norm = X / self.X_max
        return np.array([self._activacion(np.dot(self.w, x) + self.b) for x in X_norm])

    def train(self, X, y):
        self.X_max = X.max(axis=0)
        X_norm = X / self.X_max

        n, d = X_norm.shape
        self.w = np.zeros(d)
        self.b = 0.0
        self.historia = []

        print("=" * 55)
        print("ENTRENAMIENTO DEL PERCEPTRÓN")
        print("=" * 55)

        for epoch in range(1, self.max_epochs + 1):
            errores = 0
            for xi, yi in zip(X_norm, y):
                z = np.dot(self.w, xi) + self.b
                pred = self._activacion(z)

                if pred != yi:
                    delta = self.lr * (yi - pred)
                    self.w += delta * xi
                    self.b += delta
                    errores += 1

            self.historia.append({
                'epoch': epoch, 'errores': errores,
                'w': self.w.copy(), 'b': self.b
            })

            print(f"Época {epoch:3d} | Errores: {errores} | "
                  f"w1={self.w[0]:.4f}  w2={self.w[1]:.4f}  b={self.b:.4f}")

            if errores == 0:
                print(f"\nConvergió en {epoch} época(s).")
                break
        else:
            print(f"\nNo convergió en {self.max_epochs} épocas (zona ambigua).")

        print("=" * 55)
        return self

    def score(self, X, y):
        return np.mean(self.predict(X) == y)

    def plot_frontera(self, X_train, y_train, X_test=None, y_test=None):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        x1_r = np.linspace(-0.05, 1.1, 300)

        X_train_norm = X_train / self.X_max
        c_train = ['#3B6D11' if yi == 1 else '#A32D2D' for yi in y_train]

        ax = axes[0]
        ax.scatter(X_train_norm[:, 0], X_train_norm[:, 1],
                   c=c_train, s=70, edgecolors='white', zorder=4)

        for i, h in enumerate(self.historia):
            w_h, b_h = h['w'], h['b']
            if abs(w_h[1]) > 1e-9:
                x2_h = -(w_h[0] * x1_r + b_h) / w_h[1]
                alpha = 0.1 + 0.8 * (i / max(len(self.historia) - 1, 1))
                color = '#aaa' if h['errores'] > 0 else '#3266ad'
                ax.plot(x1_r, x2_h, '-', color=color, alpha=alpha, lw=1)

        ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
        ax.set_xlabel('x₁ (peso norm.)'); ax.set_ylabel('x₂ (azúcar norm.)')
        ax.set_title('Evolución de la frontera (gris→azul = épocas)')
        ax.legend(handles=[dulce_patch, acida_patch])
        ax.grid(True, alpha=0.3)

        ax2 = axes[1]
        ax2.scatter(X_train_norm[:, 0], X_train_norm[:, 1],
                    c=c_train, s=60, edgecolors='white', zorder=3, alpha=0.6)

        if X_test is not None and y_test is not None:
            X_test_norm = X_test / self.X_max
            c_test = ['#3B6D11' if yi == 1 else '#A32D2D' for yi in y_test]
            preds_test = self.predict(X_test)
            for xi, yi, pi, ci in zip(X_test_norm, y_test, preds_test, c_test):
                marker = 'o' if pi == yi else 'X'
                ax2.scatter(xi[0], xi[1], c=ci, s=110, marker=marker,
                            edgecolors='black', linewidths=1.2, zorder=5)

        if abs(self.w[1]) > 1e-9:
            x2_final = -(self.w[0] * x1_r + self.b) / self.w[1]
            ax2.plot(x1_r, x2_final, 'k--', lw=2, label='Frontera final')

        ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.05)
        ax2.set_xlabel('x₁ (peso norm.)'); ax2.set_ylabel('x₂ (azúcar norm.)')
        ax2.set_title('Frontera final  ·  ◯ entrenamiento  ·  × prueba')
        ax2.legend(handles=[dulce_patch, acida_patch,
                             plt.Line2D([0], [0], ls='--', c='k', label='Frontera final')],
                   fontsize=8)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":

    X_train, X_test, y_train, y_test, n_train, n_test = stratified_split(
        X_raw, y, nombres, test_size=0.25
    )

    print(f"Dataset total:   {len(X_raw)} frutas")
    print(f"Entrenamiento:   {len(X_train)} frutas")
    print(f"Prueba:          {len(X_test)} frutas\n")

    modelo = Perceptron(lr=0.3, max_epochs=200)
    modelo.train(X_train, y_train)

    print(f"\nPesos finales:  w = {np.round(modelo.w, 4)}")
    print(f"Bias final:     b = {round(modelo.b, 4)}")

    for X_ev, y_ev, n_ev, etiqueta in [
        (X_train, y_train, n_train, "ENTRENAMIENTO"),
        (X_test,  y_test,  n_test,  "PRUEBA (datos nuevos — nunca vistos)"),
    ]:
        acc = modelo.score(X_ev, y_ev) * 100
        print(f"\n{'─'*50}")
        print(f"  {etiqueta}")
        print(f"{'─'*50}")
        print(f"  {'Fruta':<16} {'Real':>7} {'Pred':>7} {'OK?':>5}")
        print(f"  {'-'*40}")
        for nombre, real, pred in zip(n_ev, y_ev, modelo.predict(X_ev)):
            etiq = lambda v: 'Dulce' if v == 1 else 'Ácida'
            ok = '✓' if real == pred else '✗'
            print(f"  {nombre:<16} {etiq(real):>7} {etiq(pred):>7}   {ok}")
        print(f"  {'─'*40}")
        print(f"  Precisión: {acc:.1f}%")

    print("\nPREDICCIONES NUEVAS")
    print("-" * 45)
    nuevas = {
        "Papaya  (350g, 11 Brix)": np.array([[350, 11]]),
        "Mora    (  5g,  9 Brix)": np.array([[  5,  9]]),
        "Tomate  (120g,  3 Brix)": np.array([[120,  3]]),
    }
    for nombre, X_nueva in nuevas.items():
        pred = modelo.predict(X_nueva)[0]
        print(f"  {nombre}  →  {'Dulce' if pred == 1 else 'Ácida'}")

    modelo.plot_frontera(X_train, y_train, X_test, y_test)