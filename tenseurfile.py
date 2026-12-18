import numpy as np


class Tenseur:
    def __init__(self, tenseur, require_grad=False, operation="", parents=None):
        self.data = np.asarray(tenseur, dtype=np.float32)
        self.require_grad = require_grad
        self.grad = np.zeros_like(self.data) if require_grad else None
        self._backward = lambda: None
        self.operation = operation  # str
        self.parents = set(parents) if parents is not None else set()  # set[Tenseur]
        

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tenseur(data = {self.data}, grad = {self.grad}, size = {self.shape})"

    def __add__(self, other):
        if isinstance(other, Tenseur):
            out = Tenseur(
                self.data + other.data,
                require_grad=(self.require_grad or other.require_grad),
                operation="add",
                parents={self, other},
            )

            def _backward():
                if self.require_grad:
                    self.grad += unbroadcast(out.grad, self.shape)
                if other.require_grad:
                    other.grad += unbroadcast(out.grad, other.shape)
        else:
            other = np.asarray(other, dtype=np.float32)
            out = Tenseur(
                self.data + other,
                require_grad=self.require_grad,
                operation="add",
                parents={self},
            )

            def _backward():
                if self.require_grad:
                    self.grad += unbroadcast(out.grad, self.shape)

        out._backward = _backward
        return out

    def __pow__(self, exp):
        out = Tenseur(
            np.power(self.data, exp),
            require_grad=self.require_grad,
            operation="pow",
            parents={self},
        )

        def _backward():
            if self.require_grad:
                self.grad += exp * np.power(self.data, exp - 1) * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        if isinstance(other, Tenseur):
            out = Tenseur(
                self.data * other.data,
                require_grad=(self.require_grad or other.require_grad),
                operation="mul",
                parents={self, other},
            )

            def _backward():
                if self.require_grad:
                    self.grad += unbroadcast(other.data * out.grad, self.shape)
                if other.require_grad:
                    other.grad += unbroadcast(self.data * out.grad, other.shape)
        else:
            other = np.asarray(other, dtype=np.float32)
            out = Tenseur(
                self.data * other,
                require_grad=self.require_grad,
                operation="mul",
                parents={self},
            )

            def _backward():
                if self.require_grad:
                    self.grad += unbroadcast(other * out.grad, self.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        out = Tenseur(
            -self.data,
            require_grad=self.require_grad,
            operation="neg",
            parents={self},
        )

        def _backward():
            if self.require_grad:
                self.grad -= out.grad

        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (-other)

    def __matmul__(self, other: "Tenseur"):
        if not isinstance(other, Tenseur):
            raise ValueError("Produit matriciel défini ici que sur des tenseurs")
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("Produit matriciel défini que sur des tableaux 2D")
        if self.data.shape[1] != other.data.shape[0]:
            raise ValueError(
                f"Dimensions incompatibles pour @ (retourne en sup): {self.shape} et {other.shape}"
            )
        out = Tenseur(
            self.data @ other.data,
            require_grad=(self.require_grad or other.require_grad),
            operation="matmul",
            parents={self, other},
        )

        def _backward():
            if self.require_grad:
                self.grad += out.grad @ other.data.T
            if other.require_grad:
                other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def sum(self):
        out = Tenseur(
            np.array(self.data.sum(), dtype=np.float32),
            require_grad=self.require_grad,
            operation="sum",
            parents={self},
        )

        def _backward():
            if self.require_grad:
                self.grad += np.ones_like(self.data) * out.grad

        out._backward = _backward
        return out

     def mean(self):  #Nouveau 1er 
        out = Tenseur(self.data.mean(), dtype=np.float32),require_grad=self.require_grad, operation="sum_element",parents={self})
        def _backward():
            if self.require_grad:
                self.grad += np.ones_like(self.data) * out.grad

        out._backward = _backward
        return out

    def mean(self): #Nouveau 1er pour le fichier Loosfile.py
        n = np.float32(self.data.size)
        out = Tenseur(
            np.array(self.data.mean(), dtype=np.float32),
            require_grad=self.require_grad,
            operation="mean",
            parents={self},
        )

        def _backward():
            if self.require_grad:
                grad_self = np.ones_like(self.data, dtype=np.float32) / n
                self.grad += unbroadcast(grad_self * out.grad, self.shape)

        out._backward = _backward
        return out


    def relu(self):
        out = Tenseur(
            np.maximum(0, self.data),
            require_grad=self.require_grad,
            operation="relu",
            parents={self},
        )

        def _backward():
            if self.require_grad:
                self.grad += (self.data > 0).astype(np.float32) * out.grad

        out._backward = _backward
        return out


  
        
        

    def tanh(self):
        values = np.tanh(self.data).astype(np.float32)
        out = Tenseur(
            values,
            require_grad=self.require_grad,
            operation="tanh",
            parents={self},
        )

        def _backward():
            if self.require_grad:
                self.grad += (1.0 - values**2) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        values = (1.0 / (1.0 + np.exp(-self.data))).astype(np.float32)
        out = Tenseur(
            values,
            require_grad=self.require_grad,
            operation="sigmoid",
            parents={self},
        )

        def _backward():
            if self.require_grad:
                self.grad += values * (1.0 - values) * out.grad

        out._backward = _backward
        return out

    @property
    def T(self):
        out = Tenseur(
            self.data.T,
            require_grad=self.require_grad,
            operation="transpose",
            parents={self},
        )

        def _backward():
            if self.require_grad:
                self.grad += out.grad.T

        out._backward = _backward
        return out

    def backward(self, gradient=None):
        # 1. Construire l'ordre topologique
        topo = []
        visited = set()

        def build(noeud):
            if noeud not in visited:
                visited.add(noeud)
                for parent in noeud.parents:
                    build(parent)
                topo.append(noeud)

        build(self)

        # Réinitialiser les gradients sur le graphe courant
        for noeud in topo:
            if noeud.require_grad:
                noeud.grad = np.zeros_like(noeud.data, dtype=np.float32)

        # 2. Initialiser le gradient final
        if gradient is None:
            self.grad = np.ones_like(self.data, dtype=np.float32)
        else:
            if not self.require_grad:
                raise RuntimeError("Ce tenseur ne nécessite pas de gradient.")
            grad = np.asarray(gradient, dtype=np.float32)
            if grad.shape != self.data.shape:
                raise ValueError(
                    f"Le gradient a la forme {grad.shape} mais on veut {self.data.shape}."
                )
            self.grad = grad.copy()

        # 3. Parcourir le graphe en ordre inverse
        for noeud in reversed(topo):
            if noeud.require_grad:
                noeud._backward()


def unbroadcast(gradient, shape_transfo):
    gradient = np.asarray(gradient, dtype=np.float32)

    while gradient.ndim > len(shape_transfo):
        gradient = gradient.sum(axis=0)
    for axis, size in enumerate(shape_transfo):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient.reshape(shape_transfo)


def differentiation_numerique(f, x, eps=1e-6):
    x = np.asarray(x, dtype=np.float32)
    grad = f(x + eps) - f(x)
    grad /= eps
    return grad


def auto_grad(f, x, require_grad=False):
    x_tensor = Tenseur(x, require_grad=require_grad)
    y_tensor = f(x_tensor)
    y_tensor.backward()
    return y_tensor.data, x_tensor.grad


def f(x):
    return x**2 + 3 * x + 5


if __name__ == "__main__":
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    eps = 1e-6
    diff_num = differentiation_numerique(f, x, eps)
    diff_auto = auto_grad(f, x, require_grad=True)[1]
    print("Différence numérique :", diff_num)
    print("Différence auto-différentiation :", diff_auto)
    print("Différence entre les deux méthodes :", np.abs(diff_num-diff_auto))

