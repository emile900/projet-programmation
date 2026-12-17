import numpy as np
from tenseurfile import Tenseur

class Linear:
    def __init__(self, n_in, n_out, activation = "tanh", biais = True):
        if n_in <= 0 or n_out <= 0:
            raise ValueError("Les dimensions d'une couche doivent être positives.")
        self.n_in = n_in
        self.n_out = n_out
        self.activation = activation
        if activation == "relu":
            self.weight = Tenseur(np.random.normal(0.0, np.sqrt(1/self.n_in), (self.n_in, self.n_out)), require_grad=True)
        else:
            self.weight = Tenseur(np.random.uniform(-np.sqrt(6/(self.n_in+self.n_out)), np.sqrt(6/(self.n_in+self.n_out)), (self.n_in, self.n_out)), require_grad=True)
        self.biais = Tenseur(np.zeros(1, self.n_out), dtype = np.float32, require_grad = True)

    def __call__(self, x):
        return x @ self.weight + self.biais

    def parametres(self):
        return (self.weight, self.biais)
