import numpy as np
from tenseurfile import Tenseur 
class Loss:
    def __call__(self, prediction, cible): # passe les 2 arguments à forward au lieu de faire : critere.forward(prediction,cible)
        return self.forward(prediction,cible)

class MSELoss(Loss): #erreur quadratique moyenne formule : (1/n) * sommme((prediction - cible)^2)
    def forward(self, prediction, cible):
        diff = prediction - cible
        diff_carree= diff**2
        mse = diff_carree.sum() * (1.0/ prediction.data.size)  #mse = mean squared error 
        return mse                      #preidction.data.size = nombres valeurs produits par le réseau (1/n)

class DistanceLoss(Loss): #distance euclidienne
    def __init__(self,alpha=1e-8):# évite la dérivée infinie quand la distance vaut exactement 0
        self.alpha = alpha

    def forward(self, prediction, cible):
        diff = prediction - cible
        diff_carree = diff **2
        distance = (diff_carree.sum() + self.alpha)**0.5
        return distance 
        


