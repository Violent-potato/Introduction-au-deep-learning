# TP3 - Réseaux convolutifs

## Exercice 1

### Question 1a - 1 Que se passe-t-il mathématiquement et numériquement lors de la descente de gradient si l’on oublie l’étape transforms.Normalize ? Pourquoi les statistiques (moyenne et écart-type) doivent-elles être calculées uniquement sur le jeu d’entraînement ?

Sans normalisation le gradient converge lentement. On calcule cela uniquement sur le jeu d'entrainement pour éviter les fuites de données.

### Question 1a - 2 Pourquoi utilise-t-on RandomResizedCrop et RandomHorizontalFlip sur le jeu d’entraînement, mais Resize + CenterCrop (sans flip) sur le jeu de validation ?

On utilise ceux-ci sur le jeu d'entrainement car RandomResizedCrop et RandomHorizontalFlip produisent des variantes différentes à chaque époque, ce qui limite le surapprentissage. Pour la validation une approche déterministe donne la bonne taille et des resultats reproductibles.

### Question 1a - 3 Donnez un exemple de tâche de classification d’images où l’augmentation par RandomHorizontalFlip serait néfaste et fausserait les étiquettes.

Imagerie médicale.

## Exercice 2

### Question 2a - 1

L’entrée compte 3*227*227 = 154 587 valeurs.

| Couche | Calcul avec biais | Avec biais | Sans biais |
|--------|-------------------|---|---|
| 1      | 154 587*256 + 256 | 39 574 528 | 39 574 272 |
| 2      | 256*256 + 256     | 65 792 | 65 536 |
| 3      | 256*1000 + 1000   | 257 000 | 256 000 |
| Total |                   | 39 897 320| 39 895 808|

La première couche concentre la plupart des paramèrtes.

### Question 2a - 2

On a un risque d'overfit.

### Question 2b - 1

| Couche       | Taille entrée (C, H×W)         | Hyperparamètres (Filtres/Neurones, K, S, P) | Taille sortie (C, H×W) | # Paramètres (avec biais) | Mémoire sortie (KB) 
|--------------|--------------------------------|---------------------------------------------|------------------------|---------------------------|---------------------|
| Conv1 + ReLU | 	3, 227×227                    | 	64, 11×11, S=4, P=2	                       | ?, ?	                  | ?                         | 	?                  |
MaxPool1	| ?, ?                           | 	-, 3×3, S=2, P=0                           | 	?, ?	                 | 0                         | 	?                  |
Conv2 + ReLU| 	?, ?	                         | 192, 5×5, S=1, P=2	                         | ?, ?                   | 	?	                       | ?                   |
MaxPool2	| ?, ?	| -, 3×3, S=2, P=0| 	?, ?| 	0	| ?  |                 |
Conv3 + ReLU|	?, ?	|384, 3×3, S=1, P=1|	?, ?	|?	|?
Conv4 + ReLU	| ?, ?	|256, 3×3, S=1, P=1	|?, ?|	?	|?
Conv5 + ReLU	|?, ?|	256, 3×3, S=1, P=1|	?, ?	|?	|?
MaxPool3|	?, ?|	-, 3×3, S=2, P=0	|?, ?|	0	|?
Flatten + Dropout|	?, ?|	p = 0.5	|? (1D)	|0|	?
Linear1 + ReLU + Dropout|	?	|4096 neurones (p = 0.5)	|4096	|?	|?
Linear2 + ReLU	|4096	|4096 neurones	|4096	|?	|?
Linear3 (Sortie)	|4096	|1000 classes|	1000	|?	|?

### Question 2b - 2

### Question 2b - 3