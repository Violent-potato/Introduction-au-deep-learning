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
|--------------|--------------------------------|---------------------------------------------|------------------------|--------------------------|-------------------|
| Conv1 + ReLU | 	3, 227×227                    | 	64, 11×11, S=4, P=2	                       | 64, 56x56	             | 23 296                   | 	784              |
MaxPool1	| 64, 56x56	                           | 	-, 3×3, S=2, P=0                           | 	64, 27x27	            | 0                        | 	182,25                 |
Conv2 + ReLU| 	64, 27x27	                         | 192, 5×5, S=1, P=2	                         | 192, 27x27             | 	307 392 	                       | 546,75                  |
| MaxPool2 | 192, 27×27 | 3×3, S=2, P=0 | 192, 13×13 | 0 | 126,75 |
| Conv3 + ReLU | 192, 13×13 | 384, 3×3, S=1, P=1 | 384, 13×13 | 663 936 | 253,5 |
| Conv4 + ReLU | 384, 13×13 | 256, 3×3, S=1, P=1 | 256, 13×13 | 884 992 | 169 |
| Conv5 + ReLU | 256, 13×13 | 256, 3×3, S=1, P=1 | 256, 13×13 | 590 080 | 169 |
| MaxPool3 | 256, 13×13 | 3×3, S=2, P=0 | 256, 6×6 | 0 | 36 |
| Flatten + Dropout | 256, 6×6 | p = 0,5 | 9216 | 0 | 36 |
| Linear1 + ReLU + Dropout | 9216 | 4096 neurones, p = 0,5 | 4096 | 37 752 832 | 16 |
| Linear2 + ReLU | 4096 | 4096 neurones | 4096 | 16 781 312 | 16 |
| Linear3 (sortie) | 4096 | 1000 classes | 1000 | 4 097 000 | 3,91 |

### Question 2b - 2

Les paramètres se concentrent dans les couches linéaires. La mémoire des activations se concentre dans la partie convolutive.

### Question 2b - 3

Le MLP produit 256 + 256 + 1000 activations, soit environ 400 fois moins qu’AlexNet. Les convolutions partagent leurs poids. Dans le MLP, chaque poids ne sert qu’une fois par image.