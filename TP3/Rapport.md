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

## Exercice 3

### Quel est le rôle exact de model.eval() et model.train() vis-à-vis des couches nn.Dropout présentes dans AlexNet ? Que se passerait-il si l’on oubliait model.eval() pendant l’évaluation ?

Cela permet d'activer et de désactiver le dropout car au moment dde l'inférence on doit désactiver le dropout.

### Sur un jeu de données à 1000 classes équilibrées comme ImageNet, quelle est la valeur théorique de l’accuracy et de la CrossEntropyLoss (ln⁡(1000)) à l’initialisation (choix purement aléatoire) ? Vos premières époques sont-elles cohérentes avec ces valeurs ?
Au hasard, l’accuracy vaut 0,1 % et la loss ln(1000) environ 6,91. AlexNet est cohérent à l’époque 1 (loss 6,90 ; accuracy 0,10 % en validation). Le MLP a une loss d’entraînement plus haute, probablement à cause de prédictions fausses mais confiantes lors des premières mises à jour.

### Comparez les courbes TensorBoard (Train/Val Loss et Accuracy) du MLP et d’AlexNet sur ce sous-ensemble de 20 000 images. Lequel apprend le mieux ? Lequel sur-apprend (overfit) le plus vite et pourquoi ? Insérez une capture d’écran de vos courbes TensorBoard dans le rapport.
![](img/img_1.png)

![](img/accuracy.png)
![](img/loss.png)
AlexNet apprend nettement mieux. Il dépasse le MLP en accuracy de validation dès l’époque 4 et termine près de trois fois plus haut.
Le MLP sur-apprend le plus vite. De l’époque 2 à l’époque 8, son accuracy de validation stagne entre 0,20 et 0,28 %, alors que celle d’entraînement monte de 0,18 à 0,52 %. Chez AlexNet, les deux progressent ensemble, même si l’écart de loss se creuse à la fin.
Le MLP n’a ni dropout ni partage de poids et apprend des détails liés à des positions précises, qui se généralisent mal. AlexNet applique les mêmes filtres partout et utilise dropout.

### Etape 2
![](img/img_2.png)

On observe du sous-apprentissage. La loss d’entraînement reste proche de 6,9 au début et l’accuracy proche du hasard. En sur-apprentissage, la loss train baisserait mais pas la loss val.
C’est probablement dû à la disparition du gradient qui est multiplié couche après couche pendant la rétropropagation. Avec 3 couches de plus, sans BatchNorm ni connexions résiduelles, il arrive très faible dans les premières couches.

## Exercice 4 A REFAIRE
### Profilage temporel et matériel : En consultant votre fichier de sortie logs/alexnet-full-XXXX.out (via tail -f ou less), indiquez : Combien de temps (en minutes/secondes) dure exactement une époque complète sur les 1,28 million d’images d’entraînement avec votre GPU ? À cette vitesse, combien d’heures faudrait-il pour compléter 100 époques sans Early Stopping ?
![](img/img_5.png)
![](img/img_4.png)

Une époque sur les 1,28 million d’images d’entraînement dure en moyenne 25min 5s sur GPU L4, soit environ 26 min 15 s avec la validation.

Pour 100 époques sans early stopping: 100 x 1505 / 3600 = 41,8 heures. Donc 41h 48min.

### Analyse de l’entraînement au fil de l’eau : Après avoir laissé tourner le job pendant au moins 3 à 5 époques complètes (ou ~1h30), rapatriez le dossier runs/ et logs/. Insérez dans votre rapport la courbe TensorBoard (ou le tableau des valeurs par époque) de Loss/Train, Loss/Validation, Accuracy/Train et Accuracy/Validation obtenues sur le dataset complet. Comparez l’écart entre Loss/Train et Loss/Validation sur le dataset complet (1,28M d’images + Data Augmentation) avec celui que vous aviez observé à l’exercice 3 sur le petit sous-ensemble de 20 000 images. Pourquoi le sur-apprentissage est-il beaucoup plus faible ici ?

![](img/img_6.png)
![](img/img_7.png)

| Époque | Loss train | Loss val | Accuracy train | Accuracy val |
|---:|-----------:|---------:|---------------:|-------------:|
| 1 |        5,7 |      4,7 |          4,4 % |         11 % |
| 2 |        4,7 |      4,1 |           12 % |       18,5 % |
| 3 |        4,3 |      3,7 |           17 % |       23,5 % |
| 4 |          4 |      3,4 |           21 % |         28 % |

On ne voit pas encore de sur-apprentissage car je n'ai fait tourner que 4 epoch (impossible de réserver une partition de 4h. 2h n'ont permis de faire tourner que 4 epoch, voir si je peux augMenter à 3h. EXERCICE A REFAIRE)


### Observation surprenante : Lors des premières époques, il arrive fréquemment que la perte de validation (Loss/Validation) soit légèrement inférieure (meilleure) à la perte d’entraînement (Loss/Train). Donnez deux raisons techniques liées à notre code (indice : regardez ce qui est actif pendant le train mais désactivé pendant le val) qui expliquent ce phénomène !

Le dropout est actif pendant le train et désactivé pendant la val où le réseau complet est utilisé. De plus, la loss train est une moyenne sur toute l’époque alors que la val est calculée à la fin.