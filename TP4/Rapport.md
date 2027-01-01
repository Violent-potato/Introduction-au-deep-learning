## Exo 1

### 1. Exécutez ce code et indiquez dans votre rapport le nombre exact de partitions présentes dans train.json et dans validation.json.

![](img/img.png)

Il y a 214122 partitions dans train.json et 2162 dans validation.json

### 2. Copiez le texte de la première partition (train_data[0]["abc notation"]) et collez-le dans le lecteur interactif ABC Player pour voir la partition et l’écouter. En observant le texte brut, identifiez et expliquez le rôle des métadonnées d’en-tête présentes sur les premières lignes avant le début des notes.

```
--- Exemple de partition (Train[0]) ---
X:1
L:1/8
M:4/4
K:Emin
|: E2 EF E2 EF | DEFG AFDF | E2 EF E2 B2 |1 efe^d e2 e2 :|2 efe^d e3 B |: e2 ef g2 fe |
 defg afdf |1 e2 ef g2 fe | efe^d e3 B :|2 g2 bg f2 af | efe^d e2 e2 ||
```
4/4: 4 noires dans une mesure.
1/8: l'unité de mesure est la croche
K: mi mineur

### 3. Combien y a-t-il de caractères uniques (vocab_size) ? Quelle est la longueur moyenne et la longueur maximale d’une partition dans le jeu d’entraînement ?

![](img/img_1.png)

Il y a 95 caractères uniques. La longueur moyenne d'une partition du jeu d'entrainement est de 290.1 caractères et la longueur max est de 2968 caractères.

### 4. Pourquoi est-il indispensable d’appliquer sorted(...) sur le set des caractères uniques avant de créer char_to_index ? Que se passerait-il si vous sauvegardiez les poids de votre modèle aujourd’hui et que vous relanciez votre script demain pour générer de la musique sans ce sorted() ?

L'ordre d'un set de caractères peut changer à chaque lancement de python. Sans sorted(), un même caractère n'aurait pas forcément le même indice demain alors que les poids sauvegardés correspondent aux indices d'aujourd'hui.

### 5. Pourquoi avons-nous choisi de tronquer à SEQ_LENGTH = 500 (environ deux fois la longueur moyenne) plutôt que d’aligner toutes les chansons sur la longueur maximale max_len du dataset ? Quel serait l’impact d’un padding jusqu’à max_len sur le temps de calcul, la mémoire GPU et l’apprentissage du modèle ?
Avec max_len = 2968 chaque séquence serait environ 6 fois plus longue qu'avec 500, donc le calcul et la mémoire des activations seraient à peu près multipliés par 6. Comme la moyenne est de 290 caractères, environ 90 % de chaque séquence serait du padding (1 − 290/2968).
Le modèle apprendrait surtout à prédire des espaces. Néanmoins, en contrepartie, avec 500, les chansons plus longues sont coupées.

## Exo 2
### Si l’on fixe SEQ_LENGTH = 500 et BATCH_SIZE = 128, quelles sont les dimensions exactes (shapes) des tenseurs x et y renvoyés par une itération du DataLoader ? Pourquoi utilise-t-on le type torch.long (entiers 64 bits) plutôt que torch.float32 pour ces tenseurs ?

Les dimensions de x et y sont (128,499). On utilise `torch.long` car ce sont des indices de caractères.

### Calcul théorique des paramètres : Pour vocab_size = 95, embedding_dim = 256 et hidden_size = 512, calculez à la main le nombre exact de paramètres de chacune des trois couches (embedding, rnn, fc) lorsque rnn_type="rnn", puis lorsque rnn_type="lstm" (attention : dans PyTorch, les couches récurrentes possèdent deux vecteurs de biais 𝑏𝑖⁢ℎ et 𝑏ℎ⁡ℎ par porte !). Vérifiez votre calcul avec count_parameters. Pourquoi le bloc LSTM a-t-il exactement 4 fois plus de paramètres que le bloc RNN ?

|   Couche |                                       RNN |                    LSTM |
|---------:|------------------------------------------:|------------------------:|
|Embedding|                         95 x 256 = 24 320 |       95 x 256 = 24 320 | 
| RNN| 256 x 512 + 512 x 512 + 2 x 512 = 39 4240 | 4 x 39 4240 = 1 576 960 |
| FC| 512 x 95 + 95 =	48 735|	512 x 95 + 95 = 48 735|

### Pourquoi est-il bien plus pertinent d’utiliser une couche nn.Embedding en entrée plutôt que de passer directement l’indice scalaire 𝑖 ∈{0,…,𝑉 −1} dans une couche linéaire 1 →embedding_dim ?

L'indice d'un caractère n'a pas de sens numérique. Une couche linéaire placerait tous les caractères sur une même droite et donc avec un ordre artificiel. nn.Embedding apprend un vecteur indépendant pour chaque caractère.

### Quelle est la différence de structure entre la variable hidden_state retournée par self.rnn lorsque l’on utilise nn.RNN par rapport à nn.LSTM ? Expliquez le rôle respectif des deux états retournés par le LSTM.

Avec nn.RNN on a un seul tenseur h alors qu'avec nn.LSTM c'est un tuple (h,c) avec c, cell state, la mémoire à long terme et h, hidden state, la sortie à l'instant t. h sert à prédire le caractère suivant.

## Exo 3

*run 1*
Epoch 01 | Train Loss: 1.2354 | Val Loss: 0.9656 | Val Acc: 0.7075 | Avg GradNorm: 0.731
Epoch 02 | Train Loss: 0.9052 | Val Loss: 0.8598 | Val Acc: 0.7367 | Avg GradNorm: 0.392
Epoch 03 | Train Loss: 0.8370 | Val Loss: 0.8176 | Val Acc: 0.7454 | Avg GradNorm: 0.306
Epoch 04 | Train Loss: 0.8081 | Val Loss: 0.8019 | Val Acc: 0.7519 | Avg GradNorm: 0.307
Epoch 05 | Train Loss: 0.7810 | Val Loss: 0.7783 | Val Acc: 0.7553 | Avg GradNorm: 0.271
Epoch 06 | Train Loss: 0.7666 | Val Loss: 0.7714 | Val Acc: 0.7594 | Avg GradNorm: 0.295
Epoch 07 | Train Loss: 0.7522 | Val Loss: 0.7618 | Val Acc: 0.7634 | Avg GradNorm: 0.270
Epoch 08 | Train Loss: 0.7393 | Val Loss: 0.7436 | Val Acc: 0.7658 | Avg GradNorm: 0.264
Epoch 09 | Train Loss: 0.7286 | Val Loss: 0.7303 | Val Acc: 0.7709 | Avg GradNorm: 0.271
Epoch 10 | Train Loss: 0.7338 | Val Loss: 0.7493 | Val Acc: 0.7674 | Avg GradNorm: 0.304
Epoch 11 | Train Loss: 0.7176 | Val Loss: 0.7346 | Val Acc: 0.7700 | Avg GradNorm: 0.244
Epoch 12 | Train Loss: 0.7098 | Val Loss: 0.7225 | Val Acc: 0.7727 | Avg GradNorm: 0.252
Epoch 13 | Train Loss: 0.7025 | Val Loss: 0.7304 | Val Acc: 0.7676 | Avg GradNorm: 0.250
Epoch 14 | Train Loss: 0.7341 | Val Loss: 0.7323 | Val Acc: 0.7731 | Avg GradNorm: 0.322
Epoch 15 | Train Loss: 0.7081 | Val Loss: 0.7358 | Val Acc: 0.7655 | Avg GradNorm: 0.235

*run 2*
Epoch 01 | Train Loss: 1.2166 | Val Loss: 0.9196 | Val Acc: 0.7215 | Avg GradNorm: 0.979
Epoch 02 | Train Loss: 0.8620 | Val Loss: 0.8466 | Val Acc: 0.7409 | Avg GradNorm: 0.311
Epoch 03 | Train Loss: 0.8101 | Val Loss: 0.8004 | Val Acc: 0.7503 | Avg GradNorm: 0.286
Epoch 04 | Train Loss: 0.7867 | Val Loss: 0.7823 | Val Acc: 0.7584 | Avg GradNorm: 0.278
Epoch 05 | Train Loss: 0.7595 | Val Loss: 0.7550 | Val Acc: 0.7632 | Avg GradNorm: 0.259
Epoch 06 | Train Loss: 0.7429 | Val Loss: 0.7378 | Val Acc: 0.7679 | Avg GradNorm: 0.253
Epoch 07 | Train Loss: 0.7362 | Val Loss: 0.7379 | Val Acc: 0.7678 | Avg GradNorm: 0.250
Epoch 08 | Train Loss: 0.7647 | Val Loss: 0.7809 | Val Acc: 0.7544 | Avg GradNorm: 0.289
Epoch 09 | Train Loss: 0.7632 | Val Loss: 0.7663 | Val Acc: 0.7615 | Avg GradNorm: 0.269
Epoch 10 | Train Loss: 0.7319 | Val Loss: 0.7275 | Val Acc: 0.7715 | Avg GradNorm: 0.200
Epoch 11 | Train Loss: 0.7209 | Val Loss: 0.7587 | Val Acc: 0.7649 | Avg GradNorm: 0.217
Epoch 12 | Train Loss: 0.7232 | Val Loss: 0.7206 | Val Acc: 0.7743 | Avg GradNorm: 0.218
Epoch 13 | Train Loss: 0.7223 | Val Loss: 0.7537 | Val Acc: 0.7662 | Avg GradNorm: 0.233
Epoch 14 | Train Loss: 0.7209 | Val Loss: 0.7275 | Val Acc: 0.7728 | Avg GradNorm: 0.208
Epoch 15 | Train Loss: 0.7127 | Val Loss: 0.7301 | Val Acc: 0.7712 | Avg GradNorm: 0.204

*run 3*
Epoch 01 | Train Loss: 1.2155 | Val Loss: 0.8367 | Val Acc: 0.7419 | Avg GradNorm: 0.455
Epoch 02 | Train Loss: 0.7679 | Val Loss: 0.7267 | Val Acc: 0.7707 | Avg GradNorm: 0.113
Epoch 03 | Train Loss: 0.6828 | Val Loss: 0.6584 | Val Acc: 0.7895 | Avg GradNorm: 0.093
Epoch 04 | Train Loss: 0.6402 | Val Loss: 0.6396 | Val Acc: 0.7961 | Avg GradNorm: 0.088
Epoch 05 | Train Loss: 0.6160 | Val Loss: 0.6199 | Val Acc: 0.8005 | Avg GradNorm: 0.102
Epoch 06 | Train Loss: 0.5985 | Val Loss: 0.6054 | Val Acc: 0.8049 | Avg GradNorm: 0.110
Epoch 07 | Train Loss: 0.5821 | Val Loss: 0.5950 | Val Acc: 0.8076 | Avg GradNorm: 0.114
Epoch 08 | Train Loss: 0.5724 | Val Loss: 0.5885 | Val Acc: 0.8099 | Avg GradNorm: 0.124
Epoch 09 | Train Loss: 0.5613 | Val Loss: 0.5833 | Val Acc: 0.8110 | Avg GradNorm: 0.116
Epoch 10 | Train Loss: 0.5528 | Val Loss: 0.5813 | Val Acc: 0.8114 | Avg GradNorm: 0.114
Epoch 11 | Train Loss: 0.5460 | Val Loss: 0.5774 | Val Acc: 0.8125 | Avg GradNorm: 0.122
Epoch 12 | Train Loss: 0.5359 | Val Loss: 0.5721 | Val Acc: 0.8152 | Avg GradNorm: 0.114
Epoch 13 | Train Loss: 0.5284 | Val Loss: 0.5720 | Val Acc: 0.8147 | Avg GradNorm: 0.110
Epoch 14 | Train Loss: 0.5258 | Val Loss: 0.5685 | Val Acc: 0.8163 | Avg GradNorm: 0.111
Epoch 15 | Train Loss: 0.5170 | Val Loss: 0.5656 | Val Acc: 0.8172 | Avg GradNorm: 0.107



### Manipulation des tenseurs : Pourquoi doit-on écrire logits.reshape(-1, vocab_size) et y.reshape(-1) avant d’appeler loss_fn ? Que représente la valeur numérique de la dimension obtenue à la place du -1 ?

CrossEntropyLoss attend ici des prédictions de taille (N, nombre de classes) et des cibles de taille N. On regroupe donc le batch et le temps. Le -1 vaut 128 x 499 = 63 872, le nombre de caractères à prédire dans un batch complet.

### Ordre des opérations : Pourquoi la fonction clip_grad_norm_ doit-elle impérativement être appelée après loss.backward() mais avant optimizer.step() ?

`backward()` calcule les gradients, on ne peut donc pas les clipper avant. `step()` les utilise pour mettre à jour les poids, les clipper après ne servirait à rien.

### Analyse expérimentale (TensorBoard) : Insérez dans votre rapport les courbes comparatives TensorBoard (Loss/Validation, Accuracy/Validation et GradNorm/step) des 3 runs : Comparez l’évolution de la norme des gradients et la stabilité de la perte entre le Run 1 et le Run 2. Quel problème théorique du RNN simple le gradient clipping corrige-t-il ici ?  Comparez les performances (vitesse de convergence, Loss et Accuracy de validation finales) entre le Run 2 (RNN) et le Run 3 (LSTM). Expliquez mathématiquement (à l’aide des portes et de l’équation de mise à jour du cell state 𝑐𝑡 vue en cours) pourquoi le LSTM parvient à capturer des dépendances plus longues dans la partition musicale.

Les deux runs sont très proches et le clipping n'apporte ici qu'un gain minime. La norme moyenne par époque reste sous 1 dans les deux cas, maximum 0,73 sans clipping et 0,98 avec, et on ne voit aucune divergence. La loss du run 2 oscille aussi, elle n'est donc pas plus stable.

Le clipping est ce,nsé corriger l'exploding gradient en réduisant la norme à 1 sans changer la direction. Il ne corrige pas le vanishing gradient.

[impossible d'ouvrir tenserboard. à refaire]

### Réflexion sur la métrique : Sachant qu’une partition de 250 caractères a été paddée jusqu’à 500 caractères avec des espaces ' ', pourquoi l’Accuracy/Validation affichée est-elle artificiellement optimiste quant à la capacité réelle du modèle à prédire des notes de musique ? Quelle modification simple de nn.CrossEntropyLoss permettrait de ne pas compter le padding dans la perte ?

Le padding est très facile à prédire et il est compté comme les autres caractères. On peut utiliser ignore_index dans CrossEntropyLoss. Comme l'espace est aussi un vrai caractère ABC, il faut créer un caractère de padding spécial, ignorer son indice et l'exclure aussi de l'accuracy.

## Exo 4

![](img/img_2.png)
### Efficacité algorithmique : Dans la boucle for ci-dessus, nous passons uniquement le dernier caractère généré [[next_index]] de taille (1, 1) tout en fournissant hidden_state au modèle. Si, au lieu de conserver hidden_state, nous avions concaténé toute la séquence générée depuis le début et repassé la séquence entière à model(full_seq, None) à chaque itération, quelle aurait été la complexité temporelle totale pour générer 𝑁 caractères ? Quelle est la complexité avec notre méthode ?

Si on repasse toute la séquence à chaque itération, on recalcule de plus en plus de caractères (1, puis 2, ... puis N), la complexité est en **O(N²)**. En gardant `hidden_state`, on ne traite qu'un caractère par itération, la complexité est en **O(N)**.

### Rôle mathématique de la température 𝑇 :Que devient la distribution de probabilité softmax⁡(𝑧𝑡/𝑇) lorsque 𝑇 →0+ ? À quelle stratégie de décodage cela correspond-il ? Que devient cette distribution lorsque 𝑇 →+∞ ?

Quand T tend vers 0, la probabilité du caractère le plus probable tend vers 1.

Quand T tend vers l'infini, la distribution devient uniforme et tous les caractères ont la même probabilité.

### Écoute et analyse qualitative : À l’aide de votre meilleur modèle LSTM sauvegardé (ou après avoir lancé un entraînement plus complet à l’étape 2 ci-dessous), générez 3 partitions de 300 caractères à partir de l’amorce "X:1\nT:Irish Reel\nM:4/4\nL:1/8\nK:D\n" avec trois températures : 𝑇 =0.2 (basse température),𝑇 =0.8 (température modérée), 𝑇 =2.0 (haute température)


![](img/img_4.png)
On est en 4/4 et pourtant j'observe 6 noires dans une mesure. Le M et L donnés ne correspondent pas à la partition qui suit pour T = 0.2.
Pour T=0.8 on a 8 noires dans une mesure 4/4, c'est d'autant plus faux que la partition avec T=0.2. La première mesure de la deuxième reprise comporte, elle, 6 temps au lieu de 4. Par contre il y a quand même un semblant de cohérence, on a 8 "notes" à savoir 4 noires et 2 croches. Je crois que les croches ont été comptées comme "deux" notes.
![](img/img_3.png)

Pour ce qui est de l'écoute la partition où T=0.2 est répétitive. Celle en 0.8 ne semble suivre aucune logique mélodique mais uniquement une logique auditive car on retrouve des semblants de gammes ascendantes et descendantes. 