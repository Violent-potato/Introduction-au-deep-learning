## Exo 1

### Exécutez ce code et indiquez dans votre rapport le nombre exact de partitions présentes dans train.json et dans validation.json.

![](img/img.png)

Il y a 214122 partitions dans train.json et 2162 dans validation.json

### Copiez le texte de la première partition (train_data[0]["abc notation"]) et collez-le dans le lecteur interactif ABC Player pour voir la partition et l’écouter. En observant le texte brut, identifiez et expliquez le rôle des métadonnées d’en-tête présentes sur les premières lignes avant le début des notes.

```
--- Exemple de partition (Train[0]) ---
X:1
L:1/8
M:4/4
K:Emin
|: E2 EF E2 EF | DEFG AFDF | E2 EF E2 B2 |1 efe^d e2 e2 :|2 efe^d e3 B |: e2 ef g2 fe |
 defg afdf |1 e2 ef g2 fe | efe^d e3 B :|2 g2 bg f2 af | efe^d e2 e2 ||
```

L: la longueur par défaut d'une note est 1/8 de ronde. Donc la note par défaut est la croche.
M: mesure à 4 temps.
K: mi mineur

### Combien y a-t-il de caractères uniques (vocab_size) ? Quelle est la longueur moyenne et la longueur maximale d’une partition dans le jeu d’entraînement ?

![](img/img_1.png)

Il y a 95 caractères uniques. La longueur moyenne d'une partition du jeu d'entrainement est de 290.1 caractères et la longueur max est de 2968 caractères.

### Pourquoi est-il indispensable d’appliquer sorted(...) sur le set des caractères uniques avant de créer char_to_index ? Que se passerait-il si vous sauvegardiez les poids de votre modèle aujourd’hui et que vous relanciez votre script demain pour générer de la musique sans ce sorted() ?

L'ordre d'un set de caractères peut changer à chaque lancement de python. Sans sorted(), un même caractère n'aurait pas forcément le même indice demain alors que les poids sauvegardés correspondent aux indices d'aujourd'hui.

### Pourquoi avons-nous choisi de tronquer à SEQ_LENGTH = 500 (environ deux fois la longueur moyenne) plutôt que d’aligner toutes les chansons sur la longueur maximale max_len du dataset ? Quel serait l’impact d’un padding jusqu’à max_len sur le temps de calcul, la mémoire GPU et l’apprentissage du modèle ?
Avec max_len = 2968 chaque séquence serait environ 6 fois plus longue qu'avec 500, donc le calcul et la mémoire des activations seraient à peu près multipliés par 6. Comme la moyenne est de 290 caractères, environ 90 % de chaque séquence serait du padding (1 − 290/2968).
Le modèle apprendrait surtout à prédire des espaces. Néanmoins, en contrepartie, avec 500, les chansons plus longues sont coupées.

## Exo 2
### Si l’on fixe SEQ_LENGTH = 500 et BATCH_SIZE = 128, quelles sont les dimensions exactes (shapes) des tenseurs x et y renvoyés par une itération du DataLoader ? Pourquoi utilise-t-on le type torch.long (entiers 64 bits) plutôt que torch.float32 pour ces tenseurs ?

### Calcul théorique des paramètres : Pour vocab_size = 95, embedding_dim = 256 et hidden_size = 512, calculez à la main le nombre exact de paramètres de chacune des trois couches (embedding, rnn, fc) lorsque rnn_type="rnn", puis lorsque rnn_type="lstm" (attention : dans PyTorch, les couches récurrentes possèdent deux vecteurs de biais 𝑏𝑖⁢ℎ et 𝑏ℎ⁡ℎ par porte !). Vérifiez votre calcul avec count_parameters. Pourquoi le bloc LSTM a-t-il exactement 4 fois plus de paramètres que le bloc RNN ?
### Pourquoi est-il bien plus pertinent d’utiliser une couche nn.Embedding en entrée plutôt que de passer directement l’indice scalaire 𝑖 ∈{0,…,𝑉 −1} dans une couche linéaire 1 →embedding_dim ?
### Quelle est la différence de structure entre la variable hidden_state retournée par self.rnn lorsque l’on utilise nn.RNN par rapport à nn.LSTM ? Expliquez le rôle respectif des deux états retournés par le LSTM.

## Exo 3
### Manipulation des tenseurs : Pourquoi doit-on écrire logits.reshape(-1, vocab_size) et y.reshape(-1) avant d’appeler loss_fn ? Que représente la valeur numérique de la dimension obtenue à la place du -1 ?
### Ordre des opérations : Pourquoi la fonction clip_grad_norm_ doit-elle impérativement être appelée après loss.backward() mais avant optimizer.step() ?
### Analyse expérimentale (TensorBoard) : Insérez dans votre rapport les courbes comparatives TensorBoard (Loss/Validation, Accuracy/Validation et GradNorm/step) des 3 runs : Comparez l’évolution de la norme des gradients et la stabilité de la perte entre le Run 1 et le Run 2. Quel problème théorique du RNN simple le gradient clipping corrige-t-il ici ?  Comparez les performances (vitesse de convergence, Loss et Accuracy de validation finales) entre le Run 2 (RNN) et le Run 3 (LSTM). Expliquez mathématiquement (à l’aide des portes et de l’équation de mise à jour du cell state 𝑐𝑡 vue en cours) pourquoi le LSTM parvient à capturer des dépendances plus longues dans la partition musicale.
### Réflexion sur la métrique : Sachant qu’une partition de 250 caractères a été paddée jusqu’à 500 caractères avec des espaces ' ', pourquoi l’Accuracy/Validation affichée est-elle artificiellement optimiste quant à la capacité réelle du modèle à prédire des notes de musique ? Quelle modification simple de nn.CrossEntropyLoss permettrait de ne pas compter le padding dans la perte ?

## Exo 4
### Efficacité algorithmique : Dans la boucle for ci-dessus, nous passons uniquement le dernier caractère généré [[next_index]] de taille (1, 1) tout en fournissant hidden_state au modèle. Si, au lieu de conserver hidden_state, nous avions concaténé toute la séquence générée depuis le début et repassé la séquence entière à model(full_seq, None) à chaque itération, quelle aurait été la complexité temporelle totale pour générer 𝑁 caractères ? Quelle est la complexité avec notre méthode ?
### Rôle mathématique de la température 𝑇 :Que devient la distribution de probabilité softmax⁡(𝑧𝑡/𝑇) lorsque 𝑇 →0+ ? À quelle stratégie de décodage cela correspond-il ? Que devient cette distribution lorsque 𝑇 →+∞ ?
### Écoute et analyse qualitative : À l’aide de votre meilleur modèle LSTM sauvegardé (ou après avoir lancé un entraînement plus complet à l’étape 2 ci-dessous), générez 3 partitions de 300 caractères à partir de l’amorce "X:1\nT:Irish Reel\nM:4/4\nL:1/8\nK:D\n" avec trois températures : 𝑇 =0.2 (basse température),𝑇 =0.8 (température modérée), 𝑇 =2.0 (haute température)