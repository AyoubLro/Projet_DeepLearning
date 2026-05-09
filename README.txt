Projet Deep Learning

Auteur


Nom : Ayoub Louraoui
Matiere : Deep Learning
Encadrant : M. Mestari Mohammed
Année : 2025–2026


📌 Description du projet

Ce projet consiste à concevoir, implémenter et comparer plusieurs architectures de deep learning adaptées à différents types de données :

🔵 Données tabulaires → MLP
🟢 Images → CNN
🔴 Données séquentielles → RNN / LSTM / GRU / Seq2Seq

L’objectif est de montrer que chaque type de données nécessite une architecture spécifique pour obtenir des performances optimales.

📂 Contenu du projet
Ayoub_Louraoui_4IADM_G1_Projet_Deep_Learning/
├── projet_deep_learning_complet.py   # Code source principal
├── notebook.ipynb                   # Notebook
├── Rapport.PDF	              # Rapport complet
├── resultats_projet		      # les courbes
├── models/                          # Modèles sauvegardés
│   ├── best_mlp_model.pth
│   ├── best_cnn_model.pth
│   ├── best_gru_model.pth
│   └── best_seq2seq_model.pth
└── README.md                        # Ce fichier

🧠 Partie I – MLP (Données tabulaires)
🎯 Objectif

Classification supervisée avec un perceptron multi-couche (MLP).

⚙️ Dataset
Breast Cancer Wisconsin

🔧 Méthodes testées
nn.Sequential
Classe personnalisée
Initialisations :
Gaussienne
Constante
Xavier


📊 Résultats
Méthode	Accuracy	F1-score
Initialisation Gaussienne	~96%	~0.96
Initialisation Constante	Faible	Mauvaise
Xavier (meilleur)	~97%	~0.97


🧾 Conclusion
MLP performant pour données tabulaires
Sensible à la normalisation
Ne capture pas la structure complexe des données


🖼️ Partie II – CNN (Images)
🎯 Objectif

Classification d’images avec réseaux convolutionnels.

⚙️ Dataset
MNIST

🔧 Méthodes testées
MLP vs CNN
MaxPooling vs AveragePooling
Convolution 1×1

📊 Résultats
Modèle	Accuracy
MLP	~92%
CNN	~98%

🧠 Analyse
CNN exploite :
la localité
le partage des poids
la hiérarchie des features

🧾 Conclusion
CNN largement supérieur au MLP pour images
Padding, stride et pooling influencent fortement les performances

🔄 Partie III – RNN / LSTM / GRU

🎯 Objectif
Modélisation de séquences.


⚙️ Dataset
Dataset synthétique (classification de séquences)

🔧 Modèles testés
RNN
LSTM
GRU

📊 Résultats
Modèle	Accuracy	Observation
RNN	Moyen	Problème de mémoire
LSTM	Élevé	Stable
GRU	Élevé	Rapide

🧠 Analyse
RNN souffre de gradient vanishing
LSTM/GRU résolvent ce problème avec des portes

🔁 Seq2Seq

🎯 Objectif
Transformation d’une séquence en une autre.

🔧 Implémentation
Encodeur GRU
Décodeur GRU
Teacher forcing
Décodage glouton

🧾 Résultat
Le modèle apprend à transformer une séquence (ex: inversion).

📈 Résumé global
Type de données	Modèle optimal
Tabulaire	MLP
Image	CNN
Séquence	RNN / LSTM / GRU

🧪 Installation
pip install torch torchvision torchaudio scikit-learn pandas numpy matplotlib

▶️ Exécution
python projet_deep_learning_complet.py

🎯 Conclusion finale
Le projet démontre que :

Le deep learning ne repose pas sur un modèle unique, mais sur l’adaptation des architectures à la nature des données.

MLP → données plates
CNN → données spatiales
RNN → données temporelles