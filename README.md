# Émulateur U-Net de descente d'échelle de la température (SWIO)

Projet final du cours d'IA (M1 Énergie), groupe 1 : Mourat, Bedier, Fibaque, Techer.

L'objectif est d'apprendre à produire la température à 2 m (`tas`) à 12 km, celle du modèle régional CNRM-ALADIN, sur le sud-ouest de l'océan Indien. Le réseau part de 3 variables à basse résolution (environ 150 km) :

- `hursmin` : humidité relative minimale ;
- `tasmin` : température minimale ;
- `rsds` : rayonnement solaire descendant.

Ces 3 variables viennent soit d'ALADIN dégradé (cadre parfait), soit du modèle global CNRM-ESM2-1 (cadre forcé par le GCM). Dans les deux cas, elles sont réinterpolées sur la grille 12 km avant d'entrer dans le U-Net.

## Installation (Python 3.14)

TensorFlow n'existe pas encore pour Python 3.15 : il faut donc utiliser Python 3.14 (ou une version entre 3.11 et 3.14).

Sur Mac :

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Sur Windows (PowerShell) :

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dans VS Code, il faut ensuite choisir l'interpréteur `.venv` avec « Python: Select Interpreter » (`Cmd/Ctrl+Shift+P`).

## Téléchargement des données

Le script demande les identifiants du serveur THREDDS au lancement. Ils ne doivent **jamais** être écrits dans le code ni poussés sur GitHub.

```bash
python thredds_download.py --var tas hursmin tasmin rsds
```

Les fichiers sont rangés dans `data/SWIO12/` (RCM, 12 km : 4 fichiers) et `data/ESM21/` (GCM, environ 150 km : 3 fichiers), soit environ 7 Go. Le dossier `data/` est ignoré par git. En cas de coupure, il suffit de relancer la même commande : le téléchargement reprend là où il s'était arrêté.

## Découpage des données

| Jeu          | Passé     | Futur (SSP3-7.0) |
|--------------|-----------|------------------|
| Entraînement | 1995-1997 | 2015-2017        |
| Validation   | 1998      | 2018             |
| Test         | 1999      | 2019             |

## Lancement

Essai rapide de toute la chaîne (quelques minutes, peu de jours et 2 époques) :

```bash
python projet1.py --rapide
```

Projet complet :

```bash
python projet1.py
```

Le programme suit les étapes de la feuille de route :

1. préparation des données (environ 2 min, faite une seule fois et enregistrée dans `data/prep1/`, soit environ 8 Go) ;
2. construction du U-Net (Keras) ;
3. entraînement dans le cadre parfait (MSE, Adam, early stopping, sauvegarde du meilleur modèle) ;
4. prédiction sur le test dans les deux cadres ;
5. évaluation : courbes d'apprentissage, PDF, distance de Wasserstein et biais saisonniers DJF et JJA, en comparant 1999 et 2019.

L'entraînement complet est long (environ 8 h sur le processeur d'un Mac M4). Si le fichier `resultats1/meilleur_unet.keras` et `resultats1/historique.json` existent déjà, le programme recharge le modèle au lieu de le réentraîner. Pour forcer un nouvel entraînement :

```bash
python projet1.py --reentrainer
```

## Résultats

Les figures et les métriques sont enregistrées dans `resultats1/` :

- `courbes_apprentissage.png` : pertes d'entraînement et de validation (cadre parfait) ;
- `pdf_tas.png` : densités de probabilité de tas en 1999 et 2019 ;
- `wasserstein.png` : distance de Wasserstein pixel par pixel ;
- `biais_saisonniers_parfait.png` et `biais_saisonniers_gcm.png` : biais DJF et JJA ;
- `exemple_jour.png` : comparaison sur un jour de 2019 ;
- `metriques.csv` : RMSE, biais moyen, distance de Wasserstein et biais saisonniers pour chaque cadre et chaque période.

Le modèle `meilleur_unet.keras` n'est pas poussé sur GitHub (fichier ignoré par git). Il se partage directement entre les membres du groupe.