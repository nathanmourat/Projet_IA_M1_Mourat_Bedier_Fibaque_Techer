# Émulateur U-Net de descente d'échelle de la température (SWIO)

Projet final du cours d'IA (M1 Énergie) : Mourat, Bedier, Fibaque, Techer.

Le but est d'apprendre à passer de la température `tas` du modèle global CNRM-ESM2-1 (environ 150 km) à celle du modèle régional CNRM-ALADIN (12 km), sur le sud-ouest de l'océan Indien. Les variables `hursmin`, `tasmin` et `rsds` sont aussi téléchargées : humidité relative minimale, température minimale et rayonnement solaire.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Téléchargement des données

Il faut des identifiants pour le serveur THREDDS de l'université. Ils ne doivent **jamais** être écrits dans le code ni poussés sur GitHub. Le script les demande au lancement, ou les lit dans des variables d'environnement :

```bash
export THREDDS_USER="..."
export THREDDS_PASS="..."
python thredds_data_download.py
```

Par défaut, le script télécharge `tas`, `hursmin`, `tasmin` et `rsds` pour les périodes 1995-2004 (historical) et 2015-2024 (ssp370), découpées sur la zone SWIO. Il range un fichier par an dans `data/<variable>/<experience>/`, pour environ 6 Go au total. Le dossier `data/` est ignoré par git.

## Découpage des données

| Jeu        | Passé     | Futur (SSP3-7.0) |
|------------|-----------|------------------|
| Entraînement | 1995-2000 | 2015-2020      |
| Validation | 2001-2002 | 2021-2022        |
| Test       | 2003-2004 | 2023-2024        |

Remarque : sur le serveur, les fichiers régionaux SSP3-7.0 viennent du modèle ALADIN64, et ceux de la période historique d'ALADIN63.
