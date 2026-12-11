# Émulateur U-Net de descente d'échelle de la température (SWIO)

Projet final du cours d'IA (M1 Énergie), groupe 1 : Mourat, Bedier, Fibaque, Techer.

L'objectif est d'apprendre à produire la température à 2 m (`tas`) à 12 km, celle du modèle régional CNRM-ALADIN, sur le sud-ouest de l'océan Indien. Le réseau part de 3 variables à basse résolution (environ 150 km) :

- `hursmin` : humidité relative minimale ;
- `tasmin` : température minimale ;
- `rsds` : rayonnement solaire descendant.

Ces 3 variables viennent soit d'ALADIN dégradé (cadre parfait), soit du modèle global CNRM-ESM2-1 (cadre forcé par le GCM).

## Installation (Python 3.14)

TensorFlow n'existe pas encore pour Python 3.15.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Téléchargement des données

Le script demande les identifiants du serveur THREDDS au lancement. Ils ne doivent **jamais** être écrits dans le code ni poussés sur GitHub.

```bash
python thredds_download.py --var tas hursmin tasmin rsds
```

Les fichiers sont rangés dans `data/SWIO12/` (RCM, 12 km) et `data/ESM21/` (GCM, environ 150 km), soit environ 7 Go. Le dossier `data/` est ignoré par git.

## Découpage des données

| Jeu          | Passé     | Futur (SSP3-7.0) |
|--------------|-----------|------------------|
| Entraînement | 1995-1997 | 2015-2017        |
| Validation   | 1998      | 2018             |
| Test         | 1999      | 2019             |

## Lancement

```bash
python projet.py
```
