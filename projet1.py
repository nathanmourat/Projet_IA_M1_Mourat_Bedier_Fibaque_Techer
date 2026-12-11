"""
Projet final : émulateur U-Net de descente d'échelle de la température à 2 m (tas) sur le SWIO.
Groupe 1 : Mourat, Bedier, Fibaque, Techer (M1 Énergie).

L'objectif de ce programme est de produire tas à 12 km à partir de trois variables à basse
résolution (~150 km), qui sont pour notre groupe hursmin, tasmin et rsds. Le programme suit
les étapes de la feuille de route, dans l'ordre :
    1. chargement des bibliothèques et des paramètres ;
    2. préparation des données (domaine SWIO, calendrier commun, dégradation, interpolation) ;
    3. chargement des données préparées et normalisation ;
    4. construction du U-Net ;
    5. entraînement dans le cadre parfait ;
    6. prédiction sur le test dans les deux cadres ;
    7. évaluation (PDF, distance de Wasserstein, biais saisonniers DJF et JJA).

Les deux cadres d'évaluation sont les suivants :
    - cadre parfait : les entrées sont les variables d'ALADIN dégradées à ~150 km ;
    - cadre GCM : les entrées sont les variables de CNRM-ESM2-1 à leur résolution native.
Dans les deux cas, les entrées sont réinterpolées sur la grille 12 km et la cible est tas
d'ALADIN à 12 km. Le découpage temporel est le suivant : entraînement 1995-1997 et 2015-2017,
validation 1998 et 2018, test 1999 et 2019.

Le programme se lance depuis la racine du dépôt, après le téléchargement des données :
    python thredds_download.py --var tas hursmin tasmin rsds
    python projet1.py                 # tout le projet
    python projet1.py --rapide        # essai rapide (peu de jours, 2 époques)
    python projet1.py --reentrainer   # refait l'entraînement même si un modèle existe déjà

Les étapes longues sont gardées en mémoire sur le disque : la préparation (data/prep1/) et le
modèle entraîné (resultats1/meilleur_unet.keras) ne sont refaits que s'ils n'existent pas encore.
Dans VS Code, les blocs "# %%" peuvent aussi être exécutés un par un, comme les cellules d'un notebook.
"""

# %% 1. Bibliothèques et paramètres
# Nous utilisons les bibliothèques demandées dans la feuille de route : xarray pour lire les
# fichiers NetCDF, numpy et scipy pour les calculs, Keras pour le U-Net et matplotlib pour les figures.
import argparse
import glob
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # réduit les messages techniques de TensorFlow

import matplotlib
matplotlib.use("Agg")                                 # les figures sont enregistrées en PNG au lieu d'être affichées
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy import sparse
from scipy.ndimage import distance_transform_edt

import keras
from keras import layers

# Options de lancement, qui permettent par exemple de faire un essai rapide avant le vrai entraînement
parser = argparse.ArgumentParser()
parser.add_argument("--rapide", action="store_true", help="essai rapide de toute la chaine")
parser.add_argument("--reentrainer", action="store_true", help="ignore le modele deja sauvegarde")
parser.add_argument("--epoques", type=int, default=40, help="nombre maximal d'epoques")
ARGS, _ = parser.parse_known_args()                   # parse_known_args : fonctionne aussi dans VS Code

VARS_ENTREE = ["hursmin", "tasmin", "rsds"]          # les 3 variables attribuées au groupe 1
CIBLE = "tas"                                         # la variable à reconstruire à 12 km
PREP = "data/prep1"                                   # données préparées (ignorées par git)
SORTIES = "resultats1_rapide" if ARGS.rapide else "resultats1"   # figures, métriques et modèle
CADRES = ["parfait", "gcm"]                           # les deux cadres d'évaluation
JEUX = ["train", "val", "test"]                       # entraînement, validation et test

# Découpage temporel de la feuille de route : chaque année appartient à un seul ensemble.
# Chaque ensemble contient à la fois une période passée et une période future, ce qui permet
# de vérifier si l'émulateur reste correct quand le climat se réchauffe.
ANNEES = {
    "train": [1995, 1996, 1997, 2015, 2016, 2017],
    "val":   [1998, 2018],
    "test":  [1999, 2019],
}
PERIODES_TEST = {"passe (1999)": 1999, "futur (2019)": 2019}   # comparées pour chaque métrique

# La grille 12 km fait 243 x 373 points. Nous la recadrons à 240 x 368 (on enlève quelques
# points sur les bords), car le U-Net divise la taille par 2 à chacun de ses 4 niveaux :
# il faut donc des dimensions divisibles par 16 (240 = 16 x 15 et 368 = 16 x 23).
CROP = (slice(1, 241), slice(2, 370))

keras.utils.set_random_seed(42)                       # même tirage aléatoire à chaque lancement (reproductibilité)
os.makedirs(SORTIES, exist_ok=True)


def fichier(dossier, var):
    """Renvoie le chemin du fichier d'une variable, produit par thredds_download.py
    (historique et SSP3-7.0 déjà collés dans un seul fichier)."""
    f = sorted(glob.glob(f"data/{dossier}/{var}_*historical-ssp370*.nc"))
    if not f:
        raise FileNotFoundError(f"Pas de fichier data/{dossier}/{var}_*.nc : lancer thredds_download.py")
    return f[0]


# Petites fonctions qui donnent l'année et le mois de chaque jour, utilisées pour le découpage
# en ensembles et pour les saisons DJF et JJA.
def annees_de(temps):
    return np.asarray(temps).astype("datetime64[Y]").astype(int) + 1970


def mois_de(temps):
    return np.asarray(temps).astype("datetime64[M]").astype(int) % 12 + 1


# %% 2. Préparation des données (faite une seule fois, environ 2 min)
# Cette partie construit, pour chaque jour, la cible (tas à 12 km) et les entrées des deux cadres.
# Les résultats sont enregistrés dans data/prep1/, ce qui évite de tout refaire à chaque lancement.
def boucher_trous(v):
    """Les fichiers ALADIN contiennent quelques pixels manquants (3 jours en 1999 et 4 jours
    en 2016, avec au plus 3 pixels par jour). Nous les remplaçons par la moyenne du même pixel
    sur les jours voisins (5 jours avant et 5 jours après), ce qui évite d'avoir des NaN
    dans l'entraînement."""
    for t, i, j in zip(*np.where(np.isnan(v))):
        v[t, i, j] = np.nanmean(v[max(t - 5, 0):t + 6, i, j])
    return v


def preparer_donnees():
    t0 = time.time()
    os.makedirs(PREP, exist_ok=True)

    # --- Grille 12 km (ALADIN) et calendrier commun ---
    # Premièrement, nous récupérons la grille 12 km dans le fichier de tas. Ensuite, nous gardons
    # uniquement les jours présents dans tous les fichiers (alignement des calendriers).
    ds_tas = xr.open_dataset(fichier("SWIO12", CIBLE))
    lat12, lon12 = ds_tas.lat.values, ds_tas.lon.values        # (243, 373)
    temps = ds_tas.time.dt.floor("D").values
    for dossier, variables in [("SWIO12", VARS_ENTREE), ("ESM21", VARS_ENTREE)]:
        for v in variables:
            temps = np.intersect1d(temps, xr.open_dataset(fichier(dossier, v)).time.dt.floor("D").values)
    temps = temps[np.isin(annees_de(temps), sum(ANNEES.values(), []))]
    print(f"{len(temps)} jours communs a ALADIN et CNRM-ESM2-1")

    # --- Grille du GCM, restreinte au SWIO ---
    # Le fichier du GCM couvre toute la Terre. Nous gardons seulement les mailles autour du
    # domaine ALADIN, avec une marge de 3° qui sert à l'interpolation sur les bords.
    marge = 3.0
    boite = dict(lat=slice(lat12.min() - marge, lat12.max() + marge),
                 lon=slice(lon12.min() - marge, lon12.max() + marge))
    grille_gcm = xr.open_dataset(fichier("ESM21", VARS_ENTREE[0]))[VARS_ENTREE[0]].sel(**boite)
    latG, lonG = grille_gcm.lat.values, grille_gcm.lon.values
    nG = len(latG) * len(lonG)
    print(f"Grille GCM sur le SWIO : {len(latG)} x {len(lonG)} mailles")

    # --- Dégradation 12 km -> ~150 km (cadre parfait) ---
    # Chaque point 12 km est rattaché à la maille du GCM qui le contient, puis nous faisons la
    # moyenne de tous les points d'une même maille. Le résultat est donc sur la même grille que
    # le GCM, ce qui rend les deux cadres comparables. La matrice creuse A contient ces moyennes
    # et permet de faire le calcul d'un coup pour tous les jours.
    def bords(c):
        """Limites des mailles à partir de leurs centres."""
        m = (c[1:] + c[:-1]) / 2
        return np.concatenate([[c[0] - (m[0] - c[0])], m, [c[-1] + (c[-1] - m[-1])]])

    iy = np.digitize(lat12.ravel(), bords(latG)) - 1
    ix = np.digitize(lon12.ravel(), bords(lonG)) - 1
    A = sparse.csr_matrix((np.ones(iy.size), (iy * len(lonG) + ix, np.arange(iy.size))),
                          shape=(nG, iy.size))
    n_par_maille = np.asarray(A.sum(axis=1)).ravel()
    A = sparse.diags(1 / np.maximum(n_par_maille, 1)) @ A
    vide = (n_par_maille == 0).reshape(len(latG), len(lonG))
    # Les mailles de la marge ne contiennent aucun point ALADIN : elles prennent la valeur
    # de la maille pleine la plus proche.
    _, (pi, pj) = distance_transform_edt(vide, return_indices=True)

    def vers_150km(x12):
        """Passe un champ ALADIN (T, 243, 373) sur la grille du GCM (T, lat, lon)."""
        T = x12.shape[0]
        g = (A @ x12.reshape(T, -1).T).T.reshape(T, len(latG), len(lonG))
        return g[:, pi, pj]

    # --- Réinterpolation sur la grille 12 km (les deux cadres) ---
    # Comme le demande la feuille de route, les entrées à ~150 km sont réinterpolées sur la
    # grille 12 km. Nous utilisons une interpolation bilinéaire, c'est-à-dire que chaque point
    # 12 km est une moyenne pondérée des 4 mailles du GCM qui l'entourent. Les poids (wy, wx)
    # sont calculés une seule fois, puis la même opération sert pour les deux cadres.
    lat_c, lon_c = lat12[CROP], lon12[CROP]
    fy = np.interp(lat_c, latG, np.arange(len(latG)))
    fx = np.interp(lon_c, lonG, np.arange(len(lonG)))
    y0 = np.clip(np.floor(fy).astype(int), 0, len(latG) - 2); wy = (fy - y0).astype(np.float32)
    x0 = np.clip(np.floor(fx).astype(int), 0, len(lonG) - 2); wx = (fx - x0).astype(np.float32)

    def vers_12km(g):
        """Passe un champ de la grille du GCM (T, lat, lon) à la grille 12 km recadrée (T, 240, 368)."""
        return ((1 - wy) * (1 - wx) * g[:, y0, x0] + (1 - wy) * wx * g[:, y0, x0 + 1]
                + wy * (1 - wx) * g[:, y0 + 1, x0] + wy * wx * g[:, y0 + 1, x0 + 1])

    # --- Fichiers de sortie ---
    # Les tableaux sont créés directement sur le disque (open_memmap) et remplis année par année.
    # Les données complètes font environ 8 Go, ce qui ne tiendrait pas facilement en mémoire.
    # Les entrées sont rangées sous la forme (jour, y, x, variable).
    H, W = lat_c.shape
    n_jours = {nom: int(np.isin(annees_de(temps), an).sum()) for nom, an in ANNEES.items()}
    sorties = {}
    for nom in JEUX:
        np.save(f"{PREP}/{nom}_temps.npy", temps[np.isin(annees_de(temps), ANNEES[nom])])
        sorties[nom, "cible"] = np.lib.format.open_memmap(
            f"{PREP}/{nom}_cible.npy", "w+", np.float32, (n_jours[nom], H, W))
        for cadre in CADRES:
            sorties[nom, cadre] = np.lib.format.open_memmap(
                f"{PREP}/{nom}_{cadre}.npy", "w+", np.float32, (n_jours[nom], H, W, len(VARS_ENTREE)))

    # Position de chaque année dans son ensemble (par exemple 2015 vient après 1995-1997 dans le train)
    place = {}
    for nom, an in ANNEES.items():
        debut = 0
        for a in an:
            n = int((annees_de(temps) == a).sum())
            place[a] = (nom, slice(debut, debut + n))
            debut += n

    # Pour la normalisation, nous additionnons les valeurs et leurs carrés au fur et à mesure,
    # uniquement sur les années d'entraînement. On en déduit ensuite la moyenne et l'écart-type
    # sans avoir à recharger toutes les données.
    somme = {k: np.zeros(len(VARS_ENTREE) if k != "cible" else 1) for k in ["parfait", "gcm", "cible"]}
    somme2 = {k: np.zeros_like(v) for k, v in somme.items()}
    n_train = 0

    def cumuler(cle, c, x, a):
        if a in ANNEES["train"]:
            somme[cle][c] += x.sum(dtype=np.float64)
            somme2[cle][c] += (x.astype(np.float64) ** 2).sum()

    # --- Cible : tas d'ALADIN à 12 km ---
    da = ds_tas[CIBLE]
    da = da.assign_coords(time=da.time.dt.floor("D"))
    for a, (nom, s) in place.items():
        x = boucher_trous(da.sel(time=temps[annees_de(temps) == a]).values.astype(np.float32))
        x = x[(slice(None),) + CROP]
        sorties[nom, "cible"][s] = x
        cumuler("cible", 0, x, a)
        if a in ANNEES["train"]:
            n_train += x.size
    print(f"  cible {CIBLE} ok ({time.time() - t0:.0f} s)")

    # --- Entrées des deux cadres ---
    # Pour chaque variable, nous construisons en même temps l'entrée du cadre parfait (ALADIN
    # dégradé puis réinterpolé) et celle du cadre GCM (CNRM-ESM2-1 réinterpolé).
    for c, v in enumerate(VARS_ENTREE):
        rcm = xr.open_dataset(fichier("SWIO12", v))[v]
        rcm = rcm.assign_coords(time=rcm.time.dt.floor("D"))
        gcm = xr.open_dataset(fichier("ESM21", v))[v].sel(**boite)
        gcm = gcm.assign_coords(time=gcm.time.dt.floor("D")).sel(time=temps).load()
        for a, (nom, s) in place.items():
            jours = temps[annees_de(temps) == a]
            x12 = boucher_trous(rcm.sel(time=jours).values.astype(np.float32))
            parfait = vers_12km(vers_150km(x12)).astype(np.float32)          # ALADIN dégradé
            forcage = vers_12km(gcm.sel(time=jours).values.astype(np.float32))  # CNRM-ESM2-1
            sorties[nom, "parfait"][s, :, :, c] = parfait
            sorties[nom, "gcm"][s, :, :, c] = forcage
            cumuler("parfait", c, parfait, a)
            cumuler("gcm", c, forcage, a)
        print(f"  entree {v} ok ({time.time() - t0:.0f} s)")

    # Vérification finale : il ne doit plus rester aucune valeur manquante
    for arr in sorties.values():
        if np.isnan(arr).any():
            raise ValueError("Il reste des valeurs manquantes apres la preparation")
        arr.flush()

    # --- Normalisation ---
    # La moyenne et l'écart-type sont calculés uniquement sur l'ensemble d'entraînement, pour
    # ne donner au modèle aucune information sur la validation ni sur le test. Pour les entrées,
    # nous utilisons les statistiques du cadre parfait, car c'est dans ce cadre que le U-Net est
    # entraîné. Les entrées du GCM sont normalisées avec ces mêmes valeurs : si on les normalisait
    # avec leurs propres statistiques, on effacerait une partie des biais du GCM, alors que
    # l'objectif du cadre GCM est justement de voir comment le modèle réagit à ces biais.
    n_ent = n_train                                     # même nombre de pixels pour chaque variable
    stats = {}
    for k in somme:
        moy = somme[k] / n_ent
        stats[k] = {"moy": moy.tolist(), "ecart": np.sqrt(somme2[k] / n_ent - moy ** 2).tolist()}
    stats["variables"] = VARS_ENTREE
    with open(f"{PREP}/normalisation.json", "w") as f:
        json.dump(stats, f, indent=2)
    # Coordonnées 2D de la grille 12 km recadrée, qui servent à tracer les cartes
    np.save(f"{PREP}/lat12.npy", lat_c)
    np.save(f"{PREP}/lon12.npy", lon_c)
    print(f"Preparation terminee en {(time.time() - t0) / 60:.1f} min")


# La préparation n'est lancée que si elle n'a pas déjà été faite
if not os.path.exists(f"{PREP}/normalisation.json"):
    print("Preparation des donnees (une seule fois)...")
    preparer_donnees()


# %% 3. Chargement des données préparées
# Avec mmap_mode="r", les tableaux restent sur le disque et ne sont lus qu'au moment où on en
# a besoin, ce qui permet d'économiser la mémoire vive.
donnees = {nom: {k: np.load(f"{PREP}/{nom}_{k}.npy", mmap_mode="r")
                 for k in ["temps", "cible"] + CADRES} for nom in JEUX}
with open(f"{PREP}/normalisation.json") as f:
    STATS = json.load(f)
MOY_X = np.array(STATS["parfait"]["moy"], np.float32)
ECART_X = np.array(STATS["parfait"]["ecart"], np.float32)
MOY_Y, ECART_Y = STATS["cible"]["moy"][0], STATS["cible"]["ecart"][0]
lat12, lon12 = np.load(f"{PREP}/lat12.npy"), np.load(f"{PREP}/lon12.npy")

# Petit résumé dans le terminal : nombre de jours de chaque ensemble et statistiques des entrées.
# La comparaison parfait / GCM donne déjà une idée des biais du GCM (par exemple sur hursmin).
for nom, d in donnees.items():
    t = d["temps"]
    print(f"{nom:<6} {d['cible'].shape[0]:5d} jours  {str(t[0])[:10]} -> {str(t[-1])[:10]}")
print(f"Cible {CIBLE} (train) : moyenne {MOY_Y:.2f} K, ecart-type {ECART_Y:.2f} K")
for c, v in enumerate(VARS_ENTREE):
    print(f"Entree {v:<8} (train) : parfait {STATS['parfait']['moy'][c]:8.2f} +- {STATS['parfait']['ecart'][c]:6.2f}"
          f" | GCM {STATS['gcm']['moy'][c]:8.2f} +- {STATS['gcm']['ecart'][c]:6.2f}")


def normaliser_x(x):
    """Normalise les entrées avec la moyenne et l'écart-type de l'entraînement."""
    return (np.asarray(x, np.float32) - MOY_X) / ECART_X


def en_celsius(y_norm):
    """Remet la sortie du U-Net (normalisée) en degrés Celsius."""
    return np.asarray(y_norm) * ECART_Y + MOY_Y - 273.15


class Lots(keras.utils.PyDataset):
    """Fournit au U-Net les données par lots de 16 jours (entrées et cible normalisées).
    Les jours sont lus sur le disque au fur et à mesure, ce qui évite de charger les 8 Go
    en mémoire. Pour l'entraînement, l'ordre des jours est mélangé à chaque époque."""

    def __init__(self, x, y, taille_lot=16, melanger=False, pas=1, **kw):
        super().__init__(**kw)
        self.x, self.y, self.taille, self.melanger = x, y, taille_lot, melanger
        self.indices = np.arange(0, len(x), pas)        # pas > 1 : un jour sur « pas » (mode rapide)
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.taille))

    def __getitem__(self, i):
        idx = np.sort(self.ordre[i * self.taille:(i + 1) * self.taille])
        xb = normaliser_x(self.x[idx])
        yb = (np.asarray(self.y[idx], np.float32) - MOY_Y) / ECART_Y
        return xb, yb[..., None]

    def on_epoch_end(self):
        self.ordre = np.random.permutation(self.indices) if self.melanger else self.indices


# %% 4. Modèle U-Net (encodeur, décodeur, connexions de saut)
# Le U-Net est composé de deux parties. L'encodeur réduit la taille de l'image à chaque niveau
# pour repérer des structures de plus en plus grandes. Ensuite, le décodeur remonte jusqu'à la
# résolution 12 km. Les connexions de saut recopient les sorties de l'encodeur dans le décodeur,
# ce qui permet de retrouver les détails fins perdus pendant la réduction.
def bloc_conv(x, n):
    """Deux convolutions 3x3, chacune suivie d'une normalisation par lot et d'une activation ReLU."""
    for _ in range(2):
        x = layers.Conv2D(n, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return x


@keras.saving.register_keras_serializable(package="projet1")
class CartesApprises(layers.Layer):
    """Ajoute à l'entrée 4 cartes fixes (240 x 368) dont les valeurs sont apprises pendant
    l'entraînement. Les entrées à ~150 km ne contiennent ni le relief ni le trait de côte à
    12 km, alors que ce sont eux qui expliquent une grande partie des détails de tas (par
    exemple les hauts plateaux de Madagascar, plus froids). Ces cartes permettent donc au
    U-Net de mémoriser ces détails, qui sont les mêmes tous les jours. Les seules données
    d'entrée restent les 3 variables du groupe. Lors d'un premier essai rapide, cet ajout a
    fait passer la RMSE de 2,2 K à 1,8 K."""

    def __init__(self, n_cartes=4, **kw):
        super().__init__(**kw)
        self.n_cartes = n_cartes

    def build(self, forme):
        self.cartes = self.add_weight(shape=(1, forme[1], forme[2], self.n_cartes),
                                      initializer="zeros", name="cartes")

    def call(self, x):
        cartes = keras.ops.zeros_like(x[..., :1]) + self.cartes    # mêmes cartes pour chaque jour du lot
        return keras.ops.concatenate([x, cartes], axis=-1)

    def get_config(self):
        return {**super().get_config(), "n_cartes": self.n_cartes}


def construire_unet(forme, filtres=(16, 32, 64, 128)):
    """Construit le U-Net à 4 niveaux. Le nombre de filtres double à chaque niveau
    (16, 32, 64 puis 128), pendant que la taille de l'image est divisée par 2."""
    entree = keras.Input(shape=forme)
    x, sauts = CartesApprises(4)(entree), []
    for n in filtres:                                   # encodeur : la résolution est divisée par 2
        x = bloc_conv(x, n)
        sauts.append(x)
        x = layers.MaxPooling2D(2)(x)
    x = bloc_conv(x, 2 * filtres[-1])                   # goulot (15 x 23 points, 256 filtres)
    for n, saut in zip(reversed(filtres), reversed(sauts)):   # décodeur : la résolution est multipliée par 2
        x = layers.Conv2DTranspose(n, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, saut])             # connexion de saut
        x = bloc_conv(x, n)
    sortie = layers.Conv2D(1, 1, activation="linear")(x)     # une seule sortie : tas normalisée
    return keras.Model(entree, sortie, name="unet")


# La perte est l'erreur quadratique moyenne (MSE) et l'optimiseur est Adam, comme dans la feuille de route
H, W = lat12.shape
modele = construire_unet((H, W, len(VARS_ENTREE)))
modele.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
print(f"U-Net : {modele.count_params():,} parametres, entree {H}x{W}x{len(VARS_ENTREE)}")


# %% 5. Entraînement dans le cadre parfait
# Le U-Net apprend sur les années d'entraînement et il est évalué à chaque époque sur les années
# de validation. Trois outils de Keras suivent cet apprentissage :
#   - ModelCheckpoint enregistre le modèle chaque fois que la perte de validation s'améliore ;
#   - EarlyStopping arrête l'entraînement si la validation ne s'améliore plus pendant 8 époques
#     (cela évite le sur-apprentissage) ;
#   - ReduceLROnPlateau divise le pas d'apprentissage par 2 après 4 époques sans progrès.
# Si un modèle existe déjà, il est simplement rechargé, ce qui évite de refaire plusieurs heures de calcul.
CHEMIN_MODELE = f"{SORTIES}/meilleur_unet.keras"
CHEMIN_HISTO = f"{SORTIES}/historique.json"
pas = 8 if ARGS.rapide else 1                          # mode rapide : un jour sur 8 seulement
epoques = 2 if ARGS.rapide else ARGS.epoques

if ARGS.reentrainer or not (os.path.exists(CHEMIN_MODELE) and os.path.exists(CHEMIN_HISTO)):
    lots_train = Lots(donnees["train"]["parfait"], donnees["train"]["cible"], melanger=True, pas=pas)
    lots_val = Lots(donnees["val"]["parfait"], donnees["val"]["cible"], pas=pas)
    rappels = [
        keras.callbacks.ModelCheckpoint(CHEMIN_MODELE, monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]
    t0 = time.time()
    histo = modele.fit(lots_train, validation_data=lots_val, epochs=epoques, callbacks=rappels, verbose=2)
    print(f"Entrainement termine en {(time.time() - t0) / 60:.1f} min")
    historique = {k: [float(v) for v in vals] for k, vals in histo.history.items()}
    with open(CHEMIN_HISTO, "w") as f:
        json.dump(historique, f, indent=2)
else:
    print(f"Modele deja entraine : chargement de {CHEMIN_MODELE}")
    with open(CHEMIN_HISTO) as f:
        historique = json.load(f)

modele = keras.models.load_model(CHEMIN_MODELE)       # meilleur modèle (plus petite perte de validation)

# Courbes d'apprentissage et de validation (cadre parfait uniquement, comme demandé).
# Si la courbe de validation remonte alors que celle d'entraînement continue de baisser,
# c'est le signe d'un sur-apprentissage. Le trait gris indique l'époque du modèle gardé.
fig, ax = plt.subplots(figsize=(6, 4))
ep = np.arange(1, len(historique["loss"]) + 1)
ax.plot(ep, historique["loss"], label="entrainement")
ax.plot(ep, historique["val_loss"], label="validation")
meilleure = int(np.argmin(historique["val_loss"])) + 1
ax.axvline(meilleure, color="grey", ls="--", lw=1, label=f"meilleur modele (epoque {meilleure})")
ax.set_yscale("log")
ax.set_xlabel("epoque")
ax.set_ylabel("MSE (tas normalisee)")
ax.set_title("Courbes d'apprentissage - cadre parfait")
ax.legend()
fig.tight_layout()
fig.savefig(f"{SORTIES}/courbes_apprentissage.png", dpi=150)
plt.close(fig)


# %% 6. Prédiction sur le test dans les deux cadres
# Le même modèle, entraîné dans le cadre parfait, est appliqué aux entrées des deux cadres.
# Dans le cadre GCM, il reçoit donc des données qu'il n'a jamais vues pendant l'entraînement,
# ce qui permet de tester sa transférabilité aux sorties réelles du GCM.
def predire(x, taille_lot=16):
    """Applique le U-Net par lots de 16 jours et renvoie tas en degrés Celsius."""
    sortie = np.empty(x.shape[:3], np.float32)
    for i in range(0, len(x), taille_lot):
        sortie[i:i + taille_lot] = modele.predict_on_batch(normaliser_x(x[i:i + taille_lot]))[..., 0]
    return en_celsius(sortie)


test = donnees["test"]
t_test = np.asarray(test["temps"])
if ARGS.rapide:                                        # mode rapide : un jour sur 5 seulement
    garde = np.asarray(t_test).astype("datetime64[D]").astype(int) % 5 == 0
else:
    garde = np.ones(len(t_test), bool)
t_test = t_test[garde]
verite = np.asarray(test["cible"])[garde] - 273.15    # référence : tas d'ALADIN à 12 km, en °C
pred = {cadre: predire(np.asarray(test[cadre])[garde]) for cadre in CADRES}
print("Prediction terminee :", {k: v.shape for k, v in pred.items()})


# %% 7. Évaluation : PDF, distance de Wasserstein spatiale, biais saisonniers DJF et JJA
# Chaque métrique est calculée pour les deux cadres et séparément pour le test passé (1999)
# et le test futur (2019). DJF correspond à l'été austral (décembre, janvier, février) et JJA
# à l'hiver austral (juin, juillet, août). À savoir que le test ne contient qu'une année par
# période : le DJF de 1999 regroupe donc janvier, février et décembre 1999.
NOMS = {"parfait": "U-Net cadre parfait", "gcm": "U-Net cadre GCM"}
SAISONS = {"DJF": [12, 1, 2], "JJA": [6, 7, 8]}
annee_test, mois_test = annees_de(t_test), mois_de(t_test)


def wasserstein_par_pixel(a, b):
    """Distance de Wasserstein W1 entre les distributions journalières de a et de b, calculée
    pixel par pixel. Elle mesure l'écart entre deux distributions en kelvins, sans tenir compte
    de l'ordre des jours. Comme les deux séries ont le même nombre de jours, W1 est simplement
    la moyenne des écarts entre les valeurs triées."""
    return np.mean(np.abs(np.sort(a, axis=0) - np.sort(b, axis=0)), axis=0)


def biais_saisonnier(p, v, mois, saison):
    """Carte du biais moyen sur une saison : moyenne du U-Net moins moyenne d'ALADIN."""
    m = np.isin(mois, SAISONS[saison])
    return p[m].mean(axis=0) - v[m].mean(axis=0)


def carte(ax, champ, titre, **kw):
    """Trace un champ 12 km en longitude / latitude, utilisée pour toutes les cartes."""
    im = ax.pcolormesh(lon12, lat12, champ, shading="auto", **kw)
    ax.set_title(titre, fontsize=9)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    return im


# --- Tableau de métriques sur tout le domaine ---
# Pour chaque cadre et chaque période, nous calculons la RMSE, le biais moyen, la distance de
# Wasserstein moyenne et le biais saisonnier moyen (en valeur absolue). Le tableau est affiché
# dans le terminal et enregistré dans metriques.csv pour le rapport.
lignes = []
wass, biais = {}, {}
for cadre in CADRES:
    for periode, an in PERIODES_TEST.items():
        m = annee_test == an
        p, v = pred[cadre][m], verite[m]
        wass[cadre, periode] = wasserstein_par_pixel(p, v)
        for s in SAISONS:
            biais[cadre, periode, s] = biais_saisonnier(p, v, mois_test[m], s)
        lignes.append({
            "cadre": cadre, "periode": periode,
            "RMSE (K)": float(np.sqrt(np.mean((p - v) ** 2))),
            "biais moyen (K)": float(np.mean(p - v)),
            "W1 moyen (K)": float(wass[cadre, periode].mean()),
            "|biais| DJF (K)": float(np.abs(biais[cadre, periode, "DJF"]).mean()),
            "|biais| JJA (K)": float(np.abs(biais[cadre, periode, "JJA"]).mean()),
        })

colonnes = list(lignes[0])
with open(f"{SORTIES}/metriques.csv", "w") as f:
    f.write(";".join(colonnes) + "\n")
    for l in lignes:
        f.write(";".join(f"{l[c]:.3f}" if isinstance(l[c], float) else l[c] for c in colonnes) + "\n")
print("\n" + " | ".join(f"{c:>15}" for c in colonnes))
for l in lignes:
    print(" | ".join(f"{l[c]:>15.3f}" if isinstance(l[c], float) else f"{l[c]:>15}" for c in colonnes))

# --- PDF de tas (tous les pixels et tous les jours), passé et futur ---
# Cette figure montre si le U-Net reproduit bien la distribution de tas, en particulier les
# valeurs froides (relief) et les valeurs chaudes, qui sont les plus difficiles à retrouver.
classes = np.linspace(min(verite.min(), *(p.min() for p in pred.values())),
                      max(verite.max(), *(p.max() for p in pred.values())), 200)
centres = (classes[1:] + classes[:-1]) / 2
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (periode, an) in zip(axes, PERIODES_TEST.items()):
    m = annee_test == an
    ax.plot(centres, np.histogram(verite[m], classes, density=True)[0], "k", lw=2, label="ALADIN 12 km (reference)")
    for cadre, couleur in zip(CADRES, ["tab:blue", "tab:red"]):
        ax.plot(centres, np.histogram(pred[cadre][m], classes, density=True)[0], color=couleur, label=NOMS[cadre])
    ax.set_title(f"PDF de tas - test {periode}")
    ax.set_xlabel("tas (degres C)")
    ax.legend(fontsize=8)
axes[0].set_ylabel("densite de probabilite")
fig.tight_layout()
fig.savefig(f"{SORTIES}/pdf_tas.png", dpi=150)
plt.close(fig)

# --- Cartes de distance de Wasserstein (lignes : cadres, colonnes : passé et futur) ---
# Elles montrent où, sur le domaine, la distribution du U-Net s'éloigne de celle d'ALADIN.
vmax = max(w.max() for w in wass.values())
fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
for i, cadre in enumerate(CADRES):
    for j, periode in enumerate(PERIODES_TEST):
        w = wass[cadre, periode]
        im = carte(axes[i, j], w, f"{NOMS[cadre]} - {periode}\nW1 moyen = {w.mean():.2f} K",
                   cmap="viridis", vmin=0, vmax=vmax)
fig.colorbar(im, ax=axes, label="distance de Wasserstein W1 (K)", shrink=0.8)
fig.suptitle("Distance de Wasserstein entre U-Net et ALADIN, pixel par pixel")
fig.savefig(f"{SORTIES}/wasserstein.png", dpi=150)
plt.close(fig)

# --- Biais saisonniers DJF et JJA (une figure par cadre) ---
# En rouge, le U-Net est trop chaud par rapport à ALADIN, et en bleu il est trop froid.
lim = max(np.percentile(np.abs(b), 99) for b in biais.values())   # échelle fixée sans le 1 % de pixels extrêmes
for cadre in CADRES:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for i, s in enumerate(SAISONS):
        for j, periode in enumerate(PERIODES_TEST):
            b = biais[cadre, periode, s]
            im = carte(axes[i, j], b, f"{s} - {periode}\nbiais moyen = {b.mean():+.2f} K",
                       cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=axes, label="biais U-Net - ALADIN (K)", shrink=0.8, extend="both")
    fig.suptitle(f"Biais saisonniers - {NOMS[cadre]}")
    fig.savefig(f"{SORTIES}/biais_saisonniers_{cadre}.png", dpi=150)
    plt.close(fig)

# --- Exemple d'un jour du test ---
# Cette figure compare, pour un même jour de 2019, une des entrées (tasmin à ~150 km), la
# référence ALADIN et les deux prédictions du U-Net. Elle permet de voir directement le gain
# de résolution, par exemple sur le relief de Madagascar.
jour = int(np.argmax(annee_test == 2019)) + min(14, int((annee_test == 2019).sum()) - 1)
i_test = np.flatnonzero(garde)[jour]
tasmin_entree = np.asarray(test["parfait"][i_test, :, :, VARS_ENTREE.index("tasmin")]) - 273.15
champs = [(tasmin_entree, "entree tasmin ~150 km (cadre parfait)"),
          (verite[jour], "tas ALADIN 12 km (reference)"),
          (pred["parfait"][jour], NOMS["parfait"]),
          (pred["gcm"][jour], NOMS["gcm"])]
vmin = min(c.min() for c, _ in champs)
vmax = max(c.max() for c, _ in champs)
fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
for ax, (c, titre) in zip(axes.ravel(), champs):
    im = carte(ax, c, titre, cmap="coolwarm", vmin=vmin, vmax=vmax)
fig.colorbar(im, ax=axes, label="degres C", shrink=0.8)
fig.suptitle(f"Exemple du {str(t_test[jour])[:10]}")
fig.savefig(f"{SORTIES}/exemple_jour.png", dpi=150)
plt.close(fig)

print(f"\nFigures et metriques enregistrees dans {SORTIES}/")
