"""
Projet final : emulateur U-Net de descente d'echelle de tas sur le SWIO.
Mourat, Bedier, Fibaque, Techer - M1 Energie.

A lancer depuis la racine du depot, apres le telechargement des donnees :
    python thredds_data_download.py
    python projet.py
Dans VS Code, les blocs "# %%" s'executent un par un comme les cellules d'un notebook.
"""

# %% 1. Bibliotheques
import glob
import json
import os

import numpy as np
import xarray as xr
from scipy import sparse
from scipy.ndimage import distance_transform_edt

PREP = "data/prep"                       # donnees preparees (ignorees par git)
NOMS_JEUX = ["train", "val", "test_passe", "test_futur"]
CHAMPS = ["temps", "cible", "parfait", "gcm"]

# Grille 12 km recadree de 243x373 a 240x368 : divisible par 16 pour le U-Net (4 niveaux)
CROP = (slice(1, 241), slice(2, 370))

# Decoupage temporel de la feuille de route
PERIODES = {
    "train":      [("historical", 1995, 2000), ("ssp370", 2015, 2020)],
    "val":        [("historical", 2001, 2002), ("ssp370", 2021, 2022)],
    "test_passe": [("historical", 2003, 2004)],
    "test_futur": [("ssp370", 2023, 2024)],
}


# %% 2. Preparation des donnees (environ 10 min, faite une seule fois)
def charger(var, exp, modele):
    """Colle tous les fichiers annuels d'une variable -> tableau xarray (time, ...)."""
    fichiers = sorted(glob.glob(f"data/{var}/{exp}/{var}_*{modele}*.nc"))
    da = xr.concat([xr.open_dataset(f)[var] for f in fichiers], dim="time").load()
    da["time"] = da.time.dt.floor("D")          # 12h00 ou 00h00 selon les fichiers
    # Quelques pixels manquants dans les fichiers ALADIN (3 jours en 1999, 4 en 2016) :
    # on les remplace par la moyenne du meme pixel sur les jours voisins.
    v = da.values
    for t, i, j in zip(*np.where(np.isnan(v))):
        v[t, i, j] = np.nanmean(v[max(t - 5, 0):t + 6, i, j])
    return da


def preparer_donnees():
    rcm = {exp: charger("tas", exp, "SWIO12") for exp in ["historical", "ssp370"]}  # ALADIN 12 km
    gcm = {exp: charger("tas", exp, "_gr_") for exp in ["historical", "ssp370"]}    # CNRM-ESM2-1

    f0 = xr.open_dataset(sorted(glob.glob("data/tas/historical/tas_SWIO12*.nc"))[0])
    lat12, lon12 = f0.nav_lat.values, f0.nav_lon.values
    latG, lonG = gcm["historical"].lat.values, gcm["historical"].lon.values

    # --- Degradation 12 km -> ~150 km : moyenne des points 12 km dans chaque maille du GCM ---
    def bords(c):
        m = (c[1:] + c[:-1]) / 2
        return np.concatenate([[c[0] - (m[0] - c[0])], m, [c[-1] + (c[-1] - m[-1])]])

    iy = np.digitize(lat12.ravel(), bords(latG)) - 1
    ix = np.digitize(lon12.ravel(), bords(lonG)) - 1
    cellule = iy * len(lonG) + ix
    A = sparse.csr_matrix((np.ones(cellule.size), (cellule, np.arange(cellule.size))),
                          shape=(len(latG) * len(lonG), cellule.size))
    n_par_maille = np.asarray(A.sum(axis=1)).ravel()
    A = sparse.diags(1 / np.maximum(n_par_maille, 1)) @ A
    vide = (n_par_maille == 0).reshape(len(latG), len(lonG))
    _, (pi, pj) = distance_transform_edt(vide, return_indices=True)

    def vers_150km(x12):
        T = x12.shape[0]
        g = (A @ x12.reshape(T, -1).T).T.reshape(T, len(latG), len(lonG))
        return g[:, pi, pj]          # mailles hors domaine ALADIN : valeur de la maille voisine

    # --- Reinterpolation bilineaire grille GCM -> grille 12 km (meme operation pour les 2 cadres) ---
    fy = np.interp(lat12, latG, np.arange(len(latG)))
    fx = np.interp(lon12, lonG, np.arange(len(lonG)))
    y0 = np.clip(np.floor(fy).astype(int), 0, len(latG) - 2); wy = (fy - y0).astype(np.float32)
    x0 = np.clip(np.floor(fx).astype(int), 0, len(lonG) - 2); wx = (fx - x0).astype(np.float32)

    def vers_12km(g):
        return ((1 - wy) * (1 - wx) * g[:, y0, x0] + (1 - wy) * wx * g[:, y0, x0 + 1]
                + wy * (1 - wx) * g[:, y0 + 1, x0] + wy * wx * g[:, y0 + 1, x0 + 1])

    # --- Cible et entrees des deux cadres, sur les jours communs aux deux modeles ---
    t_crop = (slice(None),) + CROP
    donnees = {}
    for exp in ["historical", "ssp370"]:
        jours = np.intersect1d(rcm[exp].time.values, gcm[exp].time.values)
        y12 = rcm[exp].sel(time=jours).values.astype(np.float32)
        gG = gcm[exp].sel(time=jours).values.astype(np.float32)
        donnees[exp] = dict(
            temps=jours,
            cible=y12[t_crop],                                # ALADIN 12 km
            parfait=vers_12km(vers_150km(y12))[t_crop],       # cadre parfait : ALADIN degrade
            gcm=vers_12km(gG)[t_crop],                        # cadre GCM : CNRM-ESM2-1
        )
    del rcm, gcm

    # --- Decoupage par annees ---
    jeux = {}
    for nom, morceaux in PERIODES.items():
        parts = []
        for exp, a0, a1 in morceaux:
            annee = donnees[exp]["temps"].astype("datetime64[Y]").astype(int) + 1970
            m = (annee >= a0) & (annee <= a1)
            parts.append({k: v[m] for k, v in donnees[exp].items()})
        jeux[nom] = {k: np.concatenate([p[k] for p in parts]) for k in CHAMPS}
    del donnees

    # --- Normalisation avec les statistiques de l'entrainement uniquement ---
    moy = float(jeux["train"]["cible"].mean())
    ecart = float(jeux["train"]["cible"].std())
    for j in jeux.values():
        for k in ["cible", "parfait", "gcm"]:
            j[k] = (j[k] - moy) / ecart

    # --- Sauvegarde ---
    os.makedirs(PREP, exist_ok=True)
    for nom, j in jeux.items():
        for k, v in j.items():
            np.save(f"{PREP}/{nom}_{k}.npy", v)
    np.save(f"{PREP}/lat12.npy", lat12[CROP])
    np.save(f"{PREP}/lon12.npy", lon12[CROP])
    with open(f"{PREP}/normalisation.json", "w") as f:
        json.dump({"moy": moy, "ecart": ecart}, f)


if not os.path.exists(f"{PREP}/normalisation.json"):
    print("Preparation des donnees (une seule fois, environ 10 min)...")
    preparer_donnees()


# %% 3. Chargement des donnees preparees (quelques secondes)
# mmap_mode="r" : les tableaux restent sur le disque et sont lus a la demande (economise la RAM)
jeux = {nom: {k: np.load(f"{PREP}/{nom}_{k}.npy", mmap_mode="r") for k in CHAMPS}
        for nom in NOMS_JEUX}
with open(f"{PREP}/normalisation.json") as f:
    norm = json.load(f)
MOY, ECART = norm["moy"], norm["ecart"]

if os.path.exists(f"{PREP}/lat12.npy"):
    lat12, lon12 = np.load(f"{PREP}/lat12.npy"), np.load(f"{PREP}/lon12.npy")
else:
    f0 = xr.open_dataset(sorted(glob.glob("data/tas/historical/tas_SWIO12*.nc"))[0])
    lat12, lon12 = f0.nav_lat.values[CROP], f0.nav_lon.values[CROP]


def en_celsius(x):
    """Donnees normalisees -> degres Celsius."""
    return np.asarray(x) * ECART + MOY - 273.15


for nom, j in jeux.items():
    t = j["temps"]
    print(f"{nom:<11} {j['cible'].shape}  {str(t[0])[:10]} -> {str(t[-1])[:10]}")
print(f"Normalisation : moyenne {MOY:.2f} K, ecart-type {ECART:.2f} K")

# Erreur des entrees seules (reference a battre par le U-Net)
for nom in ["test_passe", "test_futur"]:
    j = jeux[nom]
    for cadre in ["parfait", "gcm"]:
        rmse = np.sqrt(np.mean((np.asarray(j[cadre]) - np.asarray(j["cible"])) ** 2)) * ECART
        print(f"RMSE interpolation seule, {nom}, cadre {cadre} : {rmse:.2f} K")


# %% 4. U-Net (PyTorch) : a faire
# %% 5. Entrainement (MSE, Adam, early stopping) : a faire
# %% 6. Evaluation (PDF, Wasserstein, biais DJF/JJA, passe vs futur) : a faire
