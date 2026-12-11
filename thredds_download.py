"""Telechargement depuis un THREDDS protege (identifiant / mot de passe), avec
decoupage temporel AVANT telechargement, puis concatenation historical + ssp370.

pip install siphon requests xarray netCDF4 dask

Exemples :
  python thredds_download.py --var tas hursmin tasmin rsds --dry-run   # lister
  python thredds_download.py --var tas hursmin tasmin rsds             # telecharger

Periodes par defaut : historical 1995-1999 + ssp370 2015-2019 (10 ans).

Identifiants, dans cet ordre :
  1. variables d'environnement THREDDS_USER / THREDDS_PASS ;
  2. fichier ~/.netrc (hors du depot git, chmod 600) contenant la ligne :
       machine energylab.univ-reunion.fr login MON_ID password MON_MDP
  3. sinon ils sont demandes au lancement.

Decoupage temporel (aucun fichier complet n'est jamais telecharge) :
  1. OPeNDAP : seule la tranche de temps demandee transite sur le reseau ;
  2. sinon NetcdfSubset (NCSS) : le serveur coupe avant l'envoi ;
  3. sinon le jeu est ignore avec un message.
Les donnees sont recuperees annee par annee (limite de taille OPeNDAP du serveur,
reprise possible apres coupure) dans data/<src>/.parts/, puis concatenees en un
seul fichier par variable :
  data/SWIO12/<var>_..._historical-ssp370_..._1995-1999_2015-2019.nc   (RCM)
  data/ESM21/<var>_..._historical-ssp370_..._1995-1999_2015-2019.nc    (GCM)
tas etant la variable cible, elle n'est telechargee que pour le RCM (SWIO12).
"""
import argparse, getpass, netrc, os, re, shutil
from urllib.parse import quote, urlsplit, urlunsplit
import numpy as np
import xarray as xr
from siphon.catalog import TDSCatalog
from siphon.http_util import session_manager

BASE = "https://energylab.univ-reunion.fr/thredds/catalog"
# SWIO12 : ALADIN63 (historical) / ALADIN64 (ssp370) a 12 km (RCM, cible) ; ESM21 : CNRM-ESM2-1 a ~150 km (entree GCM)
DEFAULT_CATALOGS = [f"{BASE}/data/{src}/{exp}/catalog.xml"
                    for src in ("SWIO12", "ESM21") for exp in ("historical", "ssp370")]
DEFAULT_EXP = ["historical:1995-1999", "ssp370:2015-2019"]
# tas est la variable cible : on ne la prend que sur le RCM, pas sur le GCM.
SKIP = {("ESM21", "tas")}


def parse_exp(s):
    """'ssp370:2015-2019' -> ('ssp370', 2015, 2019)"""
    exp, yrs = s.split(":")
    y0, y1 = map(int, yrs.split("-"))
    return exp, y0, y1


def name_years(name):
    """Annees presentes dans le nom (18xx a 21xx), ex. _199501-200412, _1995, _19950101-..."""
    yrs = [int(y) for y in re.findall(r"(?<!\d)((?:18|19|20|21)\d{2})(?:\d{2}){0,2}(?!\d)", name)]
    return (min(yrs), max(yrs)) if yrs else None


def stem(name):
    """Nom sans extension ni periode finale : tas_..._19500101-20051231.nc -> tas_..."""
    return re.sub(r"_\d{4,8}(-\d{4,8})?$", "", name[:-3] if name.endswith(".nc") else name)


def final_name(base, exps):
    """tas_..._historical_... -> tas_..._historical-ssp370_..._1995-1999_2015-2019.nc"""
    joined = "-".join(e for e, _, _ in exps)
    out = base
    for e, _, _ in exps:
        out, n = re.subn(re.escape(e), joined, out, count=1, flags=re.I)
        if n:
            break
    return f"{out}_" + "_".join(f"{y0}-{y1}" for _, y0, y1 in exps) + ".nc"


def walk(cat):
    yield from cat.datasets.values()
    for ref in cat.catalog_refs.values():
        yield from walk(ref.follow())


def service(ds, *names):
    """URL d'acces d'un service, sans tenir compte de la casse (OPENDAP / OpenDAP...)."""
    urls = {k.lower(): v for k, v in ds.access_urls.items()}
    return next((urls[n.lower()] for n in names if n.lower() in urls), None)


def with_creds(url, user, pwd):
    """Identifiants dans l'URL : netCDF-C (OPeNDAP) les transmet en Basic Auth."""
    p = urlsplit(url)
    return urlunsplit(p._replace(netloc=f"{quote(user, safe='')}:{quote(pwd, safe='')}@{p.netloc}"))


def is_datetime(v):
    return v.ndim == 1 and (v.dtype.kind == "M" or
                            (v.dtype == object and v.size and hasattr(v.values[0], "year")))


def time_axis(ds):
    """(variable temps, dimension temps) : 'time', 'time_counter' (XIOS), etc."""
    cands = [n for n in ds.dims if n in ds.variables] + list(ds.variables)
    for n in cands:
        if is_datetime(ds[n]):
            return n, ds[n].dims[0]
    raise RuntimeError(f"aucun axe temporel trouve (dimensions : {dict(ds.sizes)})")


def to_time(ds, name, dim):
    """Renomme l'axe temporel en 'time' pour que historical et ssp370 se concatenent."""
    if dim == "time" and name == "time":
        return ds
    t = ds[name].variable
    ds = ds.drop_vars([v for v in ("time", name) if v in ds.variables])
    ds = ds.rename({dim: "time"}) if dim != "time" else ds
    ds.encoding.pop("unlimited_dims", None)
    ds = ds.assign_coords(time=("time", t.values, t.attrs))
    ds["time"].encoding = {k: t.encoding[k] for k in ("units", "calendar") if k in t.encoding}
    ds["time"].encoding["dtype"] = "float64"  # pas a 12h : pas representable en jours entiers
    return ds


def fetch_year(ds, var, year, dest, session, user, pwd):
    """Recupere une seule annee de ds dans dest. Renvoie False si rien a recuperer."""
    t0, t1 = f"{year}-01-01", f"{year}-12-31T23:59:59"
    part = dest + ".part"
    odap = service(ds, "OPENDAP", "OpenDAP", "dods")
    ncss = service(ds, "NetcdfSubset", "NCSS")
    if odap:
        # Ouverture paresseuse : seules les dates selectionnees sont transferees
        with xr.open_dataset(with_creds(odap, user, pwd), engine="netcdf4") as remote:
            name, dim = time_axis(remote)
            idx = np.flatnonzero(remote[name].dt.year.values == year)  # coord. temps seule
            if idx.size == 0:
                return False
            sub = remote.isel({dim: slice(idx[0], idx[-1] + 1)})
            to_time(sub.load(), name, dim).to_netcdf(part)
    elif ncss:
        with session.get(ncss, stream=True, timeout=600, params={
                "var": var, "accept": "netcdf4",
                "time_start": f"{t0}T00:00:00Z", "time_end": f"{t1}Z"}) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    else:
        raise RuntimeError("ni OPeNDAP ni NetcdfSubset sur ce jeu : decoupage "
                           "temporel impossible avant telechargement")
    os.replace(part, dest)
    return True


def merge(parts, var, dest):
    """Concatene les fichiers annuels (historical + ssp370) le long du temps.

    Les formats peuvent differer d'une experience a l'autre (ex. tas historical
    SWIO12 au format XIOS : nav_lat/nav_lon, time_counter_bnds, pas a 12h).
    On ne concatene donc que la variable elle-meme, puis on reprend la grille
    (x, y, lat, lon, crs, bornes) du dernier fichier (ssp370, format CORDEX/CMIP).
    Les donnees journalieres sont recalees a 00h ; les bornes de temps sont omises.
    """
    dss = [xr.open_dataset(f, chunks={}) for f in sorted(parts)]
    try:
        ref = dss[-1]

        def core(ds):
            da = ds[var].reset_coords(drop=True)
            return da.drop_vars([c for c in da.coords if c != "time"])

        da = xr.concat([core(d) for d in dss], "time", join="override")
        da = da.sortby("time")
        da = da.isel(time=~da.indexes["time"].duplicated())
        step = np.median(np.diff(da.indexes["time"].values[:50]).astype("timedelta64[h]").astype(int))
        if step == 24:  # journalier : 12h (XIOS) et 00h (CORDEX) -> 00h
            da = da.assign_coords(time=da.indexes["time"].floor("D"))
        da.attrs, da.encoding = dict(ref[var].attrs), {}

        out = ref.drop_dims("time")       # grille statique du fichier de reference
        out[var] = da
        out["time"].attrs = {k: v for k, v in ref["time"].attrs.items() if k != "bounds"}
        out.attrs = dict(ref.attrs)
        out.attrs["history_merge"] = "concatenation " + " + ".join(
            sorted({os.path.basename(os.path.dirname(f)) for f in parts}))
        out.to_netcdf(dest + ".part", encoding={
            var: {"zlib": True, "complevel": 4},
            "time": {"units": "days since 1950-01-01", "calendar": "standard", "dtype": "float64"}})
    finally:
        for d in dss:
            d.close()
    os.replace(dest + ".part", dest)


def credentials():
    """Identifiants : variables d'environnement, puis ~/.netrc, puis saisie."""
    user, pwd = os.environ.get("THREDDS_USER"), os.environ.get("THREDDS_PASS")
    if not (user and pwd):
        try:
            auth = netrc.netrc().authenticators(urlsplit(BASE).hostname)
        except (FileNotFoundError, netrc.NetrcParseError):
            auth = None
        if auth:
            user, _, pwd = auth
    user = user or input("Identifiant : ")
    pwd = pwd or getpass.getpass("Mot de passe : ")
    return user, pwd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--var", nargs="+", required=True, help="ex. tas hursmin tasmin rsds")
    ap.add_argument("--exp", nargs="+", type=parse_exp, default=list(map(parse_exp, DEFAULT_EXP)),
                    help="experience:debut-fin (defaut : historical:1995-1999 ssp370:2015-2019)")
    ap.add_argument("--catalog", nargs="+", default=DEFAULT_CATALOGS)
    ap.add_argument("--out", default="data")
    ap.add_argument("--keep-parts", action="store_true",
                    help="garder les fichiers annuels apres concatenation")
    ap.add_argument("--dry-run", action="store_true", help="lister sans telecharger")
    a = ap.parse_args()

    user, pwd = credentials()
    session_manager.set_session_options(auth=(user, pwd))
    session = session_manager.create_session()

    parts = {}   # (src, var) -> fichiers annuels
    bases = {}   # (src, var) -> nom de base (de preference celui du historical)
    for url in a.catalog:
        try:
            cat = TDSCatalog(url)
        except Exception as e:
            print(f"! Catalogue inaccessible, ignore : {url}\n  ({e})")
            continue
        m = re.search(r"/data/([^/]+)/", url)
        src = m[1] if m else "autre"          # SWIO12, ESM21...
        for ds in walk(cat):
            name, path = ds.name, ds.url_path or ds.name
            var = next((v for v in a.var if name.lower().startswith(f"{v.lower()}_")), None)
            if not var or (src, var.lower()) in SKIP:
                continue
            yr = name_years(name)
            for i, (exp, y0, y1) in enumerate(a.exp):
                if exp.lower() not in path.lower():  # Historical / historical
                    continue
                # Annees lisibles dans le nom : on ne demande que l'intersection.
                lo, hi = (max(y0, yr[0]), min(y1, yr[1])) if yr else (y0, y1)
                if lo > hi:
                    continue
                key = (src, var)
                if i == 0 or key not in bases:
                    bases[key] = stem(name)
                print(f"[{src} {exp} {lo}-{hi}] {path}")
                if a.dry_run:
                    continue
                pdir = os.path.join(a.out, src, ".parts", var, exp)
                os.makedirs(pdir, exist_ok=True)
                for y in range(lo, hi + 1):
                    dest = os.path.join(pdir, f"{stem(name)}_{y}.nc")
                    if not os.path.exists(dest):
                        try:
                            if not fetch_year(ds, var, y, dest, session, user, pwd):
                                print(f"    {y} : aucune date")
                                continue
                            print(f"    {y} : ok")
                        except Exception as e:
                            print(f"    {y} : ERREUR {e}")
                            if os.path.exists(dest + ".part"):
                                os.remove(dest + ".part")
                            continue
                    parts.setdefault(key, []).append(dest)

    for (src, var), base in bases.items():
        dest = os.path.join(a.out, src, final_name(base, a.exp))
        print(f"=> {dest}")
        if a.dry_run:
            continue
        if os.path.exists(dest):
            print("    deja present")
            continue
        if not parts.get((src, var)):
            print("    rien a concatener")
            continue
        merge(parts[(src, var)], var, dest)
        print(f"    ok ({len(parts[(src, var)])} annees concatenees)")
        if not a.keep_parts:
            shutil.rmtree(os.path.join(a.out, src, ".parts", var), ignore_errors=True)


if __name__ == "__main__":
    main()
