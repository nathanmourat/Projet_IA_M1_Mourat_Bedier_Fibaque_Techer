"""Telechargement generique depuis un THREDDS protege (identifiant / mot de passe).

pip install siphon requests

Exemples :
  python thredds_download.py --var tas --exp historical:1991-2000 ssp370:2021-2032
  python thredds_download.py --var pr rsds --exp ssp585:2041-2060 --dry-run
  python thredds_download.py --var tas --exp historical:1985-2014 \
      --catalog https://energylab.univ-reunion.fr/thredds/catalog/data/SWIO12/catalog.xml

Identifiants : variables d'environnement THREDDS_USER / THREDDS_PASS,
sinon ils sont demandes au lancement.
"""
import xarray as xr
import argparse, getpass, os, re
from siphon.catalog import TDSCatalog
from siphon.http_util import session_manager

BASE = "https://energylab.univ-reunion.fr/thredds/catalog"
DEFAULT_CATALOGS = [f"{BASE}/data/SWIO12/catalog.xml",  # BRIO (ALADIN, 12 km)
                    f"{BASE}/data/ESM21/catalog.xml"]   # LIGHTEN-IO (CNRM-ESM2-1)


def parse_exp(s):
    """'ssp370:2021-2032' -> ('ssp370', 2021, 2032)"""
    exp, yrs = s.split(":")
    y0, y1 = map(int, yrs.split("-"))
    return exp, y0, y1


def file_years(name):
    m = re.search(r"_(\d{4})\d*-(\d{4})\d*\.nc$", name)
    return (int(m[1]), int(m[2])) if m else None


def walk(cat):
    yield from cat.datasets.values()
    for ref in cat.catalog_refs.values():
        yield from walk(ref.follow())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--var", nargs="+", default=["tas", "hursmin", "tasmin", "rsds"],
                    help="ex. tas pr rsds")
    ap.add_argument("--exp", nargs="+", type=parse_exp,
                    default=[("historical", 1995, 2004), ("ssp370", 2015, 2024)],
                    help="experience:debut-fin, ex. historical:1991-2000")
    ap.add_argument("--catalog", nargs="+", default=DEFAULT_CATALOGS)
    ap.add_argument("--out", default="data")
    ap.add_argument("--dry-run", action="store_true", help="lister sans telecharger")
    a = ap.parse_args()

    user = (os.environ.get("THREDDS_USER") or input("Identifiant : ")).strip()
    pwd = (os.environ.get("THREDDS_PASS") or getpass.getpass("Mot de passe : ")).strip()
    session_manager.set_session_options(auth=(user, pwd))
    session = session_manager.create_session()

    for url in a.catalog:
        for ds in walk(TDSCatalog(url)):
            name, path, yr = ds.name, ds.url_path or "", file_years(ds.name)
            var = next((v for v in a.var if name.startswith(f"{v}_")), None)
            if not var or not yr:
                continue
            for exp, y0, y1 in a.exp:
                if exp not in path or yr[0] > y1 or yr[1] < y0:
                    continue
                print(("[liste] " if a.dry_run else "-> ") + path)
                if a.dry_run:
                    continue
                # OPeNDAP : on ne lit que les annees utiles (et la zone SWIO pour le GCM).
                # Une requete par an : le serveur refuse (403) les requetes de plus de quelques centaines de Mo.
                dap = ds.access_urls["OPENDAP"].replace("https://", f"https://{user}:{pwd}@")
                d = xr.open_dataset(dap)
                if "time_counter" in d.dims:
                    d = d.rename(time_counter="time")
                if "lat" in d.dims:
                    d = d.sel(lat=slice(-32, 2), lon=slice(28, 80))
                d.encoding.pop("unlimited_dims", None)
                for year in range(max(y0, yr[0]), min(y1, yr[1]) + 1):
                    dest = os.path.join(a.out, var, exp, f"{name[:-3]}_{year}.nc")
                    if os.path.exists(dest):
                        continue
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    print(f"   {year}")
                    d[[var]].sel(time=str(year)).to_netcdf(
                        dest + ".part", encoding={var: {"zlib": True, "complevel": 4}})
                    os.replace(dest + ".part", dest)


if __name__ == "__main__":
    main()
