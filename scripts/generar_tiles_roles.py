"""
Convierte el shapefile pesado `ARA_ROLES_2023_CONSOLIDADO.shp` (179.639 predios)
en teselas GeoJSON ligeras de 0,1° x 0,1° en `docs/data/roles_tiles/` para que
puedan cargarse al vuelo en Leaflet (sin congelar el navegador ni superar el
límite de 100 MB de GitHub).

Uso:
    python scripts/generar_tiles_roles.py
"""
import json
import math
import shutil
from pathlib import Path

from osgeo import ogr

ogr.UseExceptions()

ROOT = Path(__file__).resolve().parent.parent
SHP_PATH = ROOT / "capas" / "roles 2023" / "ARA_ROLES_2023_CONSOLIDADO.shp"
OUT_TILES = ROOT / "docs" / "data" / "roles_tiles"
STEP = 0.1


def round_coords(obj, ndigits=5):
    if isinstance(obj, list):
        if obj and isinstance(obj[0], (int, float)):
            return [round(obj[0], ndigits), round(obj[1], ndigits)]
        return [round_coords(x, ndigits) for x in obj]
    return obj


def main():
    if OUT_TILES.exists():
        shutil.rmtree(OUT_TILES)
    OUT_TILES.mkdir(parents=True, exist_ok=True)

    ds = ogr.Open(str(SHP_PATH))
    lyr = ds.GetLayer(0)

    tiles = {}
    total = 0
    for feat in lyr:
        geom = feat.GetGeometryRef()
        if geom is None or geom.IsEmpty():
            continue
        env = geom.GetEnvelope()  # (minX, maxX, minY, maxY)
        cx = 0.5 * (env[0] + env[1])
        cy = 0.5 * (env[2] + env[3])
        ix = math.floor(cx / STEP)
        iy = math.floor(cy / STEP)

        simp = geom.SimplifyPreserveTopology(0.00005)
        if simp is None or simp.IsEmpty():
            simp = geom
        gj_geom = json.loads(simp.ExportToJson())
        gj_geom["coordinates"] = round_coords(gj_geom["coordinates"], 5)

        props = {
            "ROL": feat.GetField("ROL") or "",
            "COM": feat.GetField("DESCCOM") or "",
            "NOM": feat.GetField("NOMBPRE") or "",
        }
        tiles.setdefault((iy, ix), []).append({
            "type": "Feature",
            "properties": props,
            "geometry": gj_geom,
        })
        total += 1

    ds = None

    index = {"step": STEP, "tiles": []}
    max_bytes = 0
    for (iy, ix), feats in sorted(tiles.items()):
        fname = f"{iy}_{ix}.geojson"
        txt = json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":"), ensure_ascii=False)
        p = OUT_TILES / fname
        p.write_text(txt, encoding="utf-8")
        sz = p.stat().st_size
        if sz > max_bytes:
            max_bytes = sz
        index["tiles"].append(f"{iy}_{ix}")

    (OUT_TILES / "index.json").write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    print(f"ROLES TILES OK: predios={total}, tiles={len(tiles)}, max_tile_kb={max_bytes/1024:.1f}")


if __name__ == "__main__":
    main()
