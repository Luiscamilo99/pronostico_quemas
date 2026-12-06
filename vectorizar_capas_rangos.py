"""
Vectoriza los pronósticos meteorológicos de La Araucanía en polígonos clasificados
por rangos operativos (temperatura, viento, ráfaga, humedad relativa y precipitación),
en formato Esri (File Geodatabase .gdb y Shapefile .shp), similar al esquema de
capas de rangos (date, var, label, rango, val_min, val_max, area_km2).

- Temperatura, viento, ráfaga y precipitación: interpolación bilineal de la grilla
  regional (0,2° -> 0,02° ≈ 2 km) desde grilla.parquet (mediana multimodelo).
- Humedad relativa (mínima y media): interpolación IDW (p=2) desde las estaciones
  en det.parquet (mediana multimodelo) sobre la misma grilla de 0,02°.
- Recorte exacto al límite regional de La Araucanía (static/comunas_araucania.geojson).

Uso:
    python vectorizar_capas_rangos.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, shapes
from rasterio.transform import from_origin
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import unary_union
from osgeo import ogr, osr

ogr.UseExceptions()

BASE_DIR = Path(r"C:\Users\luis.gonzalez.rodrig\Desktop\UAPIF 2026\github_conaf\Capa quemas")
REPO_DIR = BASE_DIR / "meteo-araucania"
DATOS_DIR = BASE_DIR / "datos_pronosticos"
OUT_DIR = BASE_DIR / "salida_gis"
VEC_SHP_DIR = OUT_DIR / "esri" / "vectorizado"
GDB_RANGOS = OUT_DIR / "esri" / "meteo_araucania_rangos.gdb"

sys.path.insert(0, str(REPO_DIR))
import fuentes as F  # noqa: E402
from generar_capas_gis import calcular_resumen_grilla, calcular_resumen_estaciones  # noqa: E402

# Definición de clases por variable: (label_int, val_min, val_max, texto_rango)
CLASES = {
    "temp_max": [
        (1, -99.0, 15.0, "< 15 °C"),
        (2, 15.0, 20.0, "15 - 20 °C"),
        (3, 20.0, 25.0, "20 - 25 °C"),
        (4, 25.0, 30.0, "25 - 30 °C"),
        (5, 30.0, 35.0, "30 - 35 °C"),
        (6, 35.0, 99.0, "> 35 °C"),
    ],
    "temp_mean": [
        (1, -99.0, 10.0, "< 10 °C"),
        (2, 10.0, 15.0, "10 - 15 °C"),
        (3, 15.0, 20.0, "15 - 20 °C"),
        (4, 20.0, 25.0, "20 - 25 °C"),
        (5, 25.0, 99.0, "> 25 °C"),
    ],
    "hr_min": [
        (1, 0.0, 20.0, "< 20 %"),
        (2, 20.0, 30.0, "20 - 30 %"),
        (3, 30.0, 40.0, "30 - 40 %"),
        (4, 40.0, 50.0, "40 - 50 %"),
        (5, 50.0, 60.0, "50 - 60 %"),
        (6, 60.0, 75.0, "60 - 75 %"),
        (7, 75.0, 100.1, "> 75 %"),
    ],
    "hr_mean": [
        (1, 0.0, 30.0, "< 30 %"),
        (2, 30.0, 45.0, "30 - 45 %"),
        (3, 45.0, 60.0, "45 - 60 %"),
        (4, 60.0, 75.0, "60 - 75 %"),
        (5, 75.0, 100.1, "> 75 %"),
    ],
    "viento_max": [
        (1, 0.0, 10.0, "< 10 km/h"),
        (2, 10.0, 20.0, "10 - 20 km/h"),
        (3, 20.0, 30.0, "20 - 30 km/h"),
        (4, 30.0, 40.0, "30 - 40 km/h"),
        (5, 40.0, 50.0, "40 - 50 km/h"),
        (6, 50.0, 999.0, "> 50 km/h"),
    ],
    "rafaga_max": [
        (1, 0.0, 20.0, "< 20 km/h"),
        (2, 20.0, 30.0, "20 - 30 km/h"),
        (3, 30.0, 40.0, "30 - 40 km/h"),
        (4, 40.0, 50.0, "40 - 50 km/h"),
        (5, 50.0, 70.0, "50 - 70 km/h"),
        (6, 70.0, 999.0, "> 70 km/h"),
    ],
    "precip_tot": [
        (1, 0.0, 1.0, "0 - 1 mm"),
        (2, 1.0, 5.0, "1 - 5 mm"),
        (3, 5.0, 15.0, "5 - 15 mm"),
        (4, 15.0, 30.0, "15 - 30 mm"),
        (5, 30.0, 60.0, "30 - 60 mm"),
        (6, 60.0, 9999.0, "> 60 mm"),
    ],
}


def cargar_limite_regional():
    gj = json.loads((REPO_DIR / "static" / "comunas_araucania.geojson").read_text(encoding="utf-8"))
    geoms = [shape(feat["geometry"]) for feat in gj["features"]]
    return unary_union(geoms).buffer(0)


def interpolar_grilla_fina(arr_2d: np.ndarray, lats_dst: np.ndarray, lons_dst: np.ndarray) -> np.ndarray:
    """Interpolación bilineal de la grilla 0.2° (norte->sur) a grilla fina 0.02°."""
    lats_src = np.sort(F.GRILLA_LAT)  # ascendente para RegularGridInterpolator
    lons_src = np.sort(F.GRILLA_LON)
    arr_asc = arr_2d[::-1, :]  # invertir eje lat (sur->norte)

    interp = RegularGridInterpolator((lats_src, lons_src), arr_asc, method="linear", bounds_error=False, fill_value=np.nan)
    lon_grid, lat_grid = np.meshgrid(lons_dst, lats_dst)
    pts = np.column_stack([lat_grid.ravel(), lon_grid.ravel()])
    out = interp(pts).reshape(len(lats_dst), len(lons_dst))
    return out.astype(np.float32)


def interpolar_idw_estaciones(df_est: pd.DataFrame, col: str, lats_dst: np.ndarray, lons_dst: np.ndarray, power: float = 2.0) -> np.ndarray:
    """Interpolación IDW desde estaciones puntuales hacia la grilla fina."""
    sub = df_est[["lat", "lon", col]].dropna()
    est_lat = sub["lat"].values[:, None, None]
    est_lon = sub["lon"].values[:, None, None]
    vals = sub[col].values[:, None, None]

    lon_grid, lat_grid = np.meshgrid(lons_dst, lats_dst)
    d2 = (lat_grid[None, :, :] - est_lat) ** 2 + (lon_grid[None, :, :] - est_lon) ** 2
    d2 = np.maximum(d2, 1e-10)
    w = 1.0 / (d2 ** (power / 2.0))
    out = np.sum(w * vals, axis=0) / np.sum(w, axis=0)
    return out.astype(np.float32)


def clasificar_y_vectorizar(arr: np.ndarray, mask_region: np.ndarray, transform, region_geom, clases_var: list) -> list[dict]:
    """Clasifica el arreglo según clases_var, vectoriza y recorta al límite regional."""
    cls_arr = np.zeros(arr.shape, dtype=np.int16)
    for label_id, vmin, vmax, _ in clases_var:
        sel = (~mask_region) & np.isfinite(arr) & (arr >= vmin) & (arr < vmax)
        cls_arr[sel] = label_id

    # Agrupar geometrías por clase (una entidad multipolígono o polígonos contiguos por clase)
    por_clase = {}
    for geom_json, val in shapes(cls_arr, mask=(cls_arr > 0), transform=transform):
        cid = int(val)
        g = shape(geom_json).buffer(0)
        if not g.is_empty:
            por_clase.setdefault(cid, []).append(g)

    lookup = {c[0]: c for c in clases_var}
    entidades = []
    for cid in sorted(por_clase):
        merged = unary_union(por_clase[cid]).intersection(region_geom)
        if merged.is_empty:
            continue
        # Separar en polígonos individuales (como en FeatureServer HC/0) para facilitar consultas espaciales
        geoms = list(merged.geoms) if isinstance(merged, MultiPolygon) else ([merged] if isinstance(merged, Polygon) else [g for g in getattr(merged, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))])
        _, vmin, vmax, rango_txt = lookup[cid]
        for g in geoms:
            if g.is_empty or g.area < 1e-7:
                continue
            entidades.append({
                "label": cid,
                "rango": rango_txt,
                "val_min": float(vmin),
                "val_max": float(vmax),
                "geom": g,
            })
    return entidades


def crear_srs(epsg: int) -> osr.SpatialReference:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


def escribir_capa_rangos(ds, srs_wgs84, srs_utm18s, layer_name: str, var_name: str, date_str: str, entidades: list[dict], is_shp: bool):
    lyr = ds.CreateLayer(layer_name, srs_wgs84, ogr.wkbMultiPolygon, options=["ENCODING=UTF-8"] if is_shp else [])
    schema = [
        ("date", ogr.OFTString, 25),
        ("var", ogr.OFTString, 20),
        ("label", ogr.OFTInteger, 0),
        ("rango", ogr.OFTString, 25),
        ("val_min", ogr.OFTReal, 0),
        ("val_max", ogr.OFTReal, 0),
        ("area_km2", ogr.OFTReal, 0),
    ]
    for nombre, tipo, ancho in schema:
        fld = ogr.FieldDefn(nombre, tipo)
        if tipo == ogr.OFTString and ancho:
            fld.SetWidth(ancho)
        lyr.CreateField(fld)

    ct_utm = osr.CoordinateTransformation(srs_wgs84, srs_utm18s)
    defn = lyr.GetLayerDefn()

    for ent in entidades:
        geom = ogr.CreateGeometryFromWkb(ent["geom"].wkb)
        if geom.GetGeometryType() == ogr.wkbPolygon:
            geom = ogr.ForceToMultiPolygon(geom)

        geom_utm = geom.Clone()
        geom_utm.Transform(ct_utm)
        area_km2 = geom_utm.GetArea() / 1_000_000.0

        feat = ogr.Feature(defn)
        feat.SetField("date", date_str)
        feat.SetField("var", var_name)
        feat.SetField("label", int(ent["label"]))
        feat.SetField("rango", ent["rango"])
        feat.SetField("val_min", ent["val_min"])
        feat.SetField("val_max", ent["val_max"])
        feat.SetField("area_km2", round(area_km2, 3))
        feat.SetGeometry(geom)
        lyr.CreateFeature(feat)
        feat = None


def main():
    VEC_SHP_DIR.mkdir(parents=True, exist_ok=True)
    if GDB_RANGOS.exists():
        shutil.rmtree(GDB_RANGOS)

    meta = json.loads((DATOS_DIR / "meta.json").read_text(encoding="utf-8"))
    generado_utc = pd.Timestamp(meta["generado"])
    desde_local = generado_utc.tz_convert("America/Santiago").tz_localize(None).floor("h")
    date_str = f"{desde_local:%Y-%m-%d}"

    grilla_df = pd.read_parquet(DATOS_DIR / "grilla.parquet")
    det_df = pd.read_parquet(DATOS_DIR / "det.parquet")

    resumen_grilla = calcular_resumen_grilla(grilla_df, desde_local)
    df_est = calcular_resumen_estaciones(det_df, desde_local)

    region_geom = cargar_limite_regional()

    # Grilla fina 0.02° (~2 km) cubriendo exactamente la extensión de grilla.parquet
    paso_fino = 0.02
    lats_finas = np.round(np.arange(-37.6, -39.601, -paso_fino), 4)  # norte a sur
    lons_finas = np.round(np.arange(-73.6, -70.799, paso_fino), 4)   # oeste a este
    transform = from_origin(float(lons_finas[0]) - paso_fino / 2.0, float(lats_finas[0]) + paso_fino / 2.0, paso_fino, paso_fino)
    mask_region = geometry_mask([region_geom], out_shape=(len(lats_finas), len(lons_finas)), transform=transform, invert=False)

    campos = {
        "temp_max": interpolar_grilla_fina(resumen_grilla["temp_max"], lats_finas, lons_finas),
        "temp_mean": interpolar_grilla_fina(resumen_grilla["temp_mean"], lats_finas, lons_finas),
        "viento_max": interpolar_grilla_fina(resumen_grilla["viento_max"], lats_finas, lons_finas),
        "rafaga_max": interpolar_grilla_fina(resumen_grilla["rafaga_max"], lats_finas, lons_finas),
        "precip_tot": interpolar_grilla_fina(resumen_grilla["precip_tot"], lats_finas, lons_finas),
        "hr_min": interpolar_idw_estaciones(df_est, "hr_min", lats_finas, lons_finas),
        "hr_mean": interpolar_idw_estaciones(df_est, "hr_mean", lats_finas, lons_finas),
    }

    srs_wgs84 = crear_srs(4326)
    srs_utm18s = crear_srs(32718)

    gdb_drv = ogr.GetDriverByName("OpenFileGDB")
    gdb_ds = gdb_drv.CreateDataSource(str(GDB_RANGOS))
    shp_drv = ogr.GetDriverByName("ESRI Shapefile")

    resumen_conteos = {}
    for var_name, arr in campos.items():
        entidades = clasificar_y_vectorizar(arr, mask_region, transform, region_geom, CLASES[var_name])
        layer_name = f"rangos_{var_name}"
        escribir_capa_rangos(gdb_ds, srs_wgs84, srs_utm18s, layer_name, var_name, date_str, entidades, is_shp=False)

        shp_path = VEC_SHP_DIR / f"{layer_name}.shp"
        if shp_path.exists():
            shp_drv.DeleteDataSource(str(shp_path))
        shp_ds = shp_drv.CreateDataSource(str(shp_path))
        escribir_capa_rangos(shp_ds, srs_wgs84, srs_utm18s, layer_name, var_name, date_str, entidades, is_shp=True)
        shp_ds = None

        resumen_conteos[layer_name] = len(entidades)

    gdb_ds = None
    print("VECTORIZACION OK:", json.dumps(resumen_conteos))


if __name__ == "__main__":
    main()
