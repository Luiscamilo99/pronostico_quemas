"""
Genera capas vectoriales tipo Botón Rojo de CONAF (homólogas a
`Boton_Rojo/FeatureServer/0` y `HC/FeatureServer/0`) para la Región de La Araucanía
a partir de los pronósticos horarios de `meteo-araucania`.

Lógica implementada:
  1. Humedad de Combustible Fino Muerto (HC, %) mediante ecuación de equilibrio de
     Simard (1968) a partir de Temperatura (grilla.parquet) y Humedad Relativa
     (interpolación IDW desde estaciones de det.parquet) en grilla de 0,02° (~2 km).
  2. Conteo horario diario de Botón Rojo por píxel:
       HC <= 8,0 %  y  Ráfaga (10 m) >= 20,0 km/h
  3. Vectorización, intersección por comuna (static/comunas_araucania.geojson) y
     cálculo de atributos exactos de Botón Rojo:
       horas (1..5), horas_tot, date, reg, prov, com, com_ha, SUM_br_ha, proportion.
  4. Capa complementaria `hc_min_araucania` con los 10 rangos exactos de HC/FeatureServer/0.

Uso:
    python generar_boton_rojo.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.features import geometry_mask, shapes
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union
from osgeo import ogr, osr

ogr.UseExceptions()

BASE_DIR = Path(r"C:\Users\luis.gonzalez.rodrig\Desktop\UAPIF 2026\github_conaf\Capa quemas")
REPO_DIR = BASE_DIR / "meteo-araucania"
DATOS_DIR = BASE_DIR / "datos_pronosticos"
OUT_DIR = BASE_DIR / "salida_gis"
BR_SHP_DIR = OUT_DIR / "esri" / "boton_rojo"
GDB_BR = OUT_DIR / "esri" / "boton_rojo_araucania.gdb"

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(BASE_DIR))
import fuentes as F  # noqa: E402
from vectorizar_capas_rangos import (  # noqa: E402
    cargar_limite_regional,
    crear_srs,
    interpolar_grilla_fina,
    interpolar_idw_estaciones,
)

# Umbrales Botón Rojo
HC_MAX = 8.0
RAFAGA_MIN = 20.0

# 10 clases exactas de HC/FeatureServer/0
CLASES_HC = [
    (1, 0.0, 2.0, "0 - 2"),
    (2, 2.0, 4.0, "2 - 4"),
    (3, 4.0, 6.0, "4 - 6"),
    (4, 6.0, 8.0, "6 - 8"),
    (5, 8.0, 10.0, "8 - 10"),
    (6, 10.0, 12.0, "10 - 12"),
    (7, 12.0, 15.0, "12 - 15"),
    (8, 15.0, 20.0, "15 - 20"),
    (9, 20.0, 25.0, "20 - 25"),
    (10, 25.0, 100.0, "Mayor a 25"),
]


def hc_simard(t: np.ndarray, hr: np.ndarray) -> np.ndarray:
    """Humedad de combustible fino muerto (%) según Simard (1968)."""
    emc = np.where(
        hr < 10.0,
        0.03229 + 0.281073 * hr - 0.000578 * hr * t,
        np.where(
            hr <= 50.0,
            2.22749 + 0.160107 * hr - 0.01478 * t,
            21.0606 + 0.005565 * (hr ** 2) - 0.00035 * hr * t - 0.483199 * hr,
        ),
    )
    return np.clip(emc, 0.5, 40.0).astype(np.float32)


def cargar_comunas(srs_wgs84, srs_utm18s) -> list[dict]:
    gj = json.loads((REPO_DIR / "static" / "comunas_araucania.geojson").read_text(encoding="utf-8"))
    ct_utm = osr.CoordinateTransformation(srs_wgs84, srs_utm18s)
    comunas = []
    for feat in gj["features"]:
        geom_sh = shape(feat["geometry"]).buffer(0)
        geom_ogr = ogr.CreateGeometryFromWkb(geom_sh.wkb)
        geom_ogr.Transform(ct_utm)
        com_ha = geom_ogr.GetArea() / 10_000.0
        comunas.append({
            "com": feat["properties"]["comuna"],
            "prov": feat["properties"]["provincia"],
            "reg": "La Araucanía",
            "com_ha": com_ha,
            "geom": geom_sh,
        })
    return comunas


def area_ha_utm(geom_sh, srs_wgs84, srs_utm18s) -> float:
    ct_utm = osr.CoordinateTransformation(srs_wgs84, srs_utm18s)
    g = ogr.CreateGeometryFromWkb(geom_sh.wkb)
    g.Transform(ct_utm)
    return g.GetArea() / 10_000.0


def vectorizar_boton_rojo_dia(
    horas_grid: np.ndarray,
    date_str: str,
    transform,
    comunas: list[dict],
    srs_wgs84,
    srs_utm18s,
) -> list[dict]:
    """Vectoriza el conteo de horas (>0), intersecta con comunas y calcula SUM_br_ha y proportion."""
    por_hora = {}
    for geom_json, val in shapes(horas_grid.astype(np.int16), mask=(horas_grid > 0), transform=transform):
        h = int(val)
        g = shape(geom_json).buffer(0)
        if not g.is_empty:
            por_hora.setdefault(h, []).append(g)

    if not por_hora:
        return []

    # Unir geometrías por cantidad de horas exactas
    uniones_h = {h: unary_union(gs).buffer(0) for h, gs in por_hora.items()}

    # Intersectar con cada comuna y agrupar por (comuna, horas_clase 1..5)
    # Nota: Boton_Rojo/FeatureServer/0 usa horas = 1..5; si hay >5 horas, se agrupa en clase 5
    registros = []
    for c in comunas:
        por_clase = {}
        for h_exact, geom_h in uniones_h.items():
            if not geom_h.intersects(c["geom"]):
                continue
            inter = geom_h.intersection(c["geom"]).buffer(0)
            if inter.is_empty:
                continue
            h_clase = min(h_exact, 5)
            por_clase.setdefault(h_clase, []).append((h_exact, inter))

        for h_clase, items in sorted(por_clase.items()):
            geom_clase = unary_union([it[1] for it in items]).buffer(0)
            if geom_clase.is_empty:
                continue
            sum_br_ha = area_ha_utm(geom_clase, srs_wgs84, srs_utm18s)
            if sum_br_ha < 0.01:
                continue
            h_max_exact = max(it[0] for it in items)
            registros.append({
                "horas": int(h_clase),
                "horas_max": int(h_max_exact),
                "date": date_str,
                "reg": c["reg"],
                "prov": c["prov"],
                "com": c["com"],
                "com_ha": round(c["com_ha"], 2),
                "SUM_br_ha": round(sum_br_ha, 2),
                "proportion": round(sum_br_ha / c["com_ha"], 6),
                "geom": geom_clase,
            })
    return registros


def escribir_capa_boton_rojo(ds, srs_wgs84, layer_name: str, registros: list[dict], is_shp: bool):
    lyr = ds.CreateLayer(layer_name, srs_wgs84, ogr.wkbMultiPolygon, options=["ENCODING=UTF-8"] if is_shp else [])
    schema = [
        ("horas", ogr.OFTInteger, 0),
        ("horas_max", ogr.OFTInteger, 0),
        ("date", ogr.OFTString, 20),
        ("reg", ogr.OFTString, 30),
        ("prov", ogr.OFTString, 25),
        ("com", ogr.OFTString, 35),
        ("com_ha", ogr.OFTReal, 0),
        ("SUM_br_ha", ogr.OFTReal, 0),
        ("proportion", ogr.OFTReal, 0),
    ]
    for nombre, tipo, ancho in schema:
        fld = ogr.FieldDefn(nombre, tipo)
        if tipo == ogr.OFTString and ancho:
            fld.SetWidth(ancho)
        lyr.CreateField(fld)

    defn = lyr.GetLayerDefn()
    for reg in registros:
        geom = ogr.CreateGeometryFromWkb(reg["geom"].wkb)
        if geom.GetGeometryType() == ogr.wkbPolygon:
            geom = ogr.ForceToMultiPolygon(geom)
        feat = ogr.Feature(defn)
        for col, _, _ in schema:
            feat.SetField(col, reg[col])
        feat.SetGeometry(geom)
        lyr.CreateFeature(feat)
        feat = None


def escribir_capa_hc(ds, srs_wgs84, srs_utm18s, hc_min_arr: np.ndarray, mask_region: np.ndarray, transform, region_geom, date_str: str, is_shp: bool):
    cls_arr = np.zeros(hc_min_arr.shape, dtype=np.int16)
    for label_id, vmin, vmax, _ in CLASES_HC:
        sel = (~mask_region) & np.isfinite(hc_min_arr) & (hc_min_arr >= vmin) & (hc_min_arr < vmax)
        cls_arr[sel] = label_id

    por_clase = {}
    for geom_json, val in shapes(cls_arr, mask=(cls_arr > 0), transform=transform):
        cid = int(val)
        g = shape(geom_json).buffer(0)
        if not g.is_empty:
            por_clase.setdefault(cid, []).append(g)

    lookup = {c[0]: c for c in CLASES_HC}
    lyr = ds.CreateLayer("hc_min_araucania", srs_wgs84, ogr.wkbMultiPolygon, options=["ENCODING=UTF-8"] if is_shp else [])
    for nombre, tipo, ancho in [
        ("date", ogr.OFTString, 20),
        ("var", ogr.OFTString, 10),
        ("label", ogr.OFTInteger, 0),
        ("rango", ogr.OFTString, 20),
        ("area_km2", ogr.OFTReal, 0),
    ]:
        fld = ogr.FieldDefn(nombre, tipo)
        if tipo == ogr.OFTString and ancho:
            fld.SetWidth(ancho)
        lyr.CreateField(fld)

    ct_utm = osr.CoordinateTransformation(srs_wgs84, srs_utm18s)
    defn = lyr.GetLayerDefn()
    for cid in sorted(por_clase):
        merged = unary_union(por_clase[cid]).intersection(region_geom).buffer(0)
        if merged.is_empty:
            continue
        geoms = list(merged.geoms) if isinstance(merged, MultiPolygon) else ([merged] if isinstance(merged, Polygon) else [])
        _, _, _, rango_txt = lookup[cid]
        for g in geoms:
            if g.is_empty or g.area < 1e-7:
                continue
            geom_ogr = ogr.CreateGeometryFromWkb(g.wkb)
            if geom_ogr.GetGeometryType() == ogr.wkbPolygon:
                geom_ogr = ogr.ForceToMultiPolygon(geom_ogr)
            geom_utm = geom_ogr.Clone()
            geom_utm.Transform(ct_utm)
            area_km2 = geom_utm.GetArea() / 1_000_000.0

            feat = ogr.Feature(defn)
            feat.SetField("date", date_str)
            feat.SetField("var", "HC")
            feat.SetField("label", int(cid))
            feat.SetField("rango", rango_txt)
            feat.SetField("area_km2", round(area_km2, 3))
            feat.SetGeometry(geom_ogr)
            lyr.CreateFeature(feat)
            feat = None


def main():
    BR_SHP_DIR.mkdir(parents=True, exist_ok=True)
    if GDB_BR.exists():
        shutil.rmtree(GDB_BR)

    meta = json.loads((DATOS_DIR / "meta.json").read_text(encoding="utf-8"))
    generado_utc = pd.Timestamp(meta["generado"])
    desde_local = generado_utc.tz_convert("America/Santiago").tz_localize(None).floor("h")

    grilla_df = pd.read_parquet(DATOS_DIR / "grilla.parquet")
    det_df = pd.read_parquet(DATOS_DIR / "det.parquet")

    paso = 0.02
    lats = np.round(np.arange(-37.6, -39.601, -paso), 4)
    lons = np.round(np.arange(-73.6, -70.799, paso), 4)
    transform = from_origin(float(lons[0]) - paso / 2.0, float(lats[0]) + paso / 2.0, paso, paso)

    region_geom = cargar_limite_regional()
    mask_region = geometry_mask([region_geom], out_shape=(len(lats), len(lons)), transform=transform, invert=False)

    srs_wgs84 = crear_srs(4326)
    srs_utm18s = crear_srs(32718)
    comunas = cargar_comunas(srs_wgs84, srs_utm18s)

    hr_med = {
        s["id"]: (s["lat"], s["lon"], det_df[[c for c in det_df.columns if c.startswith(s["id"] + "|humedad|")]].median(axis=1))
        for s in F.SITIOS
        if any(c.startswith(s["id"] + "|humedad|") for c in det_df.columns)
    }

    grilla_fut = grilla_df[grilla_df["tiempo"] >= desde_local].copy()
    horas_t, t_cube = F.cubo(grilla_fut, "temperatura", "mediana")
    _, r_cube = F.cubo(grilla_fut, "rafaga", "mediana")

    hc_min_global = np.full((len(lats), len(lons)), np.inf, dtype=np.float32)
    dias = sorted(set(horas_t.strftime("%Y-%m-%d")))

    todos_registros = []
    por_dia_registros = {}

    for day in dias:
        idx = np.where(horas_t.strftime("%Y-%m-%d") == day)[0]
        cnt_br = np.zeros((len(lats), len(lons)), dtype=np.int16)
        for k in idx:
            ts = horas_t[k]
            t_fin = interpolar_grilla_fina(t_cube[k], lats, lons)
            r_fin = interpolar_grilla_fina(r_cube[k], lats, lons)
            rows = [{"lat": la, "lon": lo, "hr": ser.loc[ts]} for la, lo, ser in hr_med.values() if ts in ser.index]
            hr_fin = interpolar_idw_estaciones(pd.DataFrame(rows), "hr", lats, lons)
            hc_fin = hc_simard(t_fin, hr_fin)
            hc_min_global = np.minimum(hc_min_global, hc_fin)
            cnt_br += (~mask_region) & (hc_fin <= HC_MAX) & (r_fin >= RAFAGA_MIN)

        regs = vectorizar_boton_rojo_dia(cnt_br, day, transform, comunas, srs_wgs84, srs_utm18s)
        if regs:
            por_dia_registros[day] = regs
            todos_registros.extend(regs)

    gdb_drv = ogr.GetDriverByName("OpenFileGDB")
    gdb_ds = gdb_drv.CreateDataSource(str(GDB_BR))
    shp_drv = ogr.GetDriverByName("ESRI Shapefile")

    # 1. Capa consolidada diaria (boton_rojo_diario)
    escribir_capa_boton_rojo(gdb_ds, srs_wgs84, "boton_rojo_diario", todos_registros, is_shp=False)
    shp_all = BR_SHP_DIR / "boton_rojo_diario.shp"
    if shp_all.exists():
        shp_drv.DeleteDataSource(str(shp_all))
    s_ds = shp_drv.CreateDataSource(str(shp_all))
    escribir_capa_boton_rojo(s_ds, srs_wgs84, "boton_rojo_diario", todos_registros, is_shp=True)
    s_ds = None

    # 2. Capas individuales por día con Botón Rojo activo
    for day, regs in por_dia_registros.items():
        lname = f"boton_rojo_{day.replace('-', '_')}"
        escribir_capa_boton_rojo(gdb_ds, srs_wgs84, lname, regs, is_shp=False)
        shp_d = BR_SHP_DIR / f"{lname}.shp"
        if shp_d.exists():
            shp_drv.DeleteDataSource(str(shp_d))
        s_ds = shp_drv.CreateDataSource(str(shp_d))
        escribir_capa_boton_rojo(s_ds, srs_wgs84, lname, regs, is_shp=True)
        s_ds = None

    # 3. Capa HC mínima (10 clases de HC/FeatureServer/0)
    date_ref = f"{desde_local:%Y-%m-%d}"
    escribir_capa_hc(gdb_ds, srs_wgs84, srs_utm18s, hc_min_global, mask_region, transform, region_geom, date_ref, is_shp=False)
    shp_hc = BR_SHP_DIR / "hc_min_araucania.shp"
    if shp_hc.exists():
        shp_drv.DeleteDataSource(str(shp_hc))
    s_ds = shp_drv.CreateDataSource(str(shp_hc))
    escribir_capa_hc(s_ds, srs_wgs84, srs_utm18s, hc_min_global, mask_region, transform, region_geom, date_ref, is_shp=True)
    s_ds = None

    gdb_ds = None
    print("BOTON ROJO OK:", {d: len(r) for d, r in por_dia_registros.items()}, "total:", len(todos_registros))


if __name__ == "__main__":
    main()
