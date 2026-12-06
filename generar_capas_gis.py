"""
Extrae la base de datos de pronósticos meteorológicos de Meteo Araucanía
(rama `datos` de `meteo-araucania`) y genera:
  1. Capas Raster (GeoTIFF multibanda, GeoTIFF por variable y Esri ASCII .asc)
     a partir de la grilla regional de 0,2° (mediana de los 7 modelos).
  2. Capas Esri (Shapefile .shp y File Geodatabase .gdb):
     - `estaciones_pronostico` (puntos): 72 estaciones con resumen de pronóstico.
     - `grilla_pronostico_celdas` (polígonos 0,2°): celdas de grilla con resumen.
     - `comunas_pronostico` (polígonos): 32 comunas de La Araucanía con estadísticas.

Uso:
    python generar_capas_gis.py
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

BASE_DIR = Path(r"C:\Users\luis.gonzalez.rodrig\Desktop\UAPIF 2026\github_conaf\Capa quemas")
REPO_DIR = BASE_DIR / "meteo-araucania"
DATOS_DIR = BASE_DIR / "datos_pronosticos"
OUT_DIR = BASE_DIR / "salida_gis"
RASTER_DIR = OUT_DIR / "raster"
ESRI_DIR = OUT_DIR / "esri"
SHP_DIR = ESRI_DIR / "shapefiles"
GDB_PATH = ESRI_DIR / "meteo_araucania.gdb"

sys.path.insert(0, str(REPO_DIR))
import fuentes as F  # noqa: E402


def limpiar_salidas():
    RASTER_DIR.mkdir(parents=True, exist_ok=True)
    SHP_DIR.mkdir(parents=True, exist_ok=True)
    if GDB_PATH.exists():
        shutil.rmtree(GDB_PATH)


def calcular_resumen_grilla(grilla_df: pd.DataFrame, desde_fecha: pd.Timestamp) -> dict[str, np.ndarray]:
    """Calcula arreglos 2D (lat x lon, norte a sur) de la mediana multimodelo
    para el horizonte de pronóstico (>= desde_fecha)."""
    df_fut = grilla_df[grilla_df["tiempo"] >= desde_fecha].copy()
    if df_fut.empty:
        df_fut = grilla_df.copy()

    _, temp = F.cubo(df_fut, "temperatura", "mediana")
    _, viento = F.cubo(df_fut, "viento", "mediana")
    _, rafaga = F.cubo(df_fut, "rafaga", "mediana")
    _, precip = F.cubo(df_fut, "precipitacion", "mediana")
    _, presion = F.cubo(df_fut, "presion", "mediana")

    # Dirección vectorial media (a partir de componentes u, v)
    _, uv = F.cubo(df_fut, "uv", "mediana")
    u_mean = np.nanmean(uv[0], axis=0)
    v_mean = np.nanmean(uv[1], axis=0)
    # Dirección desde donde viene el viento (0° = N, 90° = E)
    dir_mean = (np.degrees(np.arctan2(-u_mean, -v_mean)) + 360.0) % 360.0

    resumen = {
        "temp_max": np.nanmax(temp, axis=0).astype(np.float32),
        "temp_mean": np.nanmean(temp, axis=0).astype(np.float32),
        "temp_min": np.nanmin(temp, axis=0).astype(np.float32),
        "viento_max": np.nanmax(viento, axis=0).astype(np.float32),
        "viento_mean": np.nanmean(viento, axis=0).astype(np.float32),
        "rafaga_max": np.nanmax(rafaga, axis=0).astype(np.float32),
        "dir_mean": dir_mean.astype(np.float32),
        "precip_tot": np.nansum(precip, axis=0).astype(np.float32),
        "presion_mean": np.nanmean(presion, axis=0).astype(np.float32),
    }
    return resumen


def exportar_rasters(resumen: dict[str, np.ndarray], meta_info: dict):
    """Exporta GeoTIFF multibanda, GeoTIFF individuales y Esri ASCII Grid (.asc)."""
    paso = 0.2
    # GRILLA_LAT va de -37.6 (norte) a -39.6 (sur); GRILLA_LON de -73.6 (oeste) a -70.8 (este)
    # from_origin espera esquina superior izquierda (borde exterior de la celda)
    west = float(F.GRILLA_LON[0]) - paso / 2.0
    north = float(F.GRILLA_LAT[0]) + paso / 2.0
    transform = from_origin(west, north, paso, paso)
    height, width = len(F.GRILLA_LAT), len(F.GRILLA_LON)
    nodata = -9999.0

    bandas = list(resumen.keys())
    multiband_path = RASTER_DIR / "araucania_pronostico_resumen.tif"
    with rasterio.open(
        multiband_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=len(bandas),
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=nodata,
        compress="lzw",
    ) as dst:
        dst.update_tags(
            GENERADO_UTC=meta_info["generado"],
            HORIZONTE=meta_info["horizonte_grilla"],
            FUENTE="Open-Meteo (mediana 7 modelos: GFS, IFS, ICON, GEM, GSM, UM, ARPEGE)",
        )
        for idx, nombre in enumerate(bandas, start=1):
            arr = np.where(np.isnan(resumen[nombre]), nodata, resumen[nombre]).astype(np.float32)
            dst.write(arr, idx)
            dst.set_band_description(idx, nombre)

    # Exportar individuales GeoTIFF y Esri ASCII Grid (.asc)
    aaigrid_drv = gdal.GetDriverByName("AAIGrid")
    for nombre, arr_raw in resumen.items():
        arr = np.where(np.isnan(arr_raw), nodata, arr_raw).astype(np.float32)
        tif_path = RASTER_DIR / f"araucania_{nombre}.tif"
        with rasterio.open(
            tif_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
            nodata=nodata,
            compress="lzw",
        ) as dst:
            dst.write(arr, 1)
            dst.set_band_description(1, nombre)

        asc_path = RASTER_DIR / f"araucania_{nombre}.asc"
        src_ds = gdal.Open(str(tif_path))
        aaigrid_drv.CreateCopy(str(asc_path), src_ds, strict=0)
        src_ds = None


def calcular_resumen_estaciones(det_df: pd.DataFrame, desde_fecha: pd.Timestamp) -> pd.DataFrame:
    """Calcula mediana multimodelo por estación y variable para horas >= desde_fecha."""
    df_fut = det_df[det_df.index >= desde_fecha]
    if df_fut.empty:
        df_fut = det_df

    # Agrupar columnas "sitio|variable|modelo" -> mediana entre modelos por (sitio, variable)
    por_sitio_var = {}
    for col in df_fut.columns:
        sid, var, _modelo = col.split("|", 2)
        por_sitio_var.setdefault((sid, var), []).append(df_fut[col].values)

    filas = []
    for s in F.SITIOS:
        sid = s["id"]
        fila = {
            "id": sid,
            "nombre": s["nombre"],
            "fuente": s["fuente"],
            "codigo": s["codigo"],
            "comuna": s["comuna"],
            "grupo": s["grupo"],
            "lat": float(s["lat"]),
            "lon": float(s["lon"]),
            "alt_m": int(s["alt"]),
        }

        def serie_mediana(var):
            cols = por_sitio_var.get((sid, var))
            if not cols:
                return None
            mat = np.vstack(cols)
            return np.nanmedian(mat, axis=0)

        t = serie_mediana("temperatura")
        hr = serie_mediana("humedad")
        v = serie_mediana("viento")
        r = serie_mediana("rafaga")
        pp = serie_mediana("precipitacion")
        p = serie_mediana("presion")

        fila["temp_max"] = float(np.nanmax(t)) if t is not None else np.nan
        fila["temp_mean"] = float(np.nanmean(t)) if t is not None else np.nan
        fila["temp_min"] = float(np.nanmin(t)) if t is not None else np.nan
        fila["hr_min"] = float(np.nanmin(hr)) if hr is not None else np.nan
        fila["hr_mean"] = float(np.nanmean(hr)) if hr is not None else np.nan
        fila["hr_max"] = float(np.nanmax(hr)) if hr is not None else np.nan
        fila["viento_max"] = float(np.nanmax(v)) if v is not None else np.nan
        fila["viento_med"] = float(np.nanmean(v)) if v is not None else np.nan
        fila["rafaga_max"] = float(np.nanmax(r)) if r is not None else np.nan
        fila["precip_tot"] = float(np.nansum(pp)) if pp is not None else np.nan
        fila["pres_mean"] = float(np.nanmean(p)) if p is not None else np.nan
        filas.append(fila)

    return pd.DataFrame(filas)


def _crear_srs_wgs84() -> osr.SpatialReference:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


def _definir_campos(layer, schema: list[tuple[str, int, int]]):
    for nombre, tipo, ancho in schema:
        fld = ogr.FieldDefn(nombre, tipo)
        if tipo == ogr.OFTString and ancho:
            fld.SetWidth(ancho)
        layer.CreateField(fld)


def _escribir_estaciones(ds, srs, df_est: pd.DataFrame, layer_name: str, is_shp: bool):
    lyr = ds.CreateLayer(layer_name, srs, ogr.wkbPoint, options=["ENCODING=UTF-8"] if is_shp else [])
    schema = [
        ("id", ogr.OFTString, 40),
        ("nombre", ogr.OFTString, 60),
        ("fuente", ogr.OFTString, 10),
        ("codigo", ogr.OFTString, 20),
        ("comuna", ogr.OFTString, 30),
        ("grupo", ogr.OFTString, 15),
        ("lat", ogr.OFTReal, 0),
        ("lon", ogr.OFTReal, 0),
        ("alt_m", ogr.OFTInteger, 0),
        ("temp_max", ogr.OFTReal, 0),
        ("temp_mean", ogr.OFTReal, 0),
        ("temp_min", ogr.OFTReal, 0),
        ("hr_min", ogr.OFTReal, 0),
        ("hr_mean", ogr.OFTReal, 0),
        ("hr_max", ogr.OFTReal, 0),
        ("viento_max", ogr.OFTReal, 0),
        ("viento_med", ogr.OFTReal, 0),
        ("rafaga_max", ogr.OFTReal, 0),
        ("precip_tot", ogr.OFTReal, 0),
        ("pres_mean", ogr.OFTReal, 0),
    ]
    _definir_campos(lyr, schema)
    defn = lyr.GetLayerDefn()
    for _, row in df_est.iterrows():
        feat = ogr.Feature(defn)
        for col, _, _ in schema:
            val = row[col]
            if pd.notna(val):
                feat.SetField(col, int(val) if col == "alt_m" else (float(val) if isinstance(val, (float, np.floating)) else str(val)))
        pt = ogr.Geometry(ogr.wkbPoint)
        pt.AddPoint(float(row["lon"]), float(row["lat"]))
        feat.SetGeometry(pt)
        lyr.CreateFeature(feat)
        feat = None


def _escribir_grilla_celdas(ds, srs, resumen: dict[str, np.ndarray], layer_name: str, is_shp: bool):
    lyr = ds.CreateLayer(layer_name, srs, ogr.wkbPolygon, options=["ENCODING=UTF-8"] if is_shp else [])
    schema = [
        ("lat_centro", ogr.OFTReal, 0),
        ("lon_centro", ogr.OFTReal, 0),
        ("temp_max", ogr.OFTReal, 0),
        ("temp_mean", ogr.OFTReal, 0),
        ("temp_min", ogr.OFTReal, 0),
        ("viento_max", ogr.OFTReal, 0),
        ("viento_med", ogr.OFTReal, 0),
        ("rafaga_max", ogr.OFTReal, 0),
        ("dir_mean", ogr.OFTReal, 0),
        ("precip_tot", ogr.OFTReal, 0),
        ("pres_mean", ogr.OFTReal, 0),
    ]
    _definir_campos(lyr, schema)
    defn = lyr.GetLayerDefn()
    half = 0.1
    for iy, lat in enumerate(F.GRILLA_LAT):
        for ix, lon in enumerate(F.GRILLA_LON):
            feat = ogr.Feature(defn)
            feat.SetField("lat_centro", float(lat))
            feat.SetField("lon_centro", float(lon))
            feat.SetField("temp_max", float(resumen["temp_max"][iy, ix]))
            feat.SetField("temp_mean", float(resumen["temp_mean"][iy, ix]))
            feat.SetField("temp_min", float(resumen["temp_min"][iy, ix]))
            feat.SetField("viento_max", float(resumen["viento_max"][iy, ix]))
            feat.SetField("viento_med", float(resumen["viento_mean"][iy, ix]))
            feat.SetField("rafaga_max", float(resumen["rafaga_max"][iy, ix]))
            feat.SetField("dir_mean", float(resumen["dir_mean"][iy, ix]))
            feat.SetField("precip_tot", float(resumen["precip_tot"][iy, ix]))
            feat.SetField("pres_mean", float(resumen["presion_mean"][iy, ix]))

            ring = ogr.Geometry(ogr.wkbLinearRing)
            ring.AddPoint(float(lon - half), float(lat + half))
            ring.AddPoint(float(lon + half), float(lat + half))
            ring.AddPoint(float(lon + half), float(lat - half))
            ring.AddPoint(float(lon - half), float(lat - half))
            ring.AddPoint(float(lon - half), float(lat + half))
            poly = ogr.Geometry(ogr.wkbPolygon)
            poly.AddGeometry(ring)
            feat.SetGeometry(poly)
            lyr.CreateFeature(feat)
            feat = None


def _escribir_comunas(ds, srs, df_est: pd.DataFrame, layer_name: str, is_shp: bool):
    gj_path = REPO_DIR / "static" / "comunas_araucania.geojson"
    gj_ds = ogr.Open(str(gj_path))
    gj_lyr = gj_ds.GetLayer(0)

    agg = df_est.groupby("comuna").agg(
        n_est=("id", "count"),
        temp_max=("temp_max", "max"),
        temp_mean=("temp_mean", "mean"),
        temp_min=("temp_min", "min"),
        hr_min=("hr_min", "min"),
        hr_mean=("hr_mean", "mean"),
        viento_max=("viento_max", "max"),
        rafaga_max=("rafaga_max", "max"),
        precip_tot=("precip_tot", "mean"),
    ).to_dict("index")

    lyr = ds.CreateLayer(layer_name, srs, ogr.wkbMultiPolygon, options=["ENCODING=UTF-8"] if is_shp else [])
    schema = [
        ("comuna", ogr.OFTString, 40),
        ("provincia", ogr.OFTString, 30),
        ("n_est", ogr.OFTInteger, 0),
        ("temp_max", ogr.OFTReal, 0),
        ("temp_mean", ogr.OFTReal, 0),
        ("temp_min", ogr.OFTReal, 0),
        ("hr_min", ogr.OFTReal, 0),
        ("hr_mean", ogr.OFTReal, 0),
        ("viento_max", ogr.OFTReal, 0),
        ("rafaga_max", ogr.OFTReal, 0),
        ("precip_tot", ogr.OFTReal, 0),
    ]
    _definir_campos(lyr, schema)
    defn = lyr.GetLayerDefn()

    for src_feat in gj_lyr:
        comuna = src_feat.GetField("comuna")
        provincia = src_feat.GetField("provincia")
        stats = agg.get(comuna, {})

        feat = ogr.Feature(defn)
        feat.SetField("comuna", str(comuna))
        feat.SetField("provincia", str(provincia))
        feat.SetField("n_est", int(stats.get("n_est", 0)))
        for k in ("temp_max", "temp_mean", "temp_min", "hr_min", "hr_mean", "viento_max", "rafaga_max", "precip_tot"):
            val = stats.get(k)
            if val is not None and pd.notna(val):
                feat.SetField(k, float(val))

        geom = src_feat.GetGeometryRef().Clone()
        if geom.GetGeometryType() == ogr.wkbPolygon:
            geom = ogr.ForceToMultiPolygon(geom)
        feat.SetGeometry(geom)
        lyr.CreateFeature(feat)
        feat = None
    gj_ds = None


def exportar_esri(df_est: pd.DataFrame, resumen_grilla: dict[str, np.ndarray]):
    srs = _crear_srs_wgs84()

    # 1. Esri File Geodatabase (.gdb)
    gdb_drv = ogr.GetDriverByName("OpenFileGDB")
    gdb_ds = gdb_drv.CreateDataSource(str(GDB_PATH))
    _escribir_estaciones(gdb_ds, srs, df_est, "estaciones_pronostico", is_shp=False)
    _escribir_grilla_celdas(gdb_ds, srs, resumen_grilla, "grilla_pronostico_celdas", is_shp=False)
    _escribir_comunas(gdb_ds, srs, df_est, "comunas_pronostico", is_shp=False)
    gdb_ds = None

    # 2. Esri Shapefiles (.shp)
    shp_drv = ogr.GetDriverByName("ESRI Shapefile")
    for name, fn in [
        ("estaciones_pronostico", lambda ds: _escribir_estaciones(ds, srs, df_est, "estaciones_pronostico", is_shp=True)),
        ("grilla_pronostico_celdas", lambda ds: _escribir_grilla_celdas(ds, srs, resumen_grilla, "grilla_pronostico_celdas", is_shp=True)),
        ("comunas_pronostico", lambda ds: _escribir_comunas(ds, srs, df_est, "comunas_pronostico", is_shp=True)),
    ]:
        shp_path = SHP_DIR / f"{name}.shp"
        if shp_path.exists():
            shp_drv.DeleteDataSource(str(shp_path))
        ds = shp_drv.CreateDataSource(str(shp_path))
        fn(ds)
        ds = None


def main():
    limpiar_salidas()
    meta = json.loads((DATOS_DIR / "meta.json").read_text(encoding="utf-8"))
    generado_utc = pd.Timestamp(meta["generado"])
    desde_local = generado_utc.tz_convert("America/Santiago").tz_localize(None).floor("h")

    grilla_df = pd.read_parquet(DATOS_DIR / "grilla.parquet")
    det_df = pd.read_parquet(DATOS_DIR / "det.parquet")

    meta_info = {
        "generado": meta["generado"],
        "horizonte_grilla": f"{desde_local:%Y-%m-%d %H:%M} -> {grilla_df['tiempo'].max():%Y-%m-%d %H:%M}",
        "horizonte_estaciones": f"{desde_local:%Y-%m-%d %H:%M} -> {det_df.index.max():%Y-%m-%d %H:%M}",
    }

    resumen_grilla = calcular_resumen_grilla(grilla_df, desde_local)
    exportar_rasters(resumen_grilla, meta_info)

    df_est = calcular_resumen_estaciones(det_df, desde_local)
    df_est.to_csv(OUT_DIR / "estaciones_pronostico.csv", index=False, encoding="utf-8-sig")
    exportar_esri(df_est, resumen_grilla)

    (OUT_DIR / "resumen_metadatos.json").write_text(
        json.dumps(meta_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("OK:", json.dumps(meta_info, ensure_ascii=False))


if __name__ == "__main__":
    main()
