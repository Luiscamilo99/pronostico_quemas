"""
Script autocontenido para actualizar diariamente las capas GeoJSON de Botón Rojo,
Humedad de Combustible (HC) y Estaciones en La Araucanía, listo para GitHub Actions
y GitHub Pages / ArcGIS Online (carga desde URL GeoJSON).

Fuentes:
  - Pronósticos horarios: rama `datos` de Heszo/monitor-meteo-araucania
  - Límites comunales: meteo-araucania/static/comunas_araucania.geojson

Uso en GitHub Actions (descarga desde GitHub):
    python scripts/actualizar_capas_web.py

Uso local con archivos ya descargados:
    python scripts/actualizar_capas_web.py --local datos_pronosticos
"""
import argparse
import io
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rasterio.features import geometry_mask, shapes
from rasterio.transform import from_origin
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import transform as shapely_transform, unary_union

ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = ROOT / "docs" / "data"

URL_DATOS_BASE = "https://raw.githubusercontent.com/Heszo/monitor-meteo-araucania/datos"
URL_COMUNAS = "https://raw.githubusercontent.com/Heszo/monitor-meteo-araucania/main/static/comunas_araucania.geojson"
URL_DMC_RSS = "https://archivos.meteochile.gob.cl/portaldmc/rss/rss.php"

HC_MAX = 8.0
RAFAGA_MIN = 20.0

GRILLA_LAT = np.round(np.arange(-37.6, -39.61, -0.2), 2)
GRILLA_LON = np.round(np.arange(-73.6, -70.79, 0.2), 2)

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


def cargar_insumos(local_dir: Path | None):
    if local_dir is not None:
        meta = json.loads((local_dir / "meta.json").read_text(encoding="utf-8"))
        grilla_df = pd.read_parquet(local_dir / "grilla.parquet")
        det_df = pd.read_parquet(local_dir / "det.parquet")
        comunas_path = ROOT / "meteo-araucania" / "static" / "comunas_araucania.geojson"
        if comunas_path.exists():
            comunas_gj = json.loads(comunas_path.read_text(encoding="utf-8"))
        else:
            comunas_gj = requests.get(URL_COMUNAS, timeout=30).json()
    else:
        meta = requests.get(f"{URL_DATOS_BASE}/meta.json", timeout=30).json()
        grilla_df = pd.read_parquet(io.BytesIO(requests.get(f"{URL_DATOS_BASE}/grilla.parquet", timeout=60).content))
        det_df = pd.read_parquet(io.BytesIO(requests.get(f"{URL_DATOS_BASE}/det.parquet", timeout=60).content))
        comunas_gj = requests.get(URL_COMUNAS, timeout=30).json()
    return meta, grilla_df, det_df, comunas_gj


def area_hectareas_aprox(geom_wgs84) -> float:
    """Área aproximada en hectáreas usando proyección métrica local (sin dependencias GDAL)."""
    # Proyección equirectangular centrada en La Araucanía (-38.6°, -72.2°)
    lat0_rad = np.deg2rad(-38.6)
    r_earth = 6371000.0

    def proj(x, y, z=None):
        x_m = np.deg2rad(x) * r_earth * np.cos(lat0_rad)
        y_m = np.deg2rad(y) * r_earth
        return (x_m, y_m) if z is None else (x_m, y_m, z)

    g_m = shapely_transform(proj, geom_wgs84)
    return float(g_m.area / 10_000.0)


def cubo_mediana(df: pd.DataFrame, variable: str):
    horas = np.sort(df["tiempo"].unique())
    it = np.searchsorted(horas, df["tiempo"].values)
    iy = np.abs(df["lat"].values[:, None] - GRILLA_LAT).argmin(axis=1)
    ix = np.abs(df["lon"].values[:, None] - GRILLA_LON).argmin(axis=1)

    cols = [c for c in df.columns if c.startswith(f"{variable}|")]
    arrs = []
    for c in cols:
        a = np.full((len(horas), len(GRILLA_LAT), len(GRILLA_LON)), np.nan, np.float32)
        a[it, iy, ix] = df[c].values
        arrs.append(a)
    return pd.DatetimeIndex(horas), np.nanmedian(arrs, axis=0)


def interpolar_grilla(arr_2d: np.ndarray, lats_dst: np.ndarray, lons_dst: np.ndarray) -> np.ndarray:
    lats_src = np.sort(GRILLA_LAT)
    lons_src = np.sort(GRILLA_LON)
    interp = RegularGridInterpolator((lats_src, lons_src), arr_2d[::-1, :], method="linear", bounds_error=False, fill_value=np.nan)
    lon_g, lat_g = np.meshgrid(lons_dst, lats_dst)
    return interp(np.column_stack([lat_g.ravel(), lon_g.ravel()])).reshape(len(lats_dst), len(lons_dst)).astype(np.float32)


def interpolar_idw(lats_est: np.ndarray, lons_est: np.ndarray, vals: np.ndarray, lats_dst: np.ndarray, lons_dst: np.ndarray) -> np.ndarray:
    lon_g, lat_g = np.meshgrid(lons_dst, lats_dst)
    d2 = (lat_g[None, :, :] - lats_est[:, None, None]) ** 2 + (lon_g[None, :, :] - lons_est[:, None, None]) ** 2
    d2 = np.maximum(d2, 1e-10)
    w = 1.0 / d2
    return (np.sum(w * vals[:, None, None], axis=0) / np.sum(w, axis=0)).astype(np.float32)


def hc_simard(t: np.ndarray, hr: np.ndarray) -> np.ndarray:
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


def extraer_sitios_desde_fuentes():
    fuentes_path = ROOT / "meteo-araucania" / "fuentes.py"
    if fuentes_path.exists():
        sys.path.insert(0, str(fuentes_path.parent))
        import fuentes as F  # noqa: E402
        return F.SITIOS
    # En GitHub Actions descargamos fuentes.py o usamos el catálogo embebido si no está clonado meteo-araucania
    r = requests.get("https://raw.githubusercontent.com/Heszo/monitor-meteo-araucania/main/fuentes.py", timeout=30)
    ns = {}
    exec(compile(r.text, "fuentes.py", "exec"), ns)
    return ns["SITIOS"]


def _cap_polygon_to_geom(poly_txt: str):
    coords = []
    for par in poly_txt.strip().split():
        la_s, lo_s = par.split(",")
        coords.append((float(lo_s), float(la_s)))
    if len(coords) < 3:
        return None
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    return Polygon(coords).buffer(0)


def _cap_circle_to_geom(circ_txt: str, n_pts: int = 36):
    partes = circ_txt.strip().split()
    la_s, lo_s = partes[0].split(",")
    lat0, lon0 = float(la_s), float(lo_s)
    rad_km = float(partes[1]) if len(partes) > 1 else 50.0
    dlat = rad_km / 111.32
    dlon = rad_km / (111.32 * max(np.cos(np.deg2rad(lat0)), 0.1))
    ang = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    coords = [(lon0 + dlon * np.cos(a), lat0 + dlat * np.sin(a)) for a in ang]
    coords.append(coords[0])
    return Polygon(coords)


def actualizar_dmc_alertas(region_geom) -> tuple[list[dict], str]:
    """Descarga y parsea el feed RSS/CAP oficial de Avisos, Alertas y Alarmas de la DMC."""
    features = []
    pub_date = ""
    try:
        rss_resp = requests.get(URL_DMC_RSS, timeout=20)
        rss_resp.raise_for_status()
        rss_root = ET.fromstring(rss_resp.content)
        pub_date = (rss_root.findtext("./channel/pubDate") or "").strip()
    except Exception as ex:
        print("WARN DMC RSS:", ex)
        return features, pub_date

    ns = {"cap": "urn:oasis:names:tc:emergency:cap:1.2"}
    for item in rss_root.findall("./channel/item"):
        link = (item.findtext("link") or "").strip()
        titulo_rss = (item.findtext("title") or "").strip()
        cat_rss = (item.findtext("category") or "Aviso").strip()
        if not link:
            continue
        try:
            cap_resp = requests.get(link, timeout=20)
            cap_resp.raise_for_status()
            cap_root = ET.fromstring(cap_resp.content)
        except Exception as ex:
            print("WARN DMC CAP:", link, ex)
            continue

        info = cap_root.find("cap:info", ns)
        if info is None:
            continue
        props_base = {
            "tipo": cat_rss,
            "titulo": titulo_rss or (info.findtext("cap:headline", "", ns) or "").strip(),
            "evento": (info.findtext("cap:event", "", ns) or "").strip(),
            "severidad": (info.findtext("cap:severity", "", ns) or "").strip(),
            "urgencia": (info.findtext("cap:urgency", "", ns) or "").strip(),
            "certeza": (info.findtext("cap:certainty", "", ns) or "").strip(),
            "inicio": (info.findtext("cap:onset", "", ns) or "").strip(),
            "expira": (info.findtext("cap:expires", "", ns) or "").strip(),
            "descripcion": (info.findtext("cap:description", "", ns) or "").strip(),
            "web": (info.findtext("cap:web", "", ns) or "").strip(),
            "url_xml": link,
        }

        for area in info.findall("cap:area", ns):
            area_desc = (area.findtext("cap:areaDesc", "", ns) or "").strip()
            geoms = []
            for poly_el in area.findall("cap:polygon", ns):
                g = _cap_polygon_to_geom(poly_el.text or "")
                if g is not None and not g.is_empty:
                    geoms.append(g)
            for circ_el in area.findall("cap:circle", ns):
                g = _cap_circle_to_geom(circ_el.text or "")
                if g is not None and not g.is_empty:
                    geoms.append(g)
            for g in geoms:
                es_araucania = bool(
                    g.intersects(region_geom)
                    or "araucania" in area_desc.lower()
                    or "araucanía" in area_desc.lower()
                )
                features.append({
                    "type": "Feature",
                    "properties": props_base | {"area": area_desc, "araucania": es_araucania},
                    "geometry": mapping(g.simplify(0.002, preserve_topology=True)),
                })
    return features, pub_date


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, default=None, help="Carpeta local con los parquet/meta.json")
    args = parser.parse_args()

    OUT_DATA.mkdir(parents=True, exist_ok=True)
    meta, grilla_df, det_df, comunas_gj = cargar_insumos(args.local)
    sitios = extraer_sitios_desde_fuentes()

    generado_utc = pd.Timestamp(meta["generado"])
    desde_local = generado_utc.tz_convert("America/Santiago").tz_localize(None).floor("h")

    comunas = []
    for feat in comunas_gj["features"]:
        g = shape(feat["geometry"]).buffer(0)
        comunas.append({
            "com": feat["properties"]["comuna"],
            "prov": feat["properties"]["provincia"],
            "reg": "La Araucanía",
            "com_ha": area_hectareas_aprox(g),
            "geom": g,
        })
    region_geom = unary_union([c["geom"] for c in comunas]).buffer(0)

    paso = 0.02
    lats = np.round(np.arange(-37.6, -39.601, -paso), 4)
    lons = np.round(np.arange(-73.6, -70.799, paso), 4)
    transform = from_origin(float(lons[0]) - paso / 2.0, float(lats[0]) + paso / 2.0, paso, paso)
    mask_region = geometry_mask([region_geom], out_shape=(len(lats), len(lons)), transform=transform, invert=False)

    # Series horarias de humedad por estación
    hr_est = []
    for s in sitios:
        cols = [c for c in det_df.columns if c.startswith(s["id"] + "|humedad|")]
        if cols:
            hr_est.append((s["lat"], s["lon"], det_df[cols].median(axis=1)))

    grilla_fut = grilla_df[grilla_df["tiempo"] >= desde_local].copy()
    if grilla_fut.empty:
        grilla_fut = grilla_df.copy()

    horas_t, t_cube = cubo_mediana(grilla_fut, "temperatura")
    _, r_cube = cubo_mediana(grilla_fut, "rafaga")

    hc_min_global = np.full((len(lats), len(lons)), np.inf, dtype=np.float32)
    dias = sorted(set(horas_t.strftime("%Y-%m-%d")))
    features_br = []
    resumen_dias = {}

    for day in dias:
        idx = np.where(horas_t.strftime("%Y-%m-%d") == day)[0]
        cnt_br = np.zeros((len(lats), len(lons)), dtype=np.int16)
        for k in idx:
            ts = horas_t[k]
            t_fin = interpolar_grilla(t_cube[k], lats, lons)
            r_fin = interpolar_grilla(r_cube[k], lats, lons)

            pts_la, pts_lo, pts_v = [], [], []
            for la, lo, ser in hr_est:
                if ts in ser.index and np.isfinite(ser.loc[ts]):
                    pts_la.append(la)
                    pts_lo.append(lo)
                    pts_v.append(float(ser.loc[ts]))
            hr_fin = interpolar_idw(np.array(pts_la), np.array(pts_lo), np.array(pts_v), lats, lons)
            hc_fin = hc_simard(t_fin, hr_fin)
            hc_min_global = np.minimum(hc_min_global, hc_fin)
            cnt_br += (~mask_region) & (hc_fin <= HC_MAX) & (r_fin >= RAFAGA_MIN)

        por_hora = {}
        for geom_json, val in shapes(cnt_br, mask=(cnt_br > 0), transform=transform):
            h = int(val)
            g = shape(geom_json).buffer(0)
            if not g.is_empty:
                por_hora.setdefault(h, []).append(g)

        if not por_hora:
            continue

        uniones_h = {h: unary_union(gs).buffer(0) for h, gs in por_hora.items()}
        dia_count = 0
        for c in comunas:
            por_clase = {}
            for h_exact, geom_h in uniones_h.items():
                if not geom_h.intersects(c["geom"]):
                    continue
                inter = geom_h.intersection(c["geom"]).buffer(0)
                if not inter.is_empty:
                    por_clase.setdefault(min(h_exact, 5), []).append((h_exact, inter))

            for h_clase, items in sorted(por_clase.items()):
                geom_clase = unary_union([it[1] for it in items]).buffer(0)
                if geom_clase.is_empty:
                    continue
                sum_br_ha = area_hectareas_aprox(geom_clase)
                if sum_br_ha < 1.0:
                    continue
                features_br.append({
                    "type": "Feature",
                    "properties": {
                        "horas": int(h_clase),
                        "horas_max": int(max(it[0] for it in items)),
                        "date": day,
                        "reg": c["reg"],
                        "prov": c["prov"],
                        "com": c["com"],
                        "com_ha": round(c["com_ha"], 2),
                        "SUM_br_ha": round(sum_br_ha, 2),
                        "proportion": round(sum_br_ha / c["com_ha"], 6),
                    },
                    "geometry": mapping(geom_clase.simplify(0.002, preserve_topology=True)),
                })
                dia_count += 1
        if dia_count:
            resumen_dias[day] = dia_count

    (OUT_DATA / "boton_rojo_diario.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features_br}, ensure_ascii=False),
        encoding="utf-8",
    )

    # Capa HC mínima
    cls_arr = np.zeros(hc_min_global.shape, dtype=np.int16)
    for label_id, vmin, vmax, _ in CLASES_HC:
        sel = (~mask_region) & np.isfinite(hc_min_global) & (hc_min_global >= vmin) & (hc_min_global < vmax)
        cls_arr[sel] = label_id

    por_clase_hc = {}
    for geom_json, val in shapes(cls_arr, mask=(cls_arr > 0), transform=transform):
        g = shape(geom_json).buffer(0)
        if not g.is_empty:
            por_clase_hc.setdefault(int(val), []).append(g)

    lookup_hc = {c[0]: c for c in CLASES_HC}
    features_hc = []
    date_ref = f"{desde_local:%Y-%m-%d}"
    for cid in sorted(por_clase_hc):
        merged = unary_union(por_clase_hc[cid]).intersection(region_geom).buffer(0)
        if merged.is_empty:
            continue
        geoms = list(merged.geoms) if isinstance(merged, MultiPolygon) else ([merged] if isinstance(merged, Polygon) else [])
        _, _, _, rango_txt = lookup_hc[cid]
        for g in geoms:
            if g.is_empty or g.area < 1e-6:
                continue
            features_hc.append({
                "type": "Feature",
                "properties": {"date": date_ref, "var": "HC", "label": int(cid), "rango": rango_txt},
                "geometry": mapping(g.simplify(0.002, preserve_topology=True)),
            })

    (OUT_DATA / "hc_min_araucania.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features_hc}, ensure_ascii=False),
        encoding="utf-8",
    )

    # Estaciones GeoJSON
    det_fut = det_df[det_df.index >= desde_local]
    if det_fut.empty:
        det_fut = det_df
    features_est = []
    for s in sitios:
        sid = s["id"]
        def stat(var, fn):
            cols = [c for c in det_fut.columns if c.startswith(f"{sid}|{var}|")]
            if not cols:
                return None
            med = np.nanmedian(det_fut[cols].values, axis=1)
            return round(float(fn(med)), 1)

        features_est.append({
            "type": "Feature",
            "properties": {
                "nombre": s["nombre"],
                "comuna": s["comuna"],
                "fuente": s["fuente"],
                "temp_max": stat("temperatura", np.nanmax),
                "hr_min": stat("humedad", np.nanmin),
                "viento_max": stat("viento", np.nanmax),
                "rafaga_max": stat("rafaga", np.nanmax),
                "precip_tot": stat("precipitacion", np.nansum),
            },
            "geometry": {"type": "Point", "coordinates": [float(s["lon"]), float(s["lat"])]},
        })

    (OUT_DATA / "estaciones_pronostico.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features_est}, ensure_ascii=False),
        encoding="utf-8",
    )

    dmc_features, dmc_pub_date = actualizar_dmc_alertas(region_geom)
    (OUT_DATA / "dmc_alertas.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": dmc_features}, ensure_ascii=False),
        encoding="utf-8",
    )

    meta_out = {
        "generado_utc": meta["generado"],
        "actualizado_local": f"{desde_local:%Y-%m-%d %H:%M}",
        "actualizado_web_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "dmc_pub_date": dmc_pub_date,
        "dias_boton_rojo": sorted(resumen_dias.keys()),
        "conteos_por_dia": resumen_dias,
        "dmc_alertas_activas": len(dmc_features),
        "criterio": f"HC <= {HC_MAX}% y Ráfaga >= {RAFAGA_MIN} km/h",
    }
    (OUT_DATA / "meta.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WEB GEOJSON OK:", json.dumps(meta_out, ensure_ascii=False))


if __name__ == "__main__":
    main()
