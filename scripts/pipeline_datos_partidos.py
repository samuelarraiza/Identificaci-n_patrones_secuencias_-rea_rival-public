from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import nbformat
import numpy as np
import pandas as pd
import requests
from nbclient import NotebookClient
from pandas.errors import PerformanceWarning

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.api_utils import descargar_partido_completo, json_matches_completo  # noqa: E402
from scripts.calcular_presion_poseedor import procesar_archivo as procesar_presion  # noqa: E402
from scripts.config import HEADERS, REQUEST_TIMEOUT, SEASON_ID  # noqa: E402
from scripts.detectar_apoyos_jugadas import procesar_archivo as procesar_apoyos  # noqa: E402
from scripts.generar_videos_apoyos_partido import resumen_estadisticas_apoyos  # noqa: E402


LOGGER = logging.getLogger("pipeline_datos_partidos")
warnings.simplefilter("ignore", PerformanceWarning)

DATA_DIR = PROJECT_ROOT / "data"
JUGADAS_DIR = DATA_DIR / "jugadas_area"
APOYOS_DIR = DATA_DIR / "apoyos_jugadas"
PRESION_DIR = DATA_DIR / "presion_poseedor"
ESTADISTICAS_APOYOS_DIR = DATA_DIR / "estadisticas_apoyos"
CLUSTERING_DIR = DATA_DIR / "clustering"

IDS_TRACKING_PATH = DATA_DIR / "ids_tracking.json"
PARTIDOS_TRACKING_PATH = DATA_DIR / "partidos_tracking.json"
CAMPOS_DIMENSIONES_PATH = DATA_DIR / "equipos_dimensiones_campos.json"
JUGADAS_NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "jugadas_area_tracking.ipynb"

CLUSTERIZADO_PATH = CLUSTERING_DIR / "modelo_final_kmeans_pca13_k7_df_original_clusterizado.csv"
CLUSTERIZADO_DESENLACE_PATH = CLUSTERING_DIR / "modelo_final_kmeans_pca13_k7_df_original_clusterizado_con_desenlace.csv"
CLUSTERS_CORTO_PATH = CLUSTERING_DIR / "partido_intervalo_clusters_kmeans_pca13_k7.csv"
KMEANS_FINAL_PIPELINE_PATH = CLUSTERING_DIR / "modelo_final_kmeans_pca13_k7_pipeline.joblib"
NOMBRES_CLUSTERS_PATH = CLUSTERING_DIR / "interpretacion_clusters" / "plantilla_nombres_clusters.csv"

EVENTOS_POST_PATH = DATA_DIR / "desenlaces_jugadas_area_eventos_posteriores.csv"
EVENTOS_POST_SIMPLE_PATH = DATA_DIR / "desenlaces_jugadas_area_eventos_posteriores_simple.csv"
ETIQUETAS_DESENLACE_PATH = DATA_DIR / "desenlaces_jugadas_area_etiquetas_finales.csv"

DEFAULT_TEAM_NAME = "Mi Equipo"
DEFAULT_MI_TEAM_ID = 12987
DEFAULT_FIELD_LENGTH_M = 105.0
DEFAULT_FIELD_WIDTH_M = 68.0

DIMENSIONES_CAMPOS_INICIALES = {
    "Equipo B": {"largo_m": 102.5, "ancho_m": 61.2},
    "Equipo D": {"largo_m": 103.0, "ancho_m": 65.0},
    "C.D. Equipo C": {"largo_m": 102.0, "ancho_m": 65.0},
    "C.D. Equipo A": {"largo_m": 100.0, "ancho_m": 60.0},
    "Equipo A": {"largo_m": 100.0, "ancho_m": 60.0},
    "Mi Equipo": {"largo_m": 98.0, "ancho_m": 57.0},
}

FIELD_LENGTH_M = 105.0
FIELD_WIDTH_M = 68.0
AREA_DEPTH_NORM = 16.5 / FIELD_LENGTH_M
AREA_HALF_WIDTH_NORM = 20.16 / FIELD_WIDTH_M
DENSITY_RADIUS_M = 15.0
VENTANA_APOYO_APROVECHADO_MS = 5000

EVENT_COLS_POST = [
    "match_id",
    "period_order",
    "segundos_desde_entrada",
    "event_time",
    "id",
    "event_type",
    "team_id",
    "team_name",
    "player_id",
    "player_name",
    "property.outcome",
    "property.type",
    "property.area",
    "property.phase",
    "property.entry_type",
    "property.xg",
    "property.xa",
    "x",
    "y",
    "to_x",
    "to_y",
]

MI_EQUIPO_TEAM = "Mi Equipo"
EVENTOS_BALON = {
    "pass",
    "cross",
    "shot",
    "takeOn",
    "duel",
    "tackle",
    "interception",
    "recovery",
    "turnoverLost",
    "turnoverWon",
    "clearance",
    "aerialClearance",
    "save",
    "block",
    "entry",
    "penetration",
    "setPiece",
    "foul",
    "offside",
    "mistake",
    "assist",
    "ballReceived",
    "passReceived",
    "crossReceived",
    "ownGoal",
}
N_EVENTOS_DESPUES_ENTRADA = 8
ETIQUETAS_FINALES = [
    "GOL",
    "REMATE_SIN_GOL",
    "CENTRO_SIN_REMATE_O_BALON_PASADO",
    "PERDIDA_O_RECUPERACION_RIVAL",
    "FALTA_RIVAL_PELIGROSA_O_PENALTI",
    "FALTA_COMETIDA_MI_EQUIPO",
    "BALON_PARADO_OTRO",
    "FUERA_DE_JUEGO",
    "CONTINUIDAD_SIN_FINALIZACION",
]

COLUMNAS_EVENTO_DESENLACE = [
    "match_id",
    "period_order",
    "segundos_desde_entrada",
    "team_name",
    "player_name",
    "event_type",
    "property.outcome",
    "property.type",
    "property.area",
    "property.entry_type",
    "property.entry_zone",
    "property.is_in_penalty_area",
    "property.xg",
    "property.xa",
    "x",
    "y",
    "to_x",
    "to_y",
]
COLUMNAS_QUITAR_SALIDA_DESENLACE = {
    "entrada_idx",
    "period",
    "area_entrada",
    "id",
    "event_time",
    "minuto",
    "attack_direction",
}

CLUSTER_TITULOS_DEFAULT = {
    0: "Centros o ABP por izquierda con area cargada",
    1: "Juego combinativo por derecha",
    2: "Juego combinativo por izquierda en zona densa",
    3: "Juego vertical y transiciones directas",
    4: "Entradas centrales con duelos y continuidad",
    5: "Progresiones elaboradas que finalizan por izquierda",
    6: "Centros o ABP por derecha/centro con area cargada",
}


@dataclass
class MatchInfo:
    match_id: int
    equipo_local: str
    equipo_visitante: str
    resultado: str | None
    fecha: str | None
    analizado: bool
    raw: dict


def log_step(message: str) -> None:
    LOGGER.info("== %s", message)


def load_json(path: Path, default):
    if not path.exists():
        return default.copy() if isinstance(default, dict) else list(default)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json_if_changed(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    old = path.read_text(encoding="utf-8") if path.exists() else None
    if old == text:
        LOGGER.info("Sin cambios: %s", rel(path))
        return
    path.write_text(text, encoding="utf-8")
    LOGGER.info("Actualizado: %s", rel(path))


def rel(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def normalize_text(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def normalize_key(value) -> str:
    text = normalize_text(value).lower()
    return (
        text.replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace("ü", "u")
        .replace("ñ", "n")
    )


def match_field(match: dict, keys: Iterable[str]) -> str:
    for key in keys:
        value = match.get(key)
        if value:
            return str(value)
    return ""


def competition_text(match: dict) -> str:
    chunks = []
    for key, value in match.items():
        key_l = str(key).lower()
        if any(token in key_l for token in ["league", "competition", "tournament", "division"]):
            if isinstance(value, dict):
                chunks.extend(str(v) for v in value.values() if v is not None)
            elif value is not None:
                chunks.append(str(value))
    return " ".join(chunks)


def parse_match(match: dict) -> MatchInfo:
    home = match.get("home_team") or {}
    away = match.get("away_team") or {}
    score = match.get("score") or {}
    home_score = score.get("home_team", "N/A")
    away_score = score.get("away_team", "N/A")
    return MatchInfo(
        match_id=int(match["id"]),
        equipo_local=home.get("name", "N/A"),
        equipo_visitante=away.get("name", "N/A"),
        resultado=f"{home_score} - {away_score}" if score else None,
        fecha=match.get("match_start_time"),
        analizado=bool(match.get("is_analysis_finished", False)),
        raw=match,
    )


def fetch_matches(season_id: str, team_name: str, league_name: str | None) -> list[MatchInfo]:
    log_step(f"Consultando temporada {season_id}")
    resultado = json_matches_completo(season_id)
    matches = [parse_match(m) for m in resultado.get("data", [])]
    LOGGER.info("Partidos temporada: %s", len(matches))

    team_key = normalize_key(team_name)
    filtered = [
        m
        for m in matches
        if m.analizado
        and (normalize_key(m.equipo_local) == team_key or normalize_key(m.equipo_visitante) == team_key)
    ]

    if league_name:
        league_key = normalize_key(league_name)
        before = len(filtered)
        filtered = [m for m in filtered if league_key in normalize_key(competition_text(m.raw))]
        LOGGER.info("Filtro liga '%s': %s -> %s", league_name, before, len(filtered))

    LOGGER.info("Partidos analizados de %s: %s", team_name, len(filtered))
    return filtered


def has_tracking(match_id: int) -> bool:
    url = (
        "https://ds.bepro.ai/data-api/data/tracking"
        f"?match_id={match_id}&period_order=0&start_match_time=0&end_match_time=1000"
    )
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        LOGGER.warning("[%s] tracking check fallo: %s", match_id, exc)
        return False
    if resp.status_code != 200:
        LOGGER.info("[%s] sin tracking: HTTP %s", match_id, resp.status_code)
        return False
    data = resp.json().get("data", [])
    return bool(data)


def update_tracking_catalog(matches: list[MatchInfo], field_length: float, field_width: float, write_catalog: bool = True) -> list[MatchInfo]:
    DATA_DIR.mkdir(exist_ok=True)
    campos = load_json(CAMPOS_DIMENSIONES_PATH, {})
    for equipo, dims in DIMENSIONES_CAMPOS_INICIALES.items():
        campos.setdefault(equipo, dims)

    existing_partidos = load_json(PARTIDOS_TRACKING_PATH, [])
    existing_by_id = {int(item["match_id"]): item for item in existing_partidos if item.get("match_id") is not None}
    ids_tracking = set(int(x) for x in load_json(IDS_TRACKING_PATH, []))

    tracked = []
    no_tracking = []
    for match in matches:
        if has_tracking(match.match_id):
            tracked.append(match)
            ids_tracking.add(match.match_id)
        else:
            no_tracking.append(match)

    if no_tracking:
        LOGGER.info(
            "Sin tracking: %s",
            ", ".join(f"{m.match_id} {m.equipo_local}-{m.equipo_visitante}" for m in no_tracking),
        )

    if write_catalog:
        for match in tracked:
            if match.equipo_local not in campos:
                campos[match.equipo_local] = {"largo_m": float(field_length), "ancho_m": float(field_width)}
                LOGGER.warning(
                    "[%s] campo '%s' no estaba en maestro. Uso %.1fx%.1f.",
                    match.match_id,
                    match.equipo_local,
                    field_length,
                    field_width,
                )
            dims = campos[match.equipo_local]
            previous = existing_by_id.get(match.match_id, {})
            existing_by_id[match.match_id] = {
                **previous,
                "match_id": int(match.match_id),
                "equipo_local": match.equipo_local,
                "equipo_visitante": match.equipo_visitante,
                "resultado": match.resultado,
                "fecha": match.fecha,
                "campo_equipo": match.equipo_local,
                "dimensiones_campo": {
                    "largo_m": float(dims["largo_m"]),
                    "ancho_m": float(dims["ancho_m"]),
                },
            }

        partidos_ordenados = sorted(existing_by_id.values(), key=lambda item: str(item.get("fecha") or ""), reverse=True)
        write_json_if_changed(IDS_TRACKING_PATH, sorted(ids_tracking))
        write_json_if_changed(CAMPOS_DIMENSIONES_PATH, campos)
        write_json_if_changed(PARTIDOS_TRACKING_PATH, partidos_ordenados)
    else:
        LOGGER.info("Modo discover: catalogos JSON no escritos")
    LOGGER.info("Con tracking ejecutable: %s", len(tracked))
    return tracked


def raw_csv_paths(match_id: int) -> dict[str, Path]:
    return {
        "lineups": DATA_DIR / f"{match_id}_lineups.csv",
        "events": DATA_DIR / f"{match_id}_events.csv",
        "sequences": DATA_DIR / f"{match_id}_sequences.csv",
        "tracking": DATA_DIR / f"{match_id}_tracking.csv",
    }


def ensure_raw_data(match: MatchInfo, mi_team_id: int, force: bool) -> None:
    paths = raw_csv_paths(match.match_id)
    missing = [kind for kind, path in paths.items() if force or not path.exists()]
    if not missing:
        LOGGER.info("[%s] datos BePro ya existen", match.match_id)
        return

    log_step(f"[{match.match_id}] descargando datos BePro: {', '.join(missing)}")
    data = descargar_partido_completo(
        match_id=match.match_id,
        mi_team_id=mi_team_id,
        guardar_csv=False,
        output_dir=str(DATA_DIR),
    )
    DATA_DIR.mkdir(exist_ok=True)
    for kind, df in data.items():
        path = paths[kind]
        if force or not path.exists():
            df.to_csv(path, index=False)
            LOGGER.info("[%s] guardado %s (%s filas)", match.match_id, rel(path), len(df))
        else:
            LOGGER.info("[%s] mantengo existente %s", match.match_id, rel(path))


def jugadas_outputs(match_id: int) -> tuple[Path, Path]:
    return (
        JUGADAS_DIR / f"{match_id}_jugadas_area_tracking_variables.pkl",
        JUGADAS_DIR / f"{match_id}_intervalos_jugadas_area.csv",
    )


def execute_jugadas_notebook(match_id: int, mi_team_id: int, force: bool) -> None:
    pkl_path, intervalos_path = jugadas_outputs(match_id)
    if not force and pkl_path.exists() and intervalos_path.exists():
        LOGGER.info("[%s] jugadas area ya existen", match_id)
        return

    log_step(f"[{match_id}] ejecutando deteccion de jugadas de area")
    if not JUGADAS_NOTEBOOK_PATH.exists():
        raise FileNotFoundError(f"No existe {JUGADAS_NOTEBOOK_PATH}")

    nb = nbformat.read(JUGADAS_NOTEBOOK_PATH, as_version=4)
    filtered_cells = []
    match_set = False
    for cell in nb.cells:
        if cell.cell_type != "code":
            filtered_cells.append(cell)
            continue
        source = cell.source
        if "export_pitch_control_videos_partido" in source or "VIDEOS DE PITCH CONTROL" in source:
            continue
        if re.search(r"^\s*MATCH_ID\s*=", source, flags=re.MULTILINE):
            source = re.sub(r"^\s*MATCH_ID\s*=.*$", f"MATCH_ID = '{match_id}'", source, count=1, flags=re.MULTILINE)
            source = re.sub(r"^\s*MI_TEAM_ID\s*=.*$", f"MI_TEAM_ID = {mi_team_id}", source, count=1, flags=re.MULTILINE)
            cell.source = source
            match_set = True
        filtered_cells.append(cell)
    nb.cells = filtered_cells
    if not match_set:
        raise ValueError("No encontre MATCH_ID en notebooks/jugadas_area_tracking.ipynb")

    client = NotebookClient(
        nb,
        timeout=3600,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )
    client.execute()
    if not pkl_path.exists() or not intervalos_path.exists():
        raise RuntimeError(f"[{match_id}] notebook ejecutado, pero no genero outputs de jugadas_area")
    LOGGER.info("[%s] jugadas area OK: %s / %s", match_id, rel(pkl_path), rel(intervalos_path))


def apoyos_outputs(match_id: int) -> tuple[Path, Path]:
    stem = f"{match_id}_jugadas_area_tracking_variables"
    return APOYOS_DIR / f"{stem}_con_apoyos.pkl", APOYOS_DIR / f"{stem}_eventos_apoyos.pkl"


def ensure_apoyos(match_id: int, mi_team_id: int, force: bool) -> None:
    input_path, _ = jugadas_outputs(match_id)
    output_tracking, output_events = apoyos_outputs(match_id)
    if not force and output_tracking.exists() and output_events.exists():
        LOGGER.info("[%s] apoyos ya existen", match_id)
        return
    log_step(f"[{match_id}] detectando apoyos")
    procesar_apoyos(
        path=input_path,
        output_dir=APOYOS_DIR,
        guardar_csv=True,
        mi_team_id=mi_team_id,
    )


def presion_output(match_id: int) -> Path:
    return PRESION_DIR / f"{match_id}_jugadas_area_tracking_variables_con_presion_poseedor.pkl"


def ensure_presion(match_id: int, mi_team_id: int, force: bool) -> None:
    input_path, _ = apoyos_outputs(match_id)
    output_path = presion_output(match_id)
    if not force and output_path.exists():
        LOGGER.info("[%s] presion ya existe", match_id)
        return
    log_step(f"[{match_id}] calculando presion")
    procesar_presion(
        path=input_path,
        output_dir=PRESION_DIR,
        guardar_csv=True,
        mi_team_id=mi_team_id,
    )


def ensure_apoyos_stats(match_id: int, mi_team_id: int, force: bool) -> None:
    expected = ESTADISTICAS_APOYOS_DIR / f"{match_id}_estadisticas_apoyos_eventos.csv"
    if not force and expected.exists():
        LOGGER.info("[%s] estadisticas apoyos ya existen", match_id)
        return
    log_step(f"[{match_id}] generando estadisticas de apoyos sin video")
    df = pd.read_pickle(presion_output(match_id))
    resumen_estadisticas_apoyos(df, match_id, output_dir=ESTADISTICAS_APOYOS_DIR, mi_team_id=mi_team_id)


def rebuild_global_support_events() -> None:
    paths = sorted(APOYOS_DIR.glob("*_jugadas_area_tracking_variables_eventos_apoyos.pkl"))
    if not paths:
        return
    dfs = [pd.read_pickle(path).assign(source_file=path.name) for path in paths]
    total = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    pkl_path = APOYOS_DIR / "eventos_apoyos_todos_los_partidos.pkl"
    csv_path = APOYOS_DIR / "eventos_apoyos_todos_los_partidos.csv"
    total.to_pickle(pkl_path)
    total.to_csv(csv_path, index=False)
    LOGGER.info("Resumen global apoyos: %s filas", len(total))


def first_numeric_value(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    parts = str(value).replace(";", ",").split(",")
    for part in parts:
        try:
            return float(part.strip())
        except ValueError:
            continue
    return np.nan


def norm_text(value):
    return "" if pd.isna(value) else str(value).strip().lower()


def is_success(series: pd.DataFrame) -> pd.Series:
    if "property.outcome" not in series:
        return pd.Series(True, index=series.index)
    outcome = series["property.outcome"].map(norm_text)
    return outcome.eq("") | outcome.str.contains("success|complete|successful|completed", regex=True)


def classify_lane(y):
    if pd.isna(y):
        return np.nan
    if y < 1 / 3:
        return "izquierdo"
    if y < 2 / 3:
        return "central"
    return "derecho"


def ball_zone(x, y):
    if pd.isna(x) or pd.isna(y):
        return np.nan
    if x < 1 / 3:
        tercio = "inicio"
    elif x < 2 / 3:
        tercio = "medio"
    else:
        tercio = "final"
    return f"{tercio}_{classify_lane(y)}"


def event_mask(events: pd.DataFrame, pattern: str) -> pd.Series:
    if events.empty:
        return pd.Series(False, index=events.index)
    cols = [c for c in ["event_type", "property.type", "property.area", "property.phase", "property.entry_type"] if c in events.columns]
    if not cols:
        return pd.Series(False, index=events.index)
    combined = events[cols].fillna("").map(str).agg(" ".join, axis=1).str.lower()
    return combined.str.contains(pattern, regex=True, na=False)


def pass_distance_m(events: pd.DataFrame) -> pd.Series:
    required = {"x", "y", "to_x", "to_y"}
    if not required.issubset(events.columns) or events.empty:
        return pd.Series(dtype=float)
    dx = (pd.to_numeric(events["to_x"], errors="coerce") - pd.to_numeric(events["x"], errors="coerce")) * FIELD_LENGTH_M
    dy = (pd.to_numeric(events["to_y"], errors="coerce") - pd.to_numeric(events["y"], errors="coerce")) * FIELD_WIDTH_M
    return np.sqrt(dx**2 + dy**2)


def pass_direction_deg(events: pd.DataFrame) -> float:
    required = {"x", "y", "to_x", "to_y"}
    if not required.issubset(events.columns) or events.empty:
        return np.nan
    last = events.dropna(subset=["x", "y", "to_x", "to_y"]).tail(1)
    if last.empty:
        return np.nan
    row = last.iloc[0]
    dx = (row["to_x"] - row["x"]) * FIELD_LENGTH_M
    dy = (row["to_y"] - row["y"]) * FIELD_WIDTH_M
    return float(np.degrees(np.arctan2(dy, dx)))


def count_support_events(seq: pd.DataFrame):
    if "tipo_apoyo" not in seq.columns:
        return 0, {}, pd.DataFrame()
    apoyos = seq.copy()
    apoyos["tipo_apoyo_norm"] = apoyos["tipo_apoyo"].map(norm_text)
    apoyos = apoyos[~apoyos["tipo_apoyo_norm"].isin(["", "no", "nan", "none"])]
    if apoyos.empty:
        return 0, {}, apoyos
    sort_cols = [c for c in ["player_id", "tipo_apoyo_norm", "match_time"] if c in apoyos.columns]
    apoyos = apoyos.sort_values(sort_cols).copy()
    group_cols = ["player_id", "tipo_apoyo_norm"]
    apoyos["nuevo_evento_apoyo"] = apoyos.groupby(group_cols)["match_time"].diff().fillna(10**9).gt(750).astype(int)
    apoyos["evento_apoyo_id"] = apoyos.groupby(group_cols)["nuevo_evento_apoyo"].cumsum()
    eventos = (
        apoyos.groupby(["player_id", "tipo_apoyo_norm", "evento_apoyo_id"], dropna=False)
        .agg(inicio_apoyo=("match_time", "min"), fin_apoyo=("match_time", "max"))
        .reset_index()
    )
    por_tipo = eventos["tipo_apoyo_norm"].value_counts().to_dict()
    return len(eventos), por_tipo, eventos


def count_used_supports(seq: pd.DataFrame, support_events: pd.DataFrame, entry_time: float):
    if support_events.empty or "poseedor" not in seq.columns:
        return 0, {}
    poseedores = seq[seq["poseedor"].eq(1)].copy()
    if poseedores.empty:
        return 0, {}
    usados = []
    for _, apoyo in support_events.iterrows():
        if pd.notna(entry_time):
            fin_busqueda = min(float(entry_time), float(apoyo["fin_apoyo"]) + VENTANA_APOYO_APROVECHADO_MS)
        else:
            fin_busqueda = float(apoyo["fin_apoyo"]) + VENTANA_APOYO_APROVECHADO_MS
        mask = (
            poseedores["player_id"].eq(apoyo["player_id"])
            & poseedores["match_time"].between(float(apoyo["inicio_apoyo"]), fin_busqueda, inclusive="both")
        )
        if mask.any():
            usados.append(apoyo["tipo_apoyo_norm"])
    return len(usados), pd.Series(usados).value_counts().to_dict() if usados else {}


def frame_at_time(seq: pd.DataFrame, target_time: float) -> pd.DataFrame:
    if pd.isna(target_time) or seq.empty:
        return pd.DataFrame()
    times = pd.to_numeric(seq["match_time"], errors="coerce")
    nearest = times.sub(float(target_time)).abs().idxmin()
    period = seq.loc[nearest, "period"]
    frame = seq.loc[nearest, "frame"] if "frame" in seq.columns else None
    if frame is not None:
        return seq[(seq["period"].eq(period)) & (seq["frame"].eq(frame))].copy()
    mt = seq.loc[nearest, "match_time"]
    return seq[(seq["period"].eq(period)) & (seq["match_time"].eq(mt))].copy()


def players_in_area(players: pd.DataFrame) -> int:
    if players.empty or not {"x", "y"}.issubset(players.columns):
        return 0
    y_min = 0.5 - AREA_HALF_WIDTH_NORM
    y_max = 0.5 + AREA_HALF_WIDTH_NORM
    return int((players["x"].ge(1 - AREA_DEPTH_NORM) & players["y"].between(y_min, y_max)).sum())


def density_near_ball(players: pd.DataFrame, ball_x: float, ball_y: float) -> int:
    if players.empty or pd.isna(ball_x) or pd.isna(ball_y):
        return 0
    dx = (players["x"] - ball_x) * FIELD_LENGTH_M
    dy = (players["y"] - ball_y) * FIELD_WIDTH_M
    return int((np.sqrt(dx**2 + dy**2) <= DENSITY_RADIUS_M).sum())


def eq_team(df: pd.DataFrame, col: str, team_id: int) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").eq(float(team_id))


def read_match_csv(match_id: int, kind: str) -> pd.DataFrame:
    path = DATA_DIR / f"{match_id}_{kind}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    numeric_cols = [
        "match_id",
        "period",
        "period_order",
        "match_time",
        "event_time",
        "team_id",
        "player_id",
        "x",
        "y",
        "to_x",
        "to_y",
        "ball_x",
        "ball_y",
        "start_time",
        "end_time",
        "progress_distance",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def summarize_sequence(
    keys,
    seq: pd.DataFrame,
    df_events: pd.DataFrame,
    df_sequences: pd.DataFrame,
    mi_team_id: int,
) -> dict:
    match_id, intervalo_id = keys
    seq = seq.sort_values([c for c in ["period", "match_time", "player_id"] if c in seq.columns]).copy()
    period = int(seq["period"].dropna().iloc[0]) if "period" in seq and seq["period"].notna().any() else np.nan
    start_time = float(seq["match_time"].min())
    end_time = float(seq["match_time"].max())
    entry_time = first_numeric_value(seq["entry_times"].dropna().iloc[0]) if "entry_times" in seq and seq["entry_times"].notna().any() else end_time
    entry_time = min(entry_time, end_time) if pd.notna(entry_time) else end_time

    seq_pre_entry = seq[seq["match_time"].le(entry_time)].copy()
    if seq_pre_entry.empty:
        seq_pre_entry = seq.copy()
    unique_ball = seq_pre_entry[["period", "match_time", "ball_x", "ball_y"]].drop_duplicates().sort_values("match_time")
    ball_pre_entry = unique_ball[unique_ball["match_time"].le(entry_time)].copy()
    if ball_pre_entry.empty:
        ball_pre_entry = unique_ball.copy()
    first_ball = ball_pre_entry.iloc[0]
    entry_ball = ball_pre_entry.iloc[-1]
    dx_ball = ball_pre_entry["ball_x"].diff() * FIELD_LENGTH_M
    dy_ball = ball_pre_entry["ball_y"].diff() * FIELD_WIDTH_M
    dist_ball_total = float(np.sqrt(dx_ball**2 + dy_ball**2).sum(skipna=True))
    prog_x = float(entry_ball["ball_x"] - first_ball["ball_x"])
    prog_y = float(entry_ball["ball_y"] - first_ball["ball_y"])
    verticalidad = (abs(prog_x) * FIELD_LENGTH_M / dist_ball_total) if dist_ball_total > 0 else np.nan

    support_count, support_by_type, support_events = count_support_events(seq_pre_entry)
    used_support_count, used_support_by_type = count_used_supports(seq_pre_entry, support_events, entry_time)
    tipos_apoyos_generados = ",".join(sorted([tipo for tipo, n in support_by_type.items() if n > 0]))
    tipos_apoyos_aprovechados = ",".join(sorted([tipo for tipo, n in used_support_by_type.items() if n > 0]))
    tipo_apoyo_aprovechado_principal = max(used_support_by_type, key=used_support_by_type.get) if used_support_by_type else np.nan

    poseedores = seq_pre_entry[seq_pre_entry["poseedor"].eq(1)].copy() if "poseedor" in seq_pre_entry.columns else pd.DataFrame()
    poseedores_mi_equipo = poseedores[eq_team(poseedores, "team_id", mi_team_id)] if "team_id" in poseedores.columns else poseedores
    poseedores_para_ritmo = poseedores_mi_equipo if not poseedores_mi_equipo.empty else poseedores
    presion_media = poseedores_para_ritmo["indice_presion_poseedor"].mean() if "indice_presion_poseedor" in poseedores_para_ritmo else np.nan

    ev = df_events.copy()
    if not ev.empty:
        ev = ev[
            ev["match_id"].astype(str).eq(str(int(match_id)))
            & ev["period_order"].eq(period)
            & ev["event_time"].between(start_time, entry_time, inclusive="both")
        ].copy()
        ev_mi_equipo = ev[eq_team(ev, "team_id", mi_team_id)].copy() if "team_id" in ev.columns else ev
    else:
        ev_mi_equipo = ev

    passes = ev_mi_equipo[event_mask(ev_mi_equipo, r"\bpass\b|pase")].copy() if not ev_mi_equipo.empty else pd.DataFrame()
    completed_passes = passes[is_success(passes)].copy() if not passes.empty else passes
    pass_distances = pass_distance_m(completed_passes)
    last_pass_distance = float(pass_distances.dropna().iloc[-1]) if len(pass_distances.dropna()) else np.nan
    last_pass_direction = pass_direction_deg(completed_passes)

    seq_prev = df_sequences.copy()
    if not seq_prev.empty:
        seq_prev = seq_prev[
            seq_prev["match_id"].astype(str).eq(str(int(match_id)))
            & seq_prev["period_order"].eq(period)
            & seq_prev["end_time"].le(entry_time)
            & seq_prev["start_time"].ge(max(0, start_time - 15000))
        ].sort_values("end_time").copy()
        seq_prev_mi_equipo = seq_prev[eq_team(seq_prev, "team_id", mi_team_id)].copy() if "team_id" in seq_prev.columns else seq_prev
    else:
        seq_prev_mi_equipo = seq_prev
    last_seq = seq_prev_mi_equipo.tail(1)

    frame_entry = frame_at_time(seq, entry_time)
    ball_x_entry = float(entry_ball["ball_x"])
    ball_y_entry = float(entry_ball["ball_y"])
    own_players = frame_entry[eq_team(frame_entry, "team_id", mi_team_id)].copy() if "team_id" in frame_entry else pd.DataFrame()
    rivals = frame_entry[~eq_team(frame_entry, "team_id", mi_team_id)].copy() if "team_id" in frame_entry else pd.DataFrame()

    rivals_between_ball_goal = int(rivals["x"].gt(ball_x_entry).sum()) if not rivals.empty and "x" in rivals else 0
    altura_ultima_linea_rival = float(rivals["x_m"].max()) if not rivals.empty and "x_m" in rivals else (float(rivals["x"].max()) if not rivals.empty and "x" in rivals else np.nan)
    teammates_ahead_ball = int(own_players["x"].gt(ball_x_entry).sum()) if not own_players.empty and "x" in own_players else 0
    rival_possessors = poseedores[~eq_team(poseedores, "team_id", mi_team_id)]["player_id"].nunique() if not poseedores.empty and "team_id" in poseedores else np.nan

    zones = pd.Series([ball_zone(x, y) for x, y in zip(ball_pre_entry["ball_x"], ball_pre_entry["ball_y"])]).dropna()
    return {
        "match_id": int(match_id),
        "intervalo_area_id": int(intervalo_id),
        "period": period,
        "start_time": start_time,
        "entry_time": entry_time,
        "end_time": end_time,
        "duracion_ms": entry_time - start_time,
        "duracion_total_ventana_ms": end_time - start_time,
        "num_apoyos_generados": support_count,
        "tipos_apoyos_generados": tipos_apoyos_generados,
        "num_apoyos_aprovechados": used_support_count,
        "tipos_apoyos_aprovechados": tipos_apoyos_aprovechados,
        "tipo_apoyo_aprovechado_principal": tipo_apoyo_aprovechado_principal,
        "num_apoyos_generados_seguridad": support_by_type.get("seguridad", 0),
        "num_apoyos_generados_continuidad": support_by_type.get("continuidad", 0),
        "num_apoyos_generados_progresion": support_by_type.get("progresion", 0) + support_by_type.get("progresión", 0),
        "num_apoyos_generados_superacion": support_by_type.get("superacion", 0) + support_by_type.get("superación", 0),
        "num_apoyos_aprovechados_seguridad": used_support_by_type.get("seguridad", 0),
        "num_apoyos_aprovechados_continuidad": used_support_by_type.get("continuidad", 0),
        "num_apoyos_aprovechados_progresion": used_support_by_type.get("progresion", 0) + used_support_by_type.get("progresión", 0),
        "num_apoyos_aprovechados_superacion": used_support_by_type.get("superacion", 0) + used_support_by_type.get("superación", 0),
        "presion_media_poseedor": presion_media,
        "presion_media_rival_sobre_poseedor": presion_media,
        "num_pases": int(len(passes)),
        "num_poseedores_distintos": int(poseedores_para_ritmo["player_id"].nunique()) if "player_id" in poseedores_para_ritmo else 0,
        "distancia_media_pases_m": float(pass_distances.mean()) if len(pass_distances) else np.nan,
        "distancia_maxima_pases_m": float(pass_distances.max()) if len(pass_distances) else np.nan,
        "ball_x_inicio": float(first_ball["ball_x"]),
        "ball_x_entrada_area": ball_x_entry,
        "progresion_total_x": prog_x,
        "progresion_total_x_m": prog_x * FIELD_LENGTH_M,
        "ball_y_inicio": float(first_ball["ball_y"]),
        "ball_y_entrada_area": ball_y_entry,
        "progresion_total_y": prog_y,
        "progresion_total_y_m": prog_y * FIELD_WIDTH_M,
        "carril_inicio": classify_lane(float(first_ball["ball_y"])),
        "carril_entrada_area": classify_lane(ball_y_entry),
        "zona_inicio_balon": ball_zone(float(first_ball["ball_x"]), float(first_ball["ball_y"])),
        "zona_entrada_area_balon": ball_zone(ball_x_entry, ball_y_entry),
        "distancia_total_balon_m": dist_ball_total,
        "verticalidad_jugada": verticalidad,
        "zonas_ocupadas_balon": ",".join(zones.drop_duplicates()),
        "num_zonas_ocupadas_balon": int(zones.nunique()),
        "num_pases_completados_antes_entrada": int(len(completed_passes)),
        "num_centros_antes_entrada": int(event_mask(ev_mi_equipo, r"cross|center|centro").sum()) if not ev_mi_equipo.empty else 0,
        "num_acciones_balon_parado_antes_entrada": int(event_mask(ev_mi_equipo, r"set.?piece|corner|free.?kick|throw.?in|goal.?kick|bal[oó]n parado|saque|falta").sum()) if not ev_mi_equipo.empty else 0,
        "num_recuperaciones_antes_entrada": int(event_mask(ev_mi_equipo, r"recover|recovery|interception|steal|recuperaci[oó]n|intercep").sum()) if not ev_mi_equipo.empty else 0,
        "num_conducciones_antes_entrada": int(event_mask(ev_mi_equipo, r"carry|dribble|conduction|conducci[oó]n").sum()) if not ev_mi_equipo.empty else 0,
        "ultimo_tipo_evento_antes_entrada": ev_mi_equipo.sort_values("event_time").tail(1)["event_type"].iloc[0] if not ev_mi_equipo.empty else np.nan,
        "distancia_ultimo_pase_antes_entrada_m": last_pass_distance,
        "direccion_ultimo_pase_antes_entrada_deg": last_pass_direction,
        "num_secuencias_previas_entrada": int(len(seq_prev_mi_equipo)),
        "num_secuencias_previas_totales_entrada": int(len(seq_prev)),
        "tipo_secuencia_previa": last_seq["progress_direction"].iloc[0] if not last_seq.empty and "progress_direction" in last_seq else np.nan,
        "equipo_secuencia_previa": last_seq["team_name"].iloc[0] if not last_seq.empty and "team_name" in last_seq else np.nan,
        "estado_balon_secuencia_previa": last_seq["ball_status"].iloc[0] if not last_seq.empty and "ball_status" in last_seq else np.nan,
        "duracion_secuencia_previa_ms": float(last_seq["end_time"].iloc[0] - last_seq["start_time"].iloc[0]) if not last_seq.empty else np.nan,
        "progresion_secuencia_previa": float(last_seq["progress_distance"].iloc[0]) if not last_seq.empty and "progress_distance" in last_seq else np.nan,
        "num_rivales_entre_balon_y_porteria": rivals_between_ball_goal,
        "altura_ultima_linea_rival": altura_ultima_linea_rival,
        "densidad_rival_zona_jugada": density_near_ball(rivals, ball_x_entry, ball_y_entry),
        "num_rivales_dentro_area": players_in_area(rivals),
        "num_poseedores_rivales": int(rival_possessors) if pd.notna(rival_possessors) else np.nan,
        "densidad_equipo_propio_zona_jugada": density_near_ball(own_players, ball_x_entry, ball_y_entry),
        "num_companeros_dentro_area": players_in_area(own_players),
        "num_companeros_por_delante_balon": teammates_ahead_ball,
    }


def build_sequence_features_for_match(match_id: int, mi_team_id: int) -> pd.DataFrame:
    pressure_path = presion_output(match_id)
    if not pressure_path.exists():
        raise FileNotFoundError(f"No existe {pressure_path}")
    df_tracking = pd.read_pickle(pressure_path)
    for col in ["match_id", "intervalo_area_id", "period", "match_time", "player_id", "team_id", "x", "y", "ball_x", "ball_y", "x_m", "y_m"]:
        if col in df_tracking.columns:
            df_tracking[col] = pd.to_numeric(df_tracking[col], errors="coerce")
    df_events = read_match_csv(match_id, "events")
    df_sequences = read_match_csv(match_id, "sequences")
    rows = [
        summarize_sequence(keys, seq, df_events, df_sequences, mi_team_id)
        for keys, seq in df_tracking.groupby(["match_id", "intervalo_area_id"], sort=True, dropna=False)
    ]
    df = pd.DataFrame(rows)
    LOGGER.info("[%s] features jugadas area: %s filas", match_id, len(df))
    return df


def load_cluster_titles() -> dict[int, str]:
    if not NOMBRES_CLUSTERS_PATH.exists():
        return CLUSTER_TITULOS_DEFAULT.copy()
    df = pd.read_csv(NOMBRES_CLUSTERS_PATH)
    title_col = "nombre_provisional" if "nombre_provisional" in df.columns else None
    if not title_col:
        return CLUSTER_TITULOS_DEFAULT.copy()
    return {int(row["cluster"]): str(row[title_col]) for _, row in df.iterrows()}


def drop_model_label_cols(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [
        "cluster_kmeans",
        "cluster_titulo",
        "etiqueta_final",
        "secuencia_eventos",
        "n_eventos_post_entrada",
    ]
    return df.drop(columns=[col for col in drop_cols if col in df.columns]).copy()


def _metadata_list(metadata: dict, key: str) -> list:
    value = metadata.get(key, [])
    if value is None:
        return []
    return list(value)


def load_kmeans_final_artifact() -> dict:
    if not KMEANS_FINAL_PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"No existe {rel(KMEANS_FINAL_PIPELINE_PATH)}. "
            "Ejecuta notebooks/clustering_secuencias_area.ipynb para guardar el artefacto de kmeans_final."
        )
    artifact = joblib.load(KMEANS_FINAL_PIPELINE_PATH)
    missing = [key for key in ["preprocesamiento", "pca_final", "kmeans_final"] if key not in artifact]
    if missing:
        raise ValueError(f"Artefacto KMeans incompleto {rel(KMEANS_FINAL_PIPELINE_PATH)}: faltan {missing}")

    preprocessing = artifact["preprocesamiento"]
    required_preprocessing = [
        "input_cols_originales",
        "drop_cols",
        "numeric_cols_originales",
        "categorical_cols_originales",
        "count_like_cols_imputadas_cero",
        "continuous_cols_imputadas_mediana",
        "numeric_medians",
        "missing_indicator_cols",
        "dummy_cols_finales",
        "log_transformed_cols",
        "rare_binary_cols_dropped",
        "feature_cols_finales",
        "feature_cols_reducidas_finales",
        "scaler",
    ]
    missing_pre = [key for key in required_preprocessing if key not in preprocessing]
    if missing_pre:
        raise ValueError(f"Preprocesamiento KMeans incompleto: faltan {missing_pre}")

    LOGGER.info("Modelo kmeans_final cargado: %s", rel(KMEANS_FINAL_PIPELINE_PATH))
    return artifact


def transform_kmeans_final_features(df: pd.DataFrame, preprocessing: dict) -> pd.DataFrame:
    base = drop_model_label_cols(df)
    input_cols = _metadata_list(preprocessing, "input_cols_originales")
    for col in input_cols:
        if col not in base.columns:
            base[col] = np.nan
    base = base[input_cols].copy()

    drop_cols = _metadata_list(preprocessing, "drop_cols")
    X_raw = base.drop(columns=[col for col in drop_cols if col in base.columns]).copy()
    for col in X_raw.select_dtypes(include="object").columns:
        X_raw[col] = X_raw[col].replace({"": np.nan, "nan": np.nan, "None": np.nan})

    multi_label_vocab = preprocessing.get("multi_label_vocab", {}) or {}
    for col, vocab in multi_label_vocab.items():
        if col not in X_raw.columns:
            X_raw[col] = np.nan
        tokens = (
            X_raw[col]
            .fillna("sin_dato")
            .astype(str)
            .str.split(",")
            .apply(lambda xs: sorted({x.strip() for x in xs if x.strip()}))
        )
        for token in vocab:
            X_raw[f"{col}__{token}"] = tokens.apply(lambda xs, token=token: int(token in xs))
    X_raw = X_raw.drop(columns=[col for col in multi_label_vocab if col in X_raw.columns])

    numeric_cols = _metadata_list(preprocessing, "numeric_cols_originales")
    categorical_cols = _metadata_list(preprocessing, "categorical_cols_originales")
    for col in numeric_cols + categorical_cols:
        if col not in X_raw.columns:
            X_raw[col] = np.nan

    X_numeric = X_raw[numeric_cols].apply(pd.to_numeric, errors="coerce") if numeric_cols else pd.DataFrame(index=X_raw.index)
    X_categorical = X_raw[categorical_cols].copy() if categorical_cols else pd.DataFrame(index=X_raw.index)

    count_like_cols = _metadata_list(preprocessing, "count_like_cols_imputadas_cero")
    if count_like_cols:
        X_numeric[count_like_cols] = X_numeric[count_like_cols].fillna(0)

    continuous_cols = _metadata_list(preprocessing, "continuous_cols_imputadas_mediana")
    missing_indicator_cols = set(_metadata_list(preprocessing, "missing_indicator_cols"))
    numeric_medians = preprocessing.get("numeric_medians", {}) or {}
    for col in continuous_cols:
        if col not in X_numeric.columns:
            X_numeric[col] = np.nan
        if f"{col}__missing" in missing_indicator_cols:
            X_numeric[f"{col}__missing"] = X_numeric[col].isna().astype(int)
        X_numeric[col] = X_numeric[col].fillna(float(numeric_medians.get(col, 0.0)))

    for col in X_categorical.columns:
        X_categorical[col] = X_categorical[col].fillna("sin_dato").astype(str)
    if categorical_cols:
        X_categorical_encoded = pd.get_dummies(X_categorical, prefix=categorical_cols, dtype=int)
    else:
        X_categorical_encoded = pd.DataFrame(index=X_raw.index)
    X_categorical_encoded = X_categorical_encoded.reindex(columns=_metadata_list(preprocessing, "dummy_cols_finales"), fill_value=0)

    X_pre = pd.concat([X_numeric, X_categorical_encoded], axis=1)
    rare_binary_cols = _metadata_list(preprocessing, "rare_binary_cols_dropped")
    if rare_binary_cols:
        X_pre = X_pre.drop(columns=[col for col in rare_binary_cols if col in X_pre.columns])

    for col in _metadata_list(preprocessing, "log_transformed_cols"):
        if col in X_pre.columns:
            X_pre[col] = np.log1p(X_pre[col].clip(lower=0))

    feature_cols = _metadata_list(preprocessing, "feature_cols_finales")
    X_pre = X_pre.reindex(columns=feature_cols, fill_value=0)
    scaler = preprocessing["scaler"]
    X_scaled = pd.DataFrame(scaler.transform(X_pre), columns=feature_cols, index=df.index)
    X_scaled = X_scaled.replace([np.inf, -np.inf], 0).fillna(0)

    reduced_cols = _metadata_list(preprocessing, "feature_cols_reducidas_finales")
    return X_scaled.reindex(columns=reduced_cols, fill_value=0)


def predict_kmeans_final_clusters(df_features: pd.DataFrame, artifact: dict) -> pd.Series:
    X_final = transform_kmeans_final_features(df_features, artifact["preprocesamiento"])
    X_pca = artifact["pca_final"].transform(X_final)
    labels = artifact["kmeans_final"].predict(X_pca)
    return pd.Series(labels, index=df_features.index).astype(int)


def upsert_by_keys(existing: pd.DataFrame, new_rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if existing.empty:
        return new_rows.copy()
    existing = existing.copy()
    new_rows = new_rows.copy()
    for key in keys:
        if key in existing.columns:
            existing[key] = pd.to_numeric(existing[key], errors="coerce")
        if key in new_rows.columns:
            new_rows[key] = pd.to_numeric(new_rows[key], errors="coerce")
    existing_idx = pd.MultiIndex.from_frame(existing[keys])
    new_idx = pd.MultiIndex.from_frame(new_rows[keys])
    kept = existing.loc[~existing_idx.isin(new_idx)].copy()
    return pd.concat([kept, new_rows], ignore_index=True, sort=False)


def update_cluster_outputs(match_ids: list[int], mi_team_id: int) -> None:
    log_step("Etiquetando clusters con kmeans_final guardado")
    artifact = load_kmeans_final_artifact()
    cluster_titles = load_cluster_titles()
    reference = pd.read_csv(CLUSTERIZADO_PATH, low_memory=False) if CLUSTERIZADO_PATH.exists() else pd.DataFrame()
    new_dfs = []
    for match_id in match_ids:
        df_features = build_sequence_features_for_match(match_id, mi_team_id)
        if df_features.empty:
            LOGGER.warning("[%s] sin features para cluster", match_id)
            continue
        df_features["cluster_kmeans"] = predict_kmeans_final_clusters(df_features, artifact)
        df_features["cluster_titulo"] = df_features["cluster_kmeans"].map(cluster_titles)
        if df_features["cluster_titulo"].isna().any():
            missing = sorted(df_features.loc[df_features["cluster_titulo"].isna(), "cluster_kmeans"].unique())
            raise ValueError(f"Clusters sin titulo: {missing}")
        new_dfs.append(df_features)
        LOGGER.info("[%s] clusters asignados: %s", match_id, df_features["cluster_titulo"].value_counts().to_dict())

    if not new_dfs:
        LOGGER.info("No hay nuevas filas de cluster para escribir")
        return

    new_all = pd.concat(new_dfs, ignore_index=True)
    updated = upsert_by_keys(reference, new_all, ["match_id", "intervalo_area_id"])
    updated = updated.sort_values(["match_id", "intervalo_area_id"]).reset_index(drop=True)
    updated.to_csv(CLUSTERIZADO_PATH, index=False, encoding="utf-8-sig")
    LOGGER.info("Actualizado clusterizado: %s filas", len(updated))

    corto_cols = ["match_id", "intervalo_area_id", "cluster_kmeans", "cluster_titulo"]
    corto_existing = pd.read_csv(CLUSTERS_CORTO_PATH, low_memory=False) if CLUSTERS_CORTO_PATH.exists() else pd.DataFrame(columns=corto_cols)
    corto_new = new_all[corto_cols].copy()
    corto_updated = upsert_by_keys(corto_existing, corto_new, ["match_id", "intervalo_area_id"])
    corto_updated = corto_updated.sort_values(["match_id", "intervalo_area_id"]).reset_index(drop=True)
    corto_updated.to_csv(CLUSTERS_CORTO_PATH, index=False, encoding="utf-8-sig")
    LOGGER.info("Actualizado clusters corto: %s filas", len(corto_updated))


def parsear_lista(valor):
    if pd.isna(valor):
        return []
    if isinstance(valor, (list, tuple, set)):
        return list(valor)
    text = str(valor).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return list(parsed)
        return [parsed]
    except (ValueError, SyntaxError):
        return [item.strip() for item in text.split(",") if item.strip()]


def cargar_intervalos(match_ids: set[int] | None = None) -> pd.DataFrame:
    paths = sorted(JUGADAS_DIR.glob("*_intervalos_jugadas_area.csv"))
    dfs = []
    for path in paths:
        df = pd.read_csv(path)
        df["source_intervalos"] = path.name
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    intervalos = pd.concat(dfs, ignore_index=True)
    for col in ["match_id", "period", "start_time", "end_time", "intervalo_area_id"]:
        if col in intervalos.columns:
            intervalos[col] = pd.to_numeric(intervalos[col], errors="coerce")
    if match_ids is not None:
        intervalos = intervalos[intervalos["match_id"].astype("Int64").isin(match_ids)].copy()
    return intervalos


def explotar_entradas(intervalos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in intervalos.iterrows():
        entry_times = parsear_lista(row.get("entry_times"))
        jugada_ids = parsear_lista(row.get("jugadas_area_ids"))
        areas = parsear_lista(row.get("areas"))
        if not entry_times:
            entry_times = [row.get("start_time")]
        for i, entry_time in enumerate(entry_times):
            nueva = row.to_dict()
            nueva["entrada_idx"] = i + 1
            nueva["entry_time"] = pd.to_numeric(entry_time, errors="coerce")
            nueva["jugada_area_id"] = jugada_ids[i] if i < len(jugada_ids) else row.get("intervalo_area_id")
            nueva["area_entrada"] = areas[i] if i < len(areas) else (areas[0] if areas else None)
            rows.append(nueva)
    entradas = pd.DataFrame(rows)
    if entradas.empty:
        return entradas
    entradas["match_id"] = pd.to_numeric(entradas["match_id"], errors="coerce")
    entradas["period"] = pd.to_numeric(entradas["period"], errors="coerce")
    entradas["entry_time"] = pd.to_numeric(entradas["entry_time"], errors="coerce")
    entradas["end_time"] = pd.to_numeric(entradas["end_time"], errors="coerce")
    return entradas.sort_values(["match_id", "period", "entry_time", "intervalo_area_id"])


def seleccionar_referencia_por_jugada(entradas: pd.DataFrame, primera: bool = True) -> pd.DataFrame:
    if entradas.empty:
        return entradas
    asc = bool(primera)
    return (
        entradas.sort_values(["match_id", "intervalo_area_id", "entry_time"], ascending=[True, True, asc])
        .drop_duplicates(["match_id", "intervalo_area_id"], keep="first")
        .sort_values(["match_id", "period", "entry_time", "intervalo_area_id"])
        .reset_index(drop=True)
    )


def cargar_eventos_para_desenlaces(match_ids: Iterable[int]) -> pd.DataFrame:
    dfs = []
    for match_id in sorted(set(int(x) for x in match_ids)):
        path = DATA_DIR / f"{match_id}_events.csv"
        if not path.exists():
            LOGGER.warning("[%s] no existe events para desenlaces", match_id)
            continue
        ev = pd.read_csv(path, low_memory=False)
        ev["source_events"] = path.name
        dfs.append(ev)
    if not dfs:
        return pd.DataFrame()
    eventos = pd.concat(dfs, ignore_index=True)
    for col in ["match_id", "period_order", "event_time", "x", "y", "to_x", "to_y", "property.xg", "property.xa"]:
        if col in eventos.columns:
            eventos[col] = pd.to_numeric(eventos[col], errors="coerce")
    if "event_time" in eventos.columns:
        eventos["minuto"] = eventos["event_time"] / 60000
    if "event_type" in eventos.columns:
        eventos = eventos[eventos["event_type"].isin(EVENTOS_BALON)].copy()
    return eventos.sort_values(["match_id", "period_order", "event_time"])


def eventos_posteriores_por_entrada(entradas: pd.DataFrame, eventos: pd.DataFrame) -> pd.DataFrame:
    resultados = []
    for _, entrada in entradas.iterrows():
        ev = eventos[
            eventos["match_id"].eq(entrada["match_id"])
            & eventos["period_order"].eq(entrada["period"])
            & eventos["event_time"].ge(entrada["entry_time"])
        ].copy()
        ev = ev[ev["event_time"].le(entrada["end_time"])]
        ev = ev.head(N_EVENTOS_DESPUES_ENTRADA)
        if ev.empty:
            resultados.append(
                {
                    "match_id": entrada["match_id"],
                    "intervalo_area_id": entrada["intervalo_area_id"],
                    "jugada_area_id": entrada["jugada_area_id"],
                    "entry_time": entrada["entry_time"],
                    "end_time": entrada["end_time"],
                    "evento_orden_post_entrada": pd.NA,
                    "event_type": "SIN_EVENTOS_POSTERIORES_EN_VENTANA",
                }
            )
            continue
        ev["evento_orden_post_entrada"] = range(1, len(ev) + 1)
        ev["intervalo_area_id"] = entrada["intervalo_area_id"]
        ev["jugada_area_id"] = entrada["jugada_area_id"]
        ev["entry_time"] = entrada["entry_time"]
        ev["end_time"] = entrada["end_time"]
        ev["segundos_desde_entrada"] = (ev["event_time"] - entrada["entry_time"]) / 1000.0
        cols = [
            "match_id",
            "intervalo_area_id",
            "jugada_area_id",
            "entry_time",
            "end_time",
            "evento_orden_post_entrada",
            *[col for col in COLUMNAS_EVENTO_DESENLACE if col in ev.columns],
        ]
        cols = [c for c in list(dict.fromkeys(cols)) if c not in COLUMNAS_QUITAR_SALIDA_DESENLACE]
        resultados.extend(ev[cols].to_dict("records"))
    return pd.DataFrame(resultados)


def construir_evento_con_propiedades(row: pd.Series) -> str:
    evento = row.get("event_type")
    if pd.isna(evento):
        evento = "SIN_EVENTO"
    propiedades = []
    for col in ["property.outcome", "property.type", "property.area", "property.entry_type", "property.entry_zone"]:
        valor = row.get(col)
        if pd.notna(valor) and str(valor).strip():
            propiedades.append(f"{col.replace('property.', '')}={valor}")
    if propiedades:
        return f"{evento} ({'; '.join(propiedades)})"
    return str(evento)


def crear_csv_simple(eventos_post_entrada: pd.DataFrame) -> pd.DataFrame:
    columnas = ["match_id", "intervalo_area_id", "evento_orden_post_entrada", "event_type", "team_name"]
    simple = eventos_post_entrada[[col for col in columnas if col in eventos_post_entrada.columns]].copy()
    simple["event_type"] = eventos_post_entrada.apply(construir_evento_con_propiedades, axis=1)
    return simple


def contiene_evento(
    grupo: pd.DataFrame,
    event_types=None,
    team=None,
    outcomes=None,
    property_types=None,
) -> bool:
    mask = pd.Series(True, index=grupo.index)
    if event_types is not None:
        if isinstance(event_types, str):
            event_types = {event_types}
        mask &= grupo["event_type"].isin(event_types)
    if team is not None:
        if team == "MI_EQUIPO":
            mask &= grupo["team_name"].eq(MI_EQUIPO_TEAM)
        elif team == "RIVAL":
            mask &= grupo["team_name"].notna() & ~grupo["team_name"].eq(MI_EQUIPO_TEAM)
        else:
            mask &= grupo["team_name"].eq(team)
    if outcomes is not None and "property.outcome" in grupo.columns:
        if isinstance(outcomes, str):
            outcomes = {outcomes}
        mask &= grupo["property.outcome"].isin(outcomes)
    if property_types is not None and "property.type" in grupo.columns:
        if isinstance(property_types, str):
            property_types = {property_types}
        mask &= grupo["property.type"].isin(property_types)
    return bool(mask.any())


def etiquetar_jugada(grupo: pd.DataFrame) -> str:
    grupo = grupo.sort_values("evento_orden_post_entrada")

    if contiene_evento(grupo, "shot", outcomes="goal") or contiene_evento(grupo, "ownGoal"):
        return "GOL"

    if contiene_evento(grupo, "offside"):
        return "FUERA_DE_JUEGO"

    if contiene_evento(grupo, "foul", team="MI_EQUIPO", property_types="foul"):
        return "FALTA_COMETIDA_MI_EQUIPO"

    if contiene_evento(grupo, "foul", team="MI_EQUIPO", property_types="foulWon") or contiene_evento(grupo, "foul", team="RIVAL", property_types="foul"):
        return "FALTA_RIVAL_PELIGROSA_O_PENALTI"

    if contiene_evento(grupo, "shot") or contiene_evento(grupo, "save") or contiene_evento(grupo, "block", property_types="blockShot"):
        return "REMATE_SIN_GOL"

    if contiene_evento(grupo, "setPiece"):
        return "BALON_PARADO_OTRO"

    if (
        contiene_evento(grupo, "SIN_EVENTOS_POSTERIORES_EN_VENTANA")
        or contiene_evento(grupo, "cross")
        or contiene_evento(grupo, "crossReceived")
    ):
        return "CENTRO_SIN_REMATE_O_BALON_PASADO"

    eventos_neutralizacion = {
        "clearance",
        "aerialClearance",
        "interception",
        "recovery",
        "turnoverWon",
        "tackle",
        "turnoverLost",
        "duel",
        "block",
        "mistake",
    }
    if contiene_evento(grupo, eventos_neutralizacion, team="RIVAL") or contiene_evento(grupo, "turnoverLost", team="MI_EQUIPO"):
        return "PERDIDA_O_RECUPERACION_RIVAL"

    return "CONTINUIDAD_SIN_FINALIZACION"


def resumen_secuencia(grupo: pd.DataFrame) -> str:
    return " -> ".join(grupo.sort_values("evento_orden_post_entrada")["event_type"].astype(str).tolist())


def update_desenlaces() -> None:
    log_step("Etiquetando desenlaces")
    intervalos = cargar_intervalos()
    if intervalos.empty:
        LOGGER.warning("No hay intervalos para desenlaces")
        return
    entradas = seleccionar_referencia_por_jugada(explotar_entradas(intervalos), primera=True)
    eventos = cargar_eventos_para_desenlaces(entradas["match_id"].dropna().astype(int).unique())
    eventos_post = eventos_posteriores_por_entrada(entradas, eventos)
    eventos_post.to_csv(EVENTOS_POST_PATH, index=False, encoding="utf-8-sig")
    crear_csv_simple(eventos_post).to_csv(EVENTOS_POST_SIMPLE_PATH, index=False, encoding="utf-8-sig")

    etiquetas = (
        eventos_post.groupby(["match_id", "intervalo_area_id", "jugada_area_id"], dropna=False)
        .apply(
            lambda g: pd.Series(
                {
                    "entry_time": g["entry_time"].iloc[0],
                    "etiqueta_final": etiquetar_jugada(g),
                    "secuencia_eventos": resumen_secuencia(g),
                    "n_eventos_post_entrada": len(g),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    etiquetas["etiqueta_final"] = pd.Categorical(etiquetas["etiqueta_final"], categories=ETIQUETAS_FINALES, ordered=True)
    etiquetas = etiquetas.sort_values(["match_id", "intervalo_area_id"]).reset_index(drop=True)
    etiquetas.to_csv(ETIQUETAS_DESENLACE_PATH, index=False, encoding="utf-8-sig")
    LOGGER.info("Desenlaces etiquetados: %s", len(etiquetas))

    if not CLUSTERIZADO_PATH.exists():
        LOGGER.warning("No existe clusterizado, no puedo mergear desenlaces")
        return
    df_cluster = pd.read_csv(CLUSTERIZADO_PATH, low_memory=False)
    df_etiquetas = pd.read_csv(ETIQUETAS_DESENLACE_PATH, low_memory=False)
    for df in [df_cluster, df_etiquetas]:
        df["match_id"] = pd.to_numeric(df["match_id"], errors="coerce")
        df["intervalo_area_id"] = pd.to_numeric(df["intervalo_area_id"], errors="coerce")
    cols_etiquetas = [
        "match_id",
        "intervalo_area_id",
        "etiqueta_final",
        "secuencia_eventos",
        "n_eventos_post_entrada",
    ]
    merged = df_cluster.merge(
        df_etiquetas[[col for col in cols_etiquetas if col in df_etiquetas.columns]],
        on=["match_id", "intervalo_area_id"],
        how="left",
        validate="one_to_one",
    )
    merged.to_csv(CLUSTERIZADO_DESENLACE_PATH, index=False, encoding="utf-8-sig")
    LOGGER.info("Cluster + desenlace: %s filas", len(merged))


def match_complete_for_pipeline(match_id: int) -> bool:
    raw_ok = all(path.exists() for path in raw_csv_paths(match_id).values())
    jugadas_ok = all(path.exists() for path in jugadas_outputs(match_id))
    apoyos_ok = all(path.exists() for path in apoyos_outputs(match_id))
    presion_ok = presion_output(match_id).exists()
    cluster_ok = False
    desenlace_ok = False
    if CLUSTERIZADO_PATH.exists():
        df = pd.read_csv(CLUSTERIZADO_PATH, usecols=["match_id"], low_memory=False)
        cluster_ok = pd.to_numeric(df["match_id"], errors="coerce").eq(match_id).any()
    if CLUSTERIZADO_DESENLACE_PATH.exists():
        df = pd.read_csv(CLUSTERIZADO_DESENLACE_PATH, usecols=["match_id"], low_memory=False)
        desenlace_ok = pd.to_numeric(df["match_id"], errors="coerce").eq(match_id).any()
    return raw_ok and jugadas_ok and apoyos_ok and presion_ok and cluster_ok and desenlace_ok


def run_pipeline(args: argparse.Namespace) -> None:
    start = time.time()
    matches = fetch_matches(args.season_id, args.team_name, args.league_name)
    if args.match_id:
        requested = {int(x) for item in args.match_id for x in str(item).split(",") if x.strip()}
        matches = [m for m in matches if m.match_id in requested]
        LOGGER.info("Filtro match_id: %s partidos", len(matches))

    tracked = update_tracking_catalog(matches, args.default_field_length, args.default_field_width, write_catalog=not args.only_discover)
    if not tracked:
        LOGGER.info("No hay partidos con tracking para procesar")
        return

    completos = [m for m in tracked if match_complete_for_pipeline(m.match_id) and not args.force]
    ejecutables = [m for m in tracked if m not in completos]
    LOGGER.info(
        "Ya completos: %s",
        ", ".join(str(m.match_id) for m in completos) if completos else "ninguno",
    )
    LOGGER.info(
        "Nuevos/pendientes ejecutables: %s",
        ", ".join(str(m.match_id) for m in ejecutables) if ejecutables else "ninguno",
    )

    if args.only_discover:
        return

    processed_ids: list[int] = []
    for match in ejecutables:
        log_step(f"[{match.match_id}] pipeline partido {match.equipo_local} vs {match.equipo_visitante}")
        ensure_raw_data(match, args.mi_team_id, args.force_raw or args.force)
        execute_jugadas_notebook(match.match_id, args.mi_team_id, args.force_jugadas or args.force)
        ensure_apoyos(match.match_id, args.mi_team_id, args.force_apoyos or args.force)
        ensure_presion(match.match_id, args.mi_team_id, args.force_presion or args.force)
        ensure_apoyos_stats(match.match_id, args.mi_team_id, args.force_stats or args.force)
        processed_ids.append(match.match_id)

    rebuild_global_support_events()

    cluster_ids = [m.match_id for m in tracked if presion_output(m.match_id).exists()]
    if cluster_ids:
        update_cluster_outputs(cluster_ids, args.mi_team_id)
        update_desenlaces()
    else:
        LOGGER.info("Sin partidos con presion para clusters/desenlaces")

    if args.update_frontend_data:
        log_step("Regenerando datos frontend (opcional)")
        import subprocess

        subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "generar_estadisticas_frontend.py")], cwd=PROJECT_ROOT, check=True)

    elapsed = time.time() - start
    LOGGER.info("Pipeline terminado en %.1fs. Procesados: %s", elapsed, processed_ids or "ninguno")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline unico de datos: partidos -> tracking -> jugadas area -> apoyos -> presion -> clusters -> desenlaces.",
    )
    parser.add_argument("--season-id", default=SEASON_ID, help="ID de temporada BePro. Default: config.SEASON_ID.")
    parser.add_argument("--league-name", default=None, help="Filtro opcional de liga/competicion si la API devuelve ese campo.")
    parser.add_argument("--team-name", default=DEFAULT_TEAM_NAME, help="Equipo objetivo. Default: Mi Equipo.")
    parser.add_argument("--mi-team-id", type=int, default=DEFAULT_MI_TEAM_ID, help="Team ID del equipo propio.")
    parser.add_argument("--match-id", action="append", default=[], help="Procesa solo uno o varios match_id separados por coma.")
    parser.add_argument("--only-discover", action="store_true", help="Solo lista partidos ejecutables, no procesa.")
    parser.add_argument("--force", action="store_true", help="Recalcula todos los pasos del pipeline.")
    parser.add_argument("--force-raw", action="store_true", help="Redescarga CSV BePro.")
    parser.add_argument("--force-jugadas", action="store_true", help="Reejecuta notebook de jugadas de area.")
    parser.add_argument("--force-apoyos", action="store_true", help="Recalcula apoyos.")
    parser.add_argument("--force-presion", action="store_true", help="Recalcula presion.")
    parser.add_argument("--force-stats", action="store_true", help="Regenera estadisticas de apoyos.")
    parser.add_argument("--update-frontend-data", action="store_true", help="Regenera web/src/data/frontendStats.json al final.")
    parser.add_argument("--default-field-length", type=float, default=DEFAULT_FIELD_LENGTH_M, help="Largo usado si aparece un campo nuevo.")
    parser.add_argument("--default-field-width", type=float, default=DEFAULT_FIELD_WIDTH_M, help="Ancho usado si aparece un campo nuevo.")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
