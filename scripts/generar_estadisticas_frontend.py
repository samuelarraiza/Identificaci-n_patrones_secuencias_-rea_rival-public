from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLUSTERS_PARTIDO_CSV = PROJECT_ROOT / "data" / "clustering" / "partido_intervalo_clusters_kmeans_pca13_k7.csv"
NOMBRES_CLUSTERS_CSV = PROJECT_ROOT / "data" / "clustering" / "interpretacion_clusters" / "plantilla_nombres_clusters.csv"
PARTIDOS_JSON = PROJECT_ROOT / "data" / "partidos_tracking.json"
JUGADORES_FOTOS_DIR = PROJECT_ROOT / "jugadores_fotos"
OUTPUT_JSON = PROJECT_ROOT / "web" / "src" / "data" / "frontendStats.json"
ANALYTICS_CSV = PROJECT_ROOT / "data" / "clustering" / "modelo_final_kmeans_pca13_k7_df_original_clusterizado_con_desenlace.csv"
PRESION_DIR = PROJECT_ROOT / "data" / "presion_poseedor"
APOYOS_STATS_DIR = PROJECT_ROOT / "data" / "estadisticas_apoyos"

CLUSTER_COLORS = ["#d60f26", "#ffffff", "#00004d", "#c9a845", "#6a0712", "#f4f1e7", "#000026"]

CLUSTER_SLUGS = {
    0: "centros-abp-izquierda-area-cargada",
    1: "juego-combinativo-derecha",
    2: "juego-combinativo-izquierda-zona-densa",
    3: "vertical-transiciones-directas",
    4: "entradas-centrales-duelos-continuidad",
    5: "progresiones-elaboradas-izquierda",
    6: "centros-abp-derecha-centro-area-cargada",
}

HEATMAP_COLS = 24
HEATMAP_ROWS = 16
FIELD_LENGTH_M = 102.0
FIELD_WIDTH_M = 64.0

SHORT_LABELS = {
    0: "Centros / ABP izquierda",
    1: "Combinativo derecha",
    2: "Combinativo izquierda densa",
    3: "Vertical / transicion",
    4: "Entradas centrales",
    5: "Progresiones izquierda",
    6: "Centros / ABP der-centro",
}

MONTH_LABELS = ["ENE", "FEB", "MAR", "ABR", "MAY", "JUN", "JUL", "AGO", "SEP", "OCT", "NOV", "DIC"]

# Nombres de pila de la plantilla, usados para separar nombre y apellido en el
# nombre de fichero de la foto (que llega sin espacios ni acentos).
# La plantilla real no se publica: define ROSTER_FIRST_NAMES en un plantilla.py
# local (ignorado por git) si necesitas este comportamiento.
KNOWN_PLAYER_FIRST_NAMES: list[str] = []

# Igual que arriba: se dejan vacios porque contenian apellidos reales.
ACCENT_FIXES_FIRST: dict[str, str] = {}
ACCENT_FIXES_LAST: dict[str, str] = {}

# Prefijos de apellido compuesto ("De la Fuente", "Van der Berg"...).
COMPOUND_SURNAME_PREFIXES: set[str] = {"san", "de", "del", "la"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def to_int(value: str | None, default: int = 0) -> int:
    try:
        return int(float(value or default))
    except ValueError:
        return default


def to_float(value: str | None, default: float = 0.0) -> float:
    try:
        parsed = float(value)
        return default if pd.isna(parsed) else parsed
    except (TypeError, ValueError):
        return default


def slugify(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    ascii_text = "".join(char for char in normalized if unicodedata.category(char) != "Mn")
    return re.sub(r"(^-|-$)", "", re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()))


def get_opponent(match: dict) -> str:
    return match["equipo_visitante"] if match["equipo_local"] == "Mi Equipo" else match["equipo_local"]


def get_initials(name: str) -> str:
    words = [word for word in re.split(r"\W+", name.replace(".", " ")) if len(word) > 2]
    return "".join(word[0] for word in words).upper()[:3]


def normalize_token(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(char for char in normalized if unicodedata.category(char) != "Mn").lower()


def letters_only(text: str) -> str:
    return re.sub(r"[^a-z]", "", normalize_token(text))


def compact_name_key(parts: tuple[str, str]) -> str:
    return "".join(letters_only(part) for part in parts)


def relaxed_name_key(parts: tuple[str, str]) -> str:
    first, last = (letters_only(part) for part in parts)
    return re.sub(r"[aeiou]", "", first) + last


def is_near_key(a: str, b: str) -> bool:
    if a == b or a in b or b in a:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    edits = 0
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif edits == 0:
            edits += 1
            if len(a) > len(b):
                i += 1
            elif len(b) > len(a):
                j += 1
            else:
                i += 1
                j += 1
        else:
            return False
    return True


def format_player_name(full_name: str, photo_key: str) -> str:
    tokens = [token for token in re.split(r"\s+", full_name.strip()) if token]
    for first in tokens:
        for last in tokens:
            if first == last:
                continue
            parts = (first, last)
            if any(is_near_key(photo_key, key) for key in {compact_name_key(parts), relaxed_name_key(parts)}):
                return f"{first} {last}"
    return " ".join(tokens[:2])


def format_photo_name(photo_key: str) -> str:
    first_name = next((name for name in KNOWN_PLAYER_FIRST_NAMES if photo_key.startswith(name)), "")
    if not first_name:
        return photo_key.title()

    last_name = photo_key[len(first_name) :]
    # Mapa opcional para restaurar acentos perdidos en el nombre del fichero.
    display_first_name = ACCENT_FIXES_FIRST.get(first_name, first_name.title())

    display_last_name = ACCENT_FIXES_LAST.get(last_name, last_name.title())

    return f"{display_first_name} {display_last_name}".strip()


def compact_display_name(name: str) -> str:
    tokens = [token for token in re.split(r"\s+", name.strip()) if token]
    if len(tokens) >= 3 and normalize_token(tokens[-1]) in KNOWN_PLAYER_FIRST_NAMES:
        first_name = ACCENT_FIXES_FIRST.get(normalize_token(tokens[-1]), tokens[-1])
        surname = " ".join(tokens[:2]) if normalize_token(tokens[0]) in COMPOUND_SURNAME_PREFIXES else tokens[0]
        return f"{first_name} {surname}"
    if len(tokens) >= 3:
        return f"{tokens[0]} {tokens[-2]}"
    return " ".join(tokens[:2]) or "Jugador"


def normalize_player_id(value: str | None, fallback_name: str) -> str:
    if not value:
        return slugify(fallback_name or "jugador")
    return str(to_int(value)) if re.fullmatch(r"\d+(\.0)?", value) else value


def build_players() -> list[dict]:
    lineups = []
    for path in sorted((PROJECT_ROOT / "data").glob("*_lineups.csv")):
        lineups.extend(read_csv(path))

    mi_equipo_players = {}
    for row in lineups:
        if row.get("team_full_name") != "Mi Equipo":
            continue
        player_id = int(row["player_id"])
        mi_equipo_players[player_id] = {
            "name": row["player_full_name"],
            "position": role_from_position(row.get("position_name")),
        }

    players = []
    used_ids = set()
    for photo in sorted(JUGADORES_FOTOS_DIR.glob("*_Retrato.webp")):
        photo_key = letters_only(photo.name.split("_png_Retrato")[0])
        matched_id = None
        matched_name = None

        for player_id, meta in mi_equipo_players.items():
            tokens = [token for token in re.split(r"\s+", meta["name"].strip()) if token]
            candidate_keys = {
                key_func((first, last))
                for first in tokens
                for last in tokens
                if first != last
                for key_func in (compact_name_key, relaxed_name_key)
            }
            if any(is_near_key(photo_key, key) for key in candidate_keys):
                matched_id = player_id
                matched_name = meta["name"]
                break

        if matched_id is None and photo_key == "kepasarango":
            surname_matches = [
                (player_id, meta)
                for player_id, meta in mi_equipo_players.items()
                if last_key and any(letters_only(token) == last_key for token in re.split(r"\s+", meta["name"].strip()))
            ]
            if len(surname_matches) == 1:
                matched_id, matched_meta = surname_matches[0]
                matched_name = matched_meta["name"]

        if matched_id is None:
            display_name = format_photo_name(photo_key)
            players.append(
                {
                    "id": slugify(display_name),
                    "name": display_name,
                    "slug": slugify(display_name),
                    "photoFile": photo.name,
                }
            )
            continue

        if matched_id in used_ids:
            continue

        used_ids.add(matched_id)
        display_name = format_player_name(matched_name, photo_key)
        players.append(
            {
                "id": matched_id,
                "name": display_name,
                "slug": slugify(display_name),
                "photoFile": photo.name,
                "position": mi_equipo_players[matched_id]["position"],
            }
        )

    return sorted(players, key=lambda player: player["name"].split(" ")[-1])


def build_sequence_analytics() -> list[dict]:
    if not ANALYTICS_CSV.exists():
        return []

    rows = []
    for row in read_csv(ANALYTICS_CSV):
        rows.append(
            {
                "matchId": to_int(row.get("match_id")),
                "playId": to_int(row.get("cluster_kmeans")),
                "intervalId": to_int(row.get("intervalo_area_id")),
                "period": to_int(row.get("period")),
                "startTime": to_float(row.get("start_time")),
                "entryTime": to_float(row.get("entry_time")),
                "endTime": to_float(row.get("end_time")),
                "outcome": row.get("etiqueta_final") or "SIN_DATO",
                "startX": to_float(row.get("ball_x_inicio")),
                "startY": to_float(row.get("ball_y_inicio")),
                "entryX": to_float(row.get("ball_x_entrada_area")),
                "entryY": to_float(row.get("ball_y_entrada_area")),
                "supportsGenerated": to_int(row.get("num_apoyos_generados")),
                "supportsUsed": to_int(row.get("num_apoyos_aprovechados")),
                "passes": to_int(row.get("num_pases")),
                "completedPassesBeforeEntry": to_int(row.get("num_pases_completados_antes_entrada")),
                "crossesBeforeEntry": to_int(row.get("num_centros_antes_entrada")),
                "recoveriesBeforeEntry": to_int(row.get("num_recuperaciones_antes_entrada")),
                "pressure": to_float(row.get("presion_media_poseedor")),
                "rivalPressure": to_float(row.get("presion_media_rival_sobre_poseedor")),
                "rivalsInArea": to_int(row.get("num_rivales_dentro_area")),
                "teammatesInArea": to_int(row.get("num_companeros_dentro_area")),
                "ballDistance": to_float(row.get("distancia_total_balon_m")),
                "verticality": to_float(row.get("verticalidad_jugada")),
                "entryLane": row.get("carril_entrada_area") or "",
                "entryZone": row.get("zona_entrada_area_balon") or "",
            }
        )

    return rows


def clean_support_type(value: str | None) -> str:
    text = normalize_token(str(value or "")).strip()
    return "no" if text in {"", "no", "nan", "none"} else text


def read_pressure_tracking(match_id: int):
    csv_path = PRESION_DIR / f"{match_id}_jugadas_area_tracking_variables_con_presion_poseedor.csv"
    pkl_path = PRESION_DIR / f"{match_id}_jugadas_area_tracking_variables_con_presion_poseedor.pkl"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    if pkl_path.exists():
        return pd.read_pickle(pkl_path)
    return pd.DataFrame()


def norm_point(x, y, attack_direction: str = "right") -> dict:
    x_value = max(0.0, min(1.0, to_float(str(x))))
    if str(attack_direction).lower() == "left":
        x_value = 1.0 - x_value
    return {
        "x": x_value,
        "y": max(0.0, min(1.0, to_float(str(y)))),
    }


def tracking_point_at(df: pd.DataFrame, event_time: float, mode: str = "nearest") -> dict | None:
    if df.empty:
        return None
    ball = df[["match_time", "ball_x", "ball_y"]].drop_duplicates().copy()
    ball["match_time"] = pd.to_numeric(ball["match_time"], errors="coerce")
    ball = ball.dropna(subset=["match_time", "ball_x", "ball_y"]).sort_values("match_time")
    if ball.empty:
        return None
    if mode == "before":
        candidate = ball[ball["match_time"].le(event_time)]
        row = candidate.iloc[-1] if not candidate.empty else ball.iloc[0]
    elif mode == "after":
        candidate = ball[ball["match_time"].ge(event_time)]
        row = candidate.iloc[0] if not candidate.empty else ball.iloc[-1]
    else:
        row = ball.iloc[(ball["match_time"] - event_time).abs().argsort().iloc[0]]
    return {"x": to_float(str(row["ball_x"])), "y": to_float(str(row["ball_y"])), "time": round(float(row["match_time"]))}


def tracking_point_after_movement(df: pd.DataFrame, event_time: float, start: dict, max_after_ms: float = 3500) -> dict | None:
    if df.empty or not start:
        return tracking_point_at(df, event_time, "after")
    ball = df[["match_time", "ball_x", "ball_y"]].drop_duplicates().copy()
    ball["match_time"] = pd.to_numeric(ball["match_time"], errors="coerce")
    ball = ball.dropna(subset=["match_time", "ball_x", "ball_y"]).sort_values("match_time")
    window = ball[ball["match_time"].between(event_time + 80, event_time + max_after_ms)]
    for _, row in window.iterrows():
        dx = to_float(str(row["ball_x"])) - start["x"]
        dy = to_float(str(row["ball_y"])) - start["y"]
        if (dx * dx + dy * dy) ** 0.5 >= 0.035:
            return {"x": to_float(str(row["ball_x"])), "y": to_float(str(row["ball_y"])), "time": round(float(row["match_time"]))}
    return tracking_point_at(df, event_time + max_after_ms, "before")


def ball_distance(a: dict | None, b: dict | None) -> float:
    if not a or not b:
        return 0.0
    dx = to_float(str(a.get("x"))) - to_float(str(b.get("x")))
    dy = to_float(str(a.get("y"))) - to_float(str(b.get("y")))
    return (dx * dx + dy * dy) ** 0.5


def tracking_carry_segments(df: pd.DataFrame, start_time: float, end_time: float, max_segments: int = 2) -> list[dict]:
    if df.empty or end_time <= start_time + 500:
        return []
    ball_cols = ["match_time", "ball_x", "ball_y"] + (["vel_ball_kmh"] if "vel_ball_kmh" in df.columns else [])
    ball = df[ball_cols].drop_duplicates(["match_time", "ball_x", "ball_y"]).copy()
    ball["match_time"] = pd.to_numeric(ball["match_time"], errors="coerce")
    ball = ball.dropna(subset=["match_time", "ball_x", "ball_y"]).sort_values("match_time")
    window = ball[ball["match_time"].between(start_time + 250, end_time - 250)]
    if len(window) < 3:
        return []
    first = {"x": to_float(str(window.iloc[0]["ball_x"])), "y": to_float(str(window.iloc[0]["ball_y"])), "time": round(float(window.iloc[0]["match_time"]))}
    last = {"x": to_float(str(window.iloc[-1]["ball_x"])), "y": to_float(str(window.iloc[-1]["ball_y"])), "time": round(float(window.iloc[-1]["match_time"]))}
    if ball_distance(first, last) < 0.055:
        return []
    speed = pd.to_numeric(window["vel_ball_kmh"], errors="coerce").dropna() if "vel_ball_kmh" in window.columns else pd.Series(dtype=float)

    def make_segment(start: dict, end: dict, segment_window: pd.DataFrame) -> dict:
        segment_speed = pd.to_numeric(segment_window["vel_ball_kmh"], errors="coerce").dropna() if "vel_ball_kmh" in segment_window.columns else speed
        return {
            "start": start,
            "end": end,
            "time": start["time"],
            "durationMs": max(0, end["time"] - start["time"]),
            "distance": round(ball_distance(start, end), 4),
            "avgBallSpeed": round(float(segment_speed.mean()), 2) if not segment_speed.empty else 0.0,
            "maxBallSpeed": round(float(segment_speed.max()), 2) if not segment_speed.empty else 0.0,
        }

    if max_segments <= 1 or len(window) < 8:
        return [make_segment(first, last, window)]
    middle = window.iloc[len(window) // 2]
    mid = {"x": to_float(str(middle["ball_x"])), "y": to_float(str(middle["ball_y"])), "time": round(float(middle["match_time"]))}
    return [
        make_segment(first, mid, window[window["match_time"].le(mid["time"])]),
        make_segment(mid, last, window[window["match_time"].ge(mid["time"])]),
    ]


def event_point(row: dict, prefix: str = "") -> dict | None:
    x_key = f"{prefix}x"
    y_key = f"{prefix}y"
    x_raw = row.get(x_key)
    y_raw = row.get(y_key)
    x_value = to_float(x_raw)
    y_value = to_float(y_raw)
    if x_raw in {None, ""} or y_raw in {None, ""} or pd.isna(x_value) or pd.isna(y_value):
        return None
    return norm_point(x_value, y_value, row.get("attack_direction") or "right")


def blend_event_tracking_point(event_pt: dict | None, tracking_pt: dict | None, max_gap: float = 0.08) -> dict | None:
    if not event_pt:
        return tracking_pt
    if not tracking_pt:
        return event_pt
    dx = event_pt["x"] - tracking_pt["x"]
    dy = event_pt["y"] - tracking_pt["y"]
    if (dx * dx + dy * dy) ** 0.5 <= max_gap:
        return tracking_pt
    return event_pt


def event_action_type(row: dict) -> str:
    event_type = row.get("event_type") or ""
    area = row.get("property.area") or ""
    subtype = row.get("property.type") or ""
    joined = normalize_token(f"{event_type} {area} {subtype}")
    if "corner" in joined:
        return "corner"
    if "freekick" in joined or "free kick" in joined or "falta" in joined:
        return "falta"
    if event_type == "shot":
        return "tiro"
    if event_type == "cross":
        return "centro"
    if event_type == "setPiece":
        return "balon_parado"
    if event_type == "entry":
        return "entrada_area"
    return event_type or "accion"


def is_set_piece_action(action: dict) -> bool:
    return action.get("eventType") == "setPiece" or action.get("type") in {"corner", "falta", "balon_parado"}


def is_static_ball_segment(segment: dict) -> bool:
    return (
        segment.get("frames", 0) >= 3
        and to_float(segment.get("maxBallSpeed")) <= 3.0
        and ball_distance(segment.get("start"), segment.get("end")) <= 0.018
    )


def rival_action_type(row: dict) -> str:
    event_type = row.get("event_type") or ""
    outcome = normalize_token(row.get("property.outcome") or "")
    if event_type in {"recovery", "turnoverWon", "interception"}:
        return "rival_recuperacion"
    if event_type in {"tackle", "clearance"}:
        return "rival_toque"
    if event_type == "pass" and outcome != "success":
        return "rival_toque"
    return "rival_pase" if event_type == "pass" else "rival_toque"


def nearest_frame_value(df: pd.DataFrame, event_time: float) -> int | None:
    if df.empty or "match_time" not in df.columns:
        return None
    idx = (pd.to_numeric(df["match_time"], errors="coerce") - event_time).abs().idxmin()
    return int(df.loc[idx, "frame"])


def supports_at_frame(df: pd.DataFrame, frame: int | None) -> list[dict]:
    if frame is None or df.empty:
        return []
    frame_df = df[df["frame"].eq(frame)].copy()
    if frame_df.empty:
        return []
    frame_df["tipo_apoyo_norm"] = frame_df["tipo_apoyo"].map(clean_support_type)
    supports = frame_df[~frame_df["tipo_apoyo_norm"].eq("no")]
    return [
        {
            "playerId": normalize_player_id(str(row.get("player_id")), row.get("player_name") or "jugador"),
            "playerName": compact_display_name(row.get("player_name") or "Jugador"),
            "type": row.get("tipo_apoyo_norm") or "sin_tipo",
            "x": to_float(str(row.get("x"))),
            "y": to_float(str(row.get("y"))),
        }
        for _, row in supports.iterrows()
    ]


def support_events_for_window(
    support_events: list[dict],
    start_time: float,
    end_time: float,
    possessor_id: str = "",
    margin_ms: float = 250,
) -> list[dict]:
    if not support_events:
        return []
    start = min(start_time, end_time) - margin_ms
    end = max(start_time, end_time) + margin_ms
    rows = []
    seen = set()
    for event in support_events:
        event_start = to_float(event.get("startTime"))
        event_end = to_float(event.get("endTime"))
        player_id = str(event.get("playerId") or "")
        if possessor_id and player_id == str(possessor_id):
            continue
        if event_end < start or event_start > end:
            continue
        key = (player_id, event.get("type"), event_start, event_end)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "playerId": player_id,
                "playerName": event.get("playerName") or "Jugador",
                "type": event.get("type") or "sin_tipo",
                "x": to_float(event.get("x")),
                "y": to_float(event.get("y")),
                "startTime": round(event_start),
                "endTime": round(event_end),
                "frames": to_int(event.get("frames")),
            }
        )
    return sorted(rows, key=lambda row: (row["startTime"], row["playerName"], row["type"]))


def merge_support_rows(*groups: list[dict]) -> list[dict]:
    merged = []
    seen = set()
    for group in groups:
        for row in group:
            key = (row.get("playerId"), row.get("type"), row.get("startTime"), row.get("endTime"))
            if key in seen:
                continue
            seen.add(key)
            merged.append(row)
    return sorted(merged, key=lambda row: (row.get("startTime", 0), row.get("playerName", ""), row.get("type", "")))


def superacion_for_possessor_segment(
    support_events: list[dict],
    segment: dict | None,
    max_after_ms: float = 2200,
) -> list[dict]:
    if not segment:
        return []
    rows = []
    possessor_id = str(segment.get("playerId") or "")
    possessor_name = segment.get("playerName") or "poseedor"
    start = segment["startTime"] - 250
    end = segment["endTime"] + max_after_ms
    seen = set()
    for event in support_events:
        if event.get("type") != "superacion":
            continue
        player_id = str(event.get("playerId") or "")
        event_start = to_float(event.get("startTime"))
        event_end = to_float(event.get("endTime"))
        if event_end < start or event_start > end:
            continue
        event_poseedor_id = str(event.get("poseedorId") or "")
        if event_poseedor_id and event_poseedor_id != possessor_id:
            continue
        key = (player_id, event_start, event_end)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "playerId": player_id,
                "playerName": event.get("playerName") or "Jugador",
                "type": "superacion",
                "context": f"poseedor: {possessor_name}",
                "x": to_float(event.get("x")),
                "y": to_float(event.get("y")),
                "startTime": round(event_start),
                "endTime": round(event_end),
                "frames": to_int(event.get("frames")),
            }
        )
    return rows


def role_from_position(position: str | None) -> str:
    value = normalize_token(position or "").upper()
    labels = {
        "GK": "POR",
        "LB": "LI",
        "CB": "DFC",
        "RB": "LD",
        "LWB": "LI",
        "RWB": "LD",
        "CDM": "MC",
        "CM": "MC",
        "CAM": "MP",
        "LM": "MI",
        "RM": "MD",
        "LW": "EI",
        "RW": "ED",
        "CF": "DC",
        "ST": "DC",
    }
    return labels.get(value, value[:3] or "JUG")


def build_lineup_lookup(match_id: int) -> dict[str, dict]:
    path = PROJECT_ROOT / "data" / f"{match_id}_lineups.csv"
    if not path.exists():
        return {}
    lookup = {}
    for row in read_csv(path):
        player_id = normalize_player_id(row.get("player_id"), row.get("player_full_name") or "jugador")
        lookup[player_id] = {
            "name": compact_display_name(row.get("player_full_name") or "Jugador"),
            "teamName": row.get("team_full_name") or "",
            "team": "mi_equipo" if row.get("team_full_name") == "Mi Equipo" else "rival",
            "role": role_from_position(row.get("position_name")),
            "isStarting": str(row.get("is_starting")).lower() == "true",
        }
    return lookup


def tracking_snapshot_at(df: pd.DataFrame, event_time: float, lineup_lookup: dict[str, dict]) -> list[dict]:
    if df.empty or "frame" not in df.columns or "match_time" not in df.columns:
        return []
    idx = (pd.to_numeric(df["match_time"], errors="coerce") - event_time).abs().idxmin()
    frame = df.loc[idx, "frame"]
    frame_df = df[df["frame"].eq(frame)].copy()
    if frame_df.empty:
        return []
    rows = []
    seen = set()
    for _, row in frame_df.sort_values(["team_name", "player_id"]).iterrows():
        player_id = normalize_player_id(str(row.get("player_id")), row.get("player_name") or "jugador")
        if player_id in seen:
            continue
        seen.add(player_id)
        meta = lineup_lookup.get(player_id, {})
        team_name = row.get("team_name") or meta.get("teamName") or ""
        rows.append(
            {
                "playerId": player_id,
                "name": compact_display_name(row.get("player_name") or meta.get("name") or "Jugador"),
                "team": "mi_equipo" if team_name == "Mi Equipo" else "rival",
                "teamName": team_name,
                "role": meta.get("role") or "JUG",
                "x": to_float(row.get("x")),
                "y": to_float(row.get("y")),
                "velocityMps": to_float(row.get("velocidad_m_s")),
                "velocityKmh": to_float(row.get("velocidad_kmh")),
                "directionRad": to_float(row.get("direccion_rad"), None),
                "isPossessor": to_int(row.get("poseedor")) == 1,
                "supportType": str(row.get("tipo_apoyo") or "no"),
                "pressure": to_float(row.get("indice_presion_poseedor")),
                "rawPressure": to_float(row.get("indice_presion_poseedor_sin_calibrar")),
            }
        )

    mi_equipo = [row for row in rows if row["team"] == "mi_equipo"][:11]
    rivals = [row for row in rows if row["team"] == "rival"][:11]
    return mi_equipo + rivals


def pressure_at_frame(df: pd.DataFrame, frame: int | None, player_id: str) -> float:
    if frame is None or df.empty:
        return 0.0
    frame_df = df[df["frame"].eq(frame)].copy()
    if frame_df.empty:
        return 0.0
    player_pressure = frame_df[
        frame_df["player_id"].astype(str).str.replace(r"\.0$", "", regex=True).eq(str(player_id))
    ]["indice_presion_poseedor"]
    if not player_pressure.empty:
        value = pd.to_numeric(player_pressure, errors="coerce").dropna()
        if not value.empty and float(value.iloc[0]) > 0:
            return round(float(value.iloc[0]), 3)
    poseedor_pressure = pd.to_numeric(frame_df[frame_df["poseedor"].eq(1)]["indice_presion_poseedor"], errors="coerce").dropna()
    if not poseedor_pressure.empty:
        return round(float(poseedor_pressure.iloc[0]), 3)
    all_pressure = pd.to_numeric(frame_df["indice_presion_poseedor"], errors="coerce").dropna()
    return round(float(all_pressure.mean()), 3) if not all_pressure.empty else 0.0


def build_possession_segments(df: pd.DataFrame) -> list[dict]:
    if df.empty or "poseedor" not in df.columns:
        return []
    poss = df[df["poseedor"].eq(1)].copy()
    if poss.empty:
        return []
    poss["match_time"] = pd.to_numeric(poss["match_time"], errors="coerce")
    poss = poss.dropna(subset=["match_time"]).sort_values(["match_time", "frame"])
    poss["player_id_norm"] = poss.apply(
        lambda row: normalize_player_id(str(row.get("player_id")), row.get("player_name") or "jugador"),
        axis=1,
    )
    poss = poss.drop_duplicates(["frame", "player_id_norm"])
    new_segment = (
        poss["player_id_norm"].ne(poss["player_id_norm"].shift(1))
        | poss["match_time"].diff().fillna(10**9).gt(850)
    )
    poss["segment_id"] = new_segment.cumsum()

    segments = []
    for _, group in poss.groupby("segment_id"):
        group = group.sort_values("match_time")
        first = group.iloc[0]
        last = group.iloc[-1]
        pressure = pd.to_numeric(group["indice_presion_poseedor"], errors="coerce").dropna()
        ball_speed = pd.to_numeric(group["vel_ball_kmh"], errors="coerce").dropna() if "vel_ball_kmh" in group.columns else pd.Series(dtype=float)
        ball_distance_to_player = pd.to_numeric(group["dist_ball_m"], errors="coerce").dropna() if "dist_ball_m" in group.columns else pd.Series(dtype=float)
        segments.append(
            {
                "playerId": first["player_id_norm"],
                "playerName": compact_display_name(first.get("player_name") or "Jugador"),
                "startTime": float(first["match_time"]),
                "endTime": float(last["match_time"]),
                "start": {"x": to_float(first.get("ball_x")), "y": to_float(first.get("ball_y")), "time": round(float(first["match_time"]))},
                "end": {"x": to_float(last.get("ball_x")), "y": to_float(last.get("ball_y")), "time": round(float(last["match_time"]))},
                "pressure": round(float(pressure.mean()), 3) if not pressure.empty else 0.0,
                "frames": int(len(group)),
                "avgBallSpeed": round(float(ball_speed.mean()), 2) if not ball_speed.empty else 0.0,
                "maxBallSpeed": round(float(ball_speed.max()), 2) if not ball_speed.empty else 0.0,
                "medianDistBall": round(float(ball_distance_to_player.median()), 2) if not ball_distance_to_player.empty else 0.0,
            }
        )
    return segments


def possession_segment_at(segments: list[dict], event_time: float, player_id: str = "") -> dict | None:
    if not segments:
        return None
    candidates = [
        segment
        for segment in segments
        if segment["startTime"] - 500 <= event_time <= segment["endTime"] + 500
        and (not player_id or segment["playerId"] == str(player_id))
    ]
    if candidates:
        return min(candidates, key=lambda segment: abs(((segment["startTime"] + segment["endTime"]) / 2) - event_time))
    if player_id:
        same_player = [segment for segment in segments if segment["playerId"] == str(player_id)]
        if not same_player:
            return None
        nearest = min(same_player, key=lambda segment: min(abs(segment["startTime"] - event_time), abs(segment["endTime"] - event_time)))
        return nearest if min(abs(nearest["startTime"] - event_time), abs(nearest["endTime"] - event_time)) <= 3500 else None
    return min(segments, key=lambda segment: min(abs(segment["startTime"] - event_time), abs(segment["endTime"] - event_time)))


def classify_tracking_possession(segment: dict, next_segment: dict | None, movement: float) -> str:
    duration = max(0.0, segment["endTime"] - segment["startTime"])
    next_gap = next_segment["startTime"] - segment["endTime"] if next_segment else 10**9
    max_speed = to_float(segment.get("maxBallSpeed"))
    median_dist = to_float(segment.get("medianDistBall"))
    changes_possessor = bool(next_segment and next_segment["playerId"] != segment["playerId"])

    if changes_possessor:
        if next_gap > 1800 and (movement >= 0.1 or max_speed >= 36):
            return "balon_dividido"
        if movement >= 0.18 or max_speed >= 48:
            return "pase_largo"
        return "pass"
    if median_dist > 2.4 and movement >= 0.08 and (max_speed >= 34 or next_gap > 1200):
        return "balon_dividido"
    if duration <= 700 and movement >= 0.12 and max_speed >= 42:
        return "pase_largo"
    return "conduccion"


def classify_tracking_carry(carry: dict) -> str:
    distance = to_float(carry.get("distance"))
    max_speed = to_float(carry.get("maxBallSpeed"))
    avg_speed = to_float(carry.get("avgBallSpeed"))
    duration = to_float(carry.get("durationMs"))
    if distance >= 0.18 and (max_speed >= 48 or avg_speed >= 34):
        return "pase_largo"
    if distance >= 0.1 and duration >= 1500 and max_speed >= 36:
        return "balon_dividido"
    return "conduccion"


def copy_point(point: dict | None, fallback_time: float = 0) -> dict:
    raw_time = (point or {}).get("time")
    return {
        "x": to_float((point or {}).get("x")),
        "y": to_float((point or {}).get("y")),
        "time": round(to_float(raw_time, fallback_time)),
    }


def chained_start(prev_action: dict | None, start: dict | None, action_time: float, max_gap_ms: float = 3500) -> dict | None:
    if not prev_action or not start:
        return start
    prev_end = prev_action.get("end")
    if not prev_end:
        return start
    gap = action_time - to_float(prev_action.get("time"))
    join = ball_distance(prev_end, start)
    if 0 <= gap <= max_gap_ms and join >= 0.04:
        return copy_point(prev_end, action_time)
    return start


def normalize_action_geometry(actions: list[dict]) -> list[dict]:
    if not actions:
        return actions
    normalized = []
    for action in actions:
        current = {**action}
        prev = normalized[-1] if normalized else None
        current["start"] = copy_point(chained_start(prev, current.get("start"), current["time"]), current["time"])
        current["end"] = copy_point(current.get("end"), current["time"])
        if prev:
            current["time"] = max(round(to_float(current.get("time"))), round(to_float(prev.get("time"))), current["start"]["time"])
        else:
            current["time"] = max(round(to_float(current.get("time"))), current["start"]["time"])
        if current.get("start") and current.get("end") and ball_distance(current["start"], current["end"]) < 0.004:
            current["end"] = copy_point(current["start"], current["time"])
        normalized.append(current)
    return normalized


def truncate_actions_after_outcome(actions: list[dict], outcome: str) -> list[dict]:
    if not actions:
        return actions
    normalized = normalize_token(outcome)
    cut_index = None
    seen_mi_equipo = False
    for index, action in enumerate(actions):
        is_rival = bool(action.get("isRival"))
        if not is_rival:
            seen_mi_equipo = True
        event_type = action.get("eventType")
        action_type = action.get("type")

        if "gol" in normalized or "remate" in normalized:
            if action_type == "tiro" or event_type == "shot":
                cut_index = index
                break
        elif "falta" in normalized or "penalti" in normalized or "balon_parado" in normalized:
            if action_type in {"falta", "balon_parado", "corner"} or event_type == "setPiece":
                cut_index = index
                break
        elif "fuera_de_juego" in normalized and action_type == "perdida":
            cut_index = index
            break

    if cut_index is None:
        return actions
    return actions[: cut_index + 1]


def infer_tracking_actions(segments: list[dict], support_events: list[dict], existing_actions: list[dict]) -> list[dict]:
    inferred = []
    for index, segment in enumerate(segments):
        has_event_action = any(
            abs(action["time"] - segment["startTime"]) <= 700
            or segment["startTime"] - 250 <= action["time"] <= segment["endTime"] + 250
            for action in existing_actions
        )
        near_set_piece = any(
            is_set_piece_action(action)
            and segment["startTime"] - 1000 <= action["time"] <= segment["endTime"] + 1800
            for action in existing_actions
        )
        next_segment = segments[index + 1] if index + 1 < len(segments) else None
        movement = ball_distance(segment["start"], next_segment["start"] if next_segment else segment["end"])
        supports = support_events_for_window(
            support_events,
            segment["startTime"],
            segment["endTime"],
            possessor_id=segment["playerId"],
        )
        supports = merge_support_rows(
            supports,
            superacion_for_possessor_segment(support_events, segment),
        )
        if has_event_action or (near_set_piece and is_static_ball_segment(segment)) or (not supports and movement < 0.025 and segment["frames"] < 3):
            continue
        inferred.append(
            {
                "order": 0,
                "time": round(segment["startTime"]),
                "type": classify_tracking_possession(segment, next_segment, movement),
                "eventType": "trackingPossession",
                "outcome": "tracking",
                "playerId": segment["playerId"],
                "playerName": segment["playerName"],
                "receiverId": next_segment["playerId"] if next_segment and next_segment["playerId"] != segment["playerId"] else "",
                "receiverName": next_segment["playerName"] if next_segment and next_segment["playerId"] != segment["playerId"] else "",
                "start": segment["start"],
                "end": next_segment["start"] if next_segment and next_segment["playerId"] != segment["playerId"] else segment["end"],
                "pressure": segment["pressure"],
                "supports": supports,
            }
        )
    return inferred


def build_support_events(interval_df: pd.DataFrame) -> list[dict]:
    if interval_df.empty:
        return []
    df = interval_df[interval_df["team_name"].eq("Mi Equipo")].copy()
    df["tipo_apoyo_norm"] = df["tipo_apoyo"].map(clean_support_type)
    supports = df[~df["tipo_apoyo_norm"].eq("no")].copy()
    if supports.empty:
        return []
    supports = supports.sort_values(["player_id", "tipo_apoyo_norm", "match_time"])
    supports["gap"] = supports.groupby(["player_id", "tipo_apoyo_norm"])["match_time"].diff().fillna(10**9)
    supports["support_event"] = supports["gap"].gt(750).groupby([supports["player_id"], supports["tipo_apoyo_norm"]]).cumsum()
    events = []
    for index, (_, group) in enumerate(supports.groupby(["player_id", "tipo_apoyo_norm", "support_event"]), start=1):
        first = group.iloc[0]
        frame = int(first.get("frame"))
        poseedor = df[df["frame"].eq(frame) & df["poseedor"].eq(1)]
        if poseedor.empty:
            poseedor = (
                df[
                    df["poseedor"].eq(1)
                    & pd.to_numeric(df["match_time"], errors="coerce").le(float(group["match_time"].min()))
                ]
                .sort_values("match_time")
                .tail(1)
            )
        events.append(
            {
                "order": index,
                "playerId": normalize_player_id(str(first.get("player_id")), first.get("player_name") or "jugador"),
                "playerName": compact_display_name(first.get("player_name") or "Jugador"),
                "type": first.get("tipo_apoyo_norm") or "sin_tipo",
                "startTime": round(float(group["match_time"].min())),
                "endTime": round(float(group["match_time"].max())),
                "frames": int(len(group)),
                "x": to_float(str(first.get("x"))),
                "y": to_float(str(first.get("y"))),
                "poseedorName": compact_display_name(poseedor.iloc[0].get("player_name")) if not poseedor.empty else "Sin poseedor",
                "poseedorId": normalize_player_id(str(poseedor.iloc[0].get("player_id")), poseedor.iloc[0].get("player_name") or "poseedor") if not poseedor.empty else "",
            }
        )
    return sorted(events, key=lambda row: (row["startTime"], row["order"]))


def build_support_type_leaders(support_events: list[dict]) -> list[dict]:
    grouped = defaultdict(lambda: defaultdict(int))
    for event in support_events:
        grouped[event["type"]][event["playerName"]] += 1
    return [
        {
            "type": support_type,
            "total": sum(players.values()),
            "players": [
                {"name": name, "value": value}
                for name, value in sorted(players.items(), key=lambda item: (-item[1], item[0]))
            ],
        }
        for support_type, players in sorted(grouped.items(), key=lambda item: (-sum(item[1].values()), item[0]))
    ]


def build_play_sequences(sequence_rows: list[dict]) -> list[dict]:
    events_by_match = {
        to_int(path.name.split("_")[0]): read_csv(path)
        for path in sorted((PROJECT_ROOT / "data").glob("*_events.csv"))
    }
    tracking_by_match = {}
    lineups_by_match = {}
    output = []

    for seq in sequence_rows:
        match_id = seq["matchId"]
        interval_id = seq["intervalId"]
        if match_id not in tracking_by_match:
            tracking_by_match[match_id] = read_pressure_tracking(match_id)
        if match_id not in lineups_by_match:
            lineups_by_match[match_id] = build_lineup_lookup(match_id)
        tracking = tracking_by_match[match_id]
        lineup_lookup = lineups_by_match[match_id]
        interval_df = tracking[tracking["intervalo_area_id"].eq(interval_id)].copy() if not tracking.empty else pd.DataFrame()
        mi_equipo_tracking = interval_df[interval_df["team_name"].eq("Mi Equipo")].copy() if not interval_df.empty else pd.DataFrame()
        support_events = build_support_events(interval_df)
        possession_segments = build_possession_segments(mi_equipo_tracking)

        interval_events_all = [
            row
            for row in events_by_match.get(match_id, [])
            if to_int(row.get("period_order")) == seq["period"]
            and seq["startTime"] <= to_float(row.get("event_time")) <= seq["endTime"]
        ]
        interval_events = [row for row in interval_events_all if row.get("team_name") == "Mi Equipo"]
        raw_actions = []
        entries = []
        for row in interval_events:
            event_time = to_float(row.get("event_time"))
            event_type = row.get("event_type")
            if event_type not in {"pass", "cross", "shot", "setPiece", "entry"}:
                continue
            action_type = event_action_type(row)
            player_id = normalize_player_id(row.get("player_id"), row.get("player_name") or "jugador")
            frame = nearest_frame_value(mi_equipo_tracking, event_time)
            segment = possession_segment_at(possession_segments, event_time, player_id)

            if event_type == "entry":
                entry_point = blend_event_tracking_point(
                    event_point(row),
                    tracking_point_at(mi_equipo_tracking, event_time, "nearest"),
                    max_gap=0.08,
                ) or {
                    "x": seq["entryX"],
                    "y": seq["entryY"],
                    "time": round(event_time),
                }
                entries.append({"order": len(entries) + 1, "time": round(event_time), "x": entry_point["x"], "y": entry_point["y"]})
                frame = nearest_frame_value(mi_equipo_tracking, event_time)
                raw_actions.append(
                    {
                        "order": len(raw_actions) + 1,
                        "time": round(event_time),
                        "type": "entrada_area",
                        "eventType": "entry",
                        "outcome": "",
                        "playerId": player_id,
                        "playerName": compact_display_name(row.get("player_name") or "Balon"),
                        "receiverName": "",
                        "start": tracking_point_at(mi_equipo_tracking, event_time - 500, "nearest") or entry_point,
                        "end": entry_point,
                        "pressure": pressure_at_frame(mi_equipo_tracking, frame, player_id),
                        "supports": supports_at_frame(mi_equipo_tracking, frame),
                    }
                )
                continue

            start = blend_event_tracking_point(
                event_point(row),
                tracking_point_at(mi_equipo_tracking, event_time, "before"),
            )
            end = None
            if event_type == "pass" and row.get("property.outcome") == "success" and row.get("to_player_id"):
                receiver_id = normalize_player_id(row.get("to_player_id"), row.get("to_player_name") or "jugador")
                receive = next(
                    (
                        candidate
                        for candidate in interval_events
                        if candidate.get("event_type") == "passReceived"
                        and normalize_player_id(candidate.get("player_id"), candidate.get("player_name") or "jugador") == receiver_id
                        and 0 <= to_float(candidate.get("event_time")) - event_time <= 2500
                    ),
                    None,
                )
                if receive:
                    end = blend_event_tracking_point(
                        event_point(receive),
                        tracking_point_at(mi_equipo_tracking, to_float(receive.get("event_time")), "nearest"),
                    )
                if not receive:
                    next_segment = next(
                        (
                            item
                            for item in possession_segments
                            if item["playerId"] == receiver_id and 0 <= item["startTime"] - event_time <= 3000
                        ),
                        None,
                    )
                    if next_segment:
                        end = next_segment["start"]
            if action_type == "tiro":
                end = end or event_point(row, "goal_position_") or {"x": 1.0, "y": start["y"], "time": round(event_time)}
            else:
                end = end or blend_event_tracking_point(
                    event_point(row, "to_"),
                    tracking_point_after_movement(mi_equipo_tracking, event_time, start),
                    max_gap=0.14,
                )
            end = end or start

            action = {
                "order": len(raw_actions) + 1,
                "time": round(event_time),
                "type": action_type,
                "eventType": event_type,
                "outcome": normalize_token(row.get("property.outcome") or ""),
                "playerId": player_id,
                "playerName": compact_display_name(row.get("player_name") or "Jugador"),
                "receiverId": normalize_player_id(row.get("to_player_id"), row.get("to_player_name") or "jugador") if row.get("to_player_id") else "",
                "receiverName": compact_display_name(row.get("to_player_name") or "") if row.get("to_player_name") else "",
                "start": start,
                "end": end,
                "pressure": segment["pressure"] if segment and segment.get("pressure", 0) > 0 else pressure_at_frame(mi_equipo_tracking, frame, player_id),
                "supports": merge_support_rows(
                    support_events_for_window(
                        support_events,
                        segment["startTime"] if segment else event_time,
                        segment["endTime"] if segment else event_time,
                        possessor_id=player_id,
                    ),
                    superacion_for_possessor_segment(support_events, segment),
                    supports_at_frame(mi_equipo_tracking, frame),
                ),
            }
            raw_actions.append(action)

        rival_events = [
            row
            for row in interval_events_all
            if row.get("team_name") != "Mi Equipo"
            and row.get("event_type") in {"pass", "recovery", "turnoverWon", "interception", "tackle", "clearance", "cross", "shot"}
        ]
        for row in rival_events:
            event_time = to_float(row.get("event_time"))
            event_type = row.get("event_type")
            if event_type == "turnoverWon" and any(
                action.get("isRival") and abs(action["time"] - round(event_time)) <= 80 for action in raw_actions
            ):
                continue
            player_id = normalize_player_id(row.get("player_id"), row.get("player_name") or "rival")
            if any(
                action.get("isRival")
                and action.get("playerId") == player_id
                and abs(action["time"] - round(event_time)) <= 120
                for action in raw_actions
            ):
                continue

            start = tracking_point_at(interval_df, event_time, "nearest") or event_point(row)
            end = None
            if event_type == "shot":
                end = event_point(row, "goal_position_") or {"x": 1.0, "y": start["y"], "time": round(event_time)}
            else:
                end = tracking_point_after_movement(interval_df, event_time, start, max_after_ms=1800) or event_point(row, "to_")
            end = end or start
            raw_actions.append(
                {
                    "order": len(raw_actions) + 1,
                    "time": round(event_time),
                    "type": rival_action_type(row),
                    "eventType": event_type,
                    "outcome": normalize_token(row.get("property.outcome") or ""),
                    "playerId": player_id,
                    "playerName": compact_display_name(row.get("player_name") or "Rival"),
                    "receiverName": compact_display_name(row.get("to_player_name") or "") if row.get("to_player_name") else "",
                    "teamName": row.get("team_name") or "Rival",
                    "isRival": True,
                    "start": start,
                    "end": end,
                    "pressure": 0,
                    "supports": [],
                }
            )

        raw_actions.extend(infer_tracking_actions(possession_segments, support_events, raw_actions))
        raw_actions = sorted(raw_actions, key=lambda action: (action["time"], action["eventType"] == "trackingPossession"))

        actions = []
        for action in raw_actions:
            if (
                action["eventType"] == "pass"
                and actions
                and abs(actions[-1]["time"] - action["time"]) <= 120
                and is_set_piece_action(actions[-1])
                and actions[-1]["playerId"] == action["playerId"]
            ):
                actions[-1]["eventType"] = "pass"
                actions[-1]["outcome"] = action["outcome"]
                actions[-1]["receiverName"] = action["receiverName"]
                actions[-1]["receiverId"] = action.get("receiverId", "")
                actions[-1]["end"] = action["end"]
                actions[-1]["supports"] = action["supports"] or actions[-1]["supports"]
                actions[-1]["pressure"] = action["pressure"] or actions[-1]["pressure"]
                continue
            action["order"] = len(actions) + 1
            actions.append(action)

        enriched_actions = []
        for index, action in enumerate(actions):
            if enriched_actions and action["time"] - enriched_actions[-1]["time"] > 900:
                if is_set_piece_action(enriched_actions[-1]) or is_set_piece_action(action):
                    action["order"] = len(enriched_actions) + 1
                    if action["eventType"] == "pass" and action["outcome"] != "success" and not action["receiverName"] and not action.get("isRival"):
                        action["type"] = "perdida"
                    enriched_actions.append(action)
                    continue
                for carry in tracking_carry_segments(mi_equipo_tracking, enriched_actions[-1]["time"], action["time"]):
                    if ball_distance(carry["start"], carry["end"]) >= 0.055:
                        carry_start = copy_point(enriched_actions[-1].get("end"), enriched_actions[-1].get("time", carry["time"])) if enriched_actions[-1].get("end") else copy_point(carry["start"], carry["time"])
                        carry_end = copy_point(action.get("start"), action.get("time", carry["end"]["time"])) if action.get("start") else copy_point(carry["end"], carry["time"])
                        if carry_end["time"] <= carry_start["time"] + 120:
                            continue
                        carry_for_type = {
                            **carry,
                            "start": carry_start,
                            "end": carry_end,
                            "distance": round(ball_distance(carry_start, carry_end), 4),
                            "durationMs": max(0, carry_end.get("time", carry["end"]["time"]) - carry_start.get("time", carry["start"]["time"])),
                        }
                        # After a pass, the next carry belongs to the receiver, not the passer.
                        # This keeps superacion supports attached to the possessor who created them.
                        possessor_id = enriched_actions[-1].get("receiverId") or enriched_actions[-1].get("playerId", "")
                        possessor_name = enriched_actions[-1].get("receiverName") or enriched_actions[-1].get("playerName") or "Balon"
                        possessor_segment = possession_segment_at(possession_segments, carry_start["time"], possessor_id)
                        carry_supports = merge_support_rows(
                            support_events_for_window(
                                support_events,
                                carry_start["time"],
                                carry_end["time"],
                                possessor_id=possessor_id,
                            ),
                            superacion_for_possessor_segment(support_events, possessor_segment),
                        )
                        enriched_actions.append(
                            {
                                "order": len(enriched_actions) + 1,
                                "time": carry_start.get("time", carry["time"]),
                                "type": classify_tracking_carry(carry_for_type),
                                "eventType": "trackingCarry",
                                "outcome": "",
                                "playerId": possessor_id,
                                "playerName": possessor_name,
                                "receiverName": "",
                                "start": carry_start,
                                "end": carry_end,
                                "pressure": enriched_actions[-1].get("pressure", 0),
                                "supports": carry_supports,
                            }
                        )
            action["order"] = len(enriched_actions) + 1
            if action["eventType"] == "pass" and action["outcome"] != "success" and not action["receiverName"] and not action.get("isRival"):
                action["type"] = "perdida"
            enriched_actions.append(action)
        actions = normalize_action_geometry(enriched_actions)
        actions = truncate_actions_after_outcome(actions, seq["outcome"])
        actions = normalize_action_geometry(actions)
        for order, action in enumerate(actions, start=1):
            action["order"] = order
            action["snapshotPlayers"] = tracking_snapshot_at(interval_df, to_float(action.get("time")), lineup_lookup)

        if not entries:
            entry_point = tracking_point_at(mi_equipo_tracking, seq["entryTime"], "nearest")
            entries.append({
                "order": 1,
                "time": round(seq["entryTime"]),
                "x": entry_point["x"] if entry_point else seq["entryX"],
                "y": entry_point["y"] if entry_point else seq["entryY"],
            })

        output.append(
            {
                "matchId": match_id,
                "intervalId": interval_id,
                "actions": actions,
                "entries": entries,
                "supportEvents": support_events,
                "supportTypeLeaders": build_support_type_leaders(support_events),
            }
        )

    return output


def reconcile_sequence_support_counts(sequence_rows: list[dict], play_sequences: list[dict]) -> None:
    support_counts = {
        (sequence["matchId"], sequence["intervalId"]): len(sequence.get("supportEvents") or [])
        for sequence in play_sequences
    }
    for row in sequence_rows:
        generated = support_counts.get((row["matchId"], row["intervalId"]))
        if generated is None:
            continue
        row["supportsGenerated"] = generated
        row["supportsUsed"] = min(row.get("supportsUsed", 0), generated)


def build_ball_heatmap(rows: list[dict]) -> list[dict]:
    play_by_match_interval = {}
    for row in rows:
        play_by_match_interval[(row["matchId"], row["intervalId"])] = row["playId"]

    bins = defaultdict(float)
    seen_frames = set()
    for path in sorted((PROJECT_ROOT / "data" / "apoyos_jugadas").glob("*_jugadas_area_tracking_variables_con_apoyos.csv")):
        match_id = to_int(path.name.split("_")[0])

        for frame in read_csv(path):
            interval_id = to_int(frame.get("intervalo_area_id"))
            play_id = play_by_match_interval.get((match_id, interval_id))
            if play_id is None:
                continue
            frame_id = frame.get("frame")
            frame_key = (match_id, interval_id, frame_id)
            if frame_key in seen_frames:
                continue

            x = to_float(frame.get("ball_x"))
            y = to_float(frame.get("ball_y"))
            if x <= 0 or y <= 0:
                continue
            seen_frames.add(frame_key)
            bin_x = min(HEATMAP_COLS - 1, max(0, int(x * HEATMAP_COLS)))
            bin_y = min(HEATMAP_ROWS - 1, max(0, int(y * HEATMAP_ROWS)))
            bins[(match_id, play_id, bin_x, bin_y)] += 1

    return [
        {"matchId": match_id, "playId": play_id, "x": bin_x, "y": bin_y, "value": round(value, 2)}
        for (match_id, play_id, bin_x, bin_y), value in sorted(bins.items())
    ]


def build_outcome_matrix(rows: list[dict]) -> list[dict]:
    positive = {"GOL", "REMATE_SIN_GOL", "FALTA_RIVAL_PELIGROSA_O_PENALTI"}
    grouped = defaultdict(lambda: {"total": 0, "success": 0, "outcomes": Counter()})
    for row in rows:
        item = grouped[row["playId"]]
        item["total"] += 1
        item["success"] += int(row["outcome"] in positive)
        item["outcomes"][row["outcome"]] += 1

    return [
        {
            "playId": play_id,
            "total": item["total"],
            "success": item["success"],
            "successPct": round(item["success"] / item["total"] * 100, 1) if item["total"] else 0,
            "outcomes": dict(item["outcomes"]),
        }
        for play_id, item in sorted(grouped.items())
    ]


def build_time_entries(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(int)
    for row in rows:
        minute = row["entryTime"] / 60000
        if row["period"] == 1 and minute < 45:
            minute += 45
        bucket = min(90, int(minute // 5) * 5)
        grouped[(row["matchId"], row["playId"], bucket)] += 1

    return [
        {"matchId": match_id, "playId": play_id, "minute": minute, "entries": entries}
        for (match_id, play_id, minute), entries in sorted(grouped.items())
    ]


def build_player_influence() -> list[dict]:
    totals: dict[tuple[int, str], dict] = {}
    windows_by_match = defaultdict(list)
    for row in build_sequence_analytics():
        windows_by_match[row["matchId"]].append(row)

    def get_player(match_id: int, player_id: str, name: str) -> dict:
        key = (match_id, player_id)
        if key not in totals:
            totals[key] = {
                "matchId": match_id,
                "id": player_id,
                "name": compact_display_name(name),
                "supportsGenerated": 0,
                "passesCompleted": 0,
                "passesAttempted": 0,
                "goals": 0,
                "possessions": 0,
                "supportTypes": defaultdict(int),
            }
        return totals[key]

    for path in sorted((PROJECT_ROOT / "data" / "estadisticas_apoyos").glob("*_estadisticas_apoyos_por_jugador_y_tipo.csv")):
        match_id = to_int(path.name.split("_")[0])
        for row in read_csv(path):
            player_id = normalize_player_id(row.get("player_id"), row.get("player_name") or "jugador")
            player = get_player(match_id, player_id, row.get("player_name") or "Jugador")
            support_count = to_int(row.get("eventos_apoyo"))
            support_type = row.get("tipo_apoyo") or "sin_tipo"
            player["supportsGenerated"] += support_count
            player["supportTypes"][support_type] += support_count

    possession_events = {"pass", "passReceived", "recovery", "entry", "penetration", "cross", "shot", "carry", "turnoverWon"}
    for path in sorted((PROJECT_ROOT / "data").glob("*_events.csv")):
        match_id = to_int(path.name.split("_")[0])
        windows = windows_by_match.get(match_id, [])
        if not windows:
            continue
        for row in read_csv(path):
            if row.get("team_name") != "Mi Equipo":
                continue
            event_time = to_float(row.get("event_time"))
            period = to_int(row.get("period_order"))
            if not any(item["period"] == period and item["startTime"] <= event_time <= item["endTime"] for item in windows):
                continue
            player_name = row.get("player_name") or ""
            player_id = normalize_player_id(row.get("player_id"), player_name)
            if not player_id or not player_name:
                continue

            player = get_player(match_id, player_id, player_name)
            event_type = row.get("event_type")
            outcome = normalize_token(row.get("property.outcome") or "")
            if event_type in possession_events:
                player["possessions"] += 1
            if event_type == "pass":
                player["passesAttempted"] += 1
                if outcome == "success":
                    player["passesCompleted"] += 1
            elif event_type == "shot" and outcome == "goal":
                player["goals"] += 1

    normalized = []
    for player in totals.values():
        normalized.append({**player, "supportTypes": dict(player["supportTypes"])})

    return sorted(
        normalized,
        key=lambda player: (
            player["supportsGenerated"],
            player["passesCompleted"],
            player["possessions"],
            player["goals"],
        ),
        reverse=True,
    )


def build_player_match_details(sequence_rows: list[dict]) -> dict[str, list[dict]]:
    windows_by_match = defaultdict(list)
    sequence_by_key = {}
    for row in sequence_rows:
        windows_by_match[row["matchId"]].append(row)
        sequence_by_key[(row["matchId"], row["intervalId"])] = row

    details: dict[tuple[int, str], dict] = {}
    play_links: dict[tuple[int, int, str], dict] = {}
    heat_bins = defaultdict(float)
    support_timeline = defaultdict(int)
    influential_intervals_by_player = defaultdict(set)
    pending_heat_frames = []
    minutes_by_player_match: dict[tuple[int, str], dict] = {}

    def get_detail(match_id: int, player_id: str, name: str) -> dict:
        key = (match_id, player_id)
        if key not in details:
            details[key] = {
                "matchId": match_id,
                "id": player_id,
                "name": compact_display_name(name),
                "shirtNumber": "",
                "supportsGenerated": 0,
                "passesCompleted": 0,
                "passesAttempted": 0,
                "highPressurePassesCompleted": 0,
                "goals": 0,
                "possessions": 0,
                "touchFrames": 0,
                "pressureTouchSum": 0.0,
                "pressureTouchCount": 0,
                "supportTypes": defaultdict(int),
                "outcomes": Counter(),
                "roles": Counter(),
                "plays": set(),
            }
        return details[key]

    def get_play_link(match_id: int, interval_id: int, player_id: str, name: str) -> dict:
        key = (match_id, interval_id, player_id)
        if key not in play_links:
            seq = sequence_by_key.get((match_id, interval_id), {})
            play_links[key] = {
                "matchId": match_id,
                "intervalId": interval_id,
                "playerId": player_id,
                "playerName": compact_display_name(name),
                "playId": seq.get("playId", -1),
                "entryTime": seq.get("entryTime", 0),
                "outcome": seq.get("outcome", "SIN_DATO"),
                "touches": 0,
                "supports": 0,
                "completedPasses": 0,
                "passesAttempted": 0,
                "highPressurePassesCompleted": 0,
                "avgPressure": 0.0,
                "goalInPlay": seq.get("outcome") == "GOL",
                "ballEvents": Counter(),
                "_pressureSum": 0.0,
                "_pressureCount": 0,
                "_roles": set(),
            }
        return play_links[key]

    for path in sorted(APOYOS_STATS_DIR.glob("*_estadisticas_apoyos_eventos.csv")):
        match_id = to_int(path.name.split("_")[0])
        for row in read_csv(path):
            player_id = normalize_player_id(row.get("player_id"), row.get("player_name") or "jugador")
            name = row.get("player_name") or "Jugador"
            detail = get_detail(match_id, player_id, name)
            support_type = row.get("tipo_apoyo") or "sin_tipo"
            detail["supportsGenerated"] += 1
            detail["supportTypes"][support_type] += 1
            start_time = to_float(row.get("match_time_inicio"))
            period = to_int(row.get("period"))
            minute = start_time / 60000
            if period == 1 and minute < 45:
                minute += 45
            bucket = min(90, int(minute // 5) * 5)
            support_timeline[(match_id, player_id, bucket, support_type)] += 1

            interval = next(
                (
                    item
                    for item in windows_by_match.get(match_id, [])
                    if item["period"] == period and item["startTime"] <= start_time <= item["endTime"]
                ),
                None,
            )
            if interval:
                link = get_play_link(match_id, interval["intervalId"], player_id, name)
                link["supports"] += 1
                link["_roles"].add("apoyo")
                detail["roles"]["apoyo"] += 1
                detail["plays"].add(interval["intervalId"])
                influential_intervals_by_player[(match_id, player_id)].add(interval["intervalId"])

    pressure_by_event_key = {}
    for path in sorted(PRESION_DIR.glob("*_jugadas_area_tracking_variables_con_presion_poseedor.csv")):
        match_id = to_int(path.name.split("_")[0])
        seen_frame_player = set()
        for frame in read_csv(path):
            if frame.get("team_name") != "Mi Equipo":
                continue
            interval_id = to_int(frame.get("intervalo_area_id"))
            seq = sequence_by_key.get((match_id, interval_id))
            if not seq:
                continue
            player_id = normalize_player_id(frame.get("player_id"), frame.get("player_name") or "jugador")
            name = frame.get("player_name") or "Jugador"
            detail = get_detail(match_id, player_id, name)
            frame_key = (match_id, interval_id, frame.get("frame"), player_id)
            if frame_key in seen_frame_player:
                continue
            seen_frame_player.add(frame_key)
            pending_heat_frames.append((match_id, interval_id, player_id, to_float(frame.get("x")), to_float(frame.get("y"))))

            is_touch = to_int(frame.get("poseedor")) == 1 or to_float(frame.get("dist_ball_m"), 99) <= 1.6
            is_support = (frame.get("tipo_apoyo") or "").strip().lower() not in {"", "no", "nan"}
            if not is_touch and not is_support:
                continue

            link = get_play_link(match_id, interval_id, player_id, name)
            detail["plays"].add(interval_id)
            detail["outcomes"][seq["outcome"]] += 1

            pressure = to_float(frame.get("indice_presion_poseedor"))
            if is_touch:
                detail["touchFrames"] += 1
                detail["roles"]["poseedor"] += 1
                link["touches"] += 1
                link["_roles"].add("poseedor")
                influential_intervals_by_player[(match_id, player_id)].add(interval_id)
                if pressure > 0:
                    detail["pressureTouchSum"] += pressure
                    detail["pressureTouchCount"] += 1
                    link["_pressureSum"] += pressure
                    link["_pressureCount"] += 1
                event_key = (match_id, to_int(frame.get("period")), player_id, round(to_float(frame.get("match_time")), -2))
                pressure_by_event_key[event_key] = max(pressure_by_event_key.get(event_key, 0), pressure)

            if is_support:
                link["_roles"].add("apoyo")
                influential_intervals_by_player[(match_id, player_id)].add(interval_id)

    possession_events = {"pass", "passReceived", "recovery", "entry", "penetration", "cross", "shot", "carry", "turnoverWon"}
    for path in sorted((PROJECT_ROOT / "data").glob("*_events.csv")):
        match_id = to_int(path.name.split("_")[0])
        windows = windows_by_match.get(match_id, [])
        if not windows:
            continue
        for row in read_csv(path):
            if row.get("team_name") != "Mi Equipo":
                continue
            event_time = to_float(row.get("event_time"))
            period = to_int(row.get("period_order"))
            interval = next(
                (item for item in windows if item["period"] == period and item["startTime"] <= event_time <= item["endTime"]),
                None,
            )
            if not interval:
                continue
            player_name = row.get("player_name") or ""
            player_id = normalize_player_id(row.get("player_id"), player_name)
            if not player_id or not player_name:
                continue

            detail = get_detail(match_id, player_id, player_name)
            detail["shirtNumber"] = row.get("player_shirt_number") or detail["shirtNumber"]
            detail["plays"].add(interval["intervalId"])
            link = get_play_link(match_id, interval["intervalId"], player_id, player_name)
            event_type = row.get("event_type")
            outcome = normalize_token(row.get("property.outcome") or "")
            if event_type in possession_events:
                detail["possessions"] += 1
                link["_roles"].add("balon")
                link["ballEvents"][event_type] += 1
                influential_intervals_by_player[(match_id, player_id)].add(interval["intervalId"])
            if event_type == "pass":
                detail["passesAttempted"] += 1
                link["passesAttempted"] += 1
                pressure = pressure_by_event_key.get((match_id, period, player_id, round(event_time, -2)), 0)
                if outcome == "success":
                    detail["passesCompleted"] += 1
                    link["completedPasses"] += 1
                    if pressure >= 0.62:
                        detail["highPressurePassesCompleted"] += 1
                        link["highPressurePassesCompleted"] += 1
            elif event_type == "shot" and outcome == "goal":
                detail["goals"] += 1
                link["goalInPlay"] = True

    for path in sorted((PROJECT_ROOT / "data").glob("*_lineups.csv")):
        match_id = to_int(path.name.split("_")[0])
        for row in read_csv(path):
            if row.get("team_full_name") != "Mi Equipo":
                continue
            player_id = normalize_player_id(row.get("player_id"), row.get("player_full_name") or "jugador")
            playing_time = to_float(row.get("playing_time"))
            if playing_time <= 0:
                continue
            minutes = max(1, round(playing_time / 60000))
            start = 0 if row.get("is_starting") == "True" else max(0, 90 - minutes)
            end = start + minutes
            minutes_by_player_match[(match_id, player_id)] = {
                "minutesPlayed": minutes,
                "minuteRange": f"{start}-{end}",
            }

    for match_id, interval_id, player_id, x, y in pending_heat_frames:
        if interval_id not in influential_intervals_by_player.get((match_id, player_id), set()):
            continue
        if x > 0 and y > 0:
            bin_x = min(HEATMAP_COLS - 1, max(0, int(x * HEATMAP_COLS)))
            bin_y = min(HEATMAP_ROWS - 1, max(0, int(y * HEATMAP_ROWS)))
            heat_bins[(match_id, player_id, bin_x, bin_y)] += 1

    player_details = []
    for detail in details.values():
        plays_involved = len(detail["plays"])
        pass_pct = round(detail["passesCompleted"] / detail["passesAttempted"] * 100, 1) if detail["passesAttempted"] else 0
        avg_pressure = (
            round(detail["pressureTouchSum"] / detail["pressureTouchCount"], 2) if detail["pressureTouchCount"] else 0
        )
        player_details.append(
            {
                "matchId": detail["matchId"],
                "id": detail["id"],
                "name": detail["name"],
                "shirtNumber": detail["shirtNumber"],
                "supportsGenerated": detail["supportsGenerated"],
                "supportsPerPlay": round(detail["supportsGenerated"] / plays_involved, 1) if plays_involved else 0,
                "passesCompleted": detail["passesCompleted"],
                "passesAttempted": detail["passesAttempted"],
                "passPct": pass_pct,
                "highPressurePassesCompleted": detail["highPressurePassesCompleted"],
                "goals": detail["goals"],
                "possessions": detail["possessions"],
                "touchFrames": detail["touchFrames"],
                "playsInvolved": plays_involved,
                **minutes_by_player_match.get((detail["matchId"], detail["id"]), {"minutesPlayed": 0, "minuteRange": "s/d"}),
                "avgPressure": avg_pressure,
                "supportTypes": dict(detail["supportTypes"]),
                "outcomes": dict(detail["outcomes"]),
                "roles": dict(detail["roles"]),
            }
        )

    normalized_links = []
    for link in play_links.values():
        if not link["touches"] and not link["supports"] and not link["passesAttempted"]:
            continue
        pressure_count = link.pop("_pressureCount")
        pressure_sum = link.pop("_pressureSum")
        roles = sorted(link.pop("_roles"))
        link["roles"] = roles
        link["avgPressure"] = round(pressure_sum / pressure_count, 2) if pressure_count else 0
        link["ballEvents"] = dict(link["ballEvents"])
        normalized_links.append(link)

    return {
        "playerMatchDetails": sorted(player_details, key=lambda row: (row["matchId"], row["name"])),
        "playerPlayLinks": sorted(normalized_links, key=lambda row: (row["matchId"], row["entryTime"], row["intervalId"])),
        "playerHeatmap": [
            {"matchId": match_id, "playerId": player_id, "x": bin_x, "y": bin_y, "value": round(value, 2)}
            for (match_id, player_id, bin_x, bin_y), value in sorted(heat_bins.items())
        ],
        "playerSupportTimeline": [
            {"matchId": match_id, "playerId": player_id, "minute": minute, "type": support_type, "value": value}
            for (match_id, player_id, minute, support_type), value in sorted(support_timeline.items())
        ],
    }


def parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value)


def format_match_date(fecha: str, resultado: str) -> str:
    date = parse_datetime(fecha)
    result = resultado.replace(" ", "")
    return f"{date.day:02d} {MONTH_LABELS[date.month - 1]} {date.year} · {result}"


def main() -> None:
    cluster_rows = read_csv(CLUSTERS_PARTIDO_CSV)
    cluster_name_rows = read_csv(NOMBRES_CLUSTERS_CSV)
    partidos = json.loads(PARTIDOS_JSON.read_text(encoding="utf-8"))

    cluster_counts = Counter(int(row["cluster_kmeans"]) for row in cluster_rows)
    total_sequences = sum(cluster_counts.values())

    play_types = []
    for row in cluster_name_rows:
        cluster_id = int(row["cluster"])
        count = cluster_counts.get(cluster_id, int(float(row.get("num_secuencias") or 0)))
        play_types.append(
            {
                "id": cluster_id,
                "slug": CLUSTER_SLUGS.get(cluster_id, slugify(row["nombre_provisional"])),
                "label": row["nombre_provisional"],
                "shortLabel": SHORT_LABELS.get(cluster_id, row["nombre_provisional"]),
                "value": (count / total_sequences * 100) if total_sequences else float(row.get("pct_secuencias") or 0),
                "count": count,
                "detail": row["descripcion_futbolistica"],
                "color": CLUSTER_COLORS[cluster_id] if cluster_id < len(CLUSTER_COLORS) else "#ffffff",
            }
        )

    cluster_ids = [play_type["id"] for play_type in play_types]
    values_by_match = defaultdict(lambda: {cluster_id: 0 for cluster_id in cluster_ids})
    for row in cluster_rows:
        match_id = int(row["match_id"])
        cluster_id = int(row["cluster_kmeans"])
        values_by_match[match_id][cluster_id] += 1

    match_cards = []
    for match in partidos:
        match_id = int(match["match_id"])
        rival = get_opponent(match)
        values = [values_by_match[match_id].get(cluster_id, 0) for cluster_id in cluster_ids]
        timestamp = parse_datetime(match["fecha"]).timestamp()
        match_cards.append(
            {
                "id": match_id,
                "rival": rival,
                "date": format_match_date(match["fecha"], match["resultado"]),
                "initials": get_initials(rival),
                "fieldLength": to_float(match.get("dimensiones_campo", {}).get("largo_m"), FIELD_LENGTH_M),
                "fieldWidth": to_float(match.get("dimensiones_campo", {}).get("ancho_m"), FIELD_WIDTH_M),
                "values": values,
                "total": sum(values),
                "timestamp": timestamp,
            }
        )

    match_cards.sort(key=lambda match: match["timestamp"])
    for match in match_cards:
        del match["timestamp"]

    sequence_analytics = build_sequence_analytics()
    play_sequences = build_play_sequences(sequence_analytics)
    reconcile_sequence_support_counts(sequence_analytics, play_sequences)
    player_detail_payload = build_player_match_details(sequence_analytics)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(
            {
                "playTypes": play_types,
                "matchCards": match_cards,
                "players": build_players(),
                "sequenceAnalytics": sequence_analytics,
                "playSequences": play_sequences,
                "ballHeatmap": build_ball_heatmap(sequence_analytics),
                "outcomeMatrix": build_outcome_matrix(sequence_analytics),
                "timeEntries": build_time_entries(sequence_analytics),
                "playerInfluence": build_player_influence(),
                **player_detail_payload,
                "totalSequences": total_sequences,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
