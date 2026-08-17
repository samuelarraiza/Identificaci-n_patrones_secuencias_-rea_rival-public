from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data")
DEFAULT_INPUT_DIR = DATA_DIR / "apoyos_jugadas"
DEFAULT_OUTPUT_DIR = DATA_DIR / "presion_poseedor"
PARTIDOS_TRACKING_PATH = DATA_DIR / "partidos_tracking.json"

DEFAULT_FIELD_LENGTH_M = 102.0
DEFAULT_FIELD_WIDTH_M = 65.0
DEFAULT_DELTA_T_S = 0.25
DISTANCIA_TEST_SALIDA_M = 4.0
TOLERANCIA_LINEA_CAMPO_M = 0.5
PRESION_RAW_MAX_REALISTA = 0.45
EXPONENTE_CALIBRACION_PRESION = 0.75

VARIABLES_PRESION_POSEEDOR = [
    "distancia_rival_mas_cercano_poseedor",
    "velocidad_aproximacion_rival_mas_cercano",
    "num_rivales_1_5m",
    "num_rivales_3m",
    "num_rivales_5m",
    "presion_acumulada_distancia",
    "vel_aprox_media_rivales_cercanos",
    "vel_aprox_max_rivales_cercanos",
    "tipo_direccion_presion",
    "score_direccion_presion",
    "num_direcciones_bloqueadas",
    "score_movimiento_bloqueado",
    "direccion_actual_poseedor_bloqueada",
    "num_apoyos_seguridad",
    "num_apoyos_laterales",
    "num_apoyos_progresivos",
    "num_apoyos_profundos",
    "score_sin_apoyos",
    "indice_presion_poseedor_sin_calibrar",
    "indice_presion_poseedor",
    "categoria_presion_poseedor",
]

TIPO_APOYO_SEGURIDAD = "seguridad"
TIPO_APOYO_LATERAL = "continuidad"
TIPO_APOYO_PROGRESIVO = "progresion"
TIPO_APOYO_PROFUNDO = "superacion"

DIRECCIONES_MOVIMIENTO = [
    ("frente", 0.0, 1.00),
    ("frente_derecha", -45.0, 0.80),
    ("derecha", -90.0, 0.55),
    ("atras_derecha", -135.0, 0.30),
    ("atras", 180.0, 0.20),
    ("atras_izquierda", 135.0, 0.30),
    ("izquierda", 90.0, 0.55),
    ("frente_izquierda", 45.0, 0.80),
]


def cargar_dimensiones_campo(path: Path = PARTIDOS_TRACKING_PATH) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as f:
        partidos = json.load(f)

    dimensiones = {}
    for partido in partidos:
        match_id = str(partido.get("match_id"))
        raw = partido.get("dimensiones_campo") or {}
        largo = raw.get("largo_m")
        ancho = raw.get("ancho_m")
        if largo is not None or ancho is not None:
            dimensiones[match_id] = {
                "largo_m": float(largo) if largo is not None else DEFAULT_FIELD_LENGTH_M,
                "ancho_m": float(ancho) if ancho is not None else DEFAULT_FIELD_WIDTH_M,
            }
    return dimensiones


def validar_columnas(df: pd.DataFrame, columnas: list[str], contexto: str) -> None:
    faltan = [col for col in columnas if col not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas para {contexto}: {faltan}")


def _clip01(valor: float) -> float:
    if pd.isna(valor):
        return np.nan
    return float(np.clip(valor, 0.0, 1.0))


def _calibrar_indice_presion(indice_raw: float) -> float:
    """
    Expande el indice compuesto al rango util observado en video.

    En las jugadas revisadas, valores raw alrededor de 0.40-0.50 ya representan
    presiones muy altas. La calibracion mantiene 0 como 0 y satura cerca de 1
    cuando el indice raw alcanza ese rango visualmente extremo.
    """
    if pd.isna(indice_raw):
        return np.nan
    indice_norm = _clip01(indice_raw / PRESION_RAW_MAX_REALISTA)
    return _clip01(indice_norm ** EXPONENTE_CALIBRACION_PRESION)


def _norm_vec(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    norma = float(np.linalg.norm(vec))
    if norma > 1e-9:
        return vec / norma
    if fallback is None:
        return np.array([1.0, 0.0], dtype=float)
    return _norm_vec(fallback)


def _angle_diff_rad(a: float, b: float) -> float:
    return float((a - b + np.pi) % (2 * np.pi) - np.pi)


def _rotar(vec: np.ndarray, grados: float) -> np.ndarray:
    rad = np.deg2rad(grados)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c], dtype=float)


def _field_dims(match_id, dimensiones_campo: dict[str, dict[str, float]] | None) -> tuple[float, float]:
    dims = (dimensiones_campo or {}).get(str(match_id), {})
    return (
        float(dims.get("largo_m", DEFAULT_FIELD_LENGTH_M)),
        float(dims.get("ancho_m", DEFAULT_FIELD_WIDTH_M)),
    )


def _asegurar_coordenadas_metros(
    df: pd.DataFrame,
    dimensiones_campo: dict[str, dict[str, float]] | None,
) -> pd.DataFrame:
    df = df.copy()
    if {"x_m", "y_m"}.issubset(df.columns):
        df["x_m"] = pd.to_numeric(df["x_m"], errors="coerce")
        df["y_m"] = pd.to_numeric(df["y_m"], errors="coerce")
        return df

    validar_columnas(df, ["x", "y"], "crear x_m/y_m desde coordenadas normalizadas")
    if "match_id" not in df.columns:
        raise ValueError("Falta match_id para crear x_m/y_m con dimensiones de campo.")

    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["x_m"] = np.nan
    df["y_m"] = np.nan

    for match_id, idx in df.groupby("match_id", dropna=False).groups.items():
        largo, ancho = _field_dims(match_id, dimensiones_campo)
        df.loc[idx, "x_m"] = df.loc[idx, "x"] * largo
        df.loc[idx, "y_m"] = df.loc[idx, "y"] * ancho
    return df


def _preparar_tracking(
    df: pd.DataFrame,
    dimensiones_campo: dict[str, dict[str, float]] | None,
) -> pd.DataFrame:
    validar_columnas(df, ["poseedor", "team_id", "player_id", "tipo_apoyo"], "calcular presion del poseedor")
    if not any(col in df.columns for col in ["frame", "match_time"]):
        raise ValueError("Debe existir al menos una columna temporal: frame o match_time.")

    df = _asegurar_coordenadas_metros(df, dimensiones_campo)
    df["__orden_original"] = np.arange(len(df))
    numeric_cols = [
        "match_id",
        "period",
        "frame",
        "match_time",
        "team_id",
        "player_id",
        "poseedor",
        "velocidad_m_s",
        "velocidad_kmh",
        "direccion_rad",
        "x_prev",
        "y_prev",
        "t_prev",
        "dt",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "velocidad_m_s" not in df.columns and "velocidad_kmh" in df.columns:
        df["velocidad_m_s"] = df["velocidad_kmh"] / 3.6
    if "velocidad_m_s" not in df.columns:
        df["velocidad_m_s"] = np.nan

    sort_cols = [col for col in ["match_id", "period", "player_id", "match_time", "frame"] if col in df.columns]
    df = df.sort_values(sort_cols).copy()
    group_player_cols = [col for col in ["match_id", "period", "player_id"] if col in df.columns]

    if "x_prev" in df.columns:
        df["__x_prev"] = df["x_prev"]
    else:
        df["__x_prev"] = df.groupby(group_player_cols, dropna=False)["x_m"].shift(1)

    if "y_prev" in df.columns:
        df["__y_prev"] = df["y_prev"]
    else:
        df["__y_prev"] = df.groupby(group_player_cols, dropna=False)["y_m"].shift(1)

    if "dt" in df.columns:
        dt = df["dt"]
        # En los notebooks suele estar en segundos; si viniera en ms, lo pasamos a segundos.
        df["__dt_prev"] = np.where(dt.abs().gt(20), dt / 1000.0, dt)
    elif "t_prev" in df.columns and "match_time" in df.columns:
        df["__dt_prev"] = (df["match_time"] - df["t_prev"]) / 1000.0
    elif "match_time" in df.columns:
        df["__t_prev"] = df.groupby(group_player_cols, dropna=False)["match_time"].shift(1)
        df["__dt_prev"] = (df["match_time"] - df["__t_prev"]) / 1000.0
    elif "frame" in df.columns:
        df["__frame_prev"] = df.groupby(group_player_cols, dropna=False)["frame"].shift(1)
        df["__dt_prev"] = (df["frame"] - df["__frame_prev"]) * DEFAULT_DELTA_T_S
    else:
        df["__dt_prev"] = np.nan

    return df


def _columnas_clave_frame(df: pd.DataFrame) -> list[str]:
    cols = [col for col in ["match_id", "period", "frame", "match_time"] if col in df.columns]
    if not cols:
        raise ValueError("No hay columnas disponibles para identificar frame.")
    return cols


def _calcular_delta_t_poseedor(poseedor: pd.Series) -> float:
    dt = poseedor.get("__dt_prev", np.nan)
    if pd.notna(dt) and float(dt) > 0:
        return float(dt)
    return DEFAULT_DELTA_T_S


def _vector_referencia_poseedor(poseedor: pd.Series) -> tuple[np.ndarray, float]:
    pos = np.array([poseedor["x_m"], poseedor["y_m"]], dtype=float)
    prev = np.array([poseedor.get("__x_prev", np.nan), poseedor.get("__y_prev", np.nan)], dtype=float)
    dt = _calcular_delta_t_poseedor(poseedor)
    desplazamiento = pos - prev if np.all(np.isfinite(prev)) else np.array([0.0, 0.0], dtype=float)
    velocidad_disp = float(np.linalg.norm(desplazamiento) / dt) if dt > 0 else 0.0
    velocidad_col = poseedor.get("velocidad_m_s", np.nan)
    velocidad = float(velocidad_col) if pd.notna(velocidad_col) else velocidad_disp

    if velocidad_disp >= 0.4 and np.linalg.norm(desplazamiento) > 1e-9:
        return _norm_vec(desplazamiento), velocidad

    direccion_rad = poseedor.get("direccion_rad", np.nan)
    if pd.notna(direccion_rad) and velocidad >= 1.0:
        return _norm_vec(np.array([np.cos(direccion_rad), np.sin(direccion_rad)], dtype=float)), velocidad

    return np.array([1.0, 0.0], dtype=float), max(velocidad, velocidad_disp)


def _clasificar_direccion_presion(vec_ref: np.ndarray, vec_rival: np.ndarray) -> tuple[str, float]:
    vec_rival = _norm_vec(vec_rival)
    coseno = float(np.clip(np.dot(vec_ref, vec_rival), -1.0, 1.0))
    angulo_abs = float(np.degrees(np.arccos(coseno)))
    if angulo_abs <= 45.0:
        return "frontal", 1.00
    if angulo_abs <= 135.0:
        return "lateral", 0.60
    return "posterior", 0.35


def _velocidad_aproximacion(poseedor: pd.Series, rival: pd.Series, distancia_actual: float) -> float:
    prev_poseedor = np.array([poseedor.get("__x_prev", np.nan), poseedor.get("__y_prev", np.nan)], dtype=float)
    prev_rival = np.array([rival.get("__x_prev", np.nan), rival.get("__y_prev", np.nan)], dtype=float)
    if not np.all(np.isfinite(prev_poseedor)) or not np.all(np.isfinite(prev_rival)):
        return 0.0

    dt = _calcular_delta_t_poseedor(poseedor)
    if dt <= 0:
        return 0.0

    distancia_prev = float(np.linalg.norm(prev_rival - prev_poseedor))
    if not np.isfinite(distancia_prev):
        return 0.0
    return max(0.0, (distancia_prev - distancia_actual) / dt)


def _calcular_apoyos(companeros: pd.DataFrame) -> tuple[int, int, int, int, float]:
    if companeros.empty:
        return 0, 0, 0, 0, 1.0

    tipos = companeros["tipo_apoyo"].fillna("no").astype(str).str.strip().str.lower()

    n_seg = int(tipos.eq(TIPO_APOYO_SEGURIDAD).sum())
    n_lat = int(tipos.eq(TIPO_APOYO_LATERAL).sum())
    n_prog = int(tipos.eq(TIPO_APOYO_PROGRESIVO).sum())
    n_prof = int(tipos.eq(TIPO_APOYO_PROFUNDO).sum())

    score_apoyos = (
        0.5 * n_seg
        + 0.6 * n_lat
        + 0.8 * n_prog
        + 1.0 * n_prof
    )

    p_sin_apoyos = 1.0 - min(1.0, score_apoyos / 4.0)
    return n_seg, n_lat, n_prog, n_prof, p_sin_apoyos


def _dentro_del_campo(x: float, y: float, field_length: float, field_width: float) -> bool:
    return (
        -TOLERANCIA_LINEA_CAMPO_M <= x <= field_length + TOLERANCIA_LINEA_CAMPO_M
        and -TOLERANCIA_LINEA_CAMPO_M <= y <= field_width + TOLERANCIA_LINEA_CAMPO_M
    )


def _calcular_movimiento(
    poseedor: pd.Series,
    rivales: pd.DataFrame,
    vec_ref: np.ndarray,
    velocidad_poseedor: float,
    field_length: float,
    field_width: float,
) -> tuple[int, float, bool]:
    pos = np.array([poseedor["x_m"], poseedor["y_m"]], dtype=float)
    ang_ref = float(np.arctan2(vec_ref[1], vec_ref[0]))
    factor_velocidad = float(np.clip(velocidad_poseedor / 4.0, 0.0, 1.0))
    bloqueadas = []
    pesos = []

    for nombre, grados, peso_base in DIRECCIONES_MOVIMIENTO:
        vec_dir = _norm_vec(_rotar(vec_ref, grados))
        alineacion = float(np.dot(vec_ref, vec_dir))
        penalizacion_oposicion = max(0.0, -alineacion)
        peso_ajustado = peso_base * (1.0 - factor_velocidad * penalizacion_oposicion)
        pesos.append(peso_ajustado)

        ang_dir = float(np.arctan2(vec_dir[1], vec_dir[0]))
        punto_salida = pos + vec_dir * DISTANCIA_TEST_SALIDA_M
        bloqueada = not _dentro_del_campo(punto_salida[0], punto_salida[1], field_length, field_width)
        for _, rival in rivales.iterrows():
            rel = np.array([rival["x_m"] - pos[0], rival["y_m"] - pos[1]], dtype=float)
            dist = float(np.linalg.norm(rel))
            if dist <= 0 or dist > 5.0:
                continue
            ang_rival = float(np.arctan2(rel[1], rel[0]))
            if abs(_angle_diff_rad(ang_rival, ang_dir)) <= np.deg2rad(22.5):
                bloqueada = True
                break
        bloqueadas.append(bloqueada)

    suma_pesos = float(np.sum(pesos))
    p_movimiento = float(np.dot(pesos, bloqueadas) / suma_pesos) if suma_pesos > 0 else 0.0

    direccion_actual_bloqueada = False
    for _, rival in rivales.iterrows():
        rel = np.array([rival["x_m"] - pos[0], rival["y_m"] - pos[1]], dtype=float)
        dist = float(np.linalg.norm(rel))
        if dist <= 0 or dist > 5.0:
            continue
        ang_rival = float(np.arctan2(rel[1], rel[0]))
        if abs(_angle_diff_rad(ang_rival, ang_ref)) <= np.deg2rad(22.5):
            direccion_actual_bloqueada = True
            break

    punto_direccion_actual = pos + vec_ref * DISTANCIA_TEST_SALIDA_M
    if not _dentro_del_campo(punto_direccion_actual[0], punto_direccion_actual[1], field_length, field_width):
        direccion_actual_bloqueada = True

    p_movimiento_final = 0.75 * p_movimiento + 0.25 * float(direccion_actual_bloqueada)
    return int(np.sum(bloqueadas)), _clip01(p_movimiento_final), bool(direccion_actual_bloqueada)


def _elegir_poseedor_frame(poseedores: pd.DataFrame) -> pd.Series:
    if len(poseedores) == 1:
        return poseedores.iloc[0]

    cols_distancia_balon = [col for col in ["dist_ball_m", "dist_ball"] if col in poseedores.columns]
    if cols_distancia_balon:
        col = cols_distancia_balon[0]
        valores = pd.to_numeric(poseedores[col], errors="coerce")
        if valores.notna().any():
            return poseedores.loc[valores.idxmin()]

    warnings.warn(
        "Hay mas de un poseedor en un frame y no se puede desempatar por distancia al balon; "
        "se usara la primera fila encontrada.",
        RuntimeWarning,
        stacklevel=2,
    )
    return poseedores.iloc[0]


def _resultado_sin_rivales_validos(
    base: dict,
    poseedor: pd.Series,
    rivales: pd.DataFrame,
    companeros: pd.DataFrame,
    vec_ref: np.ndarray,
    velocidad_poseedor: float,
    field_length: float,
    field_width: float,
    tipo_direccion: str,
) -> dict:
    n_seg, n_lat, n_prog, n_prof, p_sin_apoyos = _calcular_apoyos(companeros)
    num_dirs_bloq, p_movimiento_final, direccion_actual_bloqueada = _calcular_movimiento(
        poseedor, rivales, vec_ref, velocidad_poseedor, field_length, field_width
    )
    base.update(
        {
            "distancia_rival_mas_cercano_poseedor": np.nan,
            "velocidad_aproximacion_rival_mas_cercano": 0.0,
            "num_rivales_1_5m": 0,
            "num_rivales_3m": 0,
            "num_rivales_5m": 0,
            "presion_acumulada_distancia": 0.0,
            "vel_aprox_media_rivales_cercanos": 0.0,
            "vel_aprox_max_rivales_cercanos": 0.0,
            "tipo_direccion_presion": tipo_direccion,
            "score_direccion_presion": 0.0,
            "num_direcciones_bloqueadas": num_dirs_bloq,
            "score_movimiento_bloqueado": p_movimiento_final,
            "direccion_actual_poseedor_bloqueada": direccion_actual_bloqueada,
            "num_apoyos_seguridad": n_seg,
            "num_apoyos_laterales": n_lat,
            "num_apoyos_progresivos": n_prog,
            "num_apoyos_profundos": n_prof,
            "score_sin_apoyos": p_sin_apoyos,
            "indice_presion_poseedor_sin_calibrar": 0.0,
            "indice_presion_poseedor": 0.0,
            "categoria_presion_poseedor": _categoria_presion(0.0),
        }
    )
    return base


def _calcular_presion_frame(
    frame_df: pd.DataFrame,
    dimensiones_campo: dict[str, dict[str, float]] | None,
    mi_team_id: int | float | str | None,
) -> dict:
    poseedores = frame_df[frame_df["poseedor"].eq(1)]
    if poseedores.empty:
        return {}

    poseedor = _elegir_poseedor_frame(poseedores)
    if pd.isna(poseedor.get("team_id")) or pd.isna(poseedor.get("x_m")) or pd.isna(poseedor.get("y_m")):
        return {}
    if mi_team_id is not None:
        poseedor_team = pd.to_numeric(pd.Series([poseedor.get("team_id")]), errors="coerce").iloc[0]
        mi_team = pd.to_numeric(pd.Series([mi_team_id]), errors="coerce").iloc[0]
        if pd.notna(poseedor_team) and pd.notna(mi_team):
            if float(poseedor_team) != float(mi_team):
                return {}
        elif str(poseedor.get("team_id")) != str(mi_team_id):
            return {}

    pos = np.array([poseedor["x_m"], poseedor["y_m"]], dtype=float)
    vec_ref, velocidad_poseedor = _vector_referencia_poseedor(poseedor)
    field_length, field_width = _field_dims(poseedor.get("match_id"), dimensiones_campo)

    rivales = frame_df[frame_df["team_id"].ne(poseedor["team_id"])].copy()
    companeros = frame_df[
        frame_df["team_id"].eq(poseedor["team_id"]) & frame_df["player_id"].ne(poseedor["player_id"])
    ].copy()

    base = {col: np.nan for col in VARIABLES_PRESION_POSEEDOR}
    base["direccion_actual_poseedor_bloqueada"] = False

    if rivales.empty:
        return _resultado_sin_rivales_validos(
            base,
            poseedor,
            rivales,
            companeros,
            vec_ref,
            velocidad_poseedor,
            field_length,
            field_width,
            tipo_direccion="sin_rivales",
        )

    coords_rivales = rivales[["x_m", "y_m"]].to_numpy(float)
    validos = np.isfinite(coords_rivales).all(axis=1)
    rivales = rivales.loc[validos].copy()
    coords_rivales = coords_rivales[validos]
    if rivales.empty:
        return _resultado_sin_rivales_validos(
            base,
            poseedor,
            rivales,
            companeros,
            vec_ref,
            velocidad_poseedor,
            field_length,
            field_width,
            tipo_direccion="sin_rivales_validos",
        )

    distancias = np.linalg.norm(coords_rivales - pos, axis=1)
    rivales["__dist_poseedor"] = distancias
    idx_min = int(np.argmin(distancias))
    rival_mas_cercano = rivales.iloc[idx_min]
    dist_min = float(distancias[idx_min])

    num_1_5 = int(np.sum(distancias < 1.5))
    num_3 = int(np.sum(distancias < 3.0))
    num_5 = int(np.sum(distancias < 5.0))
    presion_acum = float(np.exp(-0.6 * distancias[distancias < 8.0]).sum())
    p_acum_norm = min(1.0, presion_acum / 3.0)
    p_radios = 0.5 * min(1.0, num_1_5) + 0.3 * min(1.0, num_3 / 2.0) + 0.2 * min(1.0, num_5 / 3.0)
    p_proximidad = _clip01(0.7 * p_acum_norm + 0.3 * p_radios)

    vel_aprox = np.array(
        [_velocidad_aproximacion(poseedor, rival, float(rival["__dist_poseedor"])) for _, rival in rivales.iterrows()],
        dtype=float,
    )
    vel_aprox_cercano = float(vel_aprox[idx_min]) if len(vel_aprox) else 0.0
    vel_aprox_rivales_cercanos = vel_aprox[distancias < 5.0]
    vel_aprox_media = float(vel_aprox_rivales_cercanos.mean()) if len(vel_aprox_rivales_cercanos) else 0.0
    vel_aprox_max = float(vel_aprox_rivales_cercanos.max()) if len(vel_aprox_rivales_cercanos) else 0.0
    p_aproximacion = _clip01(
        0.5 * min(1.0, vel_aprox_cercano / 4.0)
        + 0.25 * min(1.0, vel_aprox_media / 3.0)
        + 0.25 * min(1.0, vel_aprox_max / 5.0)
    )

    vec_rival_cercano = np.array([rival_mas_cercano["x_m"], rival_mas_cercano["y_m"]], dtype=float) - pos
    tipo_direccion, score_base_dir = _clasificar_direccion_presion(vec_ref, vec_rival_cercano)
    p_direccion = _clip01(score_base_dir * np.exp(-0.5 * dist_min))

    num_dirs_bloq, p_movimiento_final, direccion_actual_bloqueada = _calcular_movimiento(
        poseedor, rivales, vec_ref, velocidad_poseedor, field_length, field_width
    )
    n_seg, n_lat, n_prog, n_prof, p_sin_apoyos = _calcular_apoyos(companeros)

    indice_raw = _clip01(
        0.30 * p_proximidad
        + 0.20 * p_aproximacion
        + 0.15 * p_direccion
        + 0.25 * p_movimiento_final
        + 0.10 * p_sin_apoyos
    )
    indice = _calibrar_indice_presion(indice_raw)

    base.update(
        {
            "distancia_rival_mas_cercano_poseedor": dist_min,
            "velocidad_aproximacion_rival_mas_cercano": vel_aprox_cercano,
            "num_rivales_1_5m": num_1_5,
            "num_rivales_3m": num_3,
            "num_rivales_5m": num_5,
            "presion_acumulada_distancia": presion_acum,
            "vel_aprox_media_rivales_cercanos": vel_aprox_media,
            "vel_aprox_max_rivales_cercanos": vel_aprox_max,
            "tipo_direccion_presion": tipo_direccion,
            "score_direccion_presion": p_direccion,
            "num_direcciones_bloqueadas": num_dirs_bloq,
            "score_movimiento_bloqueado": p_movimiento_final,
            "direccion_actual_poseedor_bloqueada": direccion_actual_bloqueada,
            "num_apoyos_seguridad": n_seg,
            "num_apoyos_laterales": n_lat,
            "num_apoyos_progresivos": n_prog,
            "num_apoyos_profundos": n_prof,
            "score_sin_apoyos": p_sin_apoyos,
            "indice_presion_poseedor_sin_calibrar": indice_raw,
            "indice_presion_poseedor": indice,
            "categoria_presion_poseedor": _categoria_presion(indice),
        }
    )
    return base


def _categoria_presion(indice: float) -> str | float:
    if pd.isna(indice):
        return np.nan
    if indice < 0.25:
        return "baja"
    if indice < 0.50:
        return "media"
    if indice < 0.75:
        return "alta"
    return "muy_alta"


def calcular_presion_poseedor(
    df_tracking: pd.DataFrame,
    dimensiones_campo: dict[str, dict[str, float]] | None = None,
    mi_team_id: int | float | str | None = 12987,
) -> pd.DataFrame:
    """
    Devuelve el mismo tracking con un indice compuesto de presion sobre el poseedor.

    El calculo se hace solo cuando poseedor == 1 pertenece a mi_team_id y despues
    se propaga al resto de jugadores del mismo frame usando las columnas temporales
    disponibles. Usa mi_team_id=None para calcularlo para cualquier poseedor.
    """
    if dimensiones_campo is None:
        dimensiones_campo = cargar_dimensiones_campo()

    df = _preparar_tracking(df_tracking, dimensiones_campo)
    key_cols = _columnas_clave_frame(df)

    resultados = []
    for key, frame_df in df.groupby(key_cols, dropna=False, sort=False):
        valores = _calcular_presion_frame(frame_df, dimensiones_campo, mi_team_id=mi_team_id)
        if not valores:
            continue
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(key_cols, key))
        row.update(valores)
        resultados.append(row)

    orden_original = df["__orden_original"].copy()
    df_out = df.drop(columns=[c for c in df.columns if c.startswith("__") and c != "__orden_original"]).copy()
    for col in VARIABLES_PRESION_POSEEDOR:
        if col not in df_out.columns:
            df_out[col] = np.nan

    if not resultados:
        return (
            df_out.sort_values("__orden_original")
            .drop(columns="__orden_original")
            .reset_index(drop=True)
        )

    df_presion = pd.DataFrame(resultados)
    cols_borrar = [col for col in VARIABLES_PRESION_POSEEDOR if col in df_out.columns]
    df_out = df_out.drop(columns=cols_borrar)
    df_out = df_out.merge(df_presion, on=key_cols, how="left")
    df_out["__orden_original"] = orden_original.to_numpy()
    return (
        df_out.sort_values("__orden_original")
        .drop(columns="__orden_original")
        .reset_index(drop=True)
    )


def cargar_dataframe(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Formato no soportado: {path}")


def descubrir_archivos_entrada(input_path: Path, match_id: str | None = None) -> list[Path]:
    if input_path.is_file():
        return [input_path]

    patrones = ["*_con_apoyos.pkl", "*_con_apoyos.csv", "*.pkl", "*.csv"]
    archivos = []
    for patron in patrones:
        archivos.extend(input_path.glob(patron))
    archivos = sorted(set(archivos))
    archivos = [
        path
        for path in archivos
        if "eventos_apoyos" not in path.name and "todos_los_partidos" not in path.name
    ]
    if match_id is not None:
        archivos = [path for path in archivos if path.name.startswith(str(match_id))]
    return archivos


def guardar_dataframe(df: pd.DataFrame, path_entrada: Path, output_dir: Path, guardar_csv: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = path_entrada.stem
    if stem.endswith("_con_apoyos"):
        stem = stem[: -len("_con_apoyos")]
    path_pkl = output_dir / f"{stem}_con_presion_poseedor.pkl"
    df.to_pickle(path_pkl)
    print(f"Guardado tracking con presion del poseedor: {path_pkl.as_posix()}")
    if guardar_csv:
        df_poseedores = generar_dataframe_frames_poseedor_presion(df)
        path_poseedores = output_dir / f"{stem}_frames_poseedor_presion.csv"
        df_poseedores.to_csv(path_poseedores, index=False)
        print(f"Guardado CSV de frames con poseedor y presion: {path_poseedores.as_posix()}")


def generar_dataframe_frames_poseedor_presion(df_presion: pd.DataFrame) -> pd.DataFrame:
    """
    Resume una fila por frame con poseedor, incluyendo solo momento y presion.
    """
    validar_columnas(df_presion, ["poseedor", "indice_presion_poseedor"], "generar resumen de poseedores con presion")
    key_cols = _columnas_clave_frame(df_presion)

    poseedores = df_presion[
        df_presion["poseedor"].eq(1) & df_presion["indice_presion_poseedor"].notna()
    ].copy()
    if poseedores.empty:
        return pd.DataFrame()

    seleccionados = []
    for _, frame_poseedores in poseedores.groupby(key_cols, dropna=False, sort=False):
        if len(frame_poseedores) == 1:
            seleccionados.append(frame_poseedores.iloc[0])
            continue

        cols_distancia_balon = [col for col in ["dist_ball_m", "dist_ball"] if col in frame_poseedores.columns]
        if cols_distancia_balon:
            col = cols_distancia_balon[0]
            valores = pd.to_numeric(frame_poseedores[col], errors="coerce")
            if valores.notna().any():
                seleccionados.append(frame_poseedores.loc[valores.idxmin()])
                continue

        seleccionados.append(frame_poseedores.iloc[0])

    df_poseedores = pd.DataFrame(seleccionados).reset_index(drop=True)
    if "match_time" in df_poseedores.columns:
        df_poseedores["momento_poseedor"] = df_poseedores["match_time"]
    elif "frame" in df_poseedores.columns:
        df_poseedores["momento_poseedor"] = df_poseedores["frame"]
    else:
        df_poseedores["momento_poseedor"] = np.nan

    return (
        df_poseedores[["momento_poseedor", "indice_presion_poseedor"]]
        .sort_values("momento_poseedor")
        .reset_index(drop=True)
    )


def procesar_archivo(path: Path, output_dir: Path, guardar_csv: bool, mi_team_id: int | None) -> pd.DataFrame:
    print(f"Procesando {path.as_posix()}")
    df = cargar_dataframe(path)
    df_presion = calcular_presion_poseedor(df, mi_team_id=mi_team_id)
    guardar_dataframe(df_presion, path, output_dir, guardar_csv)
    con_poseedor = df_presion["indice_presion_poseedor"].notna().sum()
    print(f"Filas: {len(df_presion):,} | filas con presion propagada: {con_poseedor:,}")
    return df_presion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calcula un indice compuesto de presion rival sobre el poseedor en jugadas con apoyos."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR, help="Archivo .pkl/.csv o carpeta con tracking etiquetado.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Carpeta de salida.")
    parser.add_argument("--match-id", default=None, help="Procesar solo archivos cuyo nombre empieza por este match_id.")
    parser.add_argument("--mi-team-id", type=int, default=12987, help="Team ID del equipo para el que se calcula la presion.")
    parser.add_argument("--todos-los-poseedores", action="store_true", help="Calcula presion para cualquier poseedor, tambien rivales.")
    parser.add_argument("--no-csv", action="store_true", help="No guardar el CSV minimalista de frames con poseedor.")
    args = parser.parse_args()

    archivos = descubrir_archivos_entrada(args.input, match_id=args.match_id)
    if not archivos:
        raise FileNotFoundError(f"No hay archivos de entrada en {args.input.as_posix()}")

    for archivo in archivos:
        mi_team_id = None if args.todos_los_poseedores else args.mi_team_id
        procesar_archivo(archivo, args.output_dir, guardar_csv=not args.no_csv, mi_team_id=mi_team_id)


if __name__ == "__main__":
    main()
