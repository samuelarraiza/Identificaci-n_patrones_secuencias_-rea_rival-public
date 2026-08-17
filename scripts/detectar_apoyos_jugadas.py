from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

# Evita un warning muy repetido de KMeans en Windows + MKL y reduce el riesgo
# de consumo excesivo de memoria al ejecutar miles de agrupaciones pequeñas.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

warnings.filterwarnings(
    "ignore",
    message="KMeans is known to have a memory leak on Windows with MKL.*",
    category=UserWarning,
)


DATA_DIR = Path("data")
DEFAULT_INPUT_DIR = DATA_DIR / "jugadas_area"
DEFAULT_OUTPUT_DIR = DATA_DIR / "apoyos_jugadas"
PARTIDOS_TRACKING_PATH = DATA_DIR / "partidos_tracking.json"

DEFAULT_FIELD_LENGTH_M = 102.0


def imprimir_progreso(etiqueta: str, actual: int, total: int, cada: int = 250) -> None:
    if total <= 0:
        return
    if actual == 1 or actual == total or actual % cada == 0:
        pct = actual * 100 / total
        print(f"{etiqueta}: {actual:,}/{total:,} ({pct:5.1f}%)", flush=True)


def cargar_largos_campo(path: Path = PARTIDOS_TRACKING_PATH) -> dict[str, float]:
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as f:
        partidos = json.load(f)

    largos = {}
    for partido in partidos:
        match_id = str(partido.get("match_id"))
        dimensiones = partido.get("dimensiones_campo") or {}
        largo = dimensiones.get("largo_m")
        if largo is not None:
            largos[match_id] = float(largo)
    return largos


def field_length_for_match(match_id, largos_campo: dict[str, float] | None = None) -> float:
    largos_campo = largos_campo or {}
    return float(largos_campo.get(str(match_id), DEFAULT_FIELD_LENGTH_M))


def validar_columnas(df: pd.DataFrame, columnas: list[str], contexto: str) -> None:
    faltan = [col for col in columnas if col not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas para {contexto}: {faltan}")


def preparar_tracking_para_apoyos(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = [
        "match_id",
        "period",
        "frame",
        "match_time",
        "team_id",
        "player_id",
        "x_m",
        "y_m",
        "poseedor",
        "velocidad_m_s",
        "velocidad_kmh",
        "direccion_rad",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "velocidad_m_s" not in df.columns and "velocidad_kmh" in df.columns:
        df["velocidad_m_s"] = df["velocidad_kmh"] / 3.6
    if "velocidad_kmh" not in df.columns and "velocidad_m_s" in df.columns:
        df["velocidad_kmh"] = df["velocidad_m_s"] * 3.6
    if "direccion_rad" not in df.columns:
        df["direccion_rad"] = 0.0
    if "poseedor" not in df.columns:
        df["poseedor"] = 0

    return df


def detectar_direccion_ataque_por_equipo(df: pd.DataFrame, largos_campo: dict[str, float]) -> dict[tuple, str]:
    direcciones = {}
    group_cols = ["match_id", "team_id", "period"]

    for (match_id, team_id, period), df_team in df.groupby(group_cols, dropna=False):
        if df_team.empty:
            continue

        field_length = field_length_for_match(match_id, largos_campo)
        centro_campo = field_length / 2
        primer_frame = df_team["frame"].min()
        df_inicio = df_team[df_team["frame"] < primer_frame + 100]
        if df_inicio.empty:
            df_inicio = df_team

        x_media_equipo = df_inicio["x_m"].mean()
        direcciones[(match_id, team_id, period)] = "derecha" if x_media_equipo < centro_campo else "izquierda"

    return direcciones


def normalizar_x_por_direccion(df: pd.DataFrame, direcciones: dict[tuple, str], largos_campo: dict[str, float]) -> pd.DataFrame:
    df = df.copy()
    df["x_m_norm"] = df["x_m"]

    for (match_id, team_id, period), direccion in direcciones.items():
        if direccion != "izquierda":
            continue
        field_length = field_length_for_match(match_id, largos_campo)
        mask = (
            df["match_id"].eq(match_id)
            & df["team_id"].eq(team_id)
            & df["period"].eq(period)
        )
        df.loc[mask, "x_m_norm"] = field_length - df.loc[mask, "x_m"]

    return df


def asignar_lineas(df: pd.DataFrame) -> pd.DataFrame:
    resultados = []

    group_cols = ["match_id", "period", "frame", "team_id"]
    grupos = list(df.groupby(group_cols, dropna=False))
    total = len(grupos)
    for n, (_, df_group) in enumerate(grupos, start=1):
        imprimir_progreso("Lineas KMeans", n, total, cada=500)
        df_temp = df_group.copy()
        df_temp["linea_id"] = np.nan

        valid_x = df_temp["x_m_norm"].dropna()
        if len(df_temp) < 5 or valid_x.nunique() < 4:
            resultados.append(df_temp)
            continue

        mask_valid = df_temp["x_m_norm"].notna()
        idx_portero = df_temp.loc[mask_valid, "x_m_norm"].idxmin()
        df_temp.loc[idx_portero, "linea_id"] = 0

        idx_jugadores_campo = df_temp.loc[mask_valid].index.difference([idx_portero])
        if len(idx_jugadores_campo) < 3 or df_temp.loc[idx_jugadores_campo, "x_m_norm"].nunique() < 3:
            df_temp.loc[idx_jugadores_campo, "linea_id"] = 1
            resultados.append(df_temp)
            continue

        kmeans = KMeans(n_clusters=3, random_state=0, n_init=10)
        clusters = kmeans.fit_predict(df_temp.loc[idx_jugadores_campo, ["x_m_norm"]])
        df_temp.loc[idx_jugadores_campo, "cluster"] = clusters

        order = (
            df_temp.loc[idx_jugadores_campo]
            .groupby("cluster")["x_m_norm"]
            .mean()
            .sort_values()
            .index
        )
        mapping = {cluster: linea + 1 for linea, cluster in enumerate(order)}
        df_temp.loc[idx_jugadores_campo, "linea_id"] = df_temp.loc[idx_jugadores_campo, "cluster"].map(mapping)
        resultados.append(df_temp.drop(columns=["cluster"], errors="ignore"))

    if not resultados:
        return df.assign(linea_id=np.nan)
    return pd.concat(resultados, ignore_index=True)


def suavizar_lineas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["match_id", "player_id", "period", "frame"]).copy()
    df["linea_id_smooth"] = (
        df.groupby(["match_id", "player_id", "period"])["linea_id"]
        .rolling(7, min_periods=1, center=True)
        .median()
        .reset_index(level=[0, 1, 2], drop=True)
    )
    return df


def normalizar_x_para_equipo_objetivo(df: pd.DataFrame, mi_team_id: int | None, largos_campo: dict[str, float]) -> pd.DataFrame:
    """Normaliza x respecto al ataque de mi equipo.

    Los dataframes de jugadas_area_tracking ya tienen el campo volteado para que
    MiEquipo ataque hacia la derecha. Para detectar apoyos de MiEquipo no debemos
    volver a inferir la direccion desde una ventana corta de jugada.
    """
    df = df.copy()
    df["x_m_norm"] = df["x_m"]

    if mi_team_id is None:
        return df

    team_num = float(mi_team_id)
    for match_id, idx in df.groupby("match_id", dropna=False).groups.items():
        field_length = field_length_for_match(match_id, largos_campo)
        idx_rival = df.loc[idx].index[~pd.to_numeric(df.loc[idx, "team_id"], errors="coerce").eq(team_num)]
        df.loc[idx_rival, "x_m_norm"] = field_length - df.loc[idx_rival, "x_m"]

    return df


def pipeline_deteccion_lineas(
    df: pd.DataFrame,
    largos_campo: dict[str, float] | None = None,
    mi_team_id: int | None = 12987,
) -> pd.DataFrame:
    largos_campo = largos_campo or {}
    validar_columnas(df, ["match_id", "period", "frame", "team_id", "player_id", "x_m", "y_m"], "detectar lineas")

    df_norm = normalizar_x_para_equipo_objetivo(df, mi_team_id=mi_team_id, largos_campo=largos_campo)
    df_lineas = asignar_lineas(df_norm)
    return suavizar_lineas(df_lineas)


def asignar_zonas_tacticas(df_lineas: pd.DataFrame, largos_campo: dict[str, float] | None = None) -> pd.DataFrame:
    largos_campo = largos_campo or {}
    validar_columnas(
        df_lineas,
        ["match_id", "period", "frame", "team_id", "x_m_norm", "y_m", "linea_id_smooth"],
        "asignar zonas tacticas",
    )

    def calcular_zonas_frame(frame_df: pd.DataFrame) -> pd.DataFrame:
        frame_df = frame_df.copy()
        teams = frame_df["team_id"].dropna().unique()
        if len(teams) != 2:
            frame_df["zone"] = np.nan
            return frame_df

        match_id = frame_df["match_id"].dropna().iloc[0] if frame_df["match_id"].notna().any() else None
        field_length = field_length_for_match(match_id, largos_campo)
        mapping = {teams[0]: teams[1], teams[1]: teams[0]}
        fronteras = {}

        for team_id in teams:
            rival_id = mapping[team_id]
            df_rival = frame_df[frame_df["team_id"].eq(rival_id)].copy()
            fronteras[team_id] = {}

            for lid in [1, 2, 3]:
                jugadores_linea = df_rival[df_rival["linea_id_smooth"].eq(lid)].copy()
                if not jugadores_linea.empty:
                    x_rival = field_length - jugadores_linea["x_m_norm"].to_numpy(float)
                    y_rival = jugadores_linea["y_m"].to_numpy(float)
                    idx = np.argsort(y_rival)
                    fronteras[team_id][lid] = (y_rival[idx], x_rival[idx])
                else:
                    fronteras[team_id][lid] = None

        def calcular_zona_jugador(row: pd.Series) -> float:
            team_id = row["team_id"]
            pos = row["x_m_norm"]
            y_pos = row["y_m"]
            if pd.isna(pos) or pd.isna(y_pos):
                return np.nan

            limites = {}
            for lid in [1, 2, 3]:
                frontera = fronteras[team_id].get(lid)
                if frontera is not None:
                    y_pts, x_pts = frontera
                    limites[lid] = np.interp(y_pos, y_pts, x_pts)
                elif lid == 1:
                    limites[lid] = field_length
                elif lid == 2:
                    limites[lid] = field_length / 2
                else:
                    limites[lid] = 0.0

            if pos >= limites[1]:
                return 3
            if pos >= limites[2]:
                return 2
            if pos >= limites[3]:
                return 1
            return 0

        frame_df["zone"] = frame_df.apply(calcular_zona_jugador, axis=1)
        return frame_df

    resultados = []
    grupos = list(df_lineas.groupby(["match_id", "period", "frame"], dropna=False))
    total = len(grupos)
    for n, (_, frame_df) in enumerate(grupos, start=1):
        imprimir_progreso("Zonas tacticas", n, total, cada=500)
        resultados.append(calcular_zonas_frame(frame_df))

    if not resultados:
        return df_lineas.assign(zone=np.nan)
    return pd.concat(resultados, ignore_index=True)


def es_interceptado_pro(pos_coords: np.ndarray, rec_coords: np.ndarray, rivales_df: pd.DataFrame) -> bool:
    vec_pase = rec_coords - pos_coords
    dist_total = np.linalg.norm(vec_pase)
    if dist_total == 0:
        return False

    u_pase = vec_pase / dist_total

    for _, rival in rivales_df.iterrows():
        p_rival = np.array([rival["x_m"], rival["y_m"]], dtype=float)
        vec_rival_pos = p_rival - pos_coords
        dist_proyeccion = np.dot(vec_rival_pos, u_pase)

        if -1.0 < dist_proyeccion < dist_total + 1.0:
            punto_linea = pos_coords + np.clip(dist_proyeccion, 0, dist_total) * u_pase
            dist_rival_linea = np.linalg.norm(p_rival - punto_linea)
            umbral_dinamico = 1.2 + (dist_proyeccion * 0.12)

            velocidad = 0.0 if pd.isna(rival.get("velocidad_m_s")) else float(rival["velocidad_m_s"])
            direccion = 0.0 if pd.isna(rival.get("direccion_rad")) else float(rival["direccion_rad"])
            v_rival_vec = np.array([velocidad * np.cos(direccion), velocidad * np.sin(direccion)])

            vec_hacia_linea = punto_linea - p_rival
            dist_h_l = np.linalg.norm(vec_hacia_linea)
            if dist_h_l > 0:
                u_hacia_linea = vec_hacia_linea / dist_h_l
                v_hacia_pase = np.dot(v_rival_vec, u_hacia_linea)
                dist_efectiva = dist_rival_linea - max(0, v_hacia_pase * 0.3)
            else:
                dist_efectiva = dist_rival_linea

            if dist_efectiva < umbral_dinamico:
                return True

    return False


def esta_en_rango_vision_coords(
    pos_x: float,
    pos_y: float,
    velocidad_kmh: float,
    direccion_rad: float,
    rec_x: float,
    rec_y: float,
    velocidad_umbral_kmh: float = 8.00,
    angulo_grados: float = 100.0,
) -> bool:
    if pd.isna(velocidad_kmh) or float(velocidad_kmh) < velocidad_umbral_kmh or pd.isna(direccion_rad):
        return True

    vec_receptor = np.array(
        [rec_x - pos_x, rec_y - pos_y],
        dtype=float,
    )
    if np.linalg.norm(vec_receptor) == 0:
        return True

    angulo_receptor = np.arctan2(vec_receptor[1], vec_receptor[0])
    diferencia = np.arctan2(np.sin(angulo_receptor - float(direccion_rad)), np.cos(angulo_receptor - float(direccion_rad)))
    return abs(np.degrees(diferencia)) <= angulo_grados


def esta_en_rango_vision_poseedor(possessor: pd.Series, receiver: pd.Series, velocidad_umbral_kmh: float = 6.0, angulo_grados: float = 100.0) -> bool:
    return esta_en_rango_vision_coords(
        possessor.get("x_m", np.nan),
        possessor.get("y_m", np.nan),
        possessor.get("velocidad_kmh", np.nan),
        possessor.get("direccion_rad", np.nan),
        receiver.get("x_m", np.nan),
        receiver.get("y_m", np.nan),
        velocidad_umbral_kmh=velocidad_umbral_kmh,
        angulo_grados=angulo_grados,
    )


def detectar_apoyos_seguridad(df: pd.DataFrame, mi_team_id: int | None = 12987) -> pd.DataFrame:
    df = df.copy()
    if "tipo_apoyo" not in df.columns:
        df["tipo_apoyo"] = "no"

    grupos = list(df.groupby(["match_id", "period", "frame"], dropna=False))
    total = len(grupos)
    for n, ((match_id, period, frame), df_frame) in enumerate(grupos, start=1):
        imprimir_progreso("Apoyos seguridad", n, total, cada=500)
        possessor_row = df_frame[df_frame["poseedor"].eq(1)]
        if possessor_row.empty:
            continue

        possessor = possessor_row.iloc[0]
        pos_id = possessor["player_id"]
        pos_team = possessor["team_id"]
        if mi_team_id is not None and not pd.Series([pos_team]).astype(float).eq(float(mi_team_id)).iloc[0]:
            continue
        pos_zona = possessor["zone"]
        pos_x_norm = possessor["x_m_norm"]
        pos_coords = np.array([possessor["x_m"], possessor["y_m"]], dtype=float)
        rivales_df = df_frame[df_frame["team_id"].ne(pos_team)].copy()

        teammates_mask = (
            df["match_id"].eq(match_id)
            & df["period"].eq(period)
            & df["frame"].eq(frame)
            & df["team_id"].eq(pos_team)
            & df["player_id"].ne(pos_id)
        )

        for idx, row in df[teammates_mask].iterrows():
            if not esta_en_rango_vision_poseedor(possessor, row):
                continue
            es_seguridad_geografica = (row["zone"] < pos_zona) or (
                pos_zona == 0 and row["zone"] == 0 and row["x_m_norm"] < pos_x_norm
            )
            if es_seguridad_geografica:
                receiver_coords = np.array([row["x_m"], row["y_m"]], dtype=float)
                if not es_interceptado_pro(pos_coords, receiver_coords, rivales_df):
                    df.at[idx, "tipo_apoyo"] = "seguridad"

    return df


def detectar_apoyos_continuidad(df: pd.DataFrame, mi_team_id: int | None = 12987) -> pd.DataFrame:
    df = df.copy()
    if "tipo_apoyo" not in df.columns:
        df["tipo_apoyo"] = "no"

    grupos = list(df.groupby(["match_id", "period", "frame"], dropna=False))
    total = len(grupos)
    for n, ((match_id, period, frame), df_frame) in enumerate(grupos, start=1):
        imprimir_progreso("Apoyos continuidad", n, total, cada=500)
        possessor_row = df_frame[df_frame["poseedor"].eq(1)]
        if possessor_row.empty:
            continue

        possessor = possessor_row.iloc[0]
        pos_id = possessor["player_id"]
        pos_team = possessor["team_id"]
        if mi_team_id is not None and not pd.Series([pos_team]).astype(float).eq(float(mi_team_id)).iloc[0]:
            continue
        pos_zona = possessor["zone"]
        pos_coords = np.array([possessor["x_m"], possessor["y_m"]], dtype=float)
        rivales_df = df_frame[df_frame["team_id"].ne(pos_team)].copy()

        teammates_mask = (
            df["match_id"].eq(match_id)
            & df["period"].eq(period)
            & df["frame"].eq(frame)
            & df["team_id"].eq(pos_team)
            & df["player_id"].ne(pos_id)
        )

        for idx, row in df[teammates_mask].iterrows():
            if row["tipo_apoyo"] != "no":
                continue
            if not esta_en_rango_vision_poseedor(possessor, row):
                continue
            if row["zone"] == pos_zona:
                receiver_coords = np.array([row["x_m"], row["y_m"]], dtype=float)
                if not es_interceptado_pro(pos_coords, receiver_coords, rivales_df):
                    df.at[idx, "tipo_apoyo"] = "continuidad"

    return df


def detectar_apoyos_progresion(df: pd.DataFrame, mi_team_id: int | None = 12987) -> pd.DataFrame:
    df = df.copy()
    if "tipo_apoyo" not in df.columns:
        df["tipo_apoyo"] = "no"

    grupos = list(df.groupby(["match_id", "period", "frame"], dropna=False))
    total = len(grupos)
    for n, ((match_id, period, frame), df_frame) in enumerate(grupos, start=1):
        imprimir_progreso("Apoyos progresion", n, total, cada=500)
        possessor_row = df_frame[df_frame["poseedor"].eq(1)]
        if possessor_row.empty:
            continue

        possessor = possessor_row.iloc[0]
        pos_id = possessor["player_id"]
        pos_team = possessor["team_id"]
        if mi_team_id is not None and not pd.Series([pos_team]).astype(float).eq(float(mi_team_id)).iloc[0]:
            continue
        pos_zona = possessor["zone"]
        pos_coords = np.array([possessor["x_m"], possessor["y_m"]], dtype=float)
        rivales_df = df_frame[df_frame["team_id"].ne(pos_team)].copy()

        teammates_mask = (
            df["match_id"].eq(match_id)
            & df["period"].eq(period)
            & df["frame"].eq(frame)
            & df["team_id"].eq(pos_team)
            & df["player_id"].ne(pos_id)
        )

        for idx, row in df[teammates_mask].iterrows():
            if row["tipo_apoyo"] != "no":
                continue
            if not esta_en_rango_vision_poseedor(possessor, row):
                continue
            if row["zone"] > pos_zona:
                receiver_coords = np.array([row["x_m"], row["y_m"]], dtype=float)
                if not es_interceptado_pro(pos_coords, receiver_coords, rivales_df):
                    df.at[idx, "tipo_apoyo"] = "progresion"

    return df


def anadir_ultimo_poseedor_mi_equipo(df: pd.DataFrame, mi_team_id: int | None) -> pd.DataFrame:
    df = df.copy()
    cols_ultimo = [
        "__ultimo_poseedor_time",
        "__ultimo_poseedor_x_norm",
        "__ultimo_poseedor_x",
        "__ultimo_poseedor_y",
        "__ultimo_poseedor_velocidad_kmh",
        "__ultimo_poseedor_direccion_rad",
    ]
    df = df.drop(columns=[c for c in cols_ultimo if c in df.columns], errors="ignore")

    if mi_team_id is None or "poseedor" not in df.columns:
        for col in cols_ultimo:
            df[col] = np.nan
        return df

    poseedores = df[
        df["poseedor"].eq(1)
        & pd.to_numeric(df["team_id"], errors="coerce").eq(float(mi_team_id))
    ][["match_id", "period", "match_time", "x_m_norm", "x_m", "y_m", "velocidad_kmh", "direccion_rad"]].copy()
    if poseedores.empty:
        for col in cols_ultimo:
            df[col] = np.nan
        return df

    poseedores = (
        poseedores.sort_values(["match_id", "period", "match_time"])
        .drop_duplicates(["match_id", "period", "match_time"], keep="last")
        .rename(
            columns={
                "match_time": "__ultimo_poseedor_time",
                "x_m_norm": "__ultimo_poseedor_x_norm",
                "x_m": "__ultimo_poseedor_x",
                "y_m": "__ultimo_poseedor_y",
                "velocidad_kmh": "__ultimo_poseedor_velocidad_kmh",
                "direccion_rad": "__ultimo_poseedor_direccion_rad",
            }
        )
    )

    partes = []
    for (match_id, period), grupo in df.groupby(["match_id", "period"], dropna=False):
        grupo = grupo.sort_values("match_time").copy()
        pos_grupo = poseedores[
            poseedores["match_id"].eq(match_id)
            & poseedores["period"].eq(period)
        ].sort_values("__ultimo_poseedor_time")
        if pos_grupo.empty:
            for col in cols_ultimo:
                grupo[col] = np.nan
            partes.append(grupo)
            continue

        merged = pd.merge_asof(
            grupo,
            pos_grupo[cols_ultimo],
            left_on="match_time",
            right_on="__ultimo_poseedor_time",
            direction="backward",
        )
        partes.append(merged)

    out = pd.concat(partes, ignore_index=True) if partes else df
    for col in cols_ultimo:
        if col not in out.columns:
            out[col] = np.nan
    return out


def eliminar_superaciones_cortas(df: pd.DataFrame, duracion_min_ms: float = 500.0) -> pd.DataFrame:
    if "tipo_apoyo" not in df.columns or df["tipo_apoyo"].ne("superacion").sum() == 0:
        return df

    df = df.sort_values(["match_id", "player_id", "period", "match_time"]).copy()
    mask = df["tipo_apoyo"].eq("superacion")
    df["__diff_superacion"] = df.groupby(["match_id", "player_id", "period"])["match_time"].diff()
    df["__nuevo_bloque_superacion"] = (
        mask
        & (
            ~mask.shift(fill_value=False)
            | df["__diff_superacion"].isna()
            | df["__diff_superacion"].gt(500)
        )
    )
    df["__bloque_superacion"] = df["__nuevo_bloque_superacion"].cumsum()

    superaciones = df[mask].groupby("__bloque_superacion")["match_time"].agg(["min", "max"])
    bloques_cortos = superaciones[(superaciones["max"] - superaciones["min"]) < duracion_min_ms].index
    df.loc[mask & df["__bloque_superacion"].isin(bloques_cortos), "tipo_apoyo"] = "no"

    return df.drop(columns=[c for c in df.columns if c.startswith("__")], errors="ignore")


def detectar_superacion(df: pd.DataFrame, mi_team_id: int | None = 12987) -> pd.DataFrame:
    df = df.copy()
    if "tipo_apoyo" not in df.columns:
        df["tipo_apoyo"] = "no"

    df = anadir_ultimo_poseedor_mi_equipo(df, mi_team_id)
    df = df.sort_values(["match_id", "player_id", "period", "frame"]).copy()
    df["__zona_prev"] = df.groupby(["match_id", "player_id", "period"])["zone"].shift(1)
    df["__vel_prev"] = df.groupby(["match_id", "player_id", "period"])["velocidad_kmh"].shift(1)
    df["__x_prev"] = df.groupby(["match_id", "player_id", "period"])["x_m_norm"].shift(1)
    df["__x_prev_3"] = df.groupby(["match_id", "player_id", "period"])["x_m_norm"].shift(3)

    tipo_apoyo_vals = df["tipo_apoyo"].to_numpy(copy=True)
    velocidades = df["velocidad_kmh"].to_numpy()
    zonas = df["zone"].to_numpy()
    zonas_prev = df["__zona_prev"].to_numpy()
    vel_previas = df["__vel_prev"].to_numpy()
    team_ids = df["team_id"].to_numpy()
    player_ids = df["player_id"].to_numpy()
    match_ids = df["match_id"].to_numpy()
    periods = df["period"].to_numpy()
    poseedores = df["poseedor"].to_numpy()
    match_times = df["match_time"].to_numpy()
    x_norm = df["x_m_norm"].to_numpy()
    x_m = df["x_m"].to_numpy()
    x_prev = df["__x_prev"].to_numpy()
    x_prev_3 = df["__x_prev_3"].to_numpy()
    ultimo_poseedor_time = df["__ultimo_poseedor_time"].to_numpy()
    ultimo_poseedor_x = df["__ultimo_poseedor_x_norm"].to_numpy()
    ultimo_poseedor_x_m = df["__ultimo_poseedor_x"].to_numpy()
    ultimo_poseedor_y = df["__ultimo_poseedor_y"].to_numpy()
    ultimo_poseedor_vel = df["__ultimo_poseedor_velocidad_kmh"].to_numpy()
    ultimo_poseedor_dir = df["__ultimo_poseedor_direccion_rad"].to_numpy()
    y_m = df["y_m"].to_numpy()

    en_superacion = False
    ultimo_grupo = None

    for i in range(len(df)):
        grupo_actual = (match_ids[i], player_ids[i], periods[i])
        if grupo_actual != ultimo_grupo:
            en_superacion = False
            ultimo_grupo = grupo_actual

        if mi_team_id is not None and team_ids[i] != float(mi_team_id):
            en_superacion = False
            continue
        if poseedores[i] == 1:
            en_superacion = False
            continue

        tiempo_desde_poseedor = match_times[i] - ultimo_poseedor_time[i] if pd.notna(ultimo_poseedor_time[i]) else np.inf
        poseedor_reciente = tiempo_desde_poseedor <= 2000
        por_delante_poseedor = pd.notna(ultimo_poseedor_x[i]) and x_norm[i] >= ultimo_poseedor_x[i] + 3.0
        en_vision_ultimo_poseedor = esta_en_rango_vision_coords(
            ultimo_poseedor_x_m[i],
            ultimo_poseedor_y[i],
            ultimo_poseedor_vel[i],
            ultimo_poseedor_dir[i],
            x_m[i],
            y_m[i],
        )
        avance_1 = x_norm[i] - x_prev[i] if pd.notna(x_prev[i]) else np.nan
        avance_3 = x_norm[i] - x_prev_3[i] if pd.notna(x_prev_3[i]) else np.nan
        acelera = pd.notna(vel_previas[i]) and velocidades[i] >= 16 and velocidades[i] >= vel_previas[i] + 1.0
        ruptura_espacial = (
            (pd.notna(zonas_prev[i]) and zonas_prev[i] <= 2)
            or (pd.notna(avance_3) and avance_3 >= 1.5)
        )

        es_trigger = (
            zonas[i] == 3
            and poseedor_reciente
            and por_delante_poseedor
            and en_vision_ultimo_poseedor
            and ruptura_espacial
            and pd.notna(avance_1)
            and avance_1 > 0
            and (velocidades[i] >= 20 or acelera)
        )
        if es_trigger:
            en_superacion = True

        if en_superacion:
            mantiene = (
                zonas[i] == 3
                and tiempo_desde_poseedor <= 2500
                and velocidades[i] >= 14
                and (pd.isna(avance_1) or avance_1 >= -0.5)
            )
            if not mantiene:
                en_superacion = False
            else:
                tipo_apoyo_vals[i] = "superacion"

    df["tipo_apoyo"] = tipo_apoyo_vals
    df = eliminar_superaciones_cortas(df)
    cols_borrar = [c for c in df.columns if c.startswith("__")]
    return df.drop(columns=cols_borrar).sort_values(["match_id", "period", "frame", "player_id"]).reset_index(drop=True)


def detectar_apoyos(
    df: pd.DataFrame,
    largos_campo: dict[str, float] | None = None,
    mi_team_id: int | None = 12987,
) -> pd.DataFrame:
    df = preparar_tracking_para_apoyos(df)
    df_lineas = pipeline_deteccion_lineas(df, largos_campo=largos_campo, mi_team_id=mi_team_id)
    df_zonas = asignar_zonas_tacticas(df_lineas, largos_campo=largos_campo)
    df_zonas["tipo_apoyo"] = "no"
    df_final = detectar_apoyos_seguridad(df_zonas, mi_team_id=mi_team_id)
    df_final = detectar_apoyos_continuidad(df_final, mi_team_id=mi_team_id)
    df_final = detectar_apoyos_progresion(df_final, mi_team_id=mi_team_id)
    df_final = detectar_superacion(df_final, mi_team_id=mi_team_id)
    if mi_team_id is not None and "team_id" in df_final.columns:
        df_final.loc[df_final["team_id"].ne(float(mi_team_id)), "tipo_apoyo"] = "no"
    return df_final


def generar_dataframe_apoyos_total(df: pd.DataFrame) -> pd.DataFrame:
    if "tipo_apoyo" not in df.columns:
        raise ValueError("El dataframe no tiene la columna tipo_apoyo.")

    df_apoyos = df[df["tipo_apoyo"].ne("no")].copy()
    if df_apoyos.empty:
        return pd.DataFrame()

    df_apoyos = df_apoyos.sort_values(["match_id", "player_id", "period", "match_time"])
    df_apoyos["diff_time"] = df_apoyos.groupby(["match_id", "player_id", "period"])["match_time"].diff()
    df_apoyos["nuevo_evento"] = (
        df_apoyos["player_id"].ne(df_apoyos["player_id"].shift(1))
        | df_apoyos["match_id"].ne(df_apoyos["match_id"].shift(1))
        | df_apoyos["tipo_apoyo"].ne(df_apoyos["tipo_apoyo"].shift(1))
        | df_apoyos["diff_time"].gt(500)
        | df_apoyos["diff_time"].isna()
    )
    df_apoyos["apoyo_id"] = df_apoyos["nuevo_evento"].cumsum()

    poseedores = (
        df[df["poseedor"].eq(1)][["match_id", "period", "match_time", "x_m", "y_m"]]
        .drop_duplicates(["match_id", "period", "match_time"])
    )
    dict_pos_poseedor = poseedores.set_index(["match_id", "period", "match_time"])[["x_m", "y_m"]].to_dict("index")

    agg_cols = {
        "match_id": ("match_id", "first"),
        "period": ("period", "first"),
        "player_id": ("player_id", "first"),
        "team_id": ("team_id", "first"),
        "tipo_apoyo": ("tipo_apoyo", "first"),
        "match_time_inicio": ("match_time", "min"),
        "match_time_fin": ("match_time", "max"),
        "num_registros": ("match_time", "count"),
        "player_x_inicio": ("x_m", "first"),
        "player_y_inicio": ("y_m", "first"),
        "zona_inicio": ("zone", "first"),
        "velocidad_kmh_media": ("velocidad_kmh", "mean"),
    }
    if "player_name" in df_apoyos.columns:
        agg_cols["player_name"] = ("player_name", "first")

    df_eventos = df_apoyos.groupby("apoyo_id").agg(**agg_cols).reset_index()
    df_eventos["duracion_ms"] = df_eventos["match_time_fin"] - df_eventos["match_time_inicio"]

    def get_poseedor_coords(row: pd.Series) -> pd.Series:
        key = (row["match_id"], row["period"], row["match_time_inicio"])
        coords = dict_pos_poseedor.get(key, {"x_m": np.nan, "y_m": np.nan})
        return pd.Series([coords["x_m"], coords["y_m"]])

    df_eventos[["poseedor_x_inicio", "poseedor_y_inicio"]] = df_eventos.apply(get_poseedor_coords, axis=1)
    return df_eventos.drop(columns=["apoyo_id"]).sort_values(["match_id", "period", "match_time_inicio", "player_id"])


def descubrir_archivos_entrada(input_path: Path, match_id: str | None = None) -> list[Path]:
    if input_path.is_file():
        return [input_path]

    patrones = ["*_jugadas_area_tracking_variables.pkl", "*.pkl"]
    archivos = []
    for patron in patrones:
        archivos.extend(input_path.glob(patron))
    archivos = sorted(set(archivos))

    if match_id is not None:
        archivos = [path for path in archivos if path.name.startswith(str(match_id))]
    return archivos


def cargar_dataframe(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Formato no soportado: {path}")


def guardar_resultados(df_apoyos_frame: pd.DataFrame, df_eventos: pd.DataFrame, output_dir: Path, stem: str, guardar_csv: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tracking_path = output_dir / f"{stem}_con_apoyos.pkl"
    eventos_path = output_dir / f"{stem}_eventos_apoyos.pkl"

    df_apoyos_frame.to_pickle(tracking_path)
    df_eventos.to_pickle(eventos_path)

    if guardar_csv:
        df_apoyos_frame.to_csv(output_dir / f"{stem}_con_apoyos.csv", index=False)
        df_eventos.to_csv(output_dir / f"{stem}_eventos_apoyos.csv", index=False)

    print(f"Guardado tracking con apoyos: {tracking_path.as_posix()}")
    print(f"Guardado resumen de eventos: {eventos_path.as_posix()}")


def procesar_archivo(
    path: Path,
    output_dir: Path,
    largos_campo: dict[str, float],
    guardar_csv: bool,
    mi_team_id: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print(f"Procesando {path.as_posix()}")
    df = cargar_dataframe(path)
    df_apoyos_frame = detectar_apoyos(df, largos_campo=largos_campo, mi_team_id=mi_team_id)
    df_eventos = generar_dataframe_apoyos_total(df_apoyos_frame)
    guardar_resultados(df_apoyos_frame, df_eventos, output_dir, path.stem, guardar_csv)

    conteo = df_apoyos_frame["tipo_apoyo"].value_counts(dropna=False).to_dict()
    print(f"Filas: {len(df_apoyos_frame):,} | apoyos por frame: {conteo}")
    print(f"Eventos de apoyo: {len(df_eventos):,}")
    return df_apoyos_frame, df_eventos


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detecta apoyos en todas las jugadas de area guardadas antes de la creacion de videos."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR, help="Archivo .pkl/.csv o carpeta con jugadas guardadas.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Carpeta de salida.")
    parser.add_argument("--match-id", default=None, help="Procesar solo los archivos de un partido.")
    parser.add_argument("--mi-team-id", type=int, default=12987, help="Team ID del equipo para el que se detectan apoyos.")
    parser.add_argument("--no-csv", action="store_true", help="No guardar copias CSV.")
    args = parser.parse_args()

    archivos = descubrir_archivos_entrada(args.input, match_id=args.match_id)
    if not archivos:
        raise FileNotFoundError(
            f"No hay jugadas guardadas en {args.input.as_posix()}. "
            "Ejecuta notebooks/jugadas_area_tracking.ipynb hasta la celda anterior a videos."
        )

    largos_campo = cargar_largos_campo()
    eventos_totales = []
    for archivo in archivos:
        _, df_eventos = procesar_archivo(
            archivo,
            output_dir=args.output_dir,
            largos_campo=largos_campo,
            guardar_csv=not args.no_csv,
            mi_team_id=args.mi_team_id,
        )
        if not df_eventos.empty:
            eventos_totales.append(df_eventos)

    if eventos_totales:
        df_eventos_total = pd.concat(eventos_totales, ignore_index=True)
        total_path = args.output_dir / "eventos_apoyos_todos_los_partidos.pkl"
        df_eventos_total.to_pickle(total_path)
        if not args.no_csv:
            df_eventos_total.to_csv(args.output_dir / "eventos_apoyos_todos_los_partidos.csv", index=False)
        print(f"Resumen global guardado: {total_path.as_posix()}")


if __name__ == "__main__":
    main()
