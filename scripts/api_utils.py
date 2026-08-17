import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from scripts.config import HEADERS, REQUEST_TIMEOUT


logger = logging.getLogger(__name__)


def json_matches_completo(season_ids, limit=50):
    """
    Obtiene todos los partidos para una temporada con paginación correcta.
    
    Args:
        season_ids: ID de la temporada (ej: '25/26')
        limit: Número de resultados por página (máximo 50)
    
    Returns:
        dict con estructura: {"count_total_descargado": int, "data": list}
    """
    url = f"https://ds.bepro.ai/data-api/meta/matches?season_ids={season_ids}&limit={limit}"
    all_matches = []

    while url:
        response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)

        if response.status_code != 200:
            print(f"Error {response.status_code}: {response.text}")
            break

        data = response.json()
        matches = data.get("data", [])
        all_matches.extend(matches)

        # Obtener URL de la siguiente página
        url = data.get("next")

    return {
        "count_total_descargado": len(all_matches),
        "data": all_matches
    }



def _obtener_lineups(match_id: str) -> pd.DataFrame:
    """Descarga las alineaciones de un partido tal como las devuelve la API."""
    url = f"https://ds.bepro.ai/data-api/meta/lineups?match_ids={match_id}"
    resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()

    lineup_data = resp.json().get("data", [{}])[0].get("lineup", [])
    df_lineups = pd.DataFrame(lineup_data)
    logger.info(f"[lineups] {len(df_lineups)} jugadores cargados")
    return df_lineups


def _obtener_eventos(match_id: str) -> pd.DataFrame:
    """
    Descarga todos los eventos del partido paginando automáticamente.
    Aplana la estructura anidada 'events' dentro de cada objeto.
    """
    all_data = []
    limit = 1000
    offset = 0

    while True:
        url = (
            f"https://ds.bepro.ai/data-api/data/events"
            f"?match_id={match_id}&limit={limit}&offset={offset}"
        )
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()

        batch = resp.json().get("data", [])
        if not batch:
            break

        all_data.extend(batch)

        if len(batch) < limit:
            break
        offset += limit

    if not all_data:
        logger.warning("[events] Sin datos")
        return pd.DataFrame()

    df_raw = pd.DataFrame(all_data)
    df_exploded = df_raw.explode("events").reset_index(drop=True)
    df_norm = pd.json_normalize(df_exploded["events"])
    df_events = pd.concat([df_exploded.drop(columns=["events"]), df_norm], axis=1)

    logger.info(f"[events] {len(df_events)} acciones descargadas")
    return df_events


def _obtener_secuencias(match_id: str) -> pd.DataFrame:
    """
    Descarga todas las secuencias (posesiones) del partido.
    """
    url = f"https://ds.bepro.ai/data-api/data/sequences?match_id={match_id}"
    resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()

    data = resp.json().get("data", [])
    df_seq = pd.DataFrame(data)
    logger.info(f"[sequences] {len(df_seq)} secuencias descargadas")
    return df_seq


def _descargar_tramo(match_id: str, period_order: int, start_ms: int, end_ms: int) -> dict:
    """Descarga un tramo de tracking y devuelve los frames crudos con reintentos."""
    url = (
        f"https://ds.bepro.ai/data-api/data/tracking"
        f"?match_id={match_id}"
        f"&period_order={period_order}"
        f"&start_match_time={start_ms}"
        f"&end_match_time={end_ms}"
    )
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Usamos un timeout más holgado (60s) para evitar Read timed out
            resp = requests.get(url, headers=HEADERS, timeout=60)
            
            if resp.status_code == 200:
                return {
                    "period": period_order,
                    "start_ms": start_ms,
                    "frames": resp.json().get("data", []),
                    "status_code": 200,
                }
            else:
                logger.warning(f"[tracking] tramo {start_ms}-{end_ms}: Error {resp.status_code} (Intento {attempt+1}/{max_retries})")
        
        except requests.exceptions.Timeout:
            logger.warning(f"[tracking] tramo {start_ms}-{end_ms}: Timeout (Intento {attempt+1}/{max_retries})")
        except Exception as exc:
            logger.error(f"[tracking] tramo {start_ms}-{end_ms}: {exc} (Intento {attempt+1}/{max_retries})")
            
        # Esperar antes del siguiente intento si no es el último (1s, 2s, ...)
        if attempt < max_retries - 1:
            time.sleep(2 ** attempt)

    # Si todos los intentos fallan
    logger.error(f"[tracking] tramo {start_ms}-{end_ms}: Fallido tras {max_retries} intentos.")
    return {"period": period_order, "start_ms": start_ms, "frames": [], "status_code": 0}


def _procesar_frames(
    frames: list,
    match_id: str,
) -> list[dict]:
    """Convierte frames crudos de tracking en filas (solo datos de API)."""
    rows = []
    for frame in frames:
        frame_idx = frame.get("frame_index")
        m_time = frame.get("match_time")
        period = frame.get("period_order")
        b_state = frame.get("ball_state")

        balls = frame.get("balls")
        x_ball = balls[0]["x"] if balls else None
        y_ball = balls[0]["y"] if balls else None

        for p in frame.get("players", []):
            rows.append({
                "match_id": match_id,
                "frame": frame_idx,
                "match_time": m_time,
                "period": period,
                "player_id": p.get("player_id"),
                "team_id": p.get("team_id"),
                "x": p.get("x"),
                "y": p.get("y"),
                "ball_x": x_ball,
                "ball_y": y_ball,
                "ball_state": b_state,
            })

    return rows


def _descargar_periodo_tracking(
    match_id: str,
    period_order: int,
    chunk_ms: int = 60_000,
    fin_teorico_ms: int = 2_700_000,
    max_workers: int = 8,
) -> pd.DataFrame:
    rows = []

    starts = list(range(0, fin_teorico_ms, chunk_ms))
    tareas = [(match_id, period_order, s, s + chunk_ms) for s in starts]

    resultados = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futuros = [ex.submit(_descargar_tramo, *t) for t in tareas]
        for fut in as_completed(futuros):
            resultados.append(fut.result())
    resultados.sort(key=lambda r: r["start_ms"])

    ultimo_match_time = None
    for r in resultados:
        if r["frames"]:
            mt = max(fr["match_time"] for fr in r["frames"])
            if ultimo_match_time is None or mt > ultimo_match_time:
                ultimo_match_time = mt

            rows.extend(_procesar_frames(r["frames"], match_id))

    start_ms = fin_teorico_ms
    vacios = 0
    while True:
        r = _descargar_tramo(match_id, period_order, start_ms, start_ms + chunk_ms)

        if not r["frames"]:
            vacios += 1
            if vacios >= 2:
                break
            start_ms += chunk_ms
            continue

        vacios = 0

        mt = max(fr["match_time"] for fr in r["frames"])
        if ultimo_match_time is None or mt > ultimo_match_time:
            ultimo_match_time = mt

        rows.extend(_procesar_frames(r["frames"], match_id))
        start_ms += chunk_ms

    df = pd.DataFrame(rows)

    if not df.empty:
        df = (
            df.drop_duplicates(subset=["period", "frame", "player_id"])
            .sort_values(["period", "match_time", "player_id"])
            .reset_index(drop=True)
        )

    logger.info(f"[tracking] periodo {period_order}: {len(df)} filas, último match_time={ultimo_match_time}")
    return df, ultimo_match_time


def _obtener_tracking_completo(
    match_id: str,
    chunk_ms: int = 60_000,
    fin_teorico_ms: int = 2_700_000,
    max_workers: int = 8,
    num_periodos: int = 2,
) -> pd.DataFrame:

    dfs = []
    ultimo_mt = 0

    for periodo in range(num_periodos):

        df_periodo, ultimo_mt_periodo = _descargar_periodo_tracking(
            match_id=match_id,
            period_order=periodo,
            chunk_ms=chunk_ms,
            fin_teorico_ms=fin_teorico_ms,
            max_workers=max_workers,
        )

        dfs.append(df_periodo)
        ultimo_mt = ultimo_mt_periodo or (fin_teorico_ms + chunk_ms)

    df_tracking = pd.concat(dfs, ignore_index=True)

    if not df_tracking.empty:
        df_tracking = (
            df_tracking.drop_duplicates(subset=["period", "frame", "player_id"])
            .sort_values(["period", "match_time", "player_id"])
            .reset_index(drop=True)
        )

    logger.info(f"[tracking] total: {len(df_tracking)} filas")
    return df_tracking


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL PÚBLICA
# ─────────────────────────────────────────────────────────────────────────────

def descargar_partido_completo(
    match_id: str | int,
    mi_team_id=None,
    chunk_ms: int = 60_000,
    fin_teorico_ms: int = 2_700_000,
    max_workers: int = 8,
    num_periodos: int = 2,
    guardar_csv: bool = True,
    output_dir: str = "data",
) -> dict[str, pd.DataFrame]:
    """
    Descarga todos los datos de un partido desde la API de BePro y los devuelve
    como DataFrames (opcionalmente guardados como CSV).

    Parámetros
    ----------
    match_id          : ID del partido (str o int).
    mi_team_id        : ID del equipo propio para clasificar posesión como
                        "propia"/"rival". Si es None se usa el primer equipo
                        que aparezca en lineups.
    chunk_ms          : Tamaño de cada tramo de descarga en ms. Default 60 000 (1 min).
    fin_teorico_ms    : Duración teórica de cada periodo en ms. Default 2 700 000 (45 min).
    max_workers       : Hilos paralelos para la descarga del bloque de 45 min.
    num_periodos      : Número de periodos del partido (normalmente 2).
    guardar_csv       : Si True guarda cada DataFrame como CSV en output_dir.
    output_dir        : Carpeta donde se guardan los CSV. Por defecto, "data".

    Devuelve
    --------
    dict con claves:
        "lineups"    → DataFrame con alineaciones
        "events"     → DataFrame con eventos aplanados
        "sequences"  → DataFrame con secuencias de posesión
        "tracking"   → DataFrame con posiciones frame a frame
    """
    match_id = str(match_id)
    logger.info(f"═══ Iniciando descarga del partido {match_id} ═══")
    t0 = time.time()

    # 1. Lineups ──────────────────────────────────────────────────────────────
    df_lineups = _obtener_lineups(match_id)

    if mi_team_id is None and not df_lineups.empty:
        mi_team_id = df_lineups["team_id"].iloc[0]
        logger.info(f"mi_team_id no especificado → usando {mi_team_id}")

    # 2. Eventos ──────────────────────────────────────────────────────────────
    df_events = _obtener_eventos(match_id)

    # 3. Secuencias ───────────────────────────────────────────────────────────
    df_sequences = _obtener_secuencias(match_id)

    # 4. Tracking ─────────────────────────────────────────────────────────────
    df_tracking = _obtener_tracking_completo(
    match_id=match_id,
    chunk_ms=chunk_ms,
    fin_teorico_ms=fin_teorico_ms,
    max_workers=max_workers,
    num_periodos=num_periodos,
)

    resultado = {
        "lineups": df_lineups,
        "events": df_events,
        "sequences": df_sequences,
        "tracking": df_tracking,
    }

    # 5. Guardar CSV ──────────────────────────────────────────────────────────
    if guardar_csv:
        import os
        os.makedirs(output_dir, exist_ok=True)
        for nombre, df in resultado.items():
            ruta = os.path.join(output_dir, f"{match_id}_{nombre}.csv")
            df.to_csv(ruta, index=False)
            logger.info(f"[csv] guardado → {ruta}  ({len(df)} filas)")

    elapsed = time.time() - t0
    logger.info(f"═══ Descarga completada en {elapsed:.1f}s ═══")
    return resultado


# ─────────────────────────────────────────────────────────────────────────────
# USO RÁPIDO
# ─────────────────────────────────────────────────────────────────────────────
# from scripts.api_utils import descargar_partido_completo
#
# datos = descargar_partido_completo(
#     match_id="1001",
#     mi_team_id=None,       # Se detecta automáticamente desde lineups
#     guardar_csv=True,
#     output_dir="data",
# )
#
# df_tracking   = datos["tracking"]
# df_events     = datos["events"]
# df_sequences  = datos["sequences"]
# df_lineups    = datos["lineups"]
