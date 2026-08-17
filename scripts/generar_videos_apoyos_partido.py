from pathlib import Path
import argparse
import json

import pandas as pd

from scripts.detectar_apoyos_jugadas import generar_dataframe_apoyos_total
from scripts.video_pitch_control_utils import export_pitch_control_videos_partido


DATA_DIR = Path("data")
APOYOS_DIR = DATA_DIR / "apoyos_jugadas"
PRESION_DIR = DATA_DIR / "presion_poseedor"
OUTPUT_DIR = Path("videos_pitch_control_apoyos")
STATS_DIR = DATA_DIR / "estadisticas_apoyos"
PARTIDOS_TRACKING_PATH = DATA_DIR / "partidos_tracking.json"


def cargar_info_partido(match_id, path=PARTIDOS_TRACKING_PATH):
    if not path.exists():
        return {"largo_m": 102.0, "ancho_m": 64.0}

    with path.open("r", encoding="utf-8") as f:
        partidos = json.load(f)

    for partido in partidos:
        if str(partido.get("match_id")) == str(match_id):
            dimensiones = partido.get("dimensiones_campo") or {}
            return {
                "largo_m": float(dimensiones.get("largo_m", 102.0)),
                "ancho_m": float(dimensiones.get("ancho_m", 64.0)),
            }

    return {"largo_m": 102.0, "ancho_m": 64.0}


def buscar_df_tracking_presion(match_id, presion_dir=PRESION_DIR):
    patron = f"{match_id}_jugadas_area_tracking_variables_con_presion_poseedor.pkl"
    path = presion_dir / patron
    if path.exists():
        return path

    candidatos = sorted(presion_dir.glob(f"{match_id}*_con_presion_poseedor.pkl"))
    if candidatos:
        return candidatos[0]

    raise FileNotFoundError(
        f"No encuentro el dataframe con presion para el partido {match_id} en {presion_dir.as_posix()}. "
        "Ejecuta primero scripts/calcular_presion_poseedor.py."
    )


def filtrar_jugadas_por_poseedor_mi_equipo(df, mi_team_id=12987, min_frames=5, intervalo_id=None):
    if intervalo_id is not None:
        if "intervalo_area_id" not in df.columns:
            raise ValueError("No existe intervalo_area_id para filtrar una jugada concreta.")
        return df[df["intervalo_area_id"].eq(intervalo_id)].copy()

    if min_frames is None or min_frames <= 0 or "intervalo_area_id" not in df.columns:
        return df
    if "poseedor" not in df.columns or "team_id" not in df.columns:
        return df

    team_num = pd.to_numeric(df["team_id"], errors="coerce")
    mask_poseedor_mi_equipo = df["poseedor"].eq(1) & team_num.eq(float(mi_team_id))
    frames_por_jugada = (
        df[mask_poseedor_mi_equipo]
        .groupby("intervalo_area_id")["frame"]
        .nunique()
    )
    intervalos_validos = frames_por_jugada[frames_por_jugada.ge(min_frames)].index.tolist()
    print(
        f"Jugadas con al menos {min_frames} frames de poseedor de mi equipo: "
        f"{len(intervalos_validos)}/{df['intervalo_area_id'].nunique()}"
    )
    return df[df["intervalo_area_id"].isin(intervalos_validos)].copy()


def resumen_estadisticas_apoyos(df, match_id, output_dir=STATS_DIR, mi_team_id=12987):
    output_dir.mkdir(parents=True, exist_ok=True)

    if "tipo_apoyo" not in df.columns:
        print("No se pueden calcular estadisticas de apoyos porque falta la columna tipo_apoyo.")
        return {}

    data = df.copy()
    if mi_team_id is not None and "team_id" in data.columns:
        data = data[pd.to_numeric(data["team_id"], errors="coerce").eq(float(mi_team_id))].copy()
    data["tipo_apoyo"] = data["tipo_apoyo"].fillna("no").astype(str).str.strip().str.lower()
    apoyos_frame = data[data["tipo_apoyo"].ne("no")].copy()

    if apoyos_frame.empty:
        print("No hay apoyos detectados en este dataframe para el equipo indicado.")
        return {}

    df_eventos = generar_dataframe_apoyos_total(data)
    if df_eventos.empty:
        print("No hay eventos de apoyo detectados en este dataframe para el equipo indicado.")
        return {}

    intervalo_col = "intervalo_area_id" if "intervalo_area_id" in data.columns else None
    player_cols_eventos = [c for c in ["player_id", "player_name", "team_id"] if c in df_eventos.columns]

    total_frames = len(data)
    total_frames_apoyo = len(apoyos_frame)
    total_eventos_apoyo = len(df_eventos)
    total_jugadas = data[intervalo_col].nunique() if intervalo_col else 1
    jugadas_con_apoyo = apoyos_frame[intervalo_col].nunique() if intervalo_col else 1

    por_tipo = (
        df_eventos["tipo_apoyo"]
        .value_counts()
        .rename_axis("tipo_apoyo")
        .reset_index(name="eventos_apoyo")
    )
    por_tipo["porcentaje_eventos_apoyo"] = por_tipo["eventos_apoyo"] / total_eventos_apoyo * 100

    if intervalo_col:
        eventos_por_intervalo = df_eventos.copy()
        mapa_intervalo = (
            apoyos_frame[["match_id", "period", "match_time", intervalo_col]]
            .drop_duplicates(["match_id", "period", "match_time"])
        )
        eventos_por_intervalo = eventos_por_intervalo.merge(
            mapa_intervalo,
            left_on=["match_id", "period", "match_time_inicio"],
            right_on=["match_id", "period", "match_time"],
            how="left",
        )
        por_jugada = (
            eventos_por_intervalo.groupby(intervalo_col)
            .agg(
                eventos_apoyo=("tipo_apoyo", "size"),
                jugadores_con_apoyo=("player_id", "nunique") if "player_id" in df_eventos.columns else ("tipo_apoyo", "size"),
                tipos_distintos=("tipo_apoyo", "nunique"),
                duracion_ms_media=("duracion_ms", "mean"),
            )
            .reset_index()
        )
        por_jugada_tipo = (
            eventos_por_intervalo.groupby([intervalo_col, "tipo_apoyo"])
            .size()
            .reset_index(name="eventos_apoyo")
            .sort_values([intervalo_col, "tipo_apoyo"])
        )
    else:
        por_jugada = pd.DataFrame(
            [{
                "eventos_apoyo": total_eventos_apoyo,
                "jugadores_con_apoyo": df_eventos["player_id"].nunique() if "player_id" in df_eventos.columns else None,
                "tipos_distintos": df_eventos["tipo_apoyo"].nunique(),
                "duracion_ms_media": df_eventos["duracion_ms"].mean() if "duracion_ms" in df_eventos.columns else None,
            }]
        )
        por_jugada_tipo = por_tipo.copy()

    if player_cols_eventos:
        por_jugador = (
            df_eventos.groupby(player_cols_eventos)
            .size()
            .reset_index(name="eventos_apoyo")
            .sort_values("eventos_apoyo", ascending=False)
        )
        por_jugador_tipo = (
            df_eventos.groupby(player_cols_eventos + ["tipo_apoyo"])
            .size()
            .reset_index(name="eventos_apoyo")
            .sort_values(["eventos_apoyo"], ascending=False)
        )
        if "duracion_ms" in df_eventos.columns:
            duraciones = (
                df_eventos.groupby(player_cols_eventos + ["tipo_apoyo"])["duracion_ms"]
                .mean()
                .reset_index(name="duracion_ms_media")
            )
            por_jugador_tipo = por_jugador_tipo.merge(duraciones, on=player_cols_eventos + ["tipo_apoyo"], how="left")
    else:
        por_jugador = pd.DataFrame()
        por_jugador_tipo = pd.DataFrame()

    stem = f"{match_id}_estadisticas_apoyos"
    por_tipo.to_csv(output_dir / f"{stem}_por_tipo.csv", index=False)
    por_jugada.to_csv(output_dir / f"{stem}_por_jugada.csv", index=False)
    por_jugada_tipo.to_csv(output_dir / f"{stem}_por_jugada_y_tipo.csv", index=False)
    df_eventos.to_csv(output_dir / f"{stem}_eventos.csv", index=False)
    if not por_jugador.empty:
        por_jugador.to_csv(output_dir / f"{stem}_por_jugador.csv", index=False)
        por_jugador_tipo.to_csv(output_dir / f"{stem}_por_jugador_y_tipo.csv", index=False)

    print("\n=== Estadisticas de apoyos ===")
    print(f"Frames totales: {total_frames:,}")
    print(f"Frames con apoyo: {total_frames_apoyo:,} ({total_frames_apoyo / total_frames * 100:.2f}%)")
    print(f"Eventos de apoyo: {total_eventos_apoyo:,}")
    print(f"Jugadas totales: {total_jugadas:,}")
    print(f"Jugadas con apoyo: {jugadas_con_apoyo:,}")
    print(f"Media de eventos de apoyo por jugada: {total_eventos_apoyo / max(total_jugadas, 1):.2f}")
    if "duracion_ms" in df_eventos.columns:
        print(f"Duracion media de apoyo: {df_eventos['duracion_ms'].mean():.1f} ms")

    print("\nEventos de apoyo por tipo:")
    print(por_tipo.to_string(index=False))

    if not por_jugador.empty:
        print("\nTop jugadores por eventos de apoyo:")
        print(por_jugador.head(15).to_string(index=False))

        print("\nTop jugador-tipo:")
        print(por_jugador_tipo.head(20).to_string(index=False))

    print(f"\nCSV de estadisticas guardados en: {output_dir.as_posix()}")
    return {
        "por_tipo": por_tipo,
        "por_jugada": por_jugada,
        "por_jugada_tipo": por_jugada_tipo,
        "por_jugador": por_jugador,
        "por_jugador_tipo": por_jugador_tipo,
        "eventos": df_eventos,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Genera videos de pitch control con apoyos para probar un partido concreto."
    )
    parser.add_argument("match_id", help="ID del partido, por ejemplo 1003.")
    parser.add_argument("--input", type=Path, default=None, help="Ruta exacta al .pkl con presion si no quieres buscar por match_id.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Carpeta donde guardar los videos.")
    parser.add_argument("--max-videos", type=int, default=None, help="Limita cuantas jugadas exportar.")
    parser.add_argument("--intervalo-id", type=int, default=None, help="Exporta solo una jugada concreta.")
    parser.add_argument(
        "--min-frames-poseedor-mi-equipo",
        type=int,
        default=0,
        help="Solo exporta jugadas donde tu equipo tenga al menos N frames como poseedor. Por defecto no filtra.",
    )
    parser.add_argument("--frame-skip", type=int, default=1, help="Exporta 1 de cada N frames.")
    parser.add_argument("--fps", type=int, default=None, help="FPS del video. Por defecto usa 4/frame_skip.")
    parser.add_argument("--mi-team-id", type=int, default=12987, help="Team ID de tu equipo.")
    args = parser.parse_args()

    input_path = args.input if args.input is not None else buscar_df_tracking_presion(args.match_id)
    print(f"Cargando dataframe con apoyos y presion: {input_path.as_posix()}")
    df = pd.read_pickle(input_path)
    df = filtrar_jugadas_por_poseedor_mi_equipo(
        df,
        mi_team_id=args.mi_team_id,
        min_frames=args.min_frames_poseedor_mi_equipo,
        intervalo_id=args.intervalo_id,
    )

    if "tipo_apoyo" not in df.columns:
        print("Aviso: el dataframe no tiene tipo_apoyo. Se generaran videos normales sin apoyos.")
    else:
        resumen_estadisticas_apoyos(df, args.match_id, mi_team_id=args.mi_team_id)

    if "indice_presion_poseedor" not in df.columns:
        print("Aviso: el dataframe no tiene indice_presion_poseedor. La leyenda no mostrara presion.")

    info = cargar_info_partido(args.match_id)
    rutas = export_pitch_control_videos_partido(
        df,
        output_dir=args.output_dir,
        field_length=info["largo_m"],
        field_width=info["ancho_m"],
        frame_skip=args.frame_skip,
        fps=args.fps,
        max_videos=args.max_videos,
        mi_team_id=args.mi_team_id,
        pintar_apoyos=True,
    )

    print("Videos generados:")
    for ruta in rutas:
        print(ruta)


if __name__ == "__main__":
    main()
