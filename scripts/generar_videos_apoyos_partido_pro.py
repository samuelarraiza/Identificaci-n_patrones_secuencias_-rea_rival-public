from pathlib import Path
import argparse
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap
from mplsoccer import Pitch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generar_videos_apoyos_partido import (
    OUTPUT_DIR,
    buscar_df_tracking_presion,
    cargar_info_partido,
    filtrar_jugadas_por_poseedor_mi_equipo,
    resumen_estadisticas_apoyos,
)
from scripts.video_pitch_control_utils import (
    PC_COL_BALL_X,
    PC_COL_BALL_Y,
    PC_COL_CATEGORIA_PRESION,
    PC_COL_DIR_RAD,
    PC_COL_FRAME,
    PC_COL_INDICE_PRESION,
    PC_COL_MATCH_ID,
    PC_COL_MATCH_TIME,
    PC_COL_PERIOD,
    PC_COL_PLAYER,
    PC_COL_POSEEDOR,
    PC_COL_SPEED,
    PC_COL_TEAM,
    PC_COL_X,
    PC_COL_Y,
    TRACKING_FPS,
    build_pitch_grid,
    compute_pitch_control_one_frame,
    format_match_clock,
    formatear_presion_poseedor,
    inferir_equipos_y_nombres,
    mismo_team_id,
    normalizar_tipo_apoyo,
)

try:
    import imageio_ffmpeg

    mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass


OUTPUT_DIR_PRO = OUTPUT_DIR.parent / f"{OUTPUT_DIR.name}_pro"

CANVAS_BG = "#0D1421"
PITCH_BG = "#DCE3ED"
PITCH_LINE = "#EEF4FF"
GRID_LINE = "#A8B4C7"

COLOR_LOCAL = "#E56F2D"
COLOR_VISITANTE = "#2F6BFF"
COLOR_NEUTRO = "#E7ECF3"
COLOR_POSEEDOR = "#F3D24F"
COLOR_BALL = "#111827"

COLOR_APOYO_SEGURIDAD = "#00B8D9"
COLOR_APOYO_CONTINUIDAD = "#F59E0B"
COLOR_APOYO_PROGRESION = "#22C55E"
COLOR_APOYO_SUPERACION = "#E11D8A"

COLORES_APOYOS_PRO = {
    "seguridad": COLOR_APOYO_SEGURIDAD,
    "continuidad": COLOR_APOYO_CONTINUIDAD,
    "progresion": COLOR_APOYO_PROGRESION,
    "progresión": COLOR_APOYO_PROGRESION,
    "superacion": COLOR_APOYO_SUPERACION,
    "superación": COLOR_APOYO_SUPERACION,
}


def crear_cmap_equipo_pro():
    return LinearSegmentedColormap.from_list(
        "pitch_control_pro",
        [
            (0.00, COLOR_VISITANTE),
            (0.30, "#5F6F9A"),
            (0.48, COLOR_NEUTRO),
            (0.52, COLOR_NEUTRO),
            (0.70, "#ECA178"),
            (1.00, COLOR_LOCAL),
        ],
    )


def limpiar_axes_pro(ax, pitch, field_length, field_width):
    ax.clear()
    pitch.draw(ax=ax)
    ax.set_xlim(0, field_length)
    ax.set_ylim(0, field_width)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("C")
    ax.autoscale(False)
    ax.set_axis_off()
    for spine in ax.spines.values():
        spine.set_visible(False)


def dibujar_lineas_campo_pro(ax, field_length, field_width):
    color = PITCH_LINE
    shadow = "#0B1320"
    lw = 2.2
    shadow_lw = 3.4
    z = 3

    def plot_line(x, y):
        ax.plot(x, y, color=shadow, linewidth=shadow_lw, alpha=0.55, zorder=z, solid_capstyle="round")
        ax.plot(x, y, color=color, linewidth=lw, alpha=0.96, zorder=z + 0.1, solid_capstyle="round")

    def add_circle(x, y, radius):
        for edgecolor, linewidth, alpha, zo in [
            (shadow, shadow_lw, 0.55, z),
            (color, lw, 0.96, z + 0.1),
        ]:
            ax.add_patch(
                plt.Circle(
                    (x, y),
                    radius,
                    fill=False,
                    edgecolor=edgecolor,
                    linewidth=linewidth,
                    alpha=alpha,
                    zorder=zo,
                )
            )

    box_w = min(40.32, field_width * 0.82)
    box_y0 = (field_width - box_w) / 2
    small_w = min(18.32, field_width * 0.38)
    small_y0 = (field_width - small_w) / 2
    penalty_depth = min(16.5, field_length * 0.18)
    small_depth = min(5.5, field_length * 0.08)

    plot_line([0, field_length, field_length, 0, 0], [0, 0, field_width, field_width, 0])
    plot_line([field_length / 2, field_length / 2], [0, field_width])
    add_circle(field_length / 2, field_width / 2, min(9.15, field_width * 0.15))
    ax.scatter([field_length / 2], [field_width / 2], s=18, color=color, edgecolor=shadow, linewidth=1.0, zorder=z + 0.2)

    for side in [0, field_length]:
        direction = 1 if side == 0 else -1
        x_pen = side + direction * penalty_depth
        x_small = side + direction * small_depth
        plot_line([side, x_pen, x_pen, side], [box_y0, box_y0, box_y0 + box_w, box_y0 + box_w])
        plot_line([side, x_small, x_small, side], [small_y0, small_y0, small_y0 + small_w, small_y0 + small_w])
        spot_x = side + direction * min(11.0, field_length * 0.11)
        ax.scatter([spot_x], [field_width / 2], s=18, color=color, edgecolor=shadow, linewidth=1.0, zorder=z + 0.2)


def dibujar_chip(ax, x, y, label, color, hollow=False, width=None):
    marker = "o"
    facecolor = "none" if hollow else color
    ax.scatter(
        [x],
        [y],
        s=72,
        marker=marker,
        facecolors=facecolor,
        edgecolors=color,
        linewidths=2.0 if hollow else 1.0,
        transform=ax.transAxes,
        zorder=60,
        clip_on=False,
    )
    ax.text(
        x + 0.018,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="semibold",
        color="#111827",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="white",
            edgecolor="#D1D5DB",
            linewidth=0.8,
            alpha=0.92,
        ),
        zorder=59,
        clip_on=False,
    )


def dibujar_hud_pro(
    ax,
    local_name,
    visitante_name,
    clock_text,
    texto_presion=None,
    mostrar_apoyos=True,
):
    ax.text(
        0.012,
        1.055,
        f"{local_name}  vs  {visitante_name}",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="white",
        zorder=70,
        clip_on=False,
    )
    ax.text(
        0.988,
        1.055,
        clock_text,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="white",
        bbox=dict(
            boxstyle="round,pad=0.34",
            facecolor="#172033",
            edgecolor="#344057",
            linewidth=0.9,
            alpha=0.98,
        ),
        zorder=70,
        clip_on=False,
    )

    if texto_presion:
        ax.text(
            0.50,
            1.055,
            texto_presion,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="semibold",
            color="#E5E7EB",
            bbox=dict(
                boxstyle="round,pad=0.34",
                facecolor="#111827",
                edgecolor="#4B5563",
                linewidth=0.8,
                alpha=0.95,
            ),
            zorder=70,
            clip_on=False,
        )

    dibujar_chip(ax, 0.015, -0.052, "MiEquipo", COLOR_LOCAL)
    dibujar_chip(ax, 0.145, -0.052, "Rival", COLOR_VISITANTE)
    dibujar_chip(ax, 0.265, -0.052, "Poseedor", COLOR_POSEEDOR, hollow=True)
    dibujar_chip(ax, 0.410, -0.052, "Balon", COLOR_BALL)

    if mostrar_apoyos:
        dibujar_chip(ax, 0.548, -0.052, "Seguridad", COLOR_APOYO_SEGURIDAD, hollow=True)
        dibujar_chip(ax, 0.686, -0.052, "Continuidad", COLOR_APOYO_CONTINUIDAD, hollow=True)
        dibujar_chip(ax, 0.838, -0.052, "Progresion", COLOR_APOYO_PROGRESION, hollow=True)
        dibujar_chip(ax, 0.965, -0.052, "Superacion", COLOR_APOYO_SUPERACION, hollow=True)


def dibujar_apoyos_pro(ax, frame_df, mi_team_id=None):
    if "tipo_apoyo" not in frame_df.columns:
        return False

    apoyos_df = frame_df.copy()
    if mi_team_id is not None and PC_COL_TEAM in apoyos_df.columns:
        apoyos_df = apoyos_df[mismo_team_id(apoyos_df[PC_COL_TEAM], mi_team_id)].copy()
    apoyos_df["__tipo_apoyo_norm"] = apoyos_df["tipo_apoyo"].apply(normalizar_tipo_apoyo)
    apoyos_df = apoyos_df[apoyos_df["__tipo_apoyo_norm"].isin(COLORES_APOYOS_PRO)].copy()
    if apoyos_df.empty:
        return False

    edgecolors = apoyos_df["__tipo_apoyo_norm"].map(COLORES_APOYOS_PRO)
    ax.scatter(
        apoyos_df[PC_COL_X],
        apoyos_df[PC_COL_Y],
        s=430,
        facecolors="none",
        edgecolors=edgecolors,
        linewidths=3.2,
        alpha=0.95,
        zorder=8,
    )
    return True


def dibujar_lineas_defensivas_rival_pro(ax, frame_df, rival_team_id):
    if "linea_id_smooth" not in frame_df.columns:
        return

    df_rival = frame_df[
        mismo_team_id(frame_df[PC_COL_TEAM], rival_team_id)
        & frame_df["linea_id_smooth"].notna()
    ].copy()
    if df_rival.empty:
        return

    df_rival["linea_id_smooth"] = df_rival["linea_id_smooth"].round().astype(int)
    for linea_id, df_linea in df_rival.groupby("linea_id_smooth"):
        if linea_id <= 0 or len(df_linea) < 2:
            continue
        df_linea = df_linea.sort_values(PC_COL_Y)
        ax.plot(
            df_linea[PC_COL_X].to_numpy(float),
            df_linea[PC_COL_Y].to_numpy(float),
            color="#111827",
            linewidth=2.2,
            alpha=0.72,
            zorder=4,
        )


def dibujar_jugadores_pro(ax, local_df, visitante_df, frame_df):
    if not local_df.empty:
        ax.scatter(
            local_df[PC_COL_X],
            local_df[PC_COL_Y],
            s=178,
            color=COLOR_LOCAL,
            edgecolor="#111827",
            linewidth=1.1,
            zorder=6,
        )
    if not visitante_df.empty:
        ax.scatter(
            visitante_df[PC_COL_X],
            visitante_df[PC_COL_Y],
            s=235,
            color="#0B1320",
            edgecolor="#0B1320",
            linewidth=1.0,
            alpha=0.95,
            zorder=5.8,
        )
        ax.scatter(
            visitante_df[PC_COL_X],
            visitante_df[PC_COL_Y],
            s=178,
            color=COLOR_VISITANTE,
            edgecolor="white",
            linewidth=1.35,
            zorder=6,
        )
    if local_df.empty and visitante_df.empty:
        ax.scatter(
            frame_df[PC_COL_X],
            frame_df[PC_COL_Y],
            s=170,
            color="#6B7280",
            edgecolor="#111827",
            linewidth=1.0,
            zorder=6,
        )


def export_pitch_control_video_jugada_pro(
    df,
    intervalo_area_id=None,
    output_dir=OUTPUT_DIR_PRO,
    field_length=102.0,
    field_width=64.0,
    frame_skip=1,
    fps=None,
    dpi=130,
    figsize=(13.6, 8.0),
    df_lineups_ref=None,
    mi_team_id=None,
    intervalo_col="intervalo_area_id",
    pintar_apoyos=True,
):
    required = [
        PC_COL_MATCH_ID,
        PC_COL_FRAME,
        PC_COL_PERIOD,
        PC_COL_TEAM,
        PC_COL_PLAYER,
        PC_COL_X,
        PC_COL_Y,
        PC_COL_SPEED,
        PC_COL_DIR_RAD,
        PC_COL_BALL_X,
        PC_COL_BALL_Y,
        PC_COL_MATCH_TIME,
    ]
    faltan = [c for c in required if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas necesarias para exportar video: {faltan}")

    if intervalo_area_id is not None and intervalo_col in df.columns:
        match_df = df[df[intervalo_col].eq(intervalo_area_id)].copy()
    else:
        match_df = df.copy()
    if match_df.empty:
        raise ValueError(f"No hay datos para {intervalo_col}={intervalo_area_id}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    match_id = int(match_df[PC_COL_MATCH_ID].dropna().iloc[0])
    local_team, visitante_team, local_name, visitante_name = inferir_equipos_y_nombres(
        match_df,
        df_global=df,
        df_lineups_ref=df_lineups_ref,
        mi_team_id=mi_team_id,
    )

    match_df[PC_COL_TEAM] = pd.to_numeric(match_df[PC_COL_TEAM], errors="coerce")
    match_df = match_df.dropna(subset=[PC_COL_TEAM]).copy()
    match_df = match_df.sort_values([PC_COL_PERIOD, PC_COL_FRAME, PC_COL_PLAYER]).reset_index(drop=True)

    frames = list(
        match_df[[PC_COL_PERIOD, PC_COL_FRAME]]
        .dropna()
        .drop_duplicates()
        .sort_values([PC_COL_PERIOD, PC_COL_FRAME])
        .itertuples(index=False, name=None)
    )[::frame_skip]
    if len(frames) == 0:
        raise ValueError("No hay frames disponibles para exportar.")

    if fps is None:
        fps = max(1, int(round(TRACKING_FPS / frame_skip)))

    if intervalo_area_id is None:
        video_name = f"pitch_control_pro_match_{match_id}.mp4"
    else:
        video_name = f"pitch_control_pro_match_{match_id}_intervalo_{int(intervalo_area_id)}.mp4"
    output_path = output_dir / video_name

    pitch = Pitch(
        pitch_type="custom",
        pitch_length=field_length,
        pitch_width=field_width,
        pitch_color=PITCH_BG,
        line_color=PITCH_LINE,
        linewidth=1.8,
    )
    cmap_custom = crear_cmap_equipo_pro()
    writer = FFMpegWriter(fps=fps, metadata=dict(title=f"Pitch Control Pro {match_id}", artist="TFG"))

    fig, ax = pitch.draw(figsize=figsize)
    fig.set_facecolor(CANVAS_BG)
    fig.subplots_adjust(left=0.035, right=0.965, bottom=0.095, top=0.895)

    grid_x, grid_y, grid_points = build_pitch_grid(field_length, field_width)
    grid_shape = grid_y.shape

    cols_necesarias = [
        c
        for c in [
            PC_COL_FRAME,
            PC_COL_PERIOD,
            PC_COL_PLAYER,
            PC_COL_TEAM,
            PC_COL_X,
            PC_COL_Y,
            PC_COL_SPEED,
            PC_COL_DIR_RAD,
            PC_COL_BALL_X,
            PC_COL_BALL_Y,
            PC_COL_MATCH_TIME,
            PC_COL_POSEEDOR,
            "player_name",
            "team_name",
            "tipo_apoyo",
            "linea_id_smooth",
            PC_COL_INDICE_PRESION,
            PC_COL_CATEGORIA_PRESION,
        ]
        if c in match_df.columns
    ]
    match_df_light = match_df[cols_necesarias].copy()
    frame_groups = {
        (period_id, frame_id): g.copy()
        for (period_id, frame_id), g in match_df_light.groupby([PC_COL_PERIOD, PC_COL_FRAME], sort=False)
    }

    print(f"Exportando intervalo {intervalo_area_id}: {len(frames)} frames -> {output_path}")

    with writer.saving(fig, str(output_path), dpi=dpi):
        for i, frame_key in enumerate(frames):
            if i % 100 == 0:
                print(f"  frame {i + 1}/{len(frames)}")

            limpiar_axes_pro(ax, pitch, field_length, field_width)
            frame_df = frame_groups.get(frame_key)
            result = compute_pitch_control_one_frame(frame_df, local_team, visitante_team, grid_shape, grid_points)
            if result is None:
                writer.grab_frame()
                continue

            frame_df = result["frame_df"]
            local_df = result["local_players"]
            visitante_df = result["visitante_players"]
            poseedor_df = result["poseedor_df"]

            if result["control_prob_local"] is not None:
                ax.imshow(
                    result["control_prob_local"],
                    extent=[0, field_length, 0, field_width],
                    origin="lower",
                    cmap=cmap_custom,
                    vmin=0,
                    vmax=1,
                    alpha=0.58,
                    interpolation="bilinear",
                    zorder=0,
                )
                ax.contour(
                    grid_x,
                    grid_y,
                    result["control_prob_local"],
                    levels=[0.35, 0.5, 0.65],
                    colors=[GRID_LINE, "#7382A7", GRID_LINE],
                    linewidths=[0.7, 1.15, 0.7],
                    alpha=0.55,
                    zorder=1,
                )

            dibujar_lineas_campo_pro(ax, field_length, field_width)
            dibujar_lineas_defensivas_rival_pro(ax, frame_df, visitante_team)

            raw_time = frame_df[PC_COL_MATCH_TIME].iloc[0] if PC_COL_MATCH_TIME in frame_df.columns else np.nan
            period_value = frame_df[PC_COL_PERIOD].iloc[0] if PC_COL_PERIOD in frame_df.columns else np.nan
            clock_text = format_match_clock(raw_time, period_value)

            dibujar_jugadores_pro(ax, local_df, visitante_df, frame_df)

            if pintar_apoyos:
                dibujar_apoyos_pro(ax, frame_df, mi_team_id=mi_team_id)

            if not poseedor_df.empty:
                ax.scatter(
                    poseedor_df[PC_COL_X],
                    poseedor_df[PC_COL_Y],
                    s=345,
                    facecolors="none",
                    edgecolors=COLOR_POSEEDOR,
                    linewidths=3.0,
                    zorder=9,
                )

            if pd.notna(result["ball_x"]) and pd.notna(result["ball_y"]):
                bx, by = result["ball_x"], result["ball_y"]
                ax.scatter(bx, by, s=118, color="white", edgecolor=COLOR_BALL, linewidth=1.4, zorder=10)
                ax.scatter(bx, by, s=24, color=COLOR_BALL, zorder=11)

                if not poseedor_df.empty and "player_name" in poseedor_df.columns:
                    nombre_poseedor = str(poseedor_df.iloc[0]["player_name"])
                    ax.text(
                        bx,
                        by + 2.6,
                        nombre_poseedor,
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                        color="#111827",
                        bbox=dict(
                            boxstyle="round,pad=0.22",
                            facecolor="white",
                            edgecolor="#CBD5E1",
                            linewidth=0.8,
                            alpha=0.94,
                        ),
                        zorder=12,
                    )

            texto_presion = formatear_presion_poseedor(poseedor_df)
            dibujar_hud_pro(
                ax,
                local_name,
                visitante_name,
                clock_text,
                texto_presion=texto_presion,
                mostrar_apoyos=pintar_apoyos,
            )
            writer.grab_frame()

    plt.close(fig)
    return str(output_path)


def export_pitch_control_videos_partido_pro(
    df,
    output_dir=OUTPUT_DIR_PRO,
    field_length=102.0,
    field_width=64.0,
    frame_skip=1,
    fps=None,
    dpi=130,
    figsize=(13.6, 8.0),
    max_videos=2,
    df_lineups_ref=None,
    mi_team_id=None,
    intervalo_col="intervalo_area_id",
    pintar_apoyos=True,
):
    if intervalo_col in df.columns:
        intervalos = sorted(df[intervalo_col].dropna().unique().tolist())
    else:
        intervalos = [None]

    if max_videos is not None:
        intervalos = intervalos[:max_videos]

    rutas = []
    for n, intervalo_id in enumerate(intervalos, start=1):
        print(f"Video {n}/{len(intervalos)}")
        ruta = export_pitch_control_video_jugada_pro(
            df,
            intervalo_area_id=intervalo_id,
            output_dir=output_dir,
            field_length=field_length,
            field_width=field_width,
            frame_skip=frame_skip,
            fps=fps,
            dpi=dpi,
            figsize=figsize,
            df_lineups_ref=df_lineups_ref,
            mi_team_id=mi_team_id,
            intervalo_col=intervalo_col,
            pintar_apoyos=pintar_apoyos,
        )
        rutas.append(ruta)

    return rutas


def main():
    parser = argparse.ArgumentParser(
        description="Genera videos pro de pitch control con apoyos para probar un partido concreto."
    )
    parser.add_argument("match_id", help="ID del partido, por ejemplo 1003.")
    parser.add_argument("--input", type=Path, default=None, help="Ruta exacta al .pkl con presion si no quieres buscar por match_id.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_PRO, help="Carpeta donde guardar los videos.")
    parser.add_argument("--max-videos", type=int, default=2, help="Limita cuantas jugadas exportar. Por defecto 2 para pruebas.")
    parser.add_argument("--all-videos", action="store_true", help="Exporta todas las jugadas.")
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
    rutas = export_pitch_control_videos_partido_pro(
        df,
        output_dir=args.output_dir,
        field_length=info["largo_m"],
        field_width=info["ancho_m"],
        frame_skip=args.frame_skip,
        fps=args.fps,
        max_videos=None if args.all_videos else args.max_videos,
        mi_team_id=args.mi_team_id,
        pintar_apoyos=True,
    )

    print("Videos generados:")
    for ruta in rutas:
        print(ruta)


if __name__ == "__main__":
    main()
