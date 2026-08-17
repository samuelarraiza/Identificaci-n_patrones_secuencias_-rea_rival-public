from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from mplsoccer import Pitch

try:
    import imageio_ffmpeg

    mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass


TRACKING_FPS = 4
REACTION_TIME = 0.7
V_MAX = 5.5
N_GRID_X = 60
N_GRID_Y = 38

PITCH_CONTROL_COLOR_LOCAL = "#E10600"
PITCH_CONTROL_COLOR_VISITANTE = "#5F666F"
COLOR_POSEEDOR = "#F5FF00"

COLOR_APOYO_SEGURIDAD = "#00E5FF"
COLOR_APOYO_CONTINUIDAD = "#FF7A00"
COLOR_APOYO_PROGRESION = "#39FF14"
COLOR_APOYO_SUPERACION = "#FF2D95"

COLORES_APOYOS = {
    "seguridad": COLOR_APOYO_SEGURIDAD,
    "continuidad": COLOR_APOYO_CONTINUIDAD,
    "progresion": COLOR_APOYO_PROGRESION,
    "progresión": COLOR_APOYO_PROGRESION,
    "superacion": COLOR_APOYO_SUPERACION,
    "superación": COLOR_APOYO_SUPERACION,
}

COLOR_LINEAS_RIVAL = "#111111"
COLOR_PRESION_LEYENDA = "#111111"

PC_COL_MATCH_ID = "match_id"
PC_COL_FRAME = "frame"
PC_COL_PERIOD = "period"
PC_COL_TEAM = "team_id"
PC_COL_PLAYER = "player_id"
PC_COL_X = "x_m"
PC_COL_Y = "y_m"
PC_COL_SPEED = "velocidad_m_s"
PC_COL_DIR_RAD = "direccion_rad"
PC_COL_BALL_X = "ball_x_m"
PC_COL_BALL_Y = "ball_y_m"
PC_COL_POSEEDOR = "poseedor"
PC_COL_MATCH_TIME = "match_time"
PC_COL_INDICE_PRESION = "indice_presion_poseedor"
PC_COL_CATEGORIA_PRESION = "categoria_presion_poseedor"


def mismo_team_id(serie, team_id):
    serie_num = pd.to_numeric(serie, errors="coerce")
    team_num = pd.to_numeric(pd.Series([team_id]), errors="coerce").iloc[0]
    if pd.notna(team_num):
        return serie_num.eq(team_num)
    return serie.astype(str).eq(str(team_id))


def normalizar_tipo_apoyo(tipo):
    if pd.isna(tipo):
        return "no"
    tipo_norm = str(tipo).strip().lower()
    if tipo_norm in {"", "nan", "none"}:
        return "no"
    return tipo_norm


def crear_cmap_equipo():
    return LinearSegmentedColormap.from_list(
        "pitch_control_soft",
        [
            (0.00, PITCH_CONTROL_COLOR_VISITANTE),
            (0.30, PITCH_CONTROL_COLOR_VISITANTE),
            (0.41, "#b7b7b7"),
            (0.50, "#d9d9d9"),
            (0.59, "#b7b7b7"),
            (0.70, PITCH_CONTROL_COLOR_LOCAL),
            (1.00, PITCH_CONTROL_COLOR_LOCAL),
        ],
    )


def build_pitch_grid(field_length=102.0, field_width=64.0, n_grid_x=N_GRID_X, n_grid_y=N_GRID_Y):
    x = np.linspace(0, field_length, n_grid_x)
    y = np.linspace(0, field_width, n_grid_y)
    grid_x, grid_y = np.meshgrid(x, y)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    return grid_x, grid_y, points


def arrival_times_to_points_inercial(players_df, points, reaction_time=REACTION_TIME, v_max=V_MAX):
    if len(players_df) == 0:
        return np.empty((0, len(points)))

    x = players_df[PC_COL_X].to_numpy(float)
    y = players_df[PC_COL_Y].to_numpy(float)
    speed = players_df[PC_COL_SPEED].fillna(0).to_numpy(float)
    direction = players_df[PC_COL_DIR_RAD].fillna(0).to_numpy(float)

    vx = speed * np.cos(direction)
    vy = speed * np.sin(direction)
    react_pos = np.column_stack([x + vx * reaction_time, y + vy * reaction_time])

    diff = react_pos[:, np.newaxis, :] - points[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=2)
    return reaction_time + (distances / v_max)


def compute_pitch_control_one_frame(frame_df, local_team, visitante_team, grid_shape, grid_points):
    if frame_df is None or frame_df.empty:
        return None

    frame_df = frame_df.dropna(subset=[PC_COL_X, PC_COL_Y, PC_COL_TEAM]).copy()
    if frame_df.empty:
        return None

    local_df = frame_df[mismo_team_id(frame_df[PC_COL_TEAM], local_team)].copy()
    visitante_df = frame_df[mismo_team_id(frame_df[PC_COL_TEAM], visitante_team)].copy()

    if local_df.empty or visitante_df.empty:
        p_local = None
    else:
        local_times = arrival_times_to_points_inercial(local_df, grid_points)
        visitante_times = arrival_times_to_points_inercial(visitante_df, grid_points)
        control_diff = visitante_times.min(axis=0) - local_times.min(axis=0)
        p_local = 1 / (1 + np.exp(-8 * control_diff))

    ball_x = frame_df[PC_COL_BALL_X].dropna().iloc[0] if frame_df[PC_COL_BALL_X].notna().any() else np.nan
    ball_y = frame_df[PC_COL_BALL_Y].dropna().iloc[0] if frame_df[PC_COL_BALL_Y].notna().any() else np.nan
    poseedor_df = frame_df[frame_df[PC_COL_POSEEDOR].eq(1)].copy() if PC_COL_POSEEDOR in frame_df.columns else pd.DataFrame()

    return {
        "frame_df": frame_df,
        "control_prob_local": None if p_local is None else p_local.reshape(grid_shape),
        "local_players": local_df,
        "visitante_players": visitante_df,
        "poseedor_df": poseedor_df,
        "ball_x": ball_x,
        "ball_y": ball_y,
    }


def format_match_clock(raw_time_ms, period_value):
    if pd.isna(raw_time_ms):
        return "00:00"
    total_seconds = int(float(raw_time_ms) / 1000)
    if pd.notna(period_value) and int(period_value) == 1 and total_seconds < 45 * 60:
        total_seconds += 45 * 60
    return f"{total_seconds // 60:02d}:{total_seconds % 60:02d}"


def formatear_presion_poseedor(poseedor_df):
    if poseedor_df is None or poseedor_df.empty or PC_COL_INDICE_PRESION not in poseedor_df.columns:
        return None

    poseedor = poseedor_df.iloc[0]
    indice = pd.to_numeric(pd.Series([poseedor.get(PC_COL_INDICE_PRESION)]), errors="coerce").iloc[0]
    if pd.isna(indice):
        return None

    categoria = poseedor.get(PC_COL_CATEGORIA_PRESION, np.nan)
    categoria_txt = str(categoria).strip() if pd.notna(categoria) else "sin categoria"
    return f"Presion poseedor: {categoria_txt} ({indice:.2f})"


def draw_custom_legends(ax, texto_presion=None, mostrar_apoyos=True):
    local_handle = Line2D(
        [0], [0], marker="o", linestyle="None", markerfacecolor=PITCH_CONTROL_COLOR_LOCAL,
        markeredgecolor="white", markeredgewidth=1.8, markersize=11,
    )
    visitante_handle = Line2D(
        [0], [0], marker="o", linestyle="None", markerfacecolor=PITCH_CONTROL_COLOR_VISITANTE,
        markeredgecolor="white", markeredgewidth=1.8, markersize=11,
    )
    poseedor_handle = Line2D(
        [0], [0], marker="o", linestyle="None", markerfacecolor="none",
        markeredgecolor=COLOR_POSEEDOR, markeredgewidth=3.0, markersize=13,
    )
    balon_outer = Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="white", markeredgecolor="black", markeredgewidth=2.0, markersize=11)
    balon_inner = Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="black", markeredgecolor="black", markersize=4.0)

    handles = [local_handle, visitante_handle, poseedor_handle, (balon_outer, balon_inner)]
    labels = ["MiEquipo", "Rival", "Poseedor", "Balon"]

    if texto_presion:
        presion_handle = Line2D(
            [0], [0], marker="s", linestyle="None", markerfacecolor="white",
            markeredgecolor=COLOR_PRESION_LEYENDA, markeredgewidth=1.8, markersize=10,
        )
        handles.append(presion_handle)
        labels.append(texto_presion)

    if mostrar_apoyos:
        apoyos_leyenda = [
            ("Apoyo seguridad", COLOR_APOYO_SEGURIDAD),
            ("Apoyo continuidad", COLOR_APOYO_CONTINUIDAD),
            ("Apoyo progresion", COLOR_APOYO_PROGRESION),
            ("Apoyo superacion", COLOR_APOYO_SUPERACION),
        ]
        for label, color in apoyos_leyenda:
            handle = Line2D(
                [0], [0], marker="o", linestyle="None", markerfacecolor="none",
                markeredgecolor=color, markeredgewidth=3.0, markersize=12,
            )
            handles.append(handle)
            labels.append(label)

    ax.legend(
        handles=handles,
        labels=labels,
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="upper left",
        bbox_to_anchor=(1.01, 1.00),
        borderaxespad=0.0,
        frameon=True,
        framealpha=0.95,
        fontsize=9,
    )


def inferir_equipos_y_nombres(df_intervalo, df_global=None, df_lineups_ref=None, mi_team_id=None):
    fuentes = []
    if df_intervalo is not None and not df_intervalo.empty:
        fuentes.append(df_intervalo)
    if df_global is not None and not df_global.empty:
        fuentes.append(df_global)

    equipos = pd.DataFrame(columns=[PC_COL_TEAM, "team_name"])
    for fuente in fuentes:
        if PC_COL_TEAM not in fuente.columns:
            continue
        cols = [PC_COL_TEAM]
        if "team_name" in fuente.columns:
            cols.append("team_name")
        tmp = fuente[cols].dropna(subset=[PC_COL_TEAM]).drop_duplicates(PC_COL_TEAM).copy()
        if "team_name" not in tmp.columns:
            tmp["team_name"] = np.nan
        equipos = pd.concat([equipos, tmp], ignore_index=True).drop_duplicates(PC_COL_TEAM, keep="first")
        if len(equipos) >= 2:
            break

    if len(equipos) < 2 and df_lineups_ref is not None and not df_lineups_ref.empty and {"team_id", "team_full_name"}.issubset(df_lineups_ref.columns):
        tmp = (
            df_lineups_ref[["team_id", "team_full_name"]]
            .dropna(subset=["team_id"])
            .drop_duplicates("team_id")
            .rename(columns={"team_id": PC_COL_TEAM, "team_full_name": "team_name"})
        )
        equipos = pd.concat([equipos, tmp], ignore_index=True).drop_duplicates(PC_COL_TEAM, keep="first")

    equipos[PC_COL_TEAM] = pd.to_numeric(equipos[PC_COL_TEAM], errors="coerce")
    equipos = equipos.dropna(subset=[PC_COL_TEAM]).drop_duplicates(PC_COL_TEAM).sort_values(PC_COL_TEAM)
    if len(equipos) < 2:
        raise ValueError(
            "No se han detectado dos equipos. Revisa team_id en el dataframe usado para exportar videos."
        )

    mi_team_num = pd.to_numeric(pd.Series([mi_team_id]), errors="coerce").iloc[0] if mi_team_id is not None else np.nan
    if pd.notna(mi_team_num) and equipos[PC_COL_TEAM].eq(mi_team_num).any():
        local_row = equipos[equipos[PC_COL_TEAM].eq(mi_team_num)].iloc[0]
        visitante_row = equipos[~equipos[PC_COL_TEAM].eq(mi_team_num)].iloc[0]
    else:
        local_row = equipos.iloc[0]
        visitante_row = equipos.iloc[1]

    local_team = local_row[PC_COL_TEAM]
    visitante_team = visitante_row[PC_COL_TEAM]
    local_name = local_row["team_name"] if pd.notna(local_row["team_name"]) else "Mi equipo"
    visitante_name = visitante_row["team_name"] if pd.notna(visitante_row["team_name"]) else "Rival"
    return local_team, visitante_team, local_name, visitante_name


def dibujar_apoyos(ax, frame_df, mi_team_id=None):
    if "tipo_apoyo" not in frame_df.columns:
        return False

    apoyos_df = frame_df.copy()
    if mi_team_id is not None and PC_COL_TEAM in apoyos_df.columns:
        apoyos_df = apoyos_df[mismo_team_id(apoyos_df[PC_COL_TEAM], mi_team_id)].copy()
    apoyos_df["__tipo_apoyo_norm"] = apoyos_df["tipo_apoyo"].apply(normalizar_tipo_apoyo)
    apoyos_df = apoyos_df[apoyos_df["__tipo_apoyo_norm"].isin(COLORES_APOYOS)].copy()
    if apoyos_df.empty:
        return False

    edgecolors = apoyos_df["__tipo_apoyo_norm"].map(COLORES_APOYOS)
    ax.scatter(
        apoyos_df[PC_COL_X],
        apoyos_df[PC_COL_Y],
        s=390,
        facecolors="none",
        edgecolors=edgecolors,
        linewidths=3.0,
        zorder=5,
    )
    return True


def dibujar_lineas_defensivas_rival(ax, frame_df, rival_team_id):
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
            color=COLOR_LINEAS_RIVAL,
            linewidth=2.6,
            alpha=0.85,
            zorder=2,
        )


def export_pitch_control_video_jugada(
    df,
    intervalo_area_id=None,
    output_dir="videos_pitch_control_jugadas_area",
    field_length=102.0,
    field_width=64.0,
    frame_skip=1,
    fps=None,
    dpi=120,
    figsize=(12, 7),
    df_lineups_ref=None,
    mi_team_id=None,
    intervalo_col="intervalo_area_id",
    pintar_apoyos=True,
):
    required = [
        PC_COL_MATCH_ID, PC_COL_FRAME, PC_COL_PERIOD, PC_COL_TEAM, PC_COL_PLAYER, PC_COL_X, PC_COL_Y,
        PC_COL_SPEED, PC_COL_DIR_RAD, PC_COL_BALL_X, PC_COL_BALL_Y, PC_COL_MATCH_TIME,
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
        video_name = f"pitch_control_match_{match_id}.mp4"
    else:
        video_name = f"pitch_control_match_{match_id}_intervalo_{int(intervalo_area_id)}.mp4"
    output_path = output_dir / video_name

    pitch = Pitch(
        pitch_type="custom",
        pitch_length=field_length,
        pitch_width=field_width,
        pitch_color="#f4f4f4",
        line_color="black",
        linewidth=2,
    )
    cmap_custom = crear_cmap_equipo()
    writer = FFMpegWriter(fps=fps, metadata=dict(title=f"Pitch Control {match_id}", artist="TFG"))

    fig, ax = pitch.draw(figsize=figsize)
    fig.subplots_adjust(top=0.88, right=0.78, bottom=0.06)

    _, grid_y, grid_points = build_pitch_grid(field_length, field_width)
    grid_shape = grid_y.shape

    cols_necesarias = [
        c for c in [
            PC_COL_FRAME, PC_COL_PERIOD, PC_COL_PLAYER, PC_COL_TEAM, PC_COL_X, PC_COL_Y,
            PC_COL_SPEED, PC_COL_DIR_RAD, PC_COL_BALL_X, PC_COL_BALL_Y, PC_COL_MATCH_TIME,
            PC_COL_POSEEDOR, "player_name", "team_name", "tipo_apoyo", "linea_id_smooth",
            PC_COL_INDICE_PRESION, PC_COL_CATEGORIA_PRESION,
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

            ax.clear()
            pitch.draw(ax=ax)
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
                    alpha=0.85,
                    interpolation="bilinear",
                    zorder=0,
                )

            dibujar_lineas_defensivas_rival(ax, frame_df, visitante_team)

            raw_time = frame_df[PC_COL_MATCH_TIME].iloc[0] if PC_COL_MATCH_TIME in frame_df.columns else np.nan
            period_value = frame_df[PC_COL_PERIOD].iloc[0] if PC_COL_PERIOD in frame_df.columns else np.nan
            clock_text = format_match_clock(raw_time, period_value)

            ax.text(
                0.5, 1.07, f"{local_name} vs {visitante_name}",
                transform=ax.transAxes, ha="center", va="center", fontsize=14, fontweight="bold",
                color="black", bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="black", alpha=0.95),
                zorder=30, clip_on=False,
            )
            ax.text(
                0.5, 1.00, clock_text,
                transform=ax.transAxes, ha="center", va="center", fontsize=12, fontweight="bold",
                color="black", bbox=dict(boxstyle="round,pad=0.25", facecolor="#f3f3f3", edgecolor="black", alpha=0.95),
                zorder=30, clip_on=False,
            )

            if not local_df.empty:
                ax.scatter(local_df[PC_COL_X], local_df[PC_COL_Y], s=200, color=PITCH_CONTROL_COLOR_LOCAL,
                           edgecolor="white", linewidth=1.8, zorder=3)
            if not visitante_df.empty:
                ax.scatter(visitante_df[PC_COL_X], visitante_df[PC_COL_Y], s=200, color=PITCH_CONTROL_COLOR_VISITANTE,
                           edgecolor="white", linewidth=1.8, zorder=3)
            if local_df.empty and visitante_df.empty:
                ax.scatter(frame_df[PC_COL_X], frame_df[PC_COL_Y], s=180, color="gray",
                           edgecolor="white", linewidth=1.5, zorder=3)

            if pintar_apoyos:
                dibujar_apoyos(ax, frame_df, mi_team_id=mi_team_id)

            if not poseedor_df.empty:
                ax.scatter(poseedor_df[PC_COL_X], poseedor_df[PC_COL_Y], s=360, facecolors="none",
                           edgecolors=COLOR_POSEEDOR, linewidths=2.8, zorder=6)

            if pd.notna(result["ball_x"]) and pd.notna(result["ball_y"]):
                bx, by = result["ball_x"], result["ball_y"]
                ax.scatter(bx, by, s=110, color="white", edgecolor="black", linewidth=1.5, zorder=7)
                ax.scatter(bx, by, s=24, color="black", zorder=8)

                if not poseedor_df.empty and "player_name" in poseedor_df.columns:
                    nombre_poseedor = str(poseedor_df.iloc[0]["player_name"])
                    ax.text(
                        bx, by + 2.5, nombre_poseedor,
                        ha="center", va="bottom", fontsize=9, fontweight="bold", color="black",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="black", alpha=0.9),
                        zorder=9,
                    )

            texto_presion = formatear_presion_poseedor(poseedor_df)
            draw_custom_legends(ax, texto_presion=texto_presion, mostrar_apoyos=pintar_apoyos)
            writer.grab_frame()

    plt.close(fig)
    return str(output_path)


def export_pitch_control_videos_partido(
    df,
    output_dir="videos_pitch_control_jugadas_area",
    field_length=102.0,
    field_width=64.0,
    frame_skip=1,
    fps=None,
    dpi=120,
    figsize=(12, 7),
    max_videos=None,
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
        ruta = export_pitch_control_video_jugada(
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
