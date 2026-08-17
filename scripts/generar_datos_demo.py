"""Genera un `frontendStats.json` sintetico para poder ver la interfaz.

Este repositorio no incluye datos del club: ni tracking, ni eventos, ni videos,
ni fotos de jugadores. El fichero que consume la web (`web/src/data/frontendStats.json`)
se construye normalmente con `generar_estadisticas_frontend.py` a partir de los
datos de BePro, que no son publicos.

Este script produce un fichero con **exactamente el mismo esquema** pero con
jugadores, rivales y partidos inventados y valores generados al azar, para que
la interfaz se pueda levantar y revisar sin acceso a esos datos.

    python scripts/generar_datos_demo.py

La taxonomia de tipos de jugada y de desenlaces si es la real: es el resultado
del trabajo de clustering, no un dato del club.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SEED = 11

# --- Taxonomia salida del clustering (resultado del TFG, no dato del club) ---
PLAY_TYPES = [
    (0, "centros-abp-izquierda-area-cargada",
     "Centros o ABP por izquierda con area cargada", "Centros / ABP izquierda", "#d60f26",
     "Acciones por izquierda con inicio muy avanzado, pocos pases, area cargada y contexto favorable a duelos o rechaces."),
    (1, "juego-combinativo-derecha",
     "Juego combinativo por derecha", "Combinativo derecha", "#ffffff",
     "Secuencias largas por derecha, con muchos pases encadenados y apoyos de continuidad."),
    (2, "juego-combinativo-izquierda-zona-densa",
     "Juego combinativo por izquierda en zona densa", "Combinativo izquierda densa", "#00004d",
     "Elaboracion por izquierda contra bloque junto, con alta presion sobre el poseedor."),
    (3, "vertical-transiciones-directas",
     "Juego vertical y transiciones directas", "Vertical / transicion", "#c9a845",
     "Pocas acciones, mucha progresion en x y recuperaciones cerca del area rival."),
    (4, "entradas-centrales-duelos-continuidad",
     "Entradas centrales con duelos y continuidad", "Entradas centrales", "#6a0712",
     "Entradas por el carril central, con duelos y apoyos de continuidad para mantener la posesion."),
    (5, "progresiones-elaboradas-izquierda",
     "Progresiones elaboradas que finalizan por izquierda", "Progresiones izquierda", "#f4f1e7",
     "Secuencias largas que arrancan atras y terminan entrando por izquierda."),
    (6, "centros-abp-derecha-centro-area-cargada",
     "Centros o ABP por derecha/centro con area cargada", "Centros / ABP der-centro", "#000026",
     "Centros y balon parado por derecha o centro, con varios rivales dentro del area."),
]

OUTCOMES = [
    "PERDIDA_O_RECUPERACION_RIVAL", "REMATE_SIN_GOL", "CENTRO_SIN_REMATE_O_BALON_PASADO",
    "CONTINUIDAD_SIN_FINALIZACION", "FUERA_DE_JUEGO", "FALTA_RIVAL_PELIGROSA_O_PENALTI",
    "BALON_PARADO_OTRO", "FALTA_COMETIDA_MI_EQUIPO", "GOL",
]
OUTCOME_WEIGHTS = [30, 18, 16, 14, 6, 5, 5, 4, 2]
SUCCESS = {"GOL", "REMATE_SIN_GOL", "FALTA_RIVAL_PELIGROSA_O_PENALTI"}

SUPPORT_TYPES = ["seguridad", "continuidad", "progresion", "superacion"]
ACTION_TYPES = ["pass", "conduccion", "centro", "pase_largo", "balon_dividido",
                "rival_toque", "rival_pase", "perdida", "entrada_area"]

# Plantilla inventada
FIRST = ["Nikolai", "Unai", "Iker", "Teodor", "Asier", "Marek", "Ravi", "Soren", "Eneko",
         "Milos", "Adrian", "Casimir", "Beñat", "Oier", "Aimar", "Peio", "Iñigo", "Luken",
         "Hodei", "Danel", "Ekaitz", "Aritz"]
LAST = ["Etxarri", "Larrea", "Goikoetxea", "Zubeldia", "Mendiola", "Aranburu", "Bidegain",
        "Otxoa", "Lizarraga", "Elizalde", "Barandiaran", "Ugalde", "Irisarri", "Zabaleta",
        "Muniain", "Olaizola", "Garmendia", "Berasategi", "Aldalur", "Iriondo",
        "Sarasola", "Ezkurra"]
FORMATION = ["POR", "LI", "DFC", "DFC", "LD", "MC", "MC", "MC", "EI", "DC", "ED",
             "DFC", "MC", "DC", "LI", "ED", "EI", "MC", "DFC", "LD", "DC", "MC"]

RIVALS = [("Equipo A", "EQA"), ("Equipo B", "EQB"), ("Equipo C", "EQC"), ("Equipo D", "EQD")]
DATES = ["27 SEP 2025 · 0-0", "01 NOV 2025 · 1-1", "15 NOV 2025 · 2-1", "13 DIC 2025 · 0-3"]
MATCH_IDS = [1001, 1002, 1003, 1004]


def build(n_sequences: int) -> dict:
    rng = random.Random(SEED)

    players = []
    for i in range(22):
        name = f"{FIRST[i]} {LAST[i]}"
        players.append({
            "id": 600000 + i * 37,
            "name": name,
            "slug": f"jugador-{i + 1}",
            "photoFile": "anonimo.webp",
            "position": FORMATION[i],
        })
    pid = {p["id"]: p for p in players}

    # --- secuencias ---
    sequence_analytics, play_sequences = [], []
    per_match = {m: 0 for m in MATCH_IDS}
    play_counts = {p[0]: 0 for p in PLAY_TYPES}
    interval = 0

    for _ in range(n_sequences):
        interval += 1
        match_id = rng.choice(MATCH_IDS)
        play_id = rng.randrange(len(PLAY_TYPES))
        per_match[match_id] += 1
        play_counts[play_id] += 1

        period = rng.choice([0, 1])
        start = rng.randrange(20_000, 2_600_000)
        entry = start + rng.randrange(4_000, 20_000)
        end = entry + rng.randrange(2_000, 14_000)
        outcome = rng.choices(OUTCOMES, weights=OUTCOME_WEIGHTS)[0]
        lane = rng.choice(["izquierdo", "central", "derecho"])

        supports_generated = rng.randint(3, 16)
        supports_used = rng.randint(0, min(4, supports_generated))

        sequence_analytics.append({
            "matchId": match_id, "playId": play_id, "intervalId": interval, "period": period,
            "startTime": float(start), "entryTime": float(entry), "endTime": float(end),
            "outcome": outcome,
            "startX": round(rng.uniform(0.25, 0.75), 4), "startY": round(rng.uniform(0.1, 0.9), 4),
            "entryX": round(rng.uniform(0.84, 0.99), 4), "entryY": round(rng.uniform(0.2, 0.8), 4),
            "supportsGenerated": supports_generated, "supportsUsed": supports_used,
            "passes": rng.randint(0, 9),
            "completedPassesBeforeEntry": rng.randint(0, 7),
            "crossesBeforeEntry": rng.randint(0, 2),
            "recoveriesBeforeEntry": rng.randint(0, 3),
            "pressure": round(rng.uniform(0.0, 0.6), 4),
            "rivalPressure": round(rng.uniform(0.0, 0.7), 4),
            "rivalsInArea": rng.randint(2, 9),
            "teammatesInArea": rng.randint(1, 5),
            "ballDistance": round(rng.uniform(20, 120), 2),
            "verticality": round(rng.uniform(-0.2, 1.0), 4),
            "entryLane": lane,
            "entryZone": rng.choice(["inicio", "medio", "final"]),
        })

        # acciones
        actions = []
        n_actions = rng.randint(2, 6)
        t = start
        for order in range(1, n_actions + 1):
            t += rng.randrange(600, 3_500)
            carrier = rng.choice(players)
            receiver = rng.choice([p for p in players if p["id"] != carrier["id"]])
            x, y = rng.uniform(0.3, 0.95), rng.uniform(0.1, 0.9)
            snapshot = []
            for p in players:
                snapshot.append({
                    "playerId": str(p["id"]), "name": p["name"],
                    "team": "mi_equipo", "teamName": "Mi Equipo", "role": p["position"],
                    "x": round(rng.uniform(0.05, 0.98), 4), "y": round(rng.uniform(0.02, 0.98), 4),
                    "velocityMps": round(rng.uniform(0, 7.5), 4),
                    "velocityKmh": round(rng.uniform(0, 27), 4),
                    "directionRad": round(rng.uniform(-3.14, 3.14), 4),
                    "isPossessor": p["id"] == carrier["id"],
                    "supportType": rng.choice(["no"] + SUPPORT_TYPES),
                    "pressure": round(rng.uniform(0, 0.8), 4),
                    "rawPressure": round(rng.uniform(0, 0.5), 4),
                })
            actions.append({
                "order": order, "time": t,
                "type": rng.choice(ACTION_TYPES), "eventType": "trackingPossession",
                "outcome": "tracking",
                "playerId": str(carrier["id"]), "playerName": carrier["name"],
                "receiverId": str(receiver["id"]), "receiverName": receiver["name"],
                "start": {"x": round(x, 4), "y": round(y, 4), "time": t},
                "end": {"x": round(min(0.99, x + rng.uniform(0, 0.2)), 4),
                        "y": round(min(0.98, max(0.02, y + rng.uniform(-0.2, 0.2))), 4),
                        "time": t + rng.randrange(200, 1500)},
                "pressure": round(rng.uniform(0, 0.7), 4),
                "supports": [
                    {"playerId": str(sp["id"]), "playerName": sp["name"],
                     "type": rng.choice(SUPPORT_TYPES),
                     "x": round(rng.uniform(0.1, 0.95), 4),
                     "y": round(rng.uniform(0.05, 0.95), 4),
                     "startTime": t - rng.randrange(1000, 9000),
                     "endTime": t + rng.randrange(200, 3000),
                     "frames": rng.randint(8, 55)}
                    for sp in rng.sample(players, rng.randint(0, 4))
                ],
                "snapshotPlayers": snapshot,
            })

        # apoyos
        support_events, tally = [], {}
        for order in range(1, supports_generated + 1):
            p = rng.choice(players)
            poss = rng.choice([q for q in players if q["id"] != p["id"]])
            stype = rng.choice(SUPPORT_TYPES)
            tally.setdefault(stype, {}).setdefault(p["name"], 0)
            tally[stype][p["name"]] += 1
            s0 = start + rng.randrange(0, max(1, entry - start))
            support_events.append({
                "order": order, "playerId": str(p["id"]), "playerName": p["name"],
                "type": stype, "startTime": s0, "endTime": s0 + rng.randrange(800, 9000),
                "frames": rng.randint(8, 60),
                "x": round(rng.uniform(0.1, 0.95), 4), "y": round(rng.uniform(0.05, 0.95), 4),
                "poseedorName": poss["name"], "poseedorId": str(poss["id"]),
            })

        leaders = []
        for stype, byplayer in tally.items():
            ranked = sorted(byplayer.items(), key=lambda kv: -kv[1])[:3]
            leaders.append({"type": stype, "total": sum(byplayer.values()),
                            "players": [{"name": n, "value": v} for n, v in ranked]})

        play_sequences.append({
            "matchId": match_id, "intervalId": interval,
            "actions": actions,
            "entries": [{"order": 1, "time": entry,
                         "x": round(rng.uniform(0.85, 0.99), 4),
                         "y": round(rng.uniform(0.2, 0.8), 4)}],
            "supportEvents": support_events,
            "supportTypeLeaders": leaders,
        })

    # --- tarjetas de partido ---
    match_cards = []
    for i, mid in enumerate(MATCH_IDS):
        values = [sum(1 for r in sequence_analytics if r["matchId"] == mid and r["playId"] == p)
                  for p in range(len(PLAY_TYPES))]
        match_cards.append({
            "id": mid, "rival": RIVALS[i][0], "date": DATES[i], "initials": RIVALS[i][1],
            "fieldLength": round(rng.uniform(100, 105), 1),
            "fieldWidth": round(rng.uniform(60, 68), 1),
            "values": values, "total": sum(values),
        })

    # --- matriz de desenlaces ---
    outcome_matrix = []
    for p in range(len(PLAY_TYPES)):
        rows = [r for r in sequence_analytics if r["playId"] == p]
        counts = {}
        for r in rows:
            counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
        succ = sum(v for k, v in counts.items() if k in SUCCESS)
        outcome_matrix.append({
            "playId": p, "total": len(rows), "success": succ,
            "successPct": round(100 * succ / len(rows), 1) if rows else 0.0,
            "outcomes": counts,
        })

    play_types = []
    total = len(sequence_analytics)
    for (pid_, slug, label, short, color, detail) in PLAY_TYPES:
        c = play_counts[pid_]
        play_types.append({
            "id": pid_, "slug": slug, "label": label, "shortLabel": short,
            "value": 100 * c / total if total else 0.0, "count": c,
            "detail": detail, "color": color,
        })

    # --- heatmaps y series por jugador ---
    ball_heatmap, time_entries = [], []
    for r in sequence_analytics:
        for _ in range(rng.randint(12, 26)):
            ball_heatmap.append({"matchId": r["matchId"], "playId": r["playId"],
                                 "x": rng.randrange(24), "y": rng.randrange(16),
                                 "value": float(rng.randint(1, 14))})
        time_entries.append({"matchId": r["matchId"], "playId": r["playId"],
                             "minute": int(r["entryTime"] // 60000) + (45 if r["period"] else 0),
                             "entries": 1})

    player_influence, player_match_details = [], []
    player_heatmap, player_support_timeline, player_play_links = [], [], []

    for mid in MATCH_IDS:
        squad = rng.sample(players, 14)
        seqs = [r for r in sequence_analytics if r["matchId"] == mid]
        for p in squad:
            stypes = {t: rng.randint(0, 40) for t in rng.sample(SUPPORT_TYPES, rng.randint(1, 4))}
            gen = sum(stypes.values())
            pa = rng.randint(1, 30)
            pc = rng.randint(0, pa)
            plays = rng.randint(3, max(4, len(seqs)))
            player_influence.append({
                "matchId": mid, "id": str(p["id"]), "name": p["name"],
                "supportsGenerated": gen, "passesCompleted": pc, "passesAttempted": pa,
                "goals": rng.choices([0, 1], weights=[95, 5])[0],
                "possessions": rng.randint(1, 25), "supportTypes": stypes,
            })
            mins = rng.choice([90, 90, 90, 75, 60, 45, 30])
            player_match_details.append({
                "matchId": mid, "id": str(p["id"]), "name": p["name"],
                "shirtNumber": str(rng.randint(1, 25)),
                "supportsGenerated": gen,
                "supportsPerPlay": round(gen / plays, 1),
                "passesCompleted": pc, "passesAttempted": pa,
                "passPct": round(100 * pc / pa, 1) if pa else 0.0,
                "highPressurePassesCompleted": rng.randint(0, max(0, pc)),
                "goals": 0, "possessions": rng.randint(1, 25),
                "touchFrames": rng.randint(10, 140), "playsInvolved": plays,
                "minutesPlayed": mins, "minuteRange": f"{90 - mins}-90",
                "avgPressure": round(rng.uniform(0.05, 0.45), 2),
                "supportTypes": stypes,
                "roles": {r: rng.randint(5, 90)
                          for r in rng.sample(["apoyo", "poseedor", "receptor"], rng.randint(1, 3))},
                "outcomes": {o: rng.randint(1, 60)
                             for o in rng.sample(OUTCOMES, rng.randint(2, 5))},
            })
            for _ in range(rng.randint(15, 30)):
                player_heatmap.append({"matchId": mid, "playerId": str(p["id"]),
                                       "x": rng.randrange(24), "y": rng.randrange(16),
                                       "value": float(rng.randint(1, 8))})
            for _ in range(rng.randint(10, 20)):
                player_support_timeline.append({
                    "matchId": mid, "playerId": str(p["id"]),
                    "minute": rng.randrange(0, 95),
                    "type": rng.choice(SUPPORT_TYPES), "value": rng.randint(1, 3)})
            for r in rng.sample(seqs, min(len(seqs), rng.randint(4, 12))):
                player_play_links.append({
                    "matchId": mid, "intervalId": r["intervalId"],
                    "playerId": str(p["id"]), "playerName": p["name"],
                    "playId": r["playId"], "entryTime": r["entryTime"], "outcome": r["outcome"],
                    "touches": rng.randint(0, 6), "supports": rng.randint(0, 5),
                    "completedPasses": rng.randint(0, 4), "passesAttempted": rng.randint(0, 5),
                    "highPressurePassesCompleted": rng.randint(0, 2),
                    "avgPressure": round(rng.uniform(0, 0.5), 3),
                    "goalInPlay": False, "ballEvents": {},
                    "roles": rng.sample(["apoyo", "poseedor", "receptor"], rng.randint(1, 2)),
                })

    return {
        "playTypes": play_types,
        "matchCards": match_cards,
        "players": players,
        "sequenceAnalytics": sequence_analytics,
        "playSequences": play_sequences,
        "ballHeatmap": ball_heatmap,
        "outcomeMatrix": outcome_matrix,
        "timeEntries": time_entries,
        "playerInfluence": player_influence,
        "playerMatchDetails": player_match_details,
        "playerPlayLinks": player_play_links,
        "playerHeatmap": player_heatmap,
        "playerSupportTimeline": player_support_timeline,
        "totalSequences": len(sequence_analytics),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sequences", type=int, default=99)
    ap.add_argument("--out", type=Path,
                    default=Path("web") / "src" / "data" / "frontendStats.json")
    args = ap.parse_args()

    data = build(args.sequences)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    mb = args.out.stat().st_size / 1_048_576
    print(f"{data['totalSequences']} secuencias, {len(data['players'])} jugadores, "
          f"{len(data['matchCards'])} partidos -> {args.out} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
