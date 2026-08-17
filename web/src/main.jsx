import React, { useEffect, useMemo, useRef, useState } from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Link, Route, Routes, useParams, useSearchParams } from "react-router-dom";
import { arc, pie } from "d3-shape";
import { motion } from "framer-motion";
import { Activity, ChevronLeft, ChevronRight, CircleDot, Filter, Flame, Goal, Info, Layers, LineChart, LogIn, LogOut, Maximize2, Move, Pause, Play, RotateCcw, Sparkles, Target, Users, Video, X } from "lucide-react";
import anonymousPlayerPhoto from "../../imagen_anonima.png";
import frontendStats from "./data/frontendStats.json";
import realVideoUrls from "./realVideoUrls.json";
import "./styles.css";

const TEAM_LABEL = "Mi equipo";
const RIVAL_TEAM_PREFIX = "Equipo rival";
const anonymizedStats = anonymizeFrontendStats(frontendStats);

const playTypes = anonymizedStats.playTypes;
const totalSequences = anonymizedStats.totalSequences;
const shortLabels = Object.fromEntries(playTypes.map((play) => [play.id, play.shortLabel]));
const pitchControlVideoModules = import.meta.glob("../../videos_pitch_control_apoyos_pro/*.mp4", {
  eager: true,
  query: "?url",
  import: "default",
});
const realVideoModules = import.meta.glob("../../videos_bepro/*.{mp4,webm,mov}", {
  eager: true,
  query: "?url",
  import: "default",
});
const pitchControlVideos = Object.fromEntries(
  Object.entries(pitchControlVideoModules).map(([path, url]) => [path.split("/").pop(), url]),
);
const realVideos = Object.fromEntries(
  Object.entries(realVideoModules).map(([path, url]) => [path.split("/").pop(), url]),
);

const calloutNudges = {
  0: { x: 16, y: -4 },
  1: { x: 24, y: 0 },
  2: { x: 18, y: 10 },
  3: { x: 0, y: 18 },
  4: { x: -16, y: 12 },
  5: { x: -24, y: 0 },
  6: { x: -16, y: -10 },
};

const matchMonthIndex = {
  ENE: 0,
  FEB: 1,
  MAR: 2,
  ABR: 3,
  MAY: 4,
  JUN: 5,
  JUL: 6,
  AGO: 7,
  SEP: 8,
  OCT: 9,
  NOV: 10,
  DIC: 11,
};
const parseMatchDate = (date) => {
  const [day, month, year] = date.split(" ");
  return new Date(Number(year), matchMonthIndex[month] ?? 0, Number(day)).getTime();
};
const matchCards = anonymizedStats.matchCards
  .map((match, index) => ({
    ...match,
    rival: `${RIVAL_TEAM_PREFIX} ${index + 1}`,
    initials: `ER${index + 1}`,
    crestLabel: `Rival ${index + 1}`,
  }))
  .sort((a, b) => parseMatchDate(b.date) - parseMatchDate(a.date));
const ballHeatmap = anonymizedStats.ballHeatmap ?? [];
const outcomeMatrix = anonymizedStats.outcomeMatrix ?? [];
const timeEntries = anonymizedStats.timeEntries ?? [];
const playSequences = anonymizedStats.playSequences ?? [];
const sequenceSupportMetrics = buildSequenceSupportMetrics(playSequences);
const sequenceAnalytics = (anonymizedStats.sequenceAnalytics ?? []).map((row) => {
  const metrics = sequenceSupportMetrics.get(sequenceKey(row.matchId, row.intervalId));
  if (!metrics) {
    return row;
  }
  return {
    ...row,
    supportsGenerated: metrics.generated,
    supportsUsed: Math.min(row.supportsUsed ?? 0, metrics.generated),
  };
});
const supportDistanceStats = buildSupportDistanceStats(playSequences);
const playerPositions = buildPlayerPositionLookup(playSequences, anonymizedStats.players ?? []);
const playerInfluence = anonymizedStats.playerInfluence ?? [];
const playerMatchDetails = anonymizedStats.playerMatchDetails ?? [];
const playerPlayLinks = anonymizedStats.playerPlayLinks ?? [];
const playerHeatmap = anonymizedStats.playerHeatmap ?? [];
const playerSupportTimeline = anonymizedStats.playerSupportTimeline ?? [];
const HEATMAP_COLS = 24;
const HEATMAP_ROWS = 16;
const DEFAULT_FIELD_LENGTH = 102;
const DEFAULT_FIELD_WIDTH = 64;
const LAB_FIELD = { length: 102, width: 64 };
const LAB_SUPPORT_COLORS = {
  seguridad: "#00e5ff",
  continuidad: "#ff8a1d",
  progresion: "#39ff14",
  superacion: "#ff2d95",
};
const LAB_DEFAULT_POINTS = [
  { role: "POR", x: 0.08, y: 0.5 },
  { role: "LI", x: 0.2, y: 0.18 },
  { role: "DFC", x: 0.18, y: 0.38 },
  { role: "DFC", x: 0.18, y: 0.62 },
  { role: "LD", x: 0.2, y: 0.82 },
  { role: "MI", x: 0.32, y: 0.18 },
  { role: "MC", x: 0.32, y: 0.38 },
  { role: "MC", x: 0.32, y: 0.62 },
  { role: "MD", x: 0.32, y: 0.82 },
  { role: "DC", x: 0.45, y: 0.4 },
  { role: "DC", x: 0.45, y: 0.6 },
];
const LAB_RIVAL_POINTS = LAB_DEFAULT_POINTS.map((point) => ({ ...point, x: 1 - point.x }));

const players = anonymizedStats.players.map((player, index) => {
  const playerNumber = String(player.name).match(/\d+/)?.[0] ?? String(index + 1);
  return {
    ...player,
    slug: `jugador-${playerNumber}`,
    photo: anonymousPlayerPhoto,
    position: getPlayerPosition(player),
  };
});

const outcomeProfiles = [
  { key: "centros", label: "Centros / ABP", terms: ["centros", "abp", "area cargada"] },
  { key: "continuidad", label: "Continuidad", terms: ["continuidad", "construccion", "combinativo"] },
  { key: "duelos", label: "Duelos / rechaces", terms: ["duelos", "rechaces"] },
  { key: "superacion", label: "Superacion", terms: ["superacion", "verticalidad", "recorrido"] },
];

const zoneProfiles = [
  { key: "izq", label: "Izq", terms: ["izquierda", "izq"], x: 16, y: 58 },
  { key: "centro", label: "Centro", terms: ["central", "centro", "dentro"], x: 50, y: 50 },
  { key: "der", label: "Der", terms: ["derecha"], x: 84, y: 58 },
  { key: "area", label: "Area", terms: ["area", "centros", "abp"], x: 78, y: 28 },
  { key: "vertical", label: "Prof.", terms: ["vertical", "transicion", "recorrido"], x: 55, y: 22 },
];

function normalizeSearchText(text) {
  return text
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

function anonymizeFrontendStats(stats) {
  const idAliases = new Map();
  const nameAliases = new Map();
  let nextPlayerNumber = 1;

  const isBallName = (name) => ["balon", "ball"].includes(normalizeSearchText(String(name ?? "").trim()));
  const registerAlias = (id, name) => {
    if (!name || isBallName(name)) {
      return;
    }

    const idKey = id === undefined || id === null || id === "" ? null : String(id);
    const nameKey = normalizeSearchText(String(name).trim());
    if (!nameKey) {
      return;
    }

    const existing = (idKey && idAliases.get(idKey)) || nameAliases.get(nameKey);
    const alias = existing ?? `Jugador ${nextPlayerNumber++}`;
    if (idKey) {
      idAliases.set(idKey, alias);
    }
    nameAliases.set(nameKey, alias);
  };

  const collectAliases = (value) => {
    if (Array.isArray(value)) {
      value.forEach(collectAliases);
      return;
    }
    if (!value || typeof value !== "object") {
      return;
    }

    registerAlias(value.id, value.name);
    registerAlias(value.playerId, value.playerName ?? value.name);
    registerAlias(value.receiverId, value.receiverName);
    registerAlias(value.poseedorId, value.poseedorName);
    Object.values(value).forEach(collectAliases);
  };

  stats.players?.forEach((player) => registerAlias(player.id, player.name));
  collectAliases(stats);

  const aliasFor = (id, name) => {
    if (!name || isBallName(name)) {
      return name ?? "";
    }

    const idKey = id === undefined || id === null || id === "" ? null : String(id);
    const nameKey = normalizeSearchText(String(name).trim());
    return (idKey && idAliases.get(idKey)) || nameAliases.get(nameKey) || name;
  };

  const anonymizeValue = (value) => {
    if (Array.isArray(value)) {
      return value.map(anonymizeValue);
    }
    if (!value || typeof value !== "object") {
      return value;
    }

    const copy = Object.fromEntries(Object.entries(value).map(([key, item]) => [key, anonymizeValue(item)]));
    if ("playerName" in copy) {
      copy.playerName = aliasFor(copy.playerId, copy.playerName);
    }
    if ("receiverName" in copy) {
      copy.receiverName = aliasFor(copy.receiverId, copy.receiverName);
    }
    if ("poseedorName" in copy) {
      copy.poseedorName = aliasFor(copy.poseedorId, copy.poseedorName);
    }
    if ("name" in copy) {
      copy.name = aliasFor(copy.playerId ?? copy.id, copy.name);
    }
    return copy;
  };

  return anonymizeValue(stats);
}

function buildPlayerPositionLookup(sequences, roster = []) {
  const lookup = new Map();
  const add = (player) => {
    const role = player?.role ?? player?.position;
    if (!role || role === "JUG") {
      return;
    }
    if (player.playerId) {
      lookup.set(`id:${player.playerId}`, role);
    }
    if (player.id) {
      lookup.set(`id:${player.id}`, role);
    }
    if (player.name) {
      lookup.set(`name:${normalizePlayerName(player.name)}`, role);
    }
  };

  roster.forEach(add);
  sequences.forEach((sequence) => {
    sequence.actions?.forEach((action) => action.snapshotPlayers?.forEach(add));
  });

  return lookup;
}

function getPlayerPosition(player) {
  return player.position ?? playerPositions.get(`id:${player.id}`) ?? playerPositions.get(`name:${normalizePlayerName(player.name)}`) ?? "";
}

function AnonymousCrest({ label, compact = false }) {
  const words = String(label).split(" ");
  const lines = compact && words.length > 1 ? [words[0], words.slice(1).join(" ")] : [label];
  const radius = compact ? 20 : 24;
  const yStart = lines.length > 1 ? -4 : 4;

  return (
    <g className="anonymous-crest">
      <circle r={radius} className="anonymous-crest-disc" />
      {lines.map((line, index) => (
        <text key={line} y={yStart + index * 9} textAnchor="middle" className="anonymous-crest-text">
          {line}
        </text>
      ))}
    </g>
  );
}

function getContrastFill(color) {
  return color === "#ffffff" || color === "#f4f1e7" || color === "#c9a845" ? "#00004d" : "#ffffff";
}

function TacticalWheel() {
  const arcs = pie()
    .sort(null)
    .value((item) => item.value)
    .padAngle(0)(playTypes);

  const segmentArc = arc().innerRadius(92).outerRadius(172).cornerRadius(0);
  const labelArc = arc().innerRadius(132).outerRadius(132);
  const calloutArc = arc().innerRadius(210).outerRadius(210);

  return (
    <div className="wheel-shell" aria-label="Distribucion de tipos de jugada">
      <svg className="wheel" viewBox="-345 -255 690 510" role="img">
        <defs>
          <filter id="sliceShadow" x="-30%" y="-30%" width="160%" height="160%">
            <feDropShadow dx="0" dy="18" stdDeviation="16" floodColor="#000026" floodOpacity="0.26" />
          </filter>
        </defs>

        <circle className="outer-guide" r="206" />
        <circle className="middle-guide" r="104" />
        <circle className="inner-guide" r="80" />

        {arcs.map((slice) => {
          const [x, y] = labelArc.centroid(slice);
          const [calloutX, calloutY] = calloutArc.centroid(slice);
          const nudge = calloutNudges[slice.data.id];
          const textX = calloutX + nudge.x;
          const textY = calloutY + nudge.y;
          const align = textX > 28 ? "start" : textX < -28 ? "end" : "middle";
          const percentFill = getContrastFill(slice.data.color);

          return (
            <g key={slice.data.slug} className="slice-group">
              <Link
                to={`/jugadas/${slice.data.slug}`}
                className="slice-link"
                aria-label={`${slice.data.label}: ${slice.data.value}%`}
              >
                <motion.path
                  d={segmentArc(slice)}
                  fill={slice.data.color}
                  stroke="#ffffff"
                  strokeWidth={1}
                  filter="url(#sliceShadow)"
                  initial={{ scale: 0.92, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  transition={{ duration: 0.7, delay: slice.index * 0.045, ease: [0.2, 0.8, 0.2, 1] }}
                  whileHover={{ scale: 1.025 }}
                />
                <text x={x} y={y + 5} className="slice-percent" textAnchor="middle" fill={percentFill}>
                  {slice.data.value.toFixed(2)}%
                </text>
              </Link>
              <g className="slice-callout">
                <text x={textX} y={textY} textAnchor={align}>
                  {shortLabels[slice.data.id]}
                </text>
              </g>
            </g>
          );
        })}

        <Link to="/analisis" aria-label="Abrir analisis tactico">
          <motion.g
            className="core-button"
            initial={{ scale: 0.86, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            transition={{ duration: 0.8, delay: 0.35 }}
            whileHover={{ scale: 1.06 }}
            whileTap={{ scale: 0.98 }}
          >
            <circle r="68" />
            <g transform="translate(0 -24)">
              <AnonymousCrest label={TEAM_LABEL} />
            </g>
            <text y="31" textAnchor="middle" className="core-title">
              TODAS
            </text>
          </motion.g>
        </Link>
      </svg>
    </div>
  );
}

function MatchDonut({ match }) {
  const total = match.values.reduce((sum, value) => sum + value, 0);
  const data = match.values.map((value, index) => ({
    ...playTypes[index],
    value,
    pct: total ? (value / total) * 100 : 0,
  }));

  const arcs = pie()
    .sort(null)
    .value((item) => item.value)
    .padAngle(0)(data);

  const miniArc = arc().innerRadius(62).outerRadius(116).cornerRadius(0);
  const miniLabelArc = arc().innerRadius(88).outerRadius(88);
  const miniOrbitArc = arc().innerRadius(136).outerRadius(136);

  return (
    <article className="match-card">
      <header className="match-card__header">
        <h2>{match.rival}</h2>
      </header>
      <div className="match-donut" aria-label={`Abrir partido contra ${match.rival}`}>
        <svg viewBox="-118 -118 236 236" role="img">
          <circle r="134" className="match-orbit" />
          {arcs.map((slice) => {
            const [x, y] = miniLabelArc.centroid(slice);
            const [labelX, labelY] = miniOrbitArc.centroid(slice);
            const percentFill = getContrastFill(slice.data.color);
            const labelAnchor = labelX > 18 ? "start" : labelX < -18 ? "end" : "middle";

            return (
              <g key={`${match.id}-${slice.data.id}`} className="match-slice">
                <Link
                  to={`/partidos/${match.id}/jugadas/${slice.data.slug}`}
                  aria-label={`${match.rival}: ${slice.data.shortLabel}`}
                >
                  <path d={miniArc(slice)} fill={slice.data.color} stroke="#ffffff" strokeWidth="0.9" />
                  {slice.data.value > 0 && (
                    <text x={x} y={y + 3} textAnchor="middle" className="match-slice-percent" fill={percentFill}>
                      {slice.data.pct.toFixed(0)}%
                    </text>
                  )}
                  {slice.data.value > 0 && (
                    <text x={labelX} y={labelY + 4} textAnchor={labelAnchor} className="match-slice-label">
                      {shortLabels[slice.data.id]}
                    </text>
                  )}
                </Link>
              </g>
            );
          })}
          <Link to={`/partidos/${match.id}`} aria-label={`Abrir informe del partido contra ${match.rival}`}>
            <circle r="48" className="match-core" />
            <text y="-20" textAnchor="middle" className="match-vs">
              VS
            </text>
            <g transform="translate(0 9)">
              <AnonymousCrest label={match.crestLabel} compact />
            </g>
          </Link>
        </svg>
      </div>
      <p>{match.date}</p>
    </article>
  );
}

function MatchStrip() {
  const [search, setSearch] = useState("");
  const filteredMatches = useMemo(() => {
    const query = normalizeSearchText(search.trim());
    if (!query) {
      return matchCards;
    }
    return matchCards.filter((match) => normalizeSearchText(match.rival).includes(query));
  }, [search]);

  return (
    <section className="matches-section" aria-label="Partidos analizados">
      <div className="matches-heading">
        <h2>Por rival</h2>
        <label className="section-search">
          <span>Buscar equipo</span>
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Nombre del rival"
          />
        </label>
      </div>
      <div className="matches-rail" tabIndex="0" aria-label="Lista horizontal de partidos">
        {filteredMatches.map((match) => (
          <MatchDonut key={match.id} match={match} />
        ))}
      </div>
    </section>
  );
}

function PlayerCard({ player }) {
  return (
    <article className="player-card">
      <Link to={`/jugadores/${player.slug}`} className="player-photo-link" aria-label={`Abrir ficha de ${player.name}`}>
        {player.photo && <img src={player.photo} alt={player.name} />}
      </Link>
      <h3>
        {player.name}
        {player.position && <small>{player.position}</small>}
      </h3>
    </article>
  );
}

function PlayersStrip() {
  const [search, setSearch] = useState("");
  const filteredPlayers = useMemo(() => {
    const query = normalizeSearchText(search.trim());
    if (!query) {
      return players;
    }
    return players.filter((player) => normalizeSearchText(player.name).includes(query));
  }, [search]);

  return (
    <section className="players-section" aria-label="Jugadores">
      <div className="players-heading">
        <h2>Analisis individual</h2>
        <label className="section-search">
          <span>Buscar jugador</span>
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Nombre o apellido"
          />
        </label>
      </div>
      <div className="players-rail" tabIndex="0" aria-label="Lista horizontal de jugadores">
        {filteredPlayers.map((player) => (
          <PlayerCard key={player.id} player={player} />
        ))}
      </div>
    </section>
  );
}

function LabSection() {
  return (
    <section className="lab-section" aria-label="Laboratorio">
      <div className="lab-content">
        <h2>LAB</h2>
        <p>
          Pequipo_c interactiva para mover jugadores y balon como fichas, leer apoyos cercanos, presion recibida y
          posibles salidas segun la posicion de cada pieza.
        </p>
        <Link to="/laboratorio" className="lab-link">
          Abrir LAB
        </Link>
      </div>
    </section>
  );
}

function LabBoard({ initialState }) {
  const svgRef = useRef(null);
  const dragPointerRef = useRef(null);
  const dragIdRef = useRef(null);
  const scrollLockRef = useRef(null);
  const [state, setState] = useState(initialState);
  const [manualAdjusted, setManualAdjusted] = useState(false);
  const [dragId, setDragId] = useState(null);
  const insights = getLabInsights(state, !manualAdjusted);
  const shownPressure = insights.pressure ? elevateLabPressureDisplay(insights.pressure.value) : null;
  const selectedName = dragId === "ball"
    ? "Balon"
    : state.pieces.find((piece) => piece.id === dragId)?.name ?? state.selectedAction?.playerName ?? "Pequipo_c";

  const getSvgPoint = (event) => {
    const svg = svgRef.current;
    if (!svg) {
      return null;
    }
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const transformed = point.matrixTransform(svg.getScreenCTM().inverse());
    return clampLabPoint(transformed);
  };
  useEffect(() => {
    setState(initialState);
    setManualAdjusted(false);
    dragIdRef.current = null;
    dragPointerRef.current = null;
    setDragId(null);
  }, [initialState]);

  const lockViewport = () => {
    if (scrollLockRef.current) {
      return;
    }
    const scrollX = window.scrollX;
    const scrollY = window.scrollY;
    scrollLockRef.current = {
      scrollX,
      scrollY,
      bodyPosition: document.body.style.position,
      bodyTop: document.body.style.top,
      bodyLeft: document.body.style.left,
      bodyWidth: document.body.style.width,
      bodyOverflow: document.body.style.overflow,
      bodyUserSelect: document.body.style.userSelect,
      htmlOverflow: document.documentElement.style.overflow,
      htmlOverscroll: document.documentElement.style.overscrollBehavior,
    };
    document.documentElement.style.overflow = "hidden";
    document.documentElement.style.overscrollBehavior = "none";
    document.body.style.position = "fixed";
    document.body.style.top = `-${scrollY}px`;
    document.body.style.left = `-${scrollX}px`;
    document.body.style.width = "100%";
    document.body.style.overflow = "hidden";
    document.body.style.userSelect = "none";
  };

  const unlockViewport = () => {
    const lock = scrollLockRef.current;
    if (!lock) {
      return;
    }
    document.body.style.position = lock.bodyPosition;
    document.body.style.top = lock.bodyTop;
    document.body.style.left = lock.bodyLeft;
    document.body.style.width = lock.bodyWidth;
    document.body.style.overflow = lock.bodyOverflow;
    document.body.style.userSelect = lock.bodyUserSelect;
    document.documentElement.style.overflow = lock.htmlOverflow;
    document.documentElement.style.overscrollBehavior = lock.htmlOverscroll;
    window.scrollTo(lock.scrollX, lock.scrollY);
    scrollLockRef.current = null;
  };

  const startDrag = (event, nextDragId) => {
    event.preventDefault();
    event.stopPropagation();
    lockViewport();
    dragPointerRef.current = event.pointerId;
    dragIdRef.current = nextDragId;
    setDragId(nextDragId);
    movePiece(event);
  };
  const stopDrag = (event) => {
    if (dragPointerRef.current !== null && Number.isFinite(event?.pointerId) && event.pointerId !== dragPointerRef.current) {
      return;
    }
    dragIdRef.current = null;
    dragPointerRef.current = null;
    setDragId(null);
    unlockViewport();
  };
  const movePiece = (event) => {
    const activeDragId = dragIdRef.current;
    if (!activeDragId) {
      return;
    }
    event.preventDefault();
    if (!Number.isFinite(event.pointerId) || event.pointerId !== dragPointerRef.current) {
      return;
    }
    const point = getSvgPoint(event);
    if (!point) {
      return;
    }
    setManualAdjusted(true);
    setState((current) => activeDragId === "ball"
      ? { ...current, ball: { ...current.ball, ...point } }
      : {
        ...current,
        pieces: current.pieces.map((piece) => piece.id === activeDragId ? { ...piece, ...point } : piece),
      });
  };

  useEffect(() => {
    if (!dragId) {
      return undefined;
    }
    const handleMove = (event) => movePiece(event);
    const handleStop = (event) => stopDrag(event);
    window.addEventListener("pointermove", handleMove, { passive: false });
    window.addEventListener("pointerup", handleStop);
    window.addEventListener("pointercancel", handleStop);
    window.addEventListener("blur", handleStop);
    document.addEventListener("dragstart", handleStop);
    document.addEventListener("selectstart", handleMove, { passive: false });
    document.addEventListener("touchmove", handleMove, { passive: false });
    document.addEventListener("wheel", handleMove, { passive: false });
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleStop);
      window.removeEventListener("pointercancel", handleStop);
      window.removeEventListener("blur", handleStop);
      document.removeEventListener("dragstart", handleStop);
      document.removeEventListener("selectstart", handleMove);
      document.removeEventListener("touchmove", handleMove);
      document.removeEventListener("wheel", handleMove);
      unlockViewport();
    };
  }, [dragId]);

  return (
    <section className="lab-board-wrap">
      <div className="lab-board-toolbar">
        <div>
          <span className="eyebrow">Ficha activa</span>
          <strong>{selectedName}</strong>
        </div>
        <button type="button" onClick={() => {
          setState(initialState);
          setManualAdjusted(false);
        }}>
          <RotateCcw size={16} />
          Reiniciar
        </button>
      </div>
      <div className="lab-board-layout">
        <svg
          ref={svgRef}
          className="lab-board"
          viewBox={`0 0 ${LAB_FIELD.length} ${LAB_FIELD.width}`}
          role="img"
          aria-label="Pequipo_c tactica interactiva"
        >
          <rect x="0" y="0" width={LAB_FIELD.length} height={LAB_FIELD.width} className="lab-pitch-bg" />
          <g className="lab-pitch-lines">
            <rect x="0.7" y="0.7" width={LAB_FIELD.length - 1.4} height={LAB_FIELD.width - 1.4} />
            <line x1={LAB_FIELD.length / 2} y1="0.7" x2={LAB_FIELD.length / 2} y2={LAB_FIELD.width - 0.7} />
            <circle cx={LAB_FIELD.length / 2} cy={LAB_FIELD.width / 2} r="9.15" />
            <circle cx={LAB_FIELD.length / 2} cy={LAB_FIELD.width / 2} r="0.55" />
            <rect x="0.7" y={(LAB_FIELD.width - 40.3) / 2} width="16.5" height="40.3" />
            <rect x={LAB_FIELD.length - 17.2} y={(LAB_FIELD.width - 40.3) / 2} width="16.5" height="40.3" />
            <rect x="0.7" y={(LAB_FIELD.width - 18.3) / 2} width="5.5" height="18.3" />
            <rect x={LAB_FIELD.length - 6.2} y={(LAB_FIELD.width - 18.3) / 2} width="5.5" height="18.3" />
          </g>
          <g className="lab-support-links">
            {insights.supports.slice(0, 5).map((piece) => (
              <line
                key={`support-${piece.id}`}
                x1={insights.possessor?.x ?? state.ball.x}
                y1={insights.possessor?.y ?? state.ball.y}
                x2={piece.x}
                y2={piece.y}
                style={{ stroke: LAB_SUPPORT_COLORS[piece.type] }}
              />
            ))}
          </g>
          <g className={`lab-ball ${dragId === "ball" ? "is-dragging" : ""}`} onPointerDown={(event) => startDrag(event, "ball")}>
            <circle cx={state.ball.x} cy={state.ball.y} r="1.35" />
            <text x={state.ball.x} y={state.ball.y + 0.45}>●</text>
            <title>Balon</title>
          </g>
          {state.pieces.map((piece) => (
            <g
              key={piece.id}
              className={[
                "lab-piece",
                `lab-piece--${piece.team}`,
                insights.possessor?.id === piece.id ? "is-possessor" : "",
                insights.supports.find((support) => support.id === piece.id) ? `is-support is-support--${insights.supports.find((support) => support.id === piece.id)?.type}` : "",
                dragId === piece.id ? "is-dragging" : "",
              ].filter(Boolean).join(" ")}
              transform={`translate(${piece.x} ${piece.y})`}
              onPointerDown={(event) => startDrag(event, piece.id)}
            >
              <circle r="1.72" />
              <text y="0.5">{piece.role}</text>
              <title>{piece.name}</title>
            </g>
          ))}
        </svg>
        <aside className="lab-readout">
          <div className="panel-heading">
            <span>Lectura LAB</span>
            <Move size={18} />
          </div>
          <div className="lab-readout-stat">
            <span>Presion poseedor</span>
            <strong>{shownPressure !== null ? shownPressure.toFixed(2) : "-"}</strong>
            <small>{insights.possessor ? `${insights.possessor.name} · ${pressureCategory(shownPressure).replace("_", " ")}` : "Acerca el balon a un jugador de mi equipo"}</small>
          </div>
          <p className="lab-pressure-note">Lectura simplificada: no incorpora toda la direccion real, velocidades ni cambios temporales del tracking.</p>
          {insights.pressure && (
            <div className="lab-readout-block">
              <span>Detalle presion</span>
              <b>Rivales a 5 m: {insights.pressure.close}</b>
              <b>Salidas bloqueadas: {insights.pressure.blocked}</b>
              <b>Rival cercano: {insights.pressure.nearest?.name ?? "-"} · {insights.pressure.nearestDistance?.toFixed(1)} m</b>
            </div>
          )}
          <div className="lab-support-legend">
            {Object.entries(LAB_SUPPORT_COLORS).map(([type, color]) => (
              <span key={type}><i style={{ background: color }} />{type}</span>
            ))}
          </div>
          <div className="lab-readout-block">
            <span>Apoyos utiles</span>
            {insights.supports.slice(0, 5).map((piece) => (
              <b key={piece.id}>{piece.name} · {piece.type} · {piece.distance.toFixed(1)} m</b>
            ))}
            {!insights.supports.length && <b>Sin apoyos detectados</b>}
          </div>
        </aside>
      </div>
    </section>
  );
}

function LabPage() {
  const [searchParams] = useSearchParams();
  const matchId = Number(searchParams.get("matchId"));
  const intervalId = Number(searchParams.get("intervalId"));
  const actionOrder = searchParams.get("step");
  const play = sequenceAnalytics.find((row) => row.matchId === matchId && row.intervalId === intervalId);
  const sequence = playSequences.find((row) => row.matchId === matchId && row.intervalId === intervalId);
  const initialState = useMemo(
    () => buildPlayLabState(play, sequence, actionOrder),
    [play, sequence, actionOrder],
  );
  const match = matchCards.find((item) => item.id === matchId);

  return (
    <main className="analytics-page lab-page">
      <Link to={play ? `/analisis/jugada/${matchId}/${intervalId}` : "/"} className="back-link">
        <CircleDot size={18} />
        {play ? "Volver a la jugada" : "Volver al atlas"}
      </Link>
      <section className="analytics-hero">
        <span className="eyebrow">{play ? `${match?.rival ?? matchId} · accion ${actionOrder ?? 1}` : "Laboratorio tactico"}</span>
        <h1>LAB</h1>
        <p>Mueve jugadores y balon para ver apoyos cercanos, presion recibida y salidas posibles.</p>
      </section>
      <LabBoard key={`${matchId}-${intervalId}-${actionOrder || "inicio"}`} initialState={initialState} />
    </main>
  );
}

function getPlayCountsForMatch(match) {
  if (!match) {
    return playTypes.map((play) => ({ ...play, amount: play.count }));
  }

  return playTypes.map((play, index) => ({ ...play, amount: match.values[index] ?? 0 }));
}

function scoreTerms(play, terms) {
  const text = normalizeSearchText(`${play.label} ${play.shortLabel} ${play.detail}`);
  return terms.reduce((score, term) => (text.includes(normalizeSearchText(term)) ? score + 1 : score), 0);
}

function buildOutcomeRows(plays) {
  const rows = arguments[1] ?? [];
  if (rows.length) {
    const counts = rows.reduce((acc, row) => {
      acc[row.outcome] = (acc[row.outcome] ?? 0) + 1;
      return acc;
    }, {});

    return Object.entries(counts)
      .map(([key, value]) => ({
        key,
        label: key
          .toLowerCase()
          .replaceAll("_", " ")
          .replace(/\b\w/g, (char) => char.toUpperCase()),
        value,
      }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 6);
  }

  return outcomeProfiles
    .map((profile) => ({
      ...profile,
      value: plays.reduce((sum, play) => sum + (scoreTerms(play, profile.terms) ? play.amount : 0), 0),
    }))
    .sort((a, b) => b.value - a.value);
}

function buildHeatCells(rows) {
  return rows.map((row) => ({
    ...row,
    key: `${row.matchId}-${row.playId}-${row.x}-${row.y}`,
    cx: row.x * (120 / HEATMAP_COLS) + 120 / HEATMAP_COLS / 2,
    cy: (HEATMAP_ROWS - 1 - row.y) * (80 / HEATMAP_ROWS) + 80 / HEATMAP_ROWS / 2,
  }));
}

function formatMinute(ms) {
  const minute = Math.floor(ms / 60000);
  const second = Math.floor((ms % 60000) / 1000);
  return `${minute}:${String(second).padStart(2, "0")}`;
}

function formatMetric(value, digits = 2) {
  return Number.isFinite(value) ? Number(value).toFixed(digits) : "-";
}

function meanStd(values) {
  const clean = values
    .filter((value) => value !== null && value !== undefined && value !== "")
    .map(Number)
    .filter(Number.isFinite);
  if (!clean.length) {
    return { mean: 0, std: null, count: 0 };
  }
  const mean = clean.reduce((sum, value) => sum + value, 0) / clean.length;
  const variance = clean.reduce((sum, value) => sum + ((value - mean) ** 2), 0) / clean.length;
  return {
    mean,
    std: clean.length > 1 ? Math.sqrt(variance) : null,
    count: clean.length,
  };
}

function getPitchControlVideo(matchId, intervalId) {
  return pitchControlVideos[`pitch_control_pro_match_${matchId}_intervalo_${intervalId}.mp4`];
}

function isPlayableVideoUrl(url) {
  return /\.(mp4|webm|mov|m3u8)([?#].*)?$/i.test(url);
}

function appendVideoRange(url, start, end) {
  if (!url || !Number.isFinite(start) || !Number.isFinite(end) || url.includes("#t=") || /\.m3u8([?#].*)?$/i.test(url)) {
    return url;
  }

  return `${url}#t=${Math.max(0, start).toFixed(2)},${Math.max(0, end).toFixed(2)}`;
}

function getPlayMatchBounds(play) {
  const start = getNumber(play.start_time_seg) ?? ((play.startTime ?? play.entryTime ?? 0) / 1000);
  const end = getNumber(play.end_time_seg) ?? ((play.endTime ?? play.entryTime ?? play.startTime ?? 0) / 1000);
  const safeEnd = end <= start ? start + 8 : end;

  return { start: Math.max(0, start), end: safeEnd };
}

function formatVideoRange({ start, end }) {
  return `${formatMinute(start * 1000)} - ${formatMinute(end * 1000)}`;
}

function getLocalFullMatchVideo(matchId) {
  return realVideos[`match_${matchId}.mp4`]
    ?? realVideos[`bepro_match_${matchId}.mp4`]
    ?? realVideos[`real_match_${matchId}.mp4`]
    ?? realVideos[`match_${matchId}.webm`]
    ?? realVideos[`bepro_match_${matchId}.webm`]
    ?? realVideos[`real_match_${matchId}.webm`]
    ?? realVideos[`match_${matchId}.mov`]
    ?? realVideos[`bepro_match_${matchId}.mov`]
    ?? realVideos[`real_match_${matchId}.mov`];
}

function applyMatchUrlTemplate(template, matchId) {
  return template ? template.replaceAll("{matchId}", matchId) : null;
}

function getConfiguredFullMatchVideoUrl(matchId) {
  const matchConfig = realVideoUrls.matches?.[matchId];
  const directUrl = (typeof matchConfig === "string" ? matchConfig : matchConfig?.hls_url ?? matchConfig?.hlsUrl ?? matchConfig?.url)
    ?? realVideoUrls.fullMatches?.[matchId]
    ?? realVideoUrls[`match_${matchId}`];
  const templateUrl = applyMatchUrlTemplate(realVideoUrls.matchVideoUrlTemplate, matchId);

  return [directUrl, templateUrl].find((url) => url && isPlayableVideoUrl(url));
}

function getBeproVideoConfig(matchId) {
  const matchConfig = realVideoUrls.matches?.[matchId];
  return typeof matchConfig === "object" && matchConfig ? matchConfig : {};
}

function getNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function matchSecondToVideoSecond(matchId, period, matchSecond) {
  const config = getBeproVideoConfig(matchId);
  const periodNumber = getNumber(period) ?? 0;
  const periodKeys = [periodNumber + 1, periodNumber].filter((value, index, values) => value > 0 && values.indexOf(value) === index);
  const periodKey = periodKeys.find((candidate) => (
    getNumber(config[`period${candidate}_padding_ms`] ?? config[`period${candidate}PaddingMs`]) !== null
    && getNumber(config[`period${candidate}_start_ms`] ?? config[`period${candidate}StartMs`]) !== null
  ));

  if (!periodKey) {
    return matchSecond;
  }

  const paddingMs = getNumber(config[`period${periodKey}_padding_ms`] ?? config[`period${periodKey}PaddingMs`]);
  const periodStartMs = getNumber(config[`period${periodKey}_start_ms`] ?? config[`period${periodKey}StartMs`]);

  if (paddingMs === null || periodStartMs === null) {
    return matchSecond;
  }

  return Math.max(0, (matchSecond * 1000 - periodStartMs + paddingMs) / 1000);
}

function getPlayVideoRange(play, matchId) {
  const matchBounds = getPlayMatchBounds(play);
  const start = matchSecondToVideoSecond(matchId, play.period, matchBounds.start);
  let end = matchSecondToVideoSecond(matchId, play.period, matchBounds.end);

  if (end <= start) {
    end = start + Math.max(matchBounds.end - matchBounds.start, 8);
  }

  return { start, end, matchStart: matchBounds.start, matchEnd: matchBounds.end };
}

function getRealVideoData(play, matchId, intervalId) {
  const key = `${matchId}-${intervalId}`;
  const range = getPlayVideoRange(play, matchId);
  const specificUrl = play.realVideoUrl
    ?? play.beproVideoUrl
    ?? play.videoUrl
    ?? realVideoUrls[key]
    ?? realVideoUrls[`match_${matchId}_intervalo_${intervalId}`];
  const fullMatchUrl = getConfiguredFullMatchVideoUrl(matchId);
  const localClip = realVideos[`real_match_${matchId}_intervalo_${intervalId}.mp4`]
    ?? realVideos[`bepro_match_${matchId}_intervalo_${intervalId}.mp4`]
    ?? realVideos[`jugada_real_match_${matchId}_intervalo_${intervalId}.mp4`]
    ?? realVideos[`real_match_${matchId}_intervalo_${intervalId}.webm`]
    ?? realVideos[`bepro_match_${matchId}_intervalo_${intervalId}.webm`]
    ?? realVideos[`jugada_real_match_${matchId}_intervalo_${intervalId}.webm`];
  const fullMatchVideo = getLocalFullMatchVideo(matchId) ?? fullMatchUrl;
  const playableUrl = [specificUrl, fullMatchVideo].find((url) => url && isPlayableVideoUrl(url));

  return {
    source: localClip ?? appendVideoRange(playableUrl, range.start, range.end),
    expectedFile: `videos_bepro/bepro_match_${matchId}.mp4`,
    range,
  };
}

function buildTimelineRows(rows) {
  const buckets = Array.from({ length: 19 }, (_, index) => ({ label: `${index * 5}-${index * 5 + 5}`, minute: index * 5, value: 0 }));
  rows.forEach((row) => {
    const bucket = buckets.find((item) => item.minute === row.minute);
    if (bucket) {
      bucket.value += row.entries;
    }
  });
  return buckets;
}

function buildSmoothPath(points) {
  if (!points.length) {
    return "";
  }

  return points.reduce((path, point, index) => {
    if (index === 0) {
      return `M ${point.x} ${point.y}`;
    }

    const previous = points[index - 1];
    const controlX = (previous.x + point.x) / 2;
    return `${path} C ${controlX} ${previous.y}, ${controlX} ${point.y}, ${point.x} ${point.y}`;
  }, "");
}

function buildEffectivenessRows(rows) {
  const positive = new Set(["GOL", "REMATE_SIN_GOL", "FALTA_RIVAL_PELIGROSA_O_PENALTI"]);
  const grouped = rows.reduce((acc, row) => {
    acc[row.playId] = acc[row.playId] ?? { playId: row.playId, total: 0, success: 0 };
    acc[row.playId].total += 1;
    acc[row.playId].success += positive.has(row.outcome) ? 1 : 0;
    return acc;
  }, {});

  return Object.values(grouped).map((row) => ({
    ...row,
    successPct: row.total ? Math.round((row.success / row.total) * 1000) / 10 : 0,
  }));
}

function StatTile({ icon: Icon, label, value, note }) {
  return (
    <article className="analytics-tile">
      <Icon size={19} />
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{note}</small>
    </article>
  );
}

function RadarTile({ rows, mode = "plays" }) {
  const size = 300;
  const center = size / 2;
  const radius = 72;
  const outcomeCounts = rows.reduce((acc, row) => {
    acc[row.outcome] = (acc[row.outcome] ?? 0) + 1;
    return acc;
  }, {});
  const radarItems =
    mode === "outcomes"
      ? Object.entries(outcomeCounts)
          .sort((a, b) => b[1] - a[1])
          .slice(0, 7)
          .map(([outcome, count], index) => ({
            id: outcome,
            shortLabel: outcome.split("_").join(" ").toLowerCase(),
            plays: count,
            shots: 0,
            goals: 0,
            color: playTypes[index % playTypes.length].color,
          }))
      : playTypes.map((play) => {
        const playRows = rows.filter((row) => row.playId === play.id);
        const shots = playRows.filter((row) => row.outcome === "REMATE_SIN_GOL" || row.outcome === "GOL").length;
        const goals = playRows.filter((row) => row.outcome === "GOL").length;
        return { ...play, plays: playRows.length, shots, goals };
      });
  const safeItems = radarItems.length ? radarItems : [{ id: "sin-datos", shortLabel: "sin datos", plays: 0, shots: 0, goals: 0 }];
  const maxPlays = Math.max(...safeItems.map((item) => item.plays), 1);
  const maxShots = Math.max(...safeItems.map((item) => item.shots + item.goals), 1);

  const pointsFor = (key, maxValue) =>
    safeItems
      .map((item, index) => {
        const angle = -Math.PI / 2 + (index / safeItems.length) * Math.PI * 2;
        const value = key === "finish" ? item.shots + item.goals : item[key];
        const distance = (value / maxValue) * radius;
        return `${center + Math.cos(angle) * distance},${center + Math.sin(angle) * distance}`;
      })
      .join(" ");

  return (
    <section className="analytics-panel radar-panel">
      <div className="panel-heading">
        <span>{mode === "outcomes" ? "Radar de desenlaces" : "Radar ofensivo"}</span>
        <Activity size={18} />
      </div>
      <svg viewBox={`0 0 ${size} ${size}`} role="img" aria-label="Radar de jugadas y finalizaciones">
        {[0.33, 0.66, 1].map((level) => (
          <polygon key={level} points={pointsFor("plays", maxPlays / level)} className="radar-grid" />
        ))}
        {safeItems.map((item, index) => {
          const angle = -Math.PI / 2 + (index / safeItems.length) * Math.PI * 2;
          const labelRadius = radius + 24;
          return (
            <g key={item.id}>
              <line
                x1={center}
                y1={center}
                x2={center + Math.cos(angle) * radius}
                y2={center + Math.sin(angle) * radius}
                className="radar-axis"
              />
              <text
                x={center + Math.cos(angle) * labelRadius}
                y={center + Math.sin(angle) * labelRadius}
                className="radar-label"
                textAnchor={Math.cos(angle) > 0.25 ? "start" : Math.cos(angle) < -0.25 ? "end" : "middle"}
              >
                {item.shortLabel.replace("Combinativo ", "Comb. ").replace("Centros / ABP ", "ABP ")}
              </text>
              <text
                x={center + Math.cos(angle) * (labelRadius + 15)}
                y={center + Math.sin(angle) * (labelRadius + 15)}
                className="radar-value"
                textAnchor={Math.cos(angle) > 0.25 ? "start" : Math.cos(angle) < -0.25 ? "end" : "middle"}
              >
                {mode === "outcomes" ? `${item.plays}` : `${item.plays}J · ${item.shots + item.goals}F`}
              </text>
            </g>
          );
        })}
        <polygon points={pointsFor("plays", maxPlays)} className="radar-area radar-area--plays" />
        <polygon points={pointsFor("finish", maxShots)} className="radar-area radar-area--finish" />
      </svg>
      <div className="radar-legend">
        <span><i className="legend-dot legend-dot--plays" /> {mode === "outcomes" ? "Desenlaces" : "Jugadas"}</span>
        {mode !== "outcomes" && <span><i className="legend-dot legend-dot--finish" /> Remates + goles</span>}
      </div>
    </section>
  );
}

function PlayDistribution({ plays, activeType }) {
  const max = Math.max(...plays.map((play) => play.amount), 1);

  return (
    <section className="analytics-panel analytics-panel--wide play-distribution-panel">
      <div className="panel-heading">
        <span>Tipos de jugada</span>
        <Filter size={18} />
      </div>
      <div className="play-bars">
        {plays.map((play) => (
          <div
            key={play.slug}
            className={`play-bar ${activeType === play.slug ? "is-active" : ""}`}
          >
            <span className="play-bar__top">
              <span>{play.shortLabel}</span>
              <strong>{play.amount}</strong>
            </span>
            <span className="play-bar__track">
              <span style={{ width: `${(play.amount / max) * 100}%`, background: play.color }} />
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}

function OutcomeMatrix({ outcomes, total }) {
  const max = Math.max(...outcomes.map((item) => item.value), 1);

  return (
    <section className="analytics-panel">
      <div className="panel-heading">
        <span>Desenlaces tacticos</span>
        <Goal size={18} />
      </div>
      <div className="outcome-list">
        {outcomes.map((item) => (
          <div key={item.key} className="outcome-row">
            <span>{item.label}</span>
            <strong>{item.value}</strong>
            <i>
              <b style={{ width: `${(item.value / max) * 100}%` }} />
            </i>
          </div>
        ))}
      </div>
      <p className="panel-note">Desenlaces reales desde eventos posteriores. Total base: {total} jugadas.</p>
    </section>
  );
}

function ZoneHeatmap({ cells, title = "Heatmap de movimiento del balon", note = "Densidad real de eventos de balon dentro de ventanas de jugada." }) {
  const values = cells.map((cell) => cell.value).filter((value) => value > 0).sort((a, b) => a - b);
  const percentile = (pct) => values[Math.min(values.length - 1, Math.floor(values.length * pct))] ?? 1;
  const denseCut = values.length < 18 ? values[0] ?? 1 : percentile(values.length < 80 ? 0.46 : 0.58);
  const low = denseCut;
  const high = Math.max(low, values[values.length - 1] ?? 1);
  const range = Math.max(1, high - low);
  const hotCells = cells.filter((cell) => cell.value >= denseCut);

  return (
    <section className="analytics-panel">
      <div className="panel-heading">
        <span>{title}</span>
        <Flame size={18} />
      </div>
      <svg className="pitch-map" viewBox="0 0 120 80" role="img" aria-label={title}>
        <defs>
          <filter id="heatBlur">
            <feGaussianBlur stdDeviation="6" />
          </filter>
        </defs>
        <rect x="0" y="0" width="120" height="80" className="pitch-grass" />
        <g className="heat-layer" filter="url(#heatBlur)">
          {hotCells.map((cell) => {
            const scaled = high === low ? 1 : (cell.value - low) / range;
            const heat = Math.min(1, Math.max(0.18, scaled ** 0.55));
            return (
              <g key={cell.key} style={{ "--heat": heat }}>
                <circle cx={cell.cx} cy={cell.cy} r={5.2 + heat * 8.5} className="heat-blob heat-blob--cold" />
                <circle cx={cell.cx} cy={cell.cy} r={3.8 + heat * 6.6} className="heat-blob heat-blob--warm" />
                <circle cx={cell.cx} cy={cell.cy} r={2.8 + heat * 5.4} className="heat-blob heat-blob--mid" />
                <circle cx={cell.cx} cy={cell.cy} r={2.1 + heat * 4.8} className="heat-blob heat-blob--hot" />
              </g>
            );
          })}
        </g>
        <g className="attack-arrow" aria-label="Direccion de ataque">
          <line x1="8" y1="73" x2="22" y2="73" />
          <path d="M22 73 L19 71 M22 73 L19 75" />
          <text x="15" y="69.8" textAnchor="middle">ATAQUE</text>
        </g>
        <g className="pitch-markings">
          <rect x="1" y="1" width="118" height="78" />
          <line x1="60" y1="1" x2="60" y2="79" />
          <circle cx="60" cy="40" r="10" />
          <circle cx="60" cy="40" r="0.9" />
          <rect x="1" y="18" width="17" height="44" />
          <rect x="102" y="18" width="17" height="44" />
          <rect x="1" y="30" width="6" height="20" />
          <rect x="113" y="30" width="6" height="20" />
          <path d="M18 30 A10 10 0 0 1 18 50" />
          <path d="M102 30 A10 10 0 0 0 102 50" />
          <circle cx="12" cy="40" r="0.9" />
          <circle cx="108" cy="40" r="0.9" />
        </g>
      </svg>
      <p className="panel-note">{note}</p>
    </section>
  );
}

function TimelineChart({ rows }) {
  const max = Math.max(...rows.map((row) => row.value), 1);
  const width = 320;
  const height = 170;
  const pad = 18;
  const usableW = width - pad * 2;
  const usableH = height - pad * 2;
  const points = rows.map((row, index) => ({
    ...row,
    x: pad + (index / Math.max(1, rows.length - 1)) * usableW,
    y: pad + usableH - (row.value / max) * usableH,
  }));
  const path = buildSmoothPath(points);
  const totalEntries = rows.reduce((sum, row) => sum + row.value, 0);

  return (
    <section className="analytics-panel">
      <div className="panel-heading">
        <span>Secuencia temporal</span>
        <LineChart size={18} />
      </div>
      <svg className="timeline-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Entradas al area cada 5 minutos">
        <g className="timeline-grid">
          {[0, 1, 2, 3, 4].map((tick) => (
            <line key={`h-${tick}`} x1={pad} x2={width - pad} y1={pad + tick * (usableH / 4)} y2={pad + tick * (usableH / 4)} />
          ))}
          {points.filter((_, index) => index % 3 === 0).map((point) => (
            <line key={`v-${point.label}`} x1={point.x} x2={point.x} y1={pad} y2={height - pad} />
          ))}
        </g>
        <path className="timeline-line" d={path} />
        {points.map((point) => (
          <g key={point.label}>
            <circle className="timeline-point" cx={point.x} cy={point.y} r="2.7" />
            {point.value > 0 && <text className="timeline-value" x={point.x} y={point.y - 6}>{point.value}</text>}
          </g>
        ))}
        {points.filter((_, index) => index % 3 === 0).map((point) => (
          <text key={`label-${point.label}`} className="timeline-label" x={point.x} y={height - 4}>{point.label}</text>
        ))}
      </svg>
      <p className="panel-note">Entradas al area agrupadas cada 5 minutos.</p>
      <p className="timeline-total">{totalEntries} entradas en muestra activa</p>
    </section>
  );
}

function EffectivenessPanel({ rows, title = "Efectividad por tipo" }) {
  const scoped = rows
    .map((row) => ({ ...row, play: playTypes.find((play) => play.id === row.playId) }))
    .filter((row) => row.play)
    .sort((a, b) => b.successPct - a.successPct || b.success - a.success || b.total - a.total);

  return (
    <section className="analytics-panel analytics-panel--wide">
      <div className="panel-heading">
        <span>{title}</span>
        <Target size={18} />
      </div>
      <div className="effectiveness-grid">
        {scoped.map((row) => (
          <article key={row.playId} className="effect-card">
            <div>
              <span>{row.play.shortLabel}</span>
              <strong>{row.successPct}%</strong>
            </div>
            <i>
              <b style={{ width: `${row.successPct}%`, background: row.play.color }} />
            </i>
            <small>
              {row.success}/{row.total} con gol, remate o falta peligrosa
            </small>
          </article>
        ))}
      </div>
    </section>
  );
}

function InsightPanel({ rows, matrixRows }) {
  const passStats = meanStd(rows.map((row) => row.passes));
  const supportStats = meanStd(rows.map((row) => row.supportsGenerated));
  const avgSupportDistance = getRowsSupportAvgDistance(rows);

  return (
    <section className="analytics-panel">
      <div className="panel-heading">
        <span>Lectura rapida</span>
        <Sparkles size={18} />
      </div>
      <div className="insight-list">
        <div>
          <strong>{formatMetric(passStats.mean, 1)}</strong>
          <span>pases por jugada · dt {formatMetric(passStats.std ?? 0, 1)}</span>
        </div>
        <div>
          <strong>{formatMetric(supportStats.mean, 1)}</strong>
          <span>apoyos/jugada · dt {formatMetric(supportStats.std ?? 0, 1)} · {supportDistanceText(avgSupportDistance)}</span>
        </div>
      </div>
    </section>
  );
}

function MetricLeaders({ title, players: metricPlayers, field, getMeta }) {
  const sortedPlayers = [...metricPlayers].sort((a, b) => b[field] - a[field]);
  const max = Math.max(...sortedPlayers.map((player) => player[field]), 1);

  return (
    <article className="metric-leaders">
      <strong>{title}</strong>
      <div className="metric-scroll">
        {sortedPlayers.map((player) => (
          <div key={`${field}-${player.id}-${player.matchId}`} className="metric-row">
            <span>{player.name}{getPlayerPosition(player) && <em>{getPlayerPosition(player)}</em>}</span>
            <small>{player[field]}{getMeta ? ` · ${getMeta(player)}` : ""}</small>
            <i>
              <b style={{ width: `${(player[field] / max) * 100}%` }} />
            </i>
          </div>
        ))}
      </div>
    </article>
  );
}

function SupportTypeLeaders({ players: metricPlayers }) {
  return (
    <>
      {["seguridad", "continuidad", "progresion", "superacion"].map((type) => (
        <SupportTypeBox key={type} type={type} players={metricPlayers} />
      ))}
    </>
  );
}

function SupportTypeBox({ type, players: metricPlayers }) {
  const rows = metricPlayers
    .map((player) => ({ ...player, supportValue: player.supportTypes?.[type] ?? 0 }))
    .filter((player) => player.supportValue > 0)
    .sort((a, b) => b.supportValue - a.supportValue);
  const max = Math.max(...rows.map((row) => row.supportValue), 1);

  return (
    <article className="metric-leaders metric-leaders--support">
      <strong>Apoyos de {type}</strong>
      <div className="metric-scroll">
        {rows.map((row) => (
          <div key={`${type}-${row.id}-${row.matchId}`} className="metric-row metric-row--support">
            <span>{row.name}</span>
            <small>{row.supportValue} · {supportDistanceText(getPlayerSupportAvgDistance(row, type))}</small>
            <i>
              <b style={{ width: `${(row.supportValue / max) * 100}%` }} />
            </i>
          </div>
        ))}
      </div>
    </article>
  );
}

function PlayLibrary({ rows }) {
  const sortedRows = [...rows].sort((a, b) => (
    a.matchId - b.matchId
    || (a.period ?? 0) - (b.period ?? 0)
    || a.entryTime - b.entryTime
    || a.intervalId - b.intervalId
  ));

  return (
    <section className="analytics-panel analytics-panel--full play-library">
      <div className="panel-heading">
        <span>Biblioteca de jugadas</span>
        <Layers size={18} />
      </div>
      <div className="library-list">
        {sortedRows.map((row) => {
          const play = playTypes.find((item) => item.id === row.playId);
          const match = matchCards.find((item) => item.id === row.matchId);

          return (
            <Link
              key={`${row.matchId}-${row.intervalId}`}
              to={`/analisis/jugada/${row.matchId}/${row.intervalId}`}
              className="library-row"
            >
              <span>{play?.shortLabel ?? "Jugada"}</span>
              <strong>{formatMinute(row.entryTime)}</strong>
              <small>{match?.rival ?? row.matchId}</small>
              <em>{row.outcome.split("_").join(" ")}</em>
            </Link>
          );
        })}
      </div>
    </section>
  );
}

let hlsScriptPromise;

function loadHlsScript() {
  if (window.Hls) {
    return Promise.resolve(window.Hls);
  }
  if (!hlsScriptPromise) {
    hlsScriptPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "https://cdn.jsdelivr.net/npm/hls.js@latest";
      script.async = true;
      script.onload = () => resolve(window.Hls);
      script.onerror = reject;
      document.head.appendChild(script);
    });
  }
  return hlsScriptPromise;
}

const DEFAULT_SEQUENCE_VIEW = { zoom: 1.45, pan: { x: 50, y: 58 } };
function HlsSequencePlayer({ source, range, onError, initialView = DEFAULT_SEQUENCE_VIEW, objectFit = "cover" }) {
  const videoRef = useRef(null);
  const stageRef = useRef(null);
  const dragRef = useRef(null);
  const [zoom, setZoom] = useState(initialView.zoom);
  const [pan, setPan] = useState(initialView.pan);
  const [currentTime, setCurrentTime] = useState(range ? Math.max(0, range.start) : 0);
  const [duration, setDuration] = useState(range ? Math.max(range.start + 1, range.end) : 0);
  const [isPaused, setIsPaused] = useState(true);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !source) {
      return undefined;
    }

    let hls;
    let cancelled = false;
    const hasRange = Boolean(range);
    const start = hasRange ? Math.max(0, range.start) : 0;
    const end = hasRange ? Math.max(start + 1, range.end) : null;
    const replay = () => {
      if (hasRange) {
        video.currentTime = start;
        video.play().catch(() => {});
      }
      setCurrentTime(video.currentTime || start);
      setDuration(hasRange ? end : video.duration || 0);
    };
    const stopAtEnd = () => {
      setCurrentTime(video.currentTime);
      if (hasRange && video.currentTime >= end) {
        video.pause();
        video.currentTime = end;
        setCurrentTime(end);
      }
    };
    const keepInsideRange = () => {
      if (!hasRange) {
        return;
      }
      if (video.currentTime < start) {
        video.currentTime = start;
        setCurrentTime(start);
      }
      if (video.currentTime > end) {
        video.pause();
        video.currentTime = end;
        setCurrentTime(end);
      }
    };
    const updateDuration = () => {
      setDuration(hasRange ? end : video.duration || 0);
      setCurrentTime(video.currentTime || start);
    };
    const markPlaying = () => setIsPaused(false);
    const markPaused = () => setIsPaused(true);

    video.addEventListener("timeupdate", stopAtEnd);
    video.addEventListener("seeking", keepInsideRange);
    video.addEventListener("loadedmetadata", updateDuration);
    video.addEventListener("play", markPlaying);
    video.addEventListener("pause", markPaused);

    if (/\.m3u8([?#].*)?$/i.test(source)) {
      if (video.canPlayType("application/vnd.apple.mpegurl")) {
        video.src = source;
        video.addEventListener("loadedmetadata", replay, { once: true });
      } else {
        loadHlsScript()
          .then((Hls) => {
            if (cancelled || !Hls?.isSupported()) {
              onError?.();
              return;
            }
            hls = new Hls({ startPosition: start });
            hls.loadSource(source);
            hls.attachMedia(video);
            hls.on(Hls.Events.MANIFEST_PARSED, replay);
            hls.on(Hls.Events.ERROR, (_, data) => {
              if (data?.fatal) {
                onError?.();
              }
            });
          })
          .catch(() => onError?.());
      }
    } else {
      video.src = hasRange ? appendVideoRange(source, start, end) : source;
      if (hasRange) {
        video.addEventListener("loadedmetadata", replay, { once: true });
      }
    }

    return () => {
      cancelled = true;
      video.removeEventListener("timeupdate", stopAtEnd);
      video.removeEventListener("seeking", keepInsideRange);
      video.removeEventListener("loadedmetadata", updateDuration);
      video.removeEventListener("play", markPlaying);
      video.removeEventListener("pause", markPaused);
      hls?.destroy();
    };
  }, [source, range, onError]);

  const seekMin = range ? Math.max(0, range.start) : 0;
  const seekMax = range ? Math.max(seekMin + 1, range.end) : Math.max(seekMin + 1, duration || 1);
  const safeCurrentTime = Math.min(seekMax, Math.max(seekMin, currentTime || seekMin));

  const togglePlayback = () => {
    const video = videoRef.current;
    if (!video) {
      return;
    }
    if (video.paused) {
      if (video.currentTime >= seekMax) {
        video.currentTime = seekMin;
        setCurrentTime(seekMin);
      }
      video.play().catch(() => {});
      return;
    }
    video.pause();
  };

  const seekVideo = (event) => {
    const video = videoRef.current;
    if (!video) {
      return;
    }
    const nextTime = Number(event.target.value);
    const boundedTime = Math.min(seekMax, Math.max(seekMin, nextTime));
    video.currentTime = boundedTime;
    setCurrentTime(boundedTime);
  };

  const toggleFullscreen = () => {
    stageRef.current?.requestFullscreen?.();
  };

  const setView = (nextZoom, nextPan = pan) => {
    setZoom(Math.min(3.4, Math.max(1, nextZoom)));
    setPan({
      x: Math.min(100, Math.max(0, nextPan.x)),
      y: Math.min(100, Math.max(0, nextPan.y)),
    });
  };

  const resetView = () => {
    setView(initialView.zoom, initialView.pan);
  };

  const handleWheel = (event) => {
    event.preventDefault();
    const rect = event.currentTarget.getBoundingClientRect();
    const cursorPan = {
      x: ((event.clientX - rect.left) / rect.width) * 100,
      y: ((event.clientY - rect.top) / rect.height) * 100,
    };
    const direction = event.deltaY < 0 ? 1 : -1;
    const nextZoom = Math.min(3.4, Math.max(1, zoom + direction * 0.16));
    setZoom(nextZoom);
    if (direction > 0) {
      setPan((current) => ({
        x: current.x + (cursorPan.x - current.x) * 0.35,
        y: current.y + (cursorPan.y - current.y) * 0.35,
      }));
    }
  };

  const startDrag = (event) => {
    if (zoom <= 1) {
      return;
    }
    dragRef.current = { x: event.clientX, y: event.clientY, pan };
    event.currentTarget.setPointerCapture?.(event.pointerId);
  };

  const moveDrag = (event) => {
    if (!dragRef.current) {
      return;
    }
    const dx = (event.clientX - dragRef.current.x) / (4.5 * zoom);
    const dy = (event.clientY - dragRef.current.y) / (4.5 * zoom);
    setPan({
      x: Math.min(100, Math.max(0, dragRef.current.pan.x - dx)),
      y: Math.min(100, Math.max(0, dragRef.current.pan.y - dy)),
    });
  };

  const stopDrag = () => {
    dragRef.current = null;
  };

  return (
    <div className="sequence-player">
      <div
        ref={stageRef}
        className={zoom > 1 ? "sequence-player__stage is-zoomed" : "sequence-player__stage"}
        onWheel={handleWheel}
      >
        <video
          ref={videoRef}
          muted
          playsInline
          preload="metadata"
          style={{
            width: "100%",
            height: "100%",
            objectFit,
            objectPosition: `${pan.x}% ${pan.y}%`,
            transform: `scale(${zoom})`,
            transformOrigin: `${pan.x}% ${pan.y}%`,
          }}
        />
        <div
          className="sequence-player__pan-layer"
          aria-hidden="true"
          onPointerDown={startDrag}
          onPointerMove={moveDrag}
          onPointerUp={stopDrag}
          onPointerCancel={stopDrag}
        />
      </div>
      <div className="sequence-player__tools">
        <button type="button" onClick={togglePlayback} aria-label={isPaused ? "Reanudar video" : "Pausar video"}>
          {isPaused ? <Play size={15} /> : <Pause size={15} />}
          <span>{isPaused ? "Reanudar" : "Pausar"}</span>
        </button>
        <label className="sequence-player__seek" aria-label="Mover video adelante o atras">
          <input
            type="range"
            min={seekMin}
            max={seekMax}
            step="0.1"
            value={safeCurrentTime}
            onChange={seekVideo}
          />
        </label>
        <button type="button" onClick={() => setView(1, { x: 50, y: 50 })} aria-label="Ver campo completo">
          <Maximize2 size={15} />
          <span>Campo</span>
        </button>
        <button type="button" onClick={resetView} aria-label="Vista de jugada">
          <Move size={15} />
          <span>Jugada</span>
        </button>
        <button type="button" onClick={() => setView(2.1)} aria-label="Acercar jugada">
          <Move size={15} />
          <span>Cerca {zoom.toFixed(1)}x</span>
        </button>
        <button type="button" onClick={resetView} aria-label="Restablecer vista">
          <RotateCcw size={15} />
          <span>Reset</span>
        </button>
        <button type="button" onClick={toggleFullscreen} aria-label="Pantalla completa">
          <Maximize2 size={15} />
          <span>Grande</span>
        </button>
      </div>
    </div>
  );
}

function PlainVideoPlayer({ source, onError, variant = "default" }) {
  return (
    <div className={`plain-video-frame plain-video-frame--${variant}`}>
      <video
        className="plain-video-player"
        src={source}
        controls
        playsInline
        preload="metadata"
        onError={onError}
      />
    </div>
  );
}

function PlayVideoPanel({ title, source, note, range, interactive = false, initialView, objectFit, variant = "default" }) {
  const [hasError, setHasError] = useState(false);

  return (
    <article className={`play-video-card play-video-card--${variant}`}>
      <div className="play-video-card__heading">
        <span>{title}</span>
        <Maximize2 size={16} />
      </div>
      {source && !hasError ? (
        interactive ? (
          <HlsSequencePlayer
            source={source}
            range={range}
            initialView={initialView}
            objectFit={objectFit}
            onError={() => setHasError(true)}
          />
        ) : (
          <PlainVideoPlayer source={source} variant={variant} onError={() => setHasError(true)} />
        )
      ) : (
        <div className="play-video-empty">
          <Video size={30} />
          <strong>Video no disponible</strong>
          <span>{note}</span>
        </div>
      )}
      {range && <span className="play-video-range">Corte: {formatVideoRange(range)}</span>}
    </article>
  );
}

function buildPassSteps(play, rows) {
  const passers = rows.filter((row) => row.passesAttempted > 0);
  const carriers = rows.filter((row) => row.roles.includes("poseedor") || row.touches > 0);
  const supports = rows.filter((row) => row.supports > 0);
  const carrierPressure = carriers.map((row) => row.avgPressure).filter((value) => value > 0);
  const fallbackPressure = carrierPressure.length
    ? carrierPressure.reduce((sum, value) => sum + value, 0) / carrierPressure.length
    : play.pressure;
  const count = Math.max(1, play.passes || passers.length || 1);

  return Array.from({ length: count }, (_, index) => {
    const passer = passers[index] ?? carriers[index % Math.max(1, carriers.length)] ?? rows[index % Math.max(1, rows.length)];
    const receiver = carriers[(index + 1) % Math.max(1, carriers.length)] ?? passer;
    const orderedSupports = supports.filter((_, supportIndex) => supportIndex % count === index || count === 1);
    const pressure = [passer?.avgPressure, receiver?.avgPressure, fallbackPressure, play.pressure].find((value) => value > 0) ?? 0;

    return {
      order: index + 1,
      passer,
      receiver,
      supports: orderedSupports.length ? orderedSupports : supports.slice(0, Math.min(3, supports.length)),
      pressure,
    };
  });
}

function getTerminalAction(outcome) {
  const normalized = outcome.toLowerCase();
  if (normalized.includes("gol")) {
    return { label: "Gol", detail: "La secuencia acaba en gol" };
  }
  if (normalized.includes("remate")) {
    return { label: "Tiro", detail: "La secuencia acaba en remate" };
  }
  if (normalized.includes("centro")) {
    return { label: "Centro", detail: "La secuencia acaba en centro o balon pasado" };
  }
  if (normalized.includes("perdida") || normalized.includes("recuperacion")) {
    return { label: "Perdida", detail: "La secuencia acaba con perdida o recuperacion rival" };
  }
  if (normalized.includes("falta_cometida")) {
    return { label: "Falta cometida", detail: "La secuencia acaba con falta cometida por mi equipo" };
  }
  if (normalized.includes("falta") || normalized.includes("penalti")) {
    return { label: "Falta", detail: "La secuencia acaba en accion a balon parado" };
  }
  if (normalized.includes("balon_parado")) {
    return { label: "Balon parado", detail: "La secuencia acaba en accion a balon parado" };
  }
  if (normalized.includes("continuidad")) {
    return { label: "Continuidad", detail: "La secuencia sigue sin finalizacion detectada" };
  }
  if (normalized.includes("fuera_de_juego")) {
    return { label: "Fuera de juego", detail: "La secuencia acaba en fuera de juego" };
  }
  return { label: compactOutcomeLabel(outcome), detail: `Desenlace etiquetado: ${compactOutcomeLabel(outcome)}` };
}

function actionLabel(action) {
  const labels = {
    pass: "Pase",
    centro: "Centro",
    tiro: "Tiro",
    corner: "Corner",
    falta: "Falta",
    balon_parado: "ABP",
    entrada_area: "Entrada",
    conduccion: "Conduccion",
    pase_largo: "Pase largo",
    balon_dividido: "Balon dividido",
    rival_pase: "Rival pase",
    rival_toque: "Rival toque",
    rival_recuperacion: "Rival recupera",
    perdida: "Perdida",
  };
  return labels[action.type] ?? action.type;
}

function mapPoint(point, field) {
  return {
    x: Math.max(0.8, Math.min(field.length - 0.8, (point?.x ?? 0) * field.length)),
    y: Math.max(0.8, Math.min(field.width - 0.8, (1 - (point?.y ?? 0)) * field.width)),
  };
}

function mapLabPoint(point) {
  return mapPoint(point, LAB_FIELD);
}

function mapLabPlayerSnapshot(player, index, team, fallbackPoints) {
  const mapped = mapLabPoint(player);
  return {
    id: `${team}-${player.playerId ?? index}`,
    playerId: player.playerId,
    name: player.name,
    role: player.role || fallbackPoints[index]?.role || "JUG",
    team,
    x: mapped.x,
    y: mapped.y,
    velocityMps: Number(player.velocityMps) || 0,
    velocityKmh: Number(player.velocityKmh) || 0,
    directionRad: Number.isFinite(Number(player.directionRad)) ? Number(player.directionRad) : null,
    isPossessor: Boolean(player.isPossessor),
    supportType: player.supportType,
  };
}

function clampLabPoint(point) {
  return {
    x: Math.max(1.2, Math.min(LAB_FIELD.length - 1.2, point.x)),
    y: Math.max(1.2, Math.min(LAB_FIELD.width - 1.2, point.y)),
  };
}

function makeLabPlayer(player, index, team = "mi_equipo", points = LAB_DEFAULT_POINTS) {
  const point = points[index % points.length];
  return {
    id: `${team}-${player.id ?? index}`,
    playerId: player.id,
    name: player.name,
    role: point.role,
    team,
    x: point.x * LAB_FIELD.length,
    y: point.y * LAB_FIELD.width,
  };
}

function makeLabRivals(ball, pressure = 0.35) {
  const pressureShift = Math.min(7, Math.max(0, pressure * 7));
  return LAB_RIVAL_POINTS.map((row, index) => {
    const base = {
      x: row.x * LAB_FIELD.length,
      y: row.y * LAB_FIELD.width,
    };
    const dx = ball.x - base.x;
    const dy = ball.y - base.y;
    const length = Math.max(1, Math.hypot(dx, dy));
    return {
      id: `r-${index + 1}`,
      name: `Rival ${index + 1}`,
      role: row.role,
      team: "rival",
      x: clampLabPoint({ x: base.x + (dx / length) * pressureShift, y: base.y + (dy / length) * pressureShift }).x,
      y: clampLabPoint({ x: base.x + (dx / length) * pressureShift, y: base.y + (dy / length) * pressureShift }).y,
    };
  });
}

function getActionPlayers(action) {
  const known = new Map();
  const addKnown = (key, data) => {
    if (!key || !data.name || !data.point) {
      return;
    }
    known.set(String(key), {
      playerId: key,
      name: data.name,
      point: mapLabPoint(data.point),
      role: data.role,
      supportType: data.supportType,
    });
  };

  addKnown(action.playerId ?? action.playerName, {
    name: action.playerName,
    point: action.start ?? action.end,
    role: "POS",
  });
  addKnown(action.receiverId ?? action.receiverName, {
    name: action.receiverName,
    point: action.end,
    role: "REC",
  });
  (action.supports ?? []).forEach((support) => {
    addKnown(support.playerId ?? support.playerName, {
      name: support.playerName,
      point: support,
      role: support.type?.slice(0, 3).toUpperCase() ?? "AP",
      supportType: support.type,
    });
  });

  return [...known.values()];
}

function buildMiEquipoPieces(action) {
  if (action?.snapshotPlayers?.length) {
    return action.snapshotPlayers
      .filter((player) => player.team === "mi_equipo")
      .slice(0, 11)
      .map((player, index) => mapLabPlayerSnapshot(player, index, "mi_equipo", LAB_DEFAULT_POINTS));
  }

  const knownPlayers = action ? getActionPlayers(action) : [];
  const used = new Set(knownPlayers.map((player) => String(player.playerId ?? player.name)));
  const lineup = [
    ...knownPlayers.map((player) => ({ id: player.playerId, name: player.name, labData: player })),
    ...players
      .filter((player) => !used.has(String(player.id)) && !used.has(player.name))
      .slice(0, Math.max(0, 11 - knownPlayers.length)),
  ].slice(0, 11);

  return lineup.map((player, index) => {
    const piece = makeLabPlayer(player, index);
    if (!player.labData) {
      return piece;
    }
    return {
      ...piece,
      id: `mi_equipo-${player.labData.playerId ?? player.labData.name}`,
      playerId: player.labData.playerId,
      name: player.labData.name,
      role: player.labData.role,
      supportType: player.labData.supportType,
      x: player.labData.point.x,
      y: player.labData.point.y,
    };
  });
}

function buildDefaultLabState() {
  const starters = buildMiEquipoPieces(null);
  const ball = { id: "ball", x: LAB_FIELD.length / 2, y: LAB_FIELD.width / 2 };
  return {
    source: null,
    selectedAction: null,
    ball,
    pieces: [...starters, ...makeLabRivals(ball, 0.35)],
  };
}

function buildPlayLabState(play, sequence, actionOrder) {
  const defaultState = buildDefaultLabState();
  if (!play || !sequence?.actions?.length) {
    return defaultState;
  }

  const action = sequence.actions.find((step) => String(step.order) === String(actionOrder)) ?? sequence.actions[0];
  const ball = mapLabPoint(action.end ?? action.start);
  const snapshotRivals = (action.snapshotPlayers ?? [])
    .filter((player) => player.team === "rival")
    .slice(0, 11)
    .map((player, index) => mapLabPlayerSnapshot(player, index, "rival", LAB_RIVAL_POINTS));

  return {
    source: play,
    selectedAction: action,
    ball,
    pieces: [
      ...buildMiEquipoPieces(action),
      ...(snapshotRivals.length === 11 ? snapshotRivals : makeLabRivals(ball, action.pressure ?? play.pressure)),
    ],
  };
}

function getDistance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function normalizePlayerName(name) {
  return String(name ?? "").trim().toLowerCase();
}

function sequenceKey(matchId, intervalId) {
  return `${matchId}-${intervalId}`;
}

function buildSequenceSupportMetrics(sequences) {
  const map = new Map();
  sequences.forEach((sequence) => {
    const supportEvents = sequence.supportEvents ?? [];
    map.set(sequenceKey(sequence.matchId, sequence.intervalId), {
      generated: supportEvents.length,
    });
  });
  return map;
}

function getSequenceField(sequence) {
  const match = matchCards.find((item) => String(item.id) === String(sequence?.matchId));
  return {
    length: match?.fieldLength ?? DEFAULT_FIELD_LENGTH,
    width: match?.fieldWidth ?? DEFAULT_FIELD_WIDTH,
  };
}

function getSupportPossessorPoint(action) {
  return action?.snapshotPlayers?.find((player) => player.team === "mi_equipo" && player.isPossessor) ?? action?.start ?? null;
}

function getSupportPoint(action, support) {
  if (Number.isFinite(Number(support?.x)) && Number.isFinite(Number(support?.y))) {
    return support;
  }
  return action?.snapshotPlayers?.find((player) => (
    String(player.playerId) === String(support?.playerId)
    || normalizePlayerName(player.name) === normalizePlayerName(support?.playerName)
  )) ?? null;
}

function getSupportDistance(action, support, field) {
  const possessor = getSupportPossessorPoint(action);
  const supportPoint = getSupportPoint(action, support);
  const x1 = Number(possessor?.x);
  const y1 = Number(possessor?.y);
  const x2 = Number(supportPoint?.x);
  const y2 = Number(supportPoint?.y);
  if (![x1, y1, x2, y2].every(Number.isFinite)) {
    return null;
  }
  return Math.hypot((x1 - x2) * field.length, (y1 - y2) * field.width);
}

function mapSequenceSnapshotPiece(player, index, field) {
  const mapped = mapPoint(player, field);
  return {
    id: `${player.team}-${player.playerId ?? index}`,
    playerId: player.playerId,
    name: player.name,
    role: player.role || "JUG",
    team: player.team,
    x: mapped.x,
    y: mapped.y,
    isPossessor: Boolean(player.isPossessor),
    supportType: player.supportType,
  };
}

function getActionSupportDisplayRows(action, field) {
  const snapshotPlayers = action?.snapshotPlayers ?? [];
  if (snapshotPlayers.length) {
    const pieces = snapshotPlayers.map((player, index) => mapSequenceSnapshotPiece(player, index, field));
    const mi_equipo = pieces.filter((piece) => piece.team === "mi_equipo");
    const actionStart = mapPoint(action?.start ?? action?.end, field);
    const possessor = mi_equipo.find((piece) => piece.isPossessor)
      ?? mi_equipo.find((piece) => String(piece.playerId) === String(action?.playerId))
      ?? mi_equipo.map((piece) => ({ ...piece, distance: getDistance(piece, actionStart) })).sort((a, b) => a.distance - b.distance)[0];
    if (possessor && pieces.some((piece) => piece.team === "rival")) {
      return calculateSupportsForPieces(pieces, possessor, field, false).map((piece) => ({
        id: piece.id,
        playerId: piece.playerId,
        playerName: piece.name,
        type: piece.type,
        point: { x: piece.x, y: piece.y },
        distance: piece.distance,
      }));
    }
  }

  return (action?.supports ?? []).map((support, index) => {
    const supportPoint = getSupportPoint(action, support);
    return {
      ...support,
      id: `${support.playerId ?? support.playerName ?? index}-${support.type ?? "apoyo"}`,
      playerName: support.playerName ?? "Jugador",
      type: normalizeSupportType(support.type) || "sin_tipo",
      point: supportPoint ? mapPoint(supportPoint, field) : null,
      distance: getSupportDistance(action, support, field),
    };
  });
}

function addDistanceBucket(map, key, distance) {
  if (!key || !Number.isFinite(distance)) {
    return;
  }
  const bucket = map.get(key) ?? { total: 0, count: 0, sumSq: 0 };
  bucket.total += distance;
  bucket.count += 1;
  bucket.sumSq += distance ** 2;
  map.set(key, bucket);
}

function bucketAverage(bucket) {
  return bucket?.count ? bucket.total / bucket.count : null;
}

function bucketStd(bucket) {
  if (!bucket?.count || bucket.count < 2) {
    return null;
  }
  const mean = bucket.total / bucket.count;
  const variance = Math.max(0, (bucket.sumSq / bucket.count) - (mean ** 2));
  return Math.sqrt(variance);
}

function bucketStats(bucket) {
  const average = bucketAverage(bucket);
  if (!Number.isFinite(average)) {
    return null;
  }
  return {
    average,
    std: bucketStd(bucket),
    count: bucket.count,
  };
}

function mergeBucket(target, source) {
  if (!source?.count) {
    return target;
  }
  target.total += source.total;
  target.count += source.count;
  target.sumSq += source.sumSq ?? (source.count === 1 ? source.total ** 2 : 0);
  return target;
}

function buildSupportDistanceStats(sequences) {
  const stats = {
    all: { total: 0, count: 0, sumSq: 0 },
    bySequence: new Map(),
    bySequenceType: new Map(),
    bySequencePlayerType: new Map(),
    byPlayer: new Map(),
    byPlayerMatch: new Map(),
    byPlayerType: new Map(),
    byPlayerMatchType: new Map(),
  };

  sequences.forEach((sequence) => {
    const field = getSequenceField(sequence);
    const seqKey = sequenceKey(sequence.matchId, sequence.intervalId);
    (sequence.actions ?? []).forEach((action) => {
      (action.supports ?? []).forEach((support) => {
        const distance = getSupportDistance(action, support, field);
        const type = String(support.type ?? "sin_tipo").trim().toLowerCase();
        const idKey = support.playerId ? `id:${support.playerId}` : null;
        const nameKey = support.playerName ? `name:${normalizePlayerName(support.playerName)}` : null;
        const playerKeys = [idKey, nameKey].filter(Boolean);

        mergeBucket(stats.all, { total: distance, count: Number.isFinite(distance) ? 1 : 0, sumSq: Number.isFinite(distance) ? distance ** 2 : 0 });
        addDistanceBucket(stats.bySequence, seqKey, distance);
        addDistanceBucket(stats.bySequenceType, `${seqKey}|${type}`, distance);
        if (support.playerName) {
          addDistanceBucket(stats.bySequencePlayerType, `${seqKey}|${type}|${normalizePlayerName(support.playerName)}`, distance);
        }
        playerKeys.forEach((key) => {
          addDistanceBucket(stats.byPlayer, key, distance);
          addDistanceBucket(stats.byPlayerMatch, `${key}|${sequence.matchId}`, distance);
          addDistanceBucket(stats.byPlayerType, `${key}|${type}`, distance);
          addDistanceBucket(stats.byPlayerMatchType, `${key}|${sequence.matchId}|${type}`, distance);
        });
      });
    });
  });

  return stats;
}

function formatDistanceMeters(value) {
  return Number.isFinite(value) ? `${value.toFixed(1)} m` : "s/d";
}

function supportDistanceText(value, label = "dist. media") {
  if (value && typeof value === "object") {
    const base = `${label} ${formatDistanceMeters(value.average)}`;
    return Number.isFinite(value.std) ? `${base} · dt ${formatDistanceMeters(value.std)}` : base;
  }
  return `${label} ${formatDistanceMeters(value)}`;
}

function getRowsSupportAvgDistance(rows) {
  const total = rows.reduce((acc, row) => {
    const bucket = supportDistanceStats.bySequence.get(sequenceKey(row.matchId, row.intervalId));
    return mergeBucket(acc, bucket);
  }, { total: 0, count: 0, sumSq: 0 });
  return bucketStats(total);
}

function getSequenceSupportAvgDistance(sequence, type = null) {
  if (!sequence) {
    return null;
  }
  const key = sequenceKey(sequence.matchId, sequence.intervalId);
  return bucketStats(type ? supportDistanceStats.bySequenceType.get(`${key}|${type}`) : supportDistanceStats.bySequence.get(key));
}

function getSequencePlayerSupportAvgDistance(sequence, type, playerName) {
  if (!sequence || !playerName) {
    return null;
  }
  return bucketStats(
    supportDistanceStats.bySequencePlayerType.get(`${sequenceKey(sequence.matchId, sequence.intervalId)}|${type}|${normalizePlayerName(playerName)}`),
  );
}

function getPlayerSupportAvgDistance(player, type = null) {
  const keys = [
    player?.id ? `id:${player.id}` : null,
    player?.name ? `name:${normalizePlayerName(player.name)}` : null,
  ].filter(Boolean);
  const matchId = player?.matchId && player.matchId !== "all" ? player.matchId : null;
  const maps = type
    ? [
        matchId ? supportDistanceStats.byPlayerMatchType : null,
        supportDistanceStats.byPlayerType,
      ]
    : [
        matchId ? supportDistanceStats.byPlayerMatch : null,
        supportDistanceStats.byPlayer,
      ];
  const suffixes = type
    ? [matchId ? `|${matchId}|${type}` : null, `|${type}`]
    : [matchId ? `|${matchId}` : null, ""];

  for (const key of keys) {
    for (let index = 0; index < maps.length; index += 1) {
      const map = maps[index];
      const suffix = suffixes[index];
      if (!map || suffix === null) {
        continue;
      }
      const stats = bucketStats(map.get(`${key}${suffix}`));
      if (stats) {
        return stats;
      }
    }
  }
  return null;
}

function normVec(vec, fallback = { x: 1, y: 0 }) {
  const length = Math.hypot(vec.x, vec.y);
  if (length > 0.001) {
    return { x: vec.x / length, y: vec.y / length };
  }
  return normVec(fallback, { x: 1, y: 0 });
}

function rotateVec(vec, degrees) {
  const rad = (degrees * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  return { x: vec.x * cos - vec.y * sin, y: vec.x * sin + vec.y * cos };
}

function angleDiff(a, b) {
  return Math.atan2(Math.sin(a - b), Math.cos(a - b));
}

function getLabPossessor(state, preferTracked = true) {
  const mi_equipo = state.pieces.filter((piece) => piece.team === "mi_equipo");
  const trackedPossessor = preferTracked ? mi_equipo.find((piece) => piece.isPossessor) : null;
  if (trackedPossessor) {
    return trackedPossessor;
  }
  const nearest = mi_equipo
    .map((piece) => ({ ...piece, distance: getDistance(piece, state.ball) }))
    .sort((a, b) => a.distance - b.distance)[0];
  if (nearest && nearest.distance <= 4.2) {
    return nearest;
  }
  const actionId = state.selectedAction?.receiverId || state.selectedAction?.playerId;
  return mi_equipo.find((piece) => String(piece.playerId) === String(actionId)) ?? null;
}

function isPassIntercepted(from, to, rivals) {
  const vx = to.x - from.x;
  const vy = to.y - from.y;
  const total = Math.hypot(vx, vy);
  if (total <= 0.001) {
    return false;
  }
  const ux = vx / total;
  const uy = vy / total;
  return rivals.some((rival) => {
    const rx = rival.x - from.x;
    const ry = rival.y - from.y;
    const projection = rx * ux + ry * uy;
    if (projection < -1 || projection > total + 1) {
      return false;
    }
    const closest = {
      x: from.x + Math.max(0, Math.min(total, projection)) * ux,
      y: from.y + Math.max(0, Math.min(total, projection)) * uy,
    };
    const threshold = 1.2 + projection * 0.12;
    return getDistance(rival, closest) < threshold;
  });
}

function isGoalkeeperRole(role) {
  const normalized = String(role ?? "").trim().toUpperCase();
  return normalized === "POR" || normalized === "GK" || normalized.includes("PORT");
}

function splitRivalsFallback(rivals) {
  const sorted = [...rivals].filter((rival) => Number.isFinite(rival.x)).sort((a, b) => a.x - b.x);
  if (sorted.length < 3) {
    return null;
  }
  const groups = [[], [], []];
  sorted.forEach((rival, index) => {
    groups[Math.min(2, Math.floor((index * 3) / sorted.length))].push(rival);
  });
  return groups.every((group) => group.length) ? groups : null;
}

function splitRivalsIntoLines(rivals) {
  const fieldPlayers = rivals.filter((rival) => !isGoalkeeperRole(rival.role) && Number.isFinite(rival.x) && Number.isFinite(rival.y));
  const source = fieldPlayers.length >= 3 ? fieldPlayers : rivals.filter((rival) => Number.isFinite(rival.x) && Number.isFinite(rival.y));
  if (source.length < 3) {
    return null;
  }

  const sorted = [...source].sort((a, b) => a.x - b.x);
  let centers = [
    sorted[0].x,
    sorted[Math.floor((sorted.length - 1) / 2)].x,
    sorted[sorted.length - 1].x,
  ];
  let groups = [[], [], []];

  for (let iteration = 0; iteration < 6; iteration += 1) {
    groups = [[], [], []];
    sorted.forEach((rival) => {
      const nearestCenter = centers
        .map((center, index) => ({ index, distance: Math.abs(rival.x - center) }))
        .sort((a, b) => a.distance - b.distance)[0].index;
      groups[nearestCenter].push(rival);
    });
    centers = centers.map((center, index) => (
      groups[index].length
        ? groups[index].reduce((sum, rival) => sum + rival.x, 0) / groups[index].length
        : center
    ));
  }

  if (!groups.every((group) => group.length)) {
    return splitRivalsFallback(source);
  }

  return groups
    .map((group, index) => ({
      group,
      center: group.reduce((sum, rival) => sum + rival.x, 0) / group.length,
      index,
    }))
    .sort((a, b) => a.center - b.center)
    .map((row) => row.group);
}

function lineXAtY(line, y) {
  const points = [...(line ?? [])]
    .filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y))
    .sort((a, b) => a.y - b.y);
  if (!points.length) {
    return null;
  }
  if (points.length === 1 || y <= points[0].y) {
    return points[0].x;
  }
  if (y >= points[points.length - 1].y) {
    return points[points.length - 1].x;
  }
  for (let index = 1; index < points.length; index += 1) {
    const prev = points[index - 1];
    const next = points[index];
    if (y <= next.y) {
      const span = next.y - prev.y;
      if (Math.abs(span) < 0.001) {
        return (prev.x + next.x) / 2;
      }
      const t = (y - prev.y) / span;
      return prev.x + (next.x - prev.x) * t;
    }
  }
  return points[points.length - 1].x;
}

function rivalLineLimitsAt(point, rivalLines, field = LAB_FIELD) {
  const fallback = [0.54, 0.67, 0.80].map((ratio) => ratio * field.length);
  const limits = [
    lineXAtY(rivalLines?.[0], point.y) ?? fallback[0],
    lineXAtY(rivalLines?.[1], point.y) ?? fallback[1],
    lineXAtY(rivalLines?.[2], point.y) ?? fallback[2],
  ].sort((a, b) => a - b);
  return {
    front: limits[0],
    middle: limits[1],
    back: limits[2],
  };
}

function tacticalZoneFor(point, rivalLines, field = LAB_FIELD) {
  const limits = rivalLineLimitsAt(point, rivalLines, field);
  if (point.x >= limits.back) {
    return 3;
  }
  if (point.x >= limits.middle) {
    return 2;
  }
  if (point.x >= limits.front) {
    return 1;
  }
  return 0;
}

function isSimplifiedSuperacion(piece, possessor, possessorZone, receiverZone, rivalLines, field = LAB_FIELD) {
  const limits = rivalLineLimitsAt(piece, rivalLines, field);
  return (
    receiverZone === 3
    && piece.x >= limits.back
    && piece.x >= possessor.x + 3
    && (possessorZone < 3 || piece.x >= possessor.x + 8)
  );
}

function normalizeSupportType(type) {
  return String(type ?? "").trim().toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
}

function supportTypeFor(piece, possessor, rivals, rivalLines, field = LAB_FIELD) {
  const distance = getDistance(piece, possessor);
  if (!Number.isFinite(distance) || distance <= 0.5 || isPassIntercepted(possessor, piece, rivals)) {
    return "no";
  }

  const possessorZone = tacticalZoneFor(possessor, rivalLines, field);
  const receiverZone = tacticalZoneFor(piece, rivalLines, field);

  if (isSimplifiedSuperacion(piece, possessor, possessorZone, receiverZone, rivalLines, field)) {
    return "superacion";
  }
  if (receiverZone < possessorZone) {
    return "seguridad";
  }
  if (possessorZone === 0 && receiverZone === 0 && piece.x < possessor.x) {
    return "seguridad";
  }
  if (receiverZone === possessorZone) {
    return "continuidad";
  }
  if (receiverZone > possessorZone) {
    return "progresion";
  }
  return "no";
}

function calculateSupportsForPieces(pieces, possessor, field = LAB_FIELD, preferProjectSupports = false) {
  if (!possessor) {
    return [];
  }
  const rivals = pieces.filter((piece) => piece.team === "rival");
  const rivalLines = splitRivalsIntoLines(rivals);
  return pieces
    .filter((piece) => piece.team === possessor.team && piece.id !== possessor.id)
    .map((piece) => {
      const projectType = normalizeSupportType(piece.supportType);
      const type = preferProjectSupports && Object.prototype.hasOwnProperty.call(LAB_SUPPORT_COLORS, projectType)
        ? projectType
        : supportTypeFor(piece, possessor, rivals, rivalLines, field);
      return { ...piece, type, distance: getDistance(piece, possessor) };
    })
    .filter((piece) => piece.type !== "no")
    .sort((a, b) => a.distance - b.distance);
}

function calculateLabSupports(state, possessor, preferProjectSupports = false) {
  return calculateSupportsForPieces(state.pieces, possessor, LAB_FIELD, preferProjectSupports);
}

const LAB_PRESSURE_RAW_MAX = 0.45;
const LAB_PRESSURE_EXPONENT = 0.75;

function clip01(value) {
  return Math.min(1, Math.max(0, Number(value) || 0));
}

function calibrateLabPressure(raw) {
  return clip01((clip01(raw) / LAB_PRESSURE_RAW_MAX) ** LAB_PRESSURE_EXPONENT);
}

function pressureCategory(value) {
  if (!Number.isFinite(value)) {
    return "sin poseedor";
  }
  if (value < 0.25) {
    return "baja";
  }
  if (value < 0.5) {
    return "media";
  }
  if (value < 0.75) {
    return "alta";
  }
  return "muy_alta";
}

function elevateLabPressureDisplay(value) {
  if (!Number.isFinite(value)) {
    return value;
  }
  const clipped = clip01(value);
  const midPosition = (clipped - 0.38) / 0.18;
  const midBump = 0.22 * Math.exp(-(midPosition ** 2));
  return clip01(clipped + midBump);
}

function labPressureRawWithoutVelocity(parts) {
  return clip01(
    (0.30 * parts.proximity
    + 0.15 * parts.direction
    + 0.25 * parts.movement
    + 0.10 * parts.noSupports) / 0.80,
  );
}

function calculateLabPressure(state, possessor, supports, facing, preferProjectPressure = false) {
  if (!possessor) {
    return null;
  }
  const rivals = state.pieces.filter((piece) => piece.team === "rival");
  const rivalData = rivals
    .map((rival) => ({ rival, distance: getDistance(rival, possessor) }))
    .filter((row) => Number.isFinite(row.distance));
  if (!rivalData.length) {
    return { value: 0, category: "baja", nearest: null, close: 0, blocked: 0 };
  }
  const distances = rivalData.map((row) => row.distance);
  const nearestDistance = Math.min(...distances);
  const nearest = rivalData[distances.indexOf(nearestDistance)].rival;
  const num1_5 = distances.filter((distance) => distance < 1.5).length;
  const num3 = distances.filter((distance) => distance < 3).length;
  const num5 = distances.filter((distance) => distance < 5).length;
  const pressureAccum = distances.filter((distance) => distance < 8).reduce((sum, distance) => sum + Math.exp(-0.6 * distance), 0);
  const pAccumNorm = Math.min(1, pressureAccum / 3);
  const pRadios = 0.5 * Math.min(1, num1_5) + 0.3 * Math.min(1, num3 / 2) + 0.2 * Math.min(1, num5 / 3);
  const pProximity = clip01(0.7 * pAccumNorm + 0.3 * pRadios);
  const nearestVector = { x: nearest.x - possessor.x, y: nearest.y - possessor.y };
  const cos = Math.max(-1, Math.min(1, facing.x * normVec(nearestVector).x + facing.y * normVec(nearestVector).y));
  const angle = Math.abs((Math.acos(cos) * 180) / Math.PI);
  const directionBase = angle <= 45 ? 1 : angle <= 135 ? 0.6 : 0.35;
  const pDirection = clip01(directionBase * Math.exp(-0.5 * nearestDistance));
  const speedFactor = 0;
  const movementDirs = [
    [0, 1],
    [-45, 0.8],
    [-90, 0.55],
    [-135, 0.3],
    [180, 0.2],
    [135, 0.3],
    [90, 0.55],
    [45, 0.8],
  ];
  const movementScores = movementDirs.map(([degrees, weight]) => {
    const dir = normVec(rotateVec(facing, degrees));
    const alignment = facing.x * dir.x + facing.y * dir.y;
    const adjustedWeight = weight * (1 - speedFactor * Math.max(0, -alignment));
    const out = {
      x: possessor.x + dir.x * 4,
      y: possessor.y + dir.y * 4,
    };
    const outOfPitch = out.x < -0.5 || out.x > LAB_FIELD.length + 0.5 || out.y < -0.5 || out.y > LAB_FIELD.width + 0.5;
    const angleDir = Math.atan2(dir.y, dir.x);
    const blocked = outOfPitch || rivals.some((rival) => {
      const rel = { x: rival.x - possessor.x, y: rival.y - possessor.y };
      const distance = Math.hypot(rel.x, rel.y);
      return distance > 0 && distance <= 5 && Math.abs(angleDiff(Math.atan2(rel.y, rel.x), angleDir)) <= (22.5 * Math.PI) / 180;
    });
    return { blocked, adjustedWeight };
  });
  const totalWeight = movementScores.reduce((sum, row) => sum + row.adjustedWeight, 0);
  const currentBlocked = movementScores[0]?.blocked ?? false;
  const pMovement = clip01(
    0.75 * (totalWeight ? movementScores.reduce((sum, row) => sum + (row.blocked ? row.adjustedWeight : 0), 0) / totalWeight : 0)
    + 0.25 * Number(currentBlocked),
  );
  const supportScore = supports.reduce((sum, support) => sum + ({ seguridad: 0.5, continuidad: 0.6, progresion: 0.8, superacion: 1 }[support.type] ?? 0), 0);
  const pNoSupports = 1 - Math.min(1, supportScore / 4);
  const raw = labPressureRawWithoutVelocity({
    proximity: pProximity,
    direction: pDirection,
    movement: pMovement,
    noSupports: pNoSupports,
  });
  const value = calibrateLabPressure(raw);
  return {
    value,
    category: pressureCategory(value),
    nearest,
    nearestDistance,
    close: num5,
    blocked: movementScores.filter((row) => row.blocked).length,
  };
}

function getLabInsights(state, preferProjectPressure = false) {
  const mi_equipo = state.pieces.filter((piece) => piece.team === "mi_equipo");
  const possessor = getLabPossessor(state, preferProjectPressure);
  const facing = possessor ? normVec({ x: state.ball.x - possessor.x, y: state.ball.y - possessor.y }, { x: 1, y: 0 }) : { x: 1, y: 0 };
  const supports = calculateLabSupports(state, possessor, preferProjectPressure);
  const pressure = calculateLabPressure(state, possessor, supports, facing, preferProjectPressure);
  const forward = mi_equipo
    .filter((piece) => piece.x > state.ball.x + 8)
    .sort((a, b) => getDistance(a, state.ball) - getDistance(b, state.ball))[0];
  const switchSide = mi_equipo
    .filter((piece) => Math.abs(piece.y - state.ball.y) > 22)
    .sort((a, b) => getDistance(a, state.ball) - getDistance(b, state.ball))[0];

  return {
    possessor,
    supports,
    facing,
    pressure,
    plays: [
      forward ? `Pase vertical hacia ${forward.name}` : "Fijar y atraer antes de progresar",
      switchSide ? `Cambio de orientacion con ${switchSide.name}` : "Conservar con apoyo cercano",
      pressure?.value >= 0.55 ? "Salida de seguridad: tercer hombre o descarga" : "Conduccion para ganar metros",
    ],
  };
}

function trimSegment(a, b, pad = 1.05) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const length = Math.hypot(dx, dy);
  if (length <= pad * 2.4) {
    return { start: a, end: b };
  }
  const ux = dx / length;
  const uy = dy / length;
  return {
    start: { x: a.x + ux * pad, y: a.y + uy * pad },
    end: { x: b.x - ux * pad, y: b.y - uy * pad },
  };
}

function PlayPassMap({ play, sequence }) {
  const [selectedPass, setSelectedPass] = useState(1);
  const match = matchCards.find((item) => item.id === play.matchId);
  const field = {
    length: match?.fieldLength ?? DEFAULT_FIELD_LENGTH,
    width: match?.fieldWidth ?? DEFAULT_FIELD_WIDTH,
  };
  const fallbackAction = {
    order: 1,
    type: "entrada_area",
    playerName: "Balon",
    receiverName: "",
    start: { x: play.startX, y: play.startY },
    end: { x: play.entryX, y: play.entryY },
    pressure: play.pressure,
    supports: [],
  };
  const actions = sequence?.actions?.length ? sequence.actions : [fallbackAction];
  const selected = actions.find((step) => step.order === selectedPass) ?? actions[0];
  const selectedSupports = getActionSupportDisplayRows(selected, field);
  const terminalAction = getTerminalAction(play.outcome);
  const goToPass = (delta) => {
    setSelectedPass((current) => {
      const currentIndex = Math.max(0, actions.findIndex((step) => step.order === current));
      const nextIndex = Math.min(actions.length - 1, Math.max(0, currentIndex + delta));
      return actions[nextIndex]?.order ?? current;
    });
  };

  return (
    <section className="analytics-panel play-pass-panel">
      <div className="panel-heading">
        <span>Mapa de pases · {Math.round(field.length)}x{Math.round(field.width)} m</span>
        <Play size={18} />
      </div>
      <div className="pass-map-layout">
        <svg className="pitch-map pass-sequence-map" viewBox={`0 0 ${field.length} ${field.width}`} style={{ aspectRatio: `${field.length} / ${field.width}` }} role="img" aria-label="Secuencia de pases de la jugada">
          <defs>
            <marker id="passArrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto" markerUnits="strokeWidth">
              <path d="M0,0 L7,3.5 L0,7 z" />
            </marker>
          </defs>
          <rect x="0" y="0" width={field.length} height={field.width} className="pass-pitch-bg" />
          <g className="pass-pitch-lines">
            <rect x="0.6" y="0.6" width={field.length - 1.2} height={field.width - 1.2} />
            <line x1={field.length / 2} y1="0.6" x2={field.length / 2} y2={field.width - 0.6} />
            <circle cx={field.length / 2} cy={field.width / 2} r="9.15" />
            <circle cx={field.length / 2} cy={field.width / 2} r="0.45" />
            <rect x="0.6" y={(field.width - 40.3) / 2} width="16.5" height="40.3" />
            <rect x={field.length - 17.1} y={(field.width - 40.3) / 2} width="16.5" height="40.3" />
            <rect x="0.6" y={(field.width - 18.3) / 2} width="5.5" height="18.3" />
            <rect x={field.length - 6.1} y={(field.width - 18.3) / 2} width="5.5" height="18.3" />
            <path d={`M17.1 ${(field.width / 2) - 9.15} A9.15 9.15 0 0 1 17.1 ${(field.width / 2) + 9.15}`} />
            <path d={`M${field.length - 17.1} ${(field.width / 2) - 9.15} A9.15 9.15 0 0 0 ${field.length - 17.1} ${(field.width / 2) + 9.15}`} />
          </g>
          {actions.map((step) => {
            const a = mapPoint(step.start, field);
            const b = mapPoint(step.end, field);
            const segment = trimSegment(a, b);
            const active = step.order === selectedPass;
            return (
              <g key={`pass-${step.order}`} className={active ? `pass-segment is-active pass-segment--${step.type}` : `pass-segment pass-segment--${step.type}`}>
                <line x1={segment.start.x} y1={segment.start.y} x2={segment.end.x} y2={segment.end.y} onClick={() => setSelectedPass(step.order)} />
                <circle cx={a.x} cy={a.y} r="1.18" onClick={() => setSelectedPass(step.order)} />
                <text x={a.x} y={a.y + 0.32}>{step.order}</text>
              </g>
            );
          })}
        </svg>
        <aside className="pass-detail-card">
          <div className="pass-step-controls">
            <button type="button" onClick={() => goToPass(-1)} disabled={selected.order === actions[0]?.order} aria-label="Accion anterior">
              <ChevronLeft size={16} />
            </button>
            <span>{selected.order} / {actions.length}</span>
            <button type="button" onClick={() => goToPass(1)} disabled={selected.order === actions[actions.length - 1]?.order} aria-label="Accion siguiente">
              <ChevronRight size={16} />
            </button>
          </div>
          <span>{actionLabel(selected)} {selected.order}</span>
          <strong>{selected.playerName ?? "Jugador"}{selected.receiverName ? ` → ${selected.receiverName}` : ""}</strong>
          <div className="pass-detail-stats">
            <small>Presion</small>
            <b>{formatMetric(selected.pressure)}</b>
            <small>Apoyos</small>
            <b>{selectedSupports.length}</b>
            <small>Final</small>
            <b>{terminalAction.label}</b>
          </div>
          <p>{terminalAction.detail}</p>
          <div className="pass-support-list">
            {selectedSupports.map((row, index) => (
              <div key={`${selected.order}-${row.playerId ?? row.playerName}-${row.type}-${row.startTime ?? index}`} className="pass-support-item">
                <i>{index + 1}</i>
                <span>{row.playerName}</span>
                <em>
                  {row.context ? `${row.type} · ${row.context}` : row.type}
                  {" · "}
                  {supportDistanceText(row.distance, "dist. aprox.")}
                </em>
              </div>
            ))}
          </div>
        </aside>
      </div>
      <div className="pass-map-legend">
        <span><i className="legend-line legend-line--mi_equipo" /> Blanco: pase o accion de mi equipo.</span>
        <span><i className="legend-line legend-line--long" /> Dorado discontinuo: pase largo o balon dividido.</span>
        <span><i className="legend-line legend-line--rival" /> Azul: toque, pase o recuperacion rival.</span>
        <span><i className="legend-line legend-line--carry" /> Gris sin flecha: conduccion.</span>
        <span>Los apoyos de superacion se muestran siempre en la accion del poseedor que los genero, aunque el balon cambie despues.</span>
      </div>
    </section>
  );
}

function PlaySupportStats({ sequence }) {
  const typeRows = sequence?.supportTypeLeaders ?? [];
  return (
    <section className="analytics-panel analytics-panel--full play-table-panel">
      <div className="panel-heading">
        <span>Top apoyos por tipo</span>
        <Users size={18} />
      </div>
      <div className="support-type-grid support-type-grid--leader">
        {typeRows.length ? typeRows.map((typeRow) => {
          const maxValue = Math.max(...typeRow.players.map((player) => player.value), 1);
          return (
            <article key={typeRow.type} className="support-type-card support-type-card--leader">
              <span>{typeRow.type.replaceAll("_", " ")}</span>
              <strong>{typeRow.total}</strong>
              <small>{supportDistanceText(getSequenceSupportAvgDistance(sequence, typeRow.type))}</small>
              <div className="support-top-list">
                {typeRow.players.map((player, index) => (
                  <div key={`${typeRow.type}-${player.name}`} className="support-top-row">
                    <i>{index + 1}</i>
                    <div>
                      <strong>{player.name}</strong>
                      <span>{player.value} apoyos · {supportDistanceText(getSequencePlayerSupportAvgDistance(sequence, typeRow.type, player.name))}</span>
                      <b style={{ width: `${(player.value / maxValue) * 100}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </article>
          );
        }) : (
          <article className="support-type-card">
            <span>Sin apoyos</span>
            <strong>0</strong>
            <small>No hay apoyos detectados en tracking.</small>
          </article>
        )}
      </div>
    </section>
  );
}

function SendToLabPanel({ matchId, intervalId, sequence }) {
  const actions = sequence?.actions?.length ? sequence.actions : [{ order: 1, time: null, type: "entrada_area" }];
  const [selectedOrder, setSelectedOrder] = useState(actions[0]?.order ?? 1);
  const selected = actions.find((action) => String(action.order) === String(selectedOrder)) ?? actions[0];

  return (
    <section className="analytics-panel lab-send-panel">
      <div className="panel-heading">
        <span>Llevar jugada al LAB</span>
        <Move size={18} />
      </div>
      <label className="lab-send-select">
        <span>Segundo / accion</span>
        <select value={selectedOrder} onChange={(event) => setSelectedOrder(event.target.value)}>
          {actions.map((action) => (
            <option key={action.order} value={action.order}>
              {action.time ? formatMinute(action.time) : `Accion ${action.order}`} · {actionLabel(action)}
            </option>
          ))}
        </select>
      </label>
      <p className="panel-note">
        Plasma la pequipo_c en el momento elegido con balon, poseedor, apoyos y presion aproximada.
      </p>
      <Link to={`/laboratorio?matchId=${matchId}&intervalId=${intervalId}&step=${selected.order}`} className="lab-link lab-link--panel">
        Abrir en LAB
      </Link>
    </section>
  );
}

function PlayDetailPage() {
  const params = useParams();
  const matchId = Number(params.matchId);
  const intervalId = Number(params.intervalId);
  const play = sequenceAnalytics.find((row) => row.matchId === matchId && row.intervalId === intervalId);

  if (!play) {
    return <EmptyPage kind="play" />;
  }

  const match = matchCards.find((item) => item.id === play.matchId);
  const playType = playTypes.find((item) => item.id === play.playId);
  const links = playerPlayLinks.filter((row) => row.matchId === matchId && row.intervalId === intervalId);
  const carriers = links.filter((row) => row.roles.includes("poseedor") || row.touches > 0);
  const sequence = playSequences.find((row) => row.matchId === matchId && row.intervalId === intervalId);
  const heatCells = buildHeatCells(ballHeatmap.filter((row) => row.matchId === matchId && row.playId === play.playId));
  const pitchControlVideo = getPitchControlVideo(matchId, intervalId);
  const realVideo = getRealVideoData(play, matchId, intervalId);
  const playSupportDistance = getSequenceSupportAvgDistance(sequence);

  return (
    <main className="analytics-page">
      <Link to="/analisis" className="back-link">
        <CircleDot size={18} />
        Volver al analisis
      </Link>
      <section className="analytics-hero">
        <span className="eyebrow">{match?.rival ?? matchId} · {formatMinute(play.entryTime)}</span>
        <h1>Jugada {intervalId}</h1>
        <p>{playType?.label ?? "Tipo de jugada"} · {compactOutcomeLabel(play.outcome)}</p>
      </section>
      <section className="play-detail-grid">
        <section className="analytics-panel analytics-panel--full play-video-panel">
          <div className="panel-heading">
            <span>Videos</span>
            <Video size={18} />
          </div>
          <div className="play-video-grid">
            <PlayVideoPanel
              title="Pitch control"
              source={pitchControlVideo}
              note="No hay clip generado para este intervalo."
              variant="pitch"
            />
            <PlayVideoPanel
              title="Jugada real BEPRO"
              source={realVideo.source}
              note={`Falta URL HLS (.m3u8) o archivo ${realVideo.expectedFile}.`}
              range={realVideo.range}
              interactive
            />
          </div>
        </section>

        <StatTile icon={Layers} label="Tipo" value={playType?.shortLabel ?? "-"} note={play.entryLane} />
        <StatTile icon={Goal} label="Desenlace" value={compactOutcomeLabel(play.outcome)} note={`Periodo ${play.period}`} />
        <StatTile icon={Activity} label="Presion media" value={formatMetric(play.pressure)} note={`${carriers.length} poseedores detectados`} />
        <StatTile icon={Users} label="Apoyos" value={`${play.supportsUsed}/${play.supportsGenerated}`} note={`usados / generados · ${supportDistanceText(playSupportDistance)}`} />
        <SendToLabPanel matchId={matchId} intervalId={intervalId} sequence={sequence} />

        <PlaySupportStats sequence={sequence} />
        <PlayPassMap play={play} sequence={sequence} />
        <ZoneHeatmap
          cells={heatCells}
          title="Heatmap de movimiento del balon"
          note="Filtrado por partido y tipo de jugada disponible en frontendStats."
        />
      </section>
    </main>
  );
}

function PlayerInfluencePanel({ players: metricPlayers }) {
  if (!metricPlayers.length) {
    return (
      <section className="analytics-panel analytics-panel--full">
        <div className="panel-heading">
          <span>Jugadores influyentes</span>
          <Users size={18} />
        </div>
        <div className="player-metric-grid">
          <article className="metric-empty">
            <strong>Sin datos</strong>
            <span>No hay metrica individual en frontendStats.json.</span>
          </article>
        </div>
      </section>
    );
  }

  return (
    <section className="analytics-panel analytics-panel--full">
      <div className="panel-heading">
        <span>Jugadores influyentes</span>
        <Users size={18} />
      </div>
      <div className="player-metric-grid">
        <MetricLeaders
          title="Apoyos generados"
          players={metricPlayers}
          field="supportsGenerated"
          getMeta={(player) => supportDistanceText(getPlayerSupportAvgDistance(player))}
        />
        <SupportTypeLeaders players={metricPlayers} />
        <MetricLeaders title="Pases completados" players={metricPlayers} field="passesCompleted" />
        <MetricLeaders title="Veces poseedor" players={metricPlayers} field="possessions" />
        <MetricLeaders title="Goles" players={metricPlayers} field="goals" />
      </div>
    </section>
  );
}

function aggregatePlayers(rows) {
  const totals = rows.reduce((acc, row) => {
    const key = row.id;
    acc[key] = acc[key] ?? {
      matchId: "all",
      id: row.id,
      name: row.name,
      supportsGenerated: 0,
      passesCompleted: 0,
      passesAttempted: 0,
      goals: 0,
      possessions: 0,
      supportTypes: {},
    };
    acc[key].supportsGenerated += row.supportsGenerated;
    acc[key].passesCompleted += row.passesCompleted;
    acc[key].passesAttempted += row.passesAttempted;
    acc[key].goals += row.goals;
    acc[key].possessions += row.possessions;
    Object.entries(row.supportTypes ?? {}).forEach(([type, value]) => {
      acc[key].supportTypes[type] = (acc[key].supportTypes[type] ?? 0) + value;
    });
    return acc;
  }, {});

  return Object.values(totals);
}

function aggregatePlayerDetails(rows) {
  if (!rows.length) {
    return null;
  }

  const total = rows.reduce(
    (acc, row) => {
      acc.supportsGenerated += row.supportsGenerated;
      acc.passesCompleted += row.passesCompleted;
      acc.passesAttempted += row.passesAttempted;
      acc.highPressurePassesCompleted += row.highPressurePassesCompleted;
      acc.goals += row.goals;
      acc.possessions += row.possessions;
      acc.touchFrames += row.touchFrames;
      acc.playsInvolved += row.playsInvolved;
      acc.minutesPlayed += row.minutesPlayed ?? 0;
      if (row.minuteRange && row.minuteRange !== "s/d") {
        acc.minuteRanges.push(`${row.matchId}: ${row.minuteRange}`);
      }
      acc.pressureWeighted += row.avgPressure * row.touchFrames;
      Object.entries(row.supportTypes ?? {}).forEach(([key, value]) => {
        acc.supportTypes[key] = (acc.supportTypes[key] ?? 0) + value;
      });
      Object.entries(row.outcomes ?? {}).forEach(([key, value]) => {
        acc.outcomes[key] = (acc.outcomes[key] ?? 0) + value;
      });
      Object.entries(row.roles ?? {}).forEach(([key, value]) => {
        acc.roles[key] = (acc.roles[key] ?? 0) + value;
      });
      return acc;
    },
    {
      supportsGenerated: 0,
      passesCompleted: 0,
      passesAttempted: 0,
      highPressurePassesCompleted: 0,
      goals: 0,
      possessions: 0,
      touchFrames: 0,
      playsInvolved: 0,
      minutesPlayed: 0,
      minuteRanges: [],
      pressureWeighted: 0,
      supportTypes: {},
      outcomes: {},
      roles: {},
    },
  );

  const supportRateStats = meanStd(rows.map((row) => (row.playsInvolved ? row.supportsGenerated / row.playsInvolved : null)));
  const pressureStats = meanStd(rows.filter((row) => row.touchFrames > 0).map((row) => row.avgPressure));

  return {
    ...total,
    passPct: total.passesAttempted ? Math.round((total.passesCompleted / total.passesAttempted) * 1000) / 10 : 0,
    avgPressure: total.touchFrames ? Math.round((total.pressureWeighted / total.touchFrames) * 100) / 100 : 0,
    avgPressureStd: pressureStats.std,
    supportsPerPlay: total.playsInvolved ? Math.round((total.supportsGenerated / total.playsInvolved) * 10) / 10 : 0,
    supportsPerPlayStd: supportRateStats.std,
    matchesPlayed: new Set(rows.map((row) => row.matchId)).size,
    minuteRange: rows.length === 1 ? rows[0].minuteRange : `${total.minutesPlayed} min totales`,
  };
}

function compactOutcomeLabel(value) {
  return value.toLowerCase().replaceAll("_", " ");
}

function compactRoleLabel(value) {
  const labels = {
    apoyo: "apoyo",
    balon: "accion balon",
    accion_balon: "accion balon",
    poseedor: "poseedor",
  };
  return labels[value] ?? value;
}

function getPrimaryPlayerRole(row) {
  const hasBallAction = row.roles.includes("balon")
    || Object.values(row.ballEvents ?? {}).some((value) => value > 0)
    || row.passesAttempted > 0
    || row.completedPasses > 0
    || row.goalInPlay;

  if (hasBallAction) {
    return "accion_balon";
  }
  if (row.touches > 0 || row.roles.includes("poseedor")) {
    return "poseedor";
  }
  if (row.supports > 0 || row.roles.includes("apoyo")) {
    return "apoyo";
  }
  return "sin_dato";
}

function isNearToken(a, b) {
  if (a === b || a.includes(b) || b.includes(a)) {
    return true;
  }
  if (Math.abs(a.length - b.length) > 1) {
    return false;
  }

  let edits = 0;
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      i += 1;
      j += 1;
    } else if (edits === 0) {
      edits += 1;
      if (a.length > b.length) {
        i += 1;
      } else if (b.length > a.length) {
        j += 1;
      } else {
        i += 1;
        j += 1;
      }
    } else {
      return false;
    }
  }

  return true;
}

function isGenericPlayerAlias(name) {
  return /^jugador\s+\d+$/i.test(String(name ?? "").trim());
}

function rowMatchesPlayer(row, player) {
  if (String(row.id ?? row.playerId) === String(player.id)) {
    return true;
  }

  const rowName = row.name ?? row.playerName ?? "";
  if (isGenericPlayerAlias(player.name) || isGenericPlayerAlias(rowName)) {
    return false;
  }

  if (normalizeSearchText(rowName) === normalizeSearchText(player.name)) {
    return true;
  }

  const playerTokens = normalizeSearchText(player.name)
    .split(/[^a-z0-9]+/)
    .filter((token) => token.length >= 4 && token !== "jugador");
  const rowTokens = normalizeSearchText(rowName)
    .split(/[^a-z0-9]+/)
    .filter((token) => token.length >= 4 && token !== "jugador");
  const surnameTokens = playerTokens.length > 1 ? playerTokens.slice(1) : playerTokens;
  return surnameTokens.some((token) => rowTokens.some((rowToken) => isNearToken(token, rowToken)));
}

function MiniBars({ title, rows }) {
  const max = Math.max(...rows.map((row) => row.value), 1);

  return (
    <section className="analytics-panel player-bars-panel">
      <div className="panel-heading">
        <span>{title}</span>
        <Activity size={18} />
      </div>
      <div className="player-bars">
        {rows.map((row) => (
          <div key={row.key} className="player-bar-row">
            <span>{row.label}</span>
            <strong>
              {row.displayValue ?? row.value}
              {row.meta && <small>{row.meta}</small>}
            </strong>
            <i>
              <b style={{ width: `${(row.value / max) * 100}%` }} />
            </i>
          </div>
        ))}
      </div>
    </section>
  );
}

function PlayerSupportTimeline({ rows }) {
  const supportColors = {
    seguridad: "#d60f26",
    continuidad: "#c9a845",
    progresion: "#ffffff",
    superacion: "#45c4ff",
    sin_tipo: "#8b8bb5",
  };
  const buckets = Array.from({ length: 19 }, (_, index) => ({ minute: index * 5, label: `${index * 5}-${index * 5 + 5}` }));
  const types = Array.from(new Set(rows.map((row) => row.type))).sort();
  const matchIds = Array.from(new Set(rows.map((row) => row.matchId)));
  const playerRef = { id: rows[0]?.playerId, matchId: matchIds.length === 1 ? matchIds[0] : "all" };
  const grouped = rows.reduce((acc, row) => {
    acc[row.minute] = acc[row.minute] ?? {};
    acc[row.minute][row.type] = (acc[row.minute][row.type] ?? 0) + row.value;
    return acc;
  }, {});
  const totals = buckets.map((bucket) => ({
    ...bucket,
    total: Object.values(grouped[bucket.minute] ?? {}).reduce((sum, value) => sum + value, 0),
  }));
  const max = Math.max(...totals.map((row) => row.total), 1);
  const width = 320;
  const height = 170;
  const pad = 18;
  const barWidth = 9;
  const usableH = height - pad * 2;

  return (
    <section className="analytics-panel analytics-panel--wide player-support-timeline">
      <div className="panel-heading">
        <span>Apoyos por minuto y tipo</span>
        <LineChart size={18} />
      </div>
      <svg className="timeline-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Apoyos del jugador por tipo">
        <g className="timeline-grid">
          {[0, 1, 2, 3, 4].map((tick) => (
            <line key={`h-${tick}`} x1={pad} x2={width - pad} y1={pad + tick * (usableH / 4)} y2={pad + tick * (usableH / 4)} />
          ))}
        </g>
        {totals.map((bucket, index) => {
          const x = pad + (index / Math.max(1, buckets.length - 1)) * (width - pad * 2);
          let stacked = 0;
          return (
            <g key={bucket.label}>
              {types.map((type) => {
                const value = grouped[bucket.minute]?.[type] ?? 0;
                const rectH = (value / max) * usableH;
                const y = height - pad - stacked - rectH;
                stacked += rectH;
                return value ? (
                  <rect
                    key={`${bucket.label}-${type}`}
                    x={x - barWidth / 2}
                    y={y}
                    width={barWidth}
                    height={Math.max(1.5, rectH)}
                    fill={supportColors[type] ?? "#8b8bb5"}
                  />
                ) : null;
              })}
              {index % 3 === 0 && (
                <text className="timeline-label" x={x} y={166}>
                  {bucket.label}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <div className="support-legend">
        {types.length ? types.map((type) => (
          <span key={type}>
            <i style={{ background: supportColors[type] ?? "#8b8bb5" }} />
            {type} · {supportDistanceText(getPlayerSupportAvgDistance(playerRef, type))}
          </span>
        )) : <span>Sin apoyos en filtro activo</span>}
      </div>
    </section>
  );
}

function PlayerPlayLibrary({ rows }) {
  const sortedRows = [...rows].sort((a, b) => (
    a.matchId - b.matchId
    || (a.period ?? 0) - (b.period ?? 0)
    || a.entryTime - b.entryTime
    || a.intervalId - b.intervalId
  ));

  return (
    <section className="analytics-panel analytics-panel--full play-library">
      <div className="panel-heading">
        <span>Biblioteca de jugadas del jugador</span>
        <Layers size={18} />
      </div>
      <div className="library-list">
        {sortedRows.map((row) => {
          const play = playTypes.find((item) => item.id === row.playId);
          const match = matchCards.find((item) => item.id === row.matchId);
          const role = row.roles.join(" + ") || "participa";
          const events = Object.entries(row.ballEvents ?? {})
            .filter(([, value]) => value > 0)
            .map(([key, value]) => `${key} ${value}`)
            .join(" · ");
          const action = row.goalInPlay ? "GOL en jugada" : events || "sin evento balon";

          return (
            <Link
              key={`${row.matchId}-${row.intervalId}-${row.playerId}`}
              to={`/analisis/jugada/${row.matchId}/${row.intervalId}`}
              className="library-row player-library-row"
            >
              <span>{play?.shortLabel ?? "Jugada"}</span>
              <strong>{formatMinute(row.entryTime)}</strong>
              <small>{match?.rival ?? row.matchId}</small>
              <em>{role} · {compactOutcomeLabel(row.outcome)} · {action}</em>
            </Link>
          );
        })}
      </div>
    </section>
  );
}

function PlayerPage() {
  const params = useParams();
  const player = players.find((item) => item.slug === params.slug);
  const [selectedMatch, setSelectedMatch] = useState("all");

  if (!player) {
    return <EmptyPage kind="player" />;
  }

  const allRows = playerMatchDetails.filter((row) => rowMatchesPlayer(row, player));
  const playerIds = new Set(allRows.map((row) => String(row.id)));
  const playedMatchIds = new Set(allRows.map((row) => String(row.matchId)));
  const playedMatches = matchCards.filter((match) => playedMatchIds.has(String(match.id)));
  const scopedRows = selectedMatch === "all" ? allRows : allRows.filter((row) => String(row.matchId) === selectedMatch);
  const summary = aggregatePlayerDetails(scopedRows);
  const playerDistanceRef = { id: allRows[0]?.id ?? player.id, name: player.name, matchId: selectedMatch };
  const playerSupportDistance = getPlayerSupportAvgDistance(playerDistanceRef);
  const scopedLinks = playerPlayLinks.filter((row) => {
    const playerOk = playerIds.has(String(row.playerId)) || rowMatchesPlayer(row, player);
    const matchOk = selectedMatch === "all" || String(row.matchId) === selectedMatch;
    return playerOk && matchOk;
  });
  const heatRows = playerHeatmap.filter((row) => {
    const playerOk = playerIds.has(String(row.playerId));
    const matchOk = selectedMatch === "all" || String(row.matchId) === selectedMatch;
    return playerOk && matchOk;
  });
  const supportTimelineRows = playerSupportTimeline.filter((row) => {
    const playerOk = playerIds.has(String(row.playerId));
    const matchOk = selectedMatch === "all" || String(row.matchId) === selectedMatch;
    return playerOk && matchOk;
  });
  const heatCells = buildHeatCells(heatRows);
  const supportTypes = supportTimelineRows.reduce((acc, row) => {
    acc[row.type] = (acc[row.type] ?? 0) + row.value;
    return acc;
  }, {});
  const supportTotal = Object.values(supportTypes).reduce((sum, value) => sum + value, 0);
  const supportPlayCount = scopedLinks.filter((row) => row.supports > 0).length;
  const supportsPerLibraryPlay = scopedLinks.length ? Math.round((supportTotal / scopedLinks.length) * 10) / 10 : 0;
  const scopedPlaySummary = scopedLinks.reduce(
    (acc, row) => {
      const role = getPrimaryPlayerRole(row);
      acc.roles[role] = (acc.roles[role] ?? 0) + 1;
      acc.outcomes[row.outcome] = (acc.outcomes[row.outcome] ?? 0) + 1;
      return acc;
    },
    { roles: {}, outcomes: {} },
  );
  const outcomeRows = Object.entries(scopedPlaySummary.outcomes)
    .map(([key, value]) => ({ key, label: compactOutcomeLabel(key), value }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 6);
  const roleRows = Object.entries(scopedPlaySummary.roles)
    .map(([key, value]) => ({ key, label: compactRoleLabel(key), value, displayValue: `${value}/${scopedLinks.length} jugadas` }))
    .sort((a, b) => b.value - a.value);
  const supportRows = Object.entries(supportTypes)
    .map(([key, value]) => ({ key, label: key, value, meta: supportDistanceText(getPlayerSupportAvgDistance(playerDistanceRef, key)) }))
    .sort((a, b) => b.value - a.value);

  return (
    <main className="analytics-page">
      <Link to="/" className="back-link">
        <CircleDot size={18} />
        Volver al atlas
      </Link>

      <section className="analytics-hero player-hero">
        {player.photo && <img src={player.photo} alt={player.name} />}
        <div>
          <span className="eyebrow">Analisis individual</span>
          <h1>{player.name}{player.position && <small>{player.position}</small>}</h1>
          <p>Impacto en jugadas de area: apoyos, posesiones, pases bajo presion, zonas de movimiento y desenlace de sus participaciones.</p>
        </div>
      </section>

      <section className="player-filter">
        <label className="section-search">
          <span>Filtro partido</span>
          <select value={selectedMatch} onChange={(event) => setSelectedMatch(event.target.value)}>
            <option value="all">Analisis general</option>
            {playedMatches.map((match) => (
              <option key={match.id} value={String(match.id)}>
                {match.rival} · {match.date}
              </option>
            ))}
          </select>
        </label>
      </section>

      {summary ? (
        <section className="analytics-grid">
          <StatTile icon={Goal} label="Goles" value={summary.goals} note={`${summary.matchesPlayed} partidos en muestra`} />
          <StatTile icon={Users} label="Partidos jugados" value={selectedMatch === "all" ? playedMatches.length : 1} note={`de ${matchCards.length} partidos web`} />
          <StatTile icon={LineChart} label="Minutos" value={selectedMatch === "all" ? summary.minutesPlayed : summary.minuteRange} note={selectedMatch === "all" ? "acumulados" : "tramo jugado"} />
          <StatTile icon={Target} label="% pase" value={`${summary.passPct}%`} note={`${summary.passesCompleted}/${summary.passesAttempted} completados`} />
          <StatTile icon={Users} label="Apoyos" value={supportTotal} note={`${supportsPerLibraryPlay} por jugada en biblioteca · ${supportPlayCount} jugadas con apoyo · ${supportDistanceText(playerSupportDistance)}`} />
          <StatTile icon={Filter} label="Pases alta presion" value={summary.highPressurePassesCompleted} note="completados con indice alto" />
          <StatTile icon={Activity} label="Presion media" value={summary.avgPressure} note={`cuando toca balon · dt ${formatMetric(summary.avgPressureStd ?? 0, 2)}`} />
          <ZoneHeatmap
            cells={heatCells}
            title="Heatmap de movimiento del jugador"
            note="Densidad de posiciones del jugador en jugadas donde influye: apoyo, toque o evento con balon."
          />
          <PlayerSupportTimeline rows={supportTimelineRows} />
          <MiniBars title="Como participa" rows={roleRows.length ? roleRows : [{ key: "sin-dato", label: "sin dato", value: 0 }]} />
          <MiniBars title="Desenlace cuando participa" rows={outcomeRows.length ? outcomeRows : [{ key: "sin-dato", label: "sin dato", value: 0 }]} />
          <MiniBars title="Tipos de apoyo" rows={supportRows.length ? supportRows : [{ key: "sin-apoyos", label: "sin apoyos", value: 0 }]} />
          <PlayerPlayLibrary rows={scopedLinks} />
        </section>
      ) : (
        <section className="analytics-panel analytics-panel--full">
          <div className="panel-heading">
            <span>Sin datos del filtro</span>
            <Users size={18} />
          </div>
          <p className="panel-note">No hay apoyos ni toques registrados para este jugador en el partido seleccionado.</p>
        </section>
      )}
    </main>
  );
}

function AnalyticsPage({ scope }) {
  const params = useParams();
  const match = scope === "match" || scope === "matchPlay" ? matchCards.find((item) => String(item.id) === params.slug) : null;
  const routePlay = scope === "play" || scope === "matchPlay" ? playTypes.find((item) => item.slug === params.playSlug || item.slug === params.slug) : null;
  const basePlays = getPlayCountsForMatch(match);
  const activeType = routePlay?.slug ?? "all";
  const scopedPlays = activeType === "all" ? basePlays : basePlays.filter((play) => play.slug === activeType);
  const scopedRows = sequenceAnalytics.filter((row) => {
    const matchOk = !match || row.matchId === match.id;
    const playOk = activeType === "all" || row.playId === routePlay?.id;
    return matchOk && playOk;
  });
  const total = scopedRows.length || scopedPlays.reduce((sum, play) => sum + play.amount, 0);
  const outcomes = buildOutcomeRows(scopedPlays, scopedRows);
  const heatRows = ballHeatmap.filter((row) => {
    const matchOk = !match || row.matchId === match.id;
    const playOk = activeType === "all" || row.playId === routePlay?.id;
    return matchOk && playOk;
  });
  const cells = buildHeatCells(heatRows);
  const timeRows = timeEntries.filter((row) => {
    const matchOk = !match || row.matchId === match.id;
    const playOk = activeType === "all" || row.playId === routePlay?.id;
    return matchOk && playOk;
  });
  const timeline = buildTimelineRows(timeRows);
  const matrixRows = match
    ? buildEffectivenessRows(scopedRows)
    : outcomeMatrix.filter((row) => activeType === "all" || row.playId === routePlay?.id);
  const playerRows = match
    ? playerInfluence.filter((player) => player.matchId === match.id)
    : aggregatePlayers(playerInfluence);
  const supportsTotal = scopedRows.reduce((sum, row) => sum + row.supportsGenerated, 0);
  const scopedSupportDistance = getRowsSupportAvgDistance(scopedRows);
  const topPlay = [...basePlays].sort((a, b) => b.amount - a.amount)[0];
  const pageTitle = match && routePlay ? `${match.rival} · ${routePlay.shortLabel}` : match ? match.rival : routePlay ? routePlay.shortLabel : "Informe general";
  const pageKicker = match ? match.date : routePlay ? "Tipo de jugada" : "Atlas completo";
  const effectivenessTitle = activeType === "all" ? "Efectividad por tipo" : "Efectividad del tipo";

  return (
    <main className="analytics-page">
      <Link to="/" className="back-link">
        <CircleDot size={18} />
        Volver al atlas
      </Link>

      <section className="analytics-hero">
        <span className="eyebrow">{pageKicker}</span>
        <h1>{pageTitle}</h1>
        <p>Lectura tactica de jugadas, zonas de ataque, perfiles de desenlace y disponibilidad de metricas.</p>
      </section>

      <section className="analytics-grid">
        <StatTile icon={Layers} label="Jugadas" value={total} note={activeType === "all" ? "muestra activa" : "tipo filtrado"} />
        {activeType === "all" ? (
          <StatTile icon={Goal} label="Tipo dominante" value={topPlay?.shortLabel ?? "-"} note={`${topPlay?.amount ?? 0} acciones`} />
        ) : (
          <StatTile icon={Goal} label="Tipo de jugada" value={routePlay?.shortLabel ?? "-"} note={`${total} acciones`} />
        )}
        <StatTile icon={Users} label="Apoyos" value={supportsTotal} note={`generados · ${supportDistanceText(scopedSupportDistance)}`} />
        <RadarTile rows={scopedRows} mode={activeType === "all" ? "plays" : "outcomes"} />
        {activeType === "all" ? (
          <PlayDistribution plays={basePlays} activeType={activeType} />
        ) : (
          <>
            <EffectivenessPanel rows={matrixRows} title={effectivenessTitle} />
            <InsightPanel rows={scopedRows} matrixRows={matrixRows} />
          </>
        )}
        <OutcomeMatrix outcomes={outcomes} total={total} />
        <ZoneHeatmap cells={cells} />
        <TimelineChart rows={timeline} />
        {activeType === "all" && (
          <>
            <EffectivenessPanel rows={matrixRows} title={effectivenessTitle} />
            <InsightPanel rows={scopedRows} matrixRows={matrixRows} />
          </>
        )}
        <PlayerInfluencePanel players={playerRows} />
        <PlayLibrary rows={scopedRows} />
      </section>
    </main>
  );
}

function CoachGuide({ onClose }) {
  return (
    <div className="coach-guide-backdrop" role="presentation" onClick={onClose}>
      <section
        className="coach-guide"
        role="dialog"
        aria-modal="true"
        aria-labelledby="coach-guide-title"
        onClick={(event) => event.stopPropagation()}
      >
        <button type="button" className="coach-guide__close" onClick={onClose} aria-label="Cerrar guia">
          <X size={18} />
        </button>
        <span className="eyebrow">Guia rapida</span>
        <h2 id="coach-guide-title">Como sacar partido a la web</h2>
        <p>
          Esta web convierte las jugadas ofensivas analizadas en un atlas practico para preparar partidos, revisar
          patrones del equipo y bajar cada dato al video. La idea es empezar por una vision general, filtrar por rival,
          tipo de accion o jugador, y terminar viendo la jugada exacta con pitch control y video real.
        </p>
        <div className="coach-guide__flow">
          <strong>Ruta recomendada</strong>
          <span>1. Rueda inicial para detectar patrones dominantes.</span>
          <span>2. Informe de analisis para comparar eficacia, zonas, tiempos y jugadores.</span>
          <span>3. Biblioteca de jugadas para abrir clips concretos y validar con video.</span>
          <span>4. LAB para probar ajustes de posicionamiento y apoyos antes de entrenarlos.</span>
        </div>
        <div className="coach-guide__grid">
          <article>
            <strong>Rueda inicial</strong>
            <span>
              Resume el peso de cada patron ofensivo. Pulsa un sector para aislar ese tipo de accion o el centro para
              abrir el analisis completo.
            </span>
          </article>
          <article>
            <strong>Analisis general</strong>
            <span>
              Muestra volumen, efectividad, desenlaces, mapa de zonas, momentos del partido y jugadores con mayor
              intervencion. Sirve para decidir que patrones merecen mas trabajo.
            </span>
          </article>
          <article>
            <strong>Por rival</strong>
            <span>
              Cada dona abre el partido filtrado por rival. Util para ver si el equipo ataco diferente segun contexto,
              marcador o comportamiento defensivo del contrario.
            </span>
          </article>
          <article>
            <strong>Tipos de jugada</strong>
            <span>
              Permite estudiar solo conducciones, pases interiores, centros, cambios de orientacion u otros patrones.
              Compara su frecuencia con su desenlace real.
            </span>
          </article>
          <article>
            <strong>Jugadores</strong>
            <span>
              La ficha individual enseña participacion, apoyos generados, zonas donde aparece y acciones donde influye.
              Buena vista para feedback individual.
            </span>
          </article>
          <article>
            <strong>Biblioteca de jugadas</strong>
            <span>
              Al final del analisis aparecen jugadas concretas. Desde ahi puedes abrir una accion, revisar secuencia,
              pases, apoyos, presion y desenlace.
            </span>
          </article>
          <article>
            <strong>Pitch control + video real</strong>
            <span>
              En el detalle de jugada se comparan el campograma con control espacial y el clip real BePro. Usalo para
              validar si el apoyo era posible, si habia ventaja o si la decision fue precipitada.
            </span>
          </article>
          <article>
            <strong>LAB</strong>
            <span>
              Pequipo_c interactiva para mover jugadores y balon. Ayuda a explicar correcciones: distancia de apoyo,
              lineas de pase, presion al poseedor y posibles salidas.
            </span>
          </article>
        </div>
        <div className="coach-guide__use-cases">
          <strong>Preguntas que puedes responder</strong>
          <span>Que patron ofensivo usamos mas y cual produce mejores desenlaces.</span>
          <span>Que jugadores ofrecen mas apoyos y a que distancia aparecen.</span>
          <span>En que zonas entramos al area y donde perdemos continuidad.</span>
          <span>Que acciones conviene llevar a video para reunion o entrenamiento.</span>
        </div>
      </section>
    </div>
  );
}

function Home() {
  const [isGuideOpen, setIsGuideOpen] = useState(false);

  return (
    <main className="app-shell">
      <section className="hero">
        <div className="hero-copy">
          <h1>Patrones ofensivos</h1>
          <button type="button" className="coach-guide-trigger" onClick={() => setIsGuideOpen(true)}>
            <Info size={17} />
            <span>Guia para entrenador</span>
          </button>
        </div>

        <TacticalWheel />
      </section>
      {isGuideOpen && <CoachGuide onClose={() => setIsGuideOpen(false)} />}
      <MatchStrip />
      <PlayersStrip />
      <LabSection />
    </main>
  );
}

function LoginPage({ onLogin }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleSubmit = async (event) => {
    event.preventDefault();
    setIsSubmitting(true);
    setError("");

    try {
      const response = await fetch("/api/login", {
        method: "POST",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ username: username.trim(), password }),
      });

      if (!response.ok) {
        setError(response.status === 500 ? "Autenticacion no configurada en el servidor." : "Usuario o contraseña incorrectos.");
        return;
      }

      onLogin();
    } catch {
      setError("No se pudo conectar con el servidor de autenticacion.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <main className="login-page">
      <section className="login-intro" aria-label="Bienvenida">
        <span className="eyebrow">Analisis ofensivo</span>
        <h1>Bienvenido</h1>
        <p>
          Jugadas en las que el equipo consigue generar una entrada al area rival, permitiendo analizar que ocurrio
          antes de cada accion. Se podran explorar automaticamente los tipos de entrada detectados, los apoyos
          generados alrededor del poseedor, el nivel de presion defensiva recibido y las relaciones espaciales entre
          jugadores durante la jugada.
        </p>
      </section>

      <section className="login-panel" aria-label="Inicio de sesion">
        <div className="login-panel__heading">
          <div>
            <span>Acceso privado</span>
            <h2>Iniciar sesion</h2>
          </div>
        </div>

        <form className="login-form" onSubmit={handleSubmit}>
          <label>
            Usuario
            <input
              autoComplete="username"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              type="text"
            />
          </label>
          <label>
            Contraseña
            <input
              autoComplete="current-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              type="password"
            />
          </label>
          {error && <p className="login-error">{error}</p>}
          <button type="submit" disabled={isSubmitting}>
            <LogIn size={18} />
            Entrar
          </button>
        </form>
      </section>
    </main>
  );
}

function EmptyPage({ kind }) {
  const params = useParams();
  const play = playTypes.find((item) => item.slug === params.slug);

  return (
    <main className="empty-page">
      <Link to="/" className="back-link">
        <CircleDot size={18} />
        Volver al atlas
      </Link>
      <section>
        <span className="eyebrow">
          {kind === "play" ? "PAGINA DE TIPO DE JUGADA" : kind === "player" ? "FICHA DE JUGADOR" : "LABORATORIO"}
        </span>
        <h1>{play?.label ?? "Pagina vacia"}</h1>
        <p>{play?.detail ?? "Base preparada para la siguiente fase."}</p>
      </section>
    </main>
  );
}

function App() {
  const [isLoggedIn, setIsLoggedIn] = useState(true);

  const handleLogout = async () => {
    try {
      await fetch("/api/logout", { method: "POST", credentials: "include" });
    } finally {
      setIsLoggedIn(false);
      window.location.assign("/");
    }
  };

  if (!isLoggedIn) {
    return <LoginPage onLogin={() => setIsLoggedIn(true)} />;
  }

  return (
    <BrowserRouter>
      <button type="button" className="session-logout" onClick={handleLogout}>
        <LogOut size={17} />
        Salir
      </button>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/analisis" element={<AnalyticsPage scope="all" />} />
        <Route path="/laboratorio" element={<LabPage />} />
        <Route path="/analisis/jugada/:matchId/:intervalId" element={<PlayDetailPage />} />
        <Route path="/jugadas/:slug" element={<AnalyticsPage scope="play" />} />
        <Route path="/partidos/:slug" element={<AnalyticsPage scope="match" />} />
        <Route path="/partidos/:slug/jugadas/:playSlug" element={<AnalyticsPage scope="matchPlay" />} />
        <Route path="/jugadores/:slug" element={<PlayerPage />} />
      </Routes>
    </BrowserRouter>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
