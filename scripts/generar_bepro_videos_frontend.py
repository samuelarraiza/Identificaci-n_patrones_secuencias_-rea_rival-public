import csv
import json
import os
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
INPUTS = [
    ROOT / "outputs" / "app_data" / "bepro_videos.csv",
    ROOT / "data" / "app_data" / "bepro_videos.csv",
    ROOT / "bepro_videos.csv",
]
OUTPUT = ROOT / "web" / "src" / "realVideoUrls.json"
TRACKING_DIR = ROOT / "data"
FRONTEND_STATS = ROOT / "web" / "src" / "data" / "frontendStats.json"
ENV_FILE = ROOT / ".env"
CSV_COLUMNS = [
    "match_id",
    "hls_url",
    "period1_start_ms",
    "period1_padding_ms",
    "period2_start_ms",
    "period2_padding_ms",
]


def clean(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def number_or_text(value):
    text = clean(value)
    if text is None:
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number.is_integer() else number


def read_period_offsets(match_id):
    path = TRACKING_DIR / f"{match_id}_tracking.csv"
    if not path.exists():
        return {}

    first_by_period = {}
    previous = None
    fps_samples = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            try:
                period = int(float(clean(row.get("period")) or "0"))
                frame = int(float(clean(row.get("frame")) or "0"))
                match_time = float(clean(row.get("match_time")) or "0")
            except ValueError:
                continue

            first_by_period.setdefault(period, {"frame": frame, "match_time": match_time})

            key = (period, frame, match_time)
            if previous and key != previous["key"] and period == previous["period"]:
                frame_delta = frame - previous["frame"]
                time_delta = match_time - previous["match_time"]
                if frame_delta > 0 and time_delta > 0:
                    fps_samples.append(frame_delta / (time_delta / 1000))
                    if len(fps_samples) >= 20 and len(first_by_period) >= 2:
                        break

            previous = {"key": key, "period": period, "frame": frame, "match_time": match_time}

    if not first_by_period:
        return {}

    fps = sum(fps_samples) / len(fps_samples) if fps_samples else 25
    offsets = {}

    for period, first in first_by_period.items():
        period_key = period + 1
        offsets[f"period{period_key}_start_ms"] = round(first["match_time"])
        offsets[f"period{period_key}_padding_ms"] = round((first["frame"] / fps) * 1000)

    return offsets


def load_dotenv():
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def frontend_match_ids():
    ids = set()
    if not FRONTEND_STATS.exists():
        return ids
    try:
        data = json.loads(FRONTEND_STATS.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return ids
    for key in ("matchCards", "sequenceAnalytics"):
        for row in data.get(key, []):
            match_id = row.get("id") if key == "matchCards" else row.get("matchId")
            if match_id is not None:
                ids.add(str(match_id))
    return ids


def bepro_credentials():
    load_dotenv()
    email = os.getenv("BEPRO_EMAIL") or os.getenv("BEPRO_CORREO") or os.getenv("BEPRO_USER")
    password = os.getenv("BEPRO_PASSWORD") or os.getenv("BEPRO_PASS") or os.getenv("CTR_BEPRO")
    return email, password


def bepro_login(session):
    email, password = bepro_credentials()
    if not email or not password:
        return None
    response = session.post(
        "https://d.bepro11.com/api/login",
        json={"email": email, "password": password, "phone": "", "countryCode": ""},
        headers={
            "X-Bepro-Client": "space",
            "x-bepro-client": "space",
            "X-Test-Request": "library_renewal",
            "User-Agent": "Mozilla/5.0",
            "Content-Type": "application/json",
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json().get("token")


def fetch_bepro_hls_urls(match_ids):
    if not match_ids:
        return {}
    session = requests.Session()
    try:
        token = bepro_login(session)
    except Exception as exc:
        print(f"[bepro] Login API omitido: {exc}")
        return {}
    if not token:
        return {}

    headers = {
        "Authorization": token,
        "X-Bepro-Client": "space",
        "x-bepro-client": "space",
        "X-Test-Request": "library_renewal",
        "x-bepro-referer": "https://space.bepro.ai",
        "User-Agent": "Mozilla/5.0",
    }
    found = {}
    for match_id in sorted(match_ids, key=lambda value: int(value)):
        try:
            response = session.get(
                "https://d.bepro11.com/api/v2/match-videos",
                params={"_json": json.dumps({"matchId": int(match_id)}, separators=(",", ":"))},
                headers=headers,
                timeout=30,
            )
            response.raise_for_status()
            rows = response.json().get("data", [])
        except Exception as exc:
            print(f"[bepro] No pude leer videos partido {match_id}: {exc}")
            continue

        urls = []
        for row in rows:
            video = row.get("video") or {}
            for key in ("originalServingMediaUrl", "originalServingUrl", "resizedServingUrl", "localServingUrl"):
                url = clean(video.get(key))
                if url and ".m3u8" in url:
                    urls.append(url)
        if urls:
            found[match_id] = urls[0]
    return found


def load_existing():
    if not OUTPUT.exists():
        return {"matchVideoUrlTemplate": "", "matches": {}}
    try:
        return json.loads(OUTPUT.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"matchVideoUrlTemplate": "", "matches": {}}


def load_csv_rows(source):
    if source is None:
        return {}
    rows = {}
    with source.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            match_id = clean(row.get("match_id"))
            if match_id:
                rows[match_id] = dict(row)
    return rows


def write_csv_rows(rows):
    csv_path = INPUTS[0]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for match_id in sorted(rows, key=lambda value: int(value)):
            row = {column: rows[match_id].get(column, "") for column in CSV_COLUMNS}
            writer.writerow(row)


def main():
    source = next((path for path in INPUTS if path.exists()), None)
    current = load_existing()
    current.setdefault("matchVideoUrlTemplate", "")
    current.setdefault("matches", {})
    csv_rows = load_csv_rows(source)
    match_ids = set(csv_rows) | set(current["matches"]) | frontend_match_ids()
    api_urls = fetch_bepro_hls_urls(match_ids)

    for match_id, hls_url in api_urls.items():
        row = csv_rows.setdefault(match_id, {"match_id": match_id})
        row["hls_url"] = hls_url

    if source is None and not csv_rows:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("[bepro] CSV no encontrado; mantengo realVideoUrls.json.")
        return

    for match_id in sorted(match_ids, key=lambda value: int(value)):
        row = csv_rows.get(match_id, {"match_id": match_id})
        hls_url = clean(row.get("hls_url") or row.get("hlsUrl") or row.get("url"))
        if not match_id or not hls_url:
            continue

        entry = current["matches"].get(match_id)
        if not isinstance(entry, dict):
            entry = {}
        entry["hls_url"] = hls_url

        for key, value in row.items():
            if key == "match_id" or key in {"hls_url", "hlsUrl", "url"}:
                continue
            cleaned = number_or_text(value)
            if cleaned is not None:
                entry[key] = cleaned

        offsets = read_period_offsets(match_id)
        entry.update(offsets)
        csv_rows.setdefault(match_id, {"match_id": match_id})
        csv_rows[match_id].update({"hls_url": hls_url, **{key: str(value) for key, value in offsets.items()}})

        current["matches"][match_id] = entry

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv_rows(csv_rows)
    origin = "API BePro" if api_urls else source
    print(f"[bepro] URLs HLS generadas desde {origin}.")


if __name__ == "__main__":
    main()
