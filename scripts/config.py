import os
from pathlib import Path


def load_local_env(path='.env'):
    env_path = Path(path)
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_local_env()

# Configuracion de BePro API

API_BASE_URL = 'https://ds.bepro.ai/data-api/meta'

# API Key. Define BEPRO_API_KEY en tu entorno o en un archivo .env local.
API_KEY = os.getenv('BEPRO_API_KEY', '')

# Temporada objetivo
SEASON_ID = '5341'

# Headers para las peticiones HTTP
HEADERS = {
    'Content-Type': 'application/json',
    'Authorization': f'Bearer {API_KEY}',
    'User-Agent': 'TFG-BePro-Analysis/1.0'
}

# Timeout para las peticiones (en segundos)
REQUEST_TIMEOUT = 10
REQUEST_TIMEOUT_SHORT = 5

# Configuración de logging
LOG_LEVEL = 'INFO'

# Parámetros de paginación (si aplica)
PAGE_SIZE = 100

# Configuración de reintentos
MAX_RETRIES = 3
RETRY_DELAY = 1

# Diccionarios de mapeo (si es necesario)
DATA_TYPES = {
    'tracking': 'Datos de posicionamiento',
    'eventing': 'Datos de eventos'
}
