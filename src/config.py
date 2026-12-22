"""Konfigurasi bersama untuk semua notebook eksperimen."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data_raw"
DATA_INTERIM = ROOT / "data_interim"
DATA_PROCESSED = ROOT / "data_processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

SEED = 42

# Pilot: 25% dari data asli (semua kelas). Ubah ke 1.0 untuk eksperimen penuh.
SAMPLE_FRACTION = 0.25

# Porsi benign yang dipakai (default = sama dengan SAMPLE_FRACTION).
# Notebook 01 menyimpan seluruh benign, jadi bisa dinaikkan ke 1.0 tanpa memindai ulang.
BENIGN_FRACTION = SAMPLE_FRACTION

# Porsi data domain target (03-11) untuk fine-tuning; sisanya = data uji akhir.
FINETUNE_FRACTION = 0.20

SOURCE_DAY = "01-12"  # domain sumber
TARGET_DAY = "03-11"  # domain target

# Label asli di CSV -> label seragam
LABEL_MAP = {
    "BENIGN": "Benign",
    "DrDoS_LDAP": "LDAP", "LDAP": "LDAP",
    "DrDoS_MSSQL": "MSSQL", "MSSQL": "MSSQL",
    "DrDoS_NetBIOS": "NetBIOS", "NetBIOS": "NetBIOS",
    "Syn": "Syn",
}
KEEP_LABELS = set(LABEL_MAP)

# Kolom string/identitas yang tidak disimpan saat ekstraksi
DROP_AT_EXTRACT = ["Unnamed: 0", "Flow ID", "Source IP", "Destination IP",
                   "Timestamp", "SimillarHTTP"]

# Kolom identitas koneksi (port, Inbound = arah turunan IP) + kolom duplikat yang dibuang saat prapemrosesan
DROP_IDENTITY = ["Source Port", "Destination Port", "Inbound", "Fwd Header Length.1"]
META_COLS = ["Label_raw", "Label", "u", "day", "src_file"]
