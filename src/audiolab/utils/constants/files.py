"""Shared data directory names, audio formats and storage limits."""

RAW_CHARTS = "rawchart"

AUDIO_EXTENSIONS = frozenset({".flac", ".wav", ".ogg", ".mp3"})
MAX_UPLOAD = 128 * 1024**2
DISK_RESERVE_GIB = 8
