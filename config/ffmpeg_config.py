import os
import shutil
from pathlib import Path


def _find_windows_ffmpeg(executable_name: str):
    """Busca FFmpeg instalado con WinGet en Windows."""
    base = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    patterns = [
        f"**/ffmpeg-*/bin/{executable_name}.exe",
        f"**/*FFmpeg*/**/bin/{executable_name}.exe",
    ]

    for pattern in patterns:
        matches = list(base.glob(pattern))
        if matches:
            return str(matches[0])

    return None


def _find_executable(name: str):
    """Encuentra un ejecutable en PATH o en la instalación local de WinGet."""
    found = shutil.which(name)
    if found:
        return found

    if os.name == "nt":
        found = _find_windows_ffmpeg(name)
        if found:
            return found

    return None


FFMPEG_PATH = _find_executable("ffmpeg")
FFPROBE_PATH = _find_executable("ffprobe")

if not FFMPEG_PATH or not FFPROBE_PATH:
    raise RuntimeError(
        "No se encontraron FFmpeg y FFprobe. "
        "En Streamlit Community Cloud deben instalarse mediante packages.txt. "
        "En Windows, verifica que FFmpeg esté instalado."
    )
