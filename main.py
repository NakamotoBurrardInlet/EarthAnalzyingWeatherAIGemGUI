#!/usr/bin/env python3
"""
Orbital Earth Studio — Skyfield + PyQt6 + Gemini Mission Control GUI
==================================================================
Features:
  • Skyfield SGP4 orbital propagation (built-in sample TLEs + live CelesTrak refresh + custom TLE editor)
  • Instant startup Earth capture + looping auto-capture sequencer (default: 600 s / 10 min)
  • Vectorized NumPy 3D ray-sphere Earth renderer (Full-Disk Globe & LEO Horizon Perspective modes)
    with dynamic clouds, solar terminator, twilight scattering, city lights, ozone & gravity overlays,
    optional equirectangular texture loader, and optional live HTTP satellite image URL feed
  • Upgraded Gemini API integration (default: gemini-3.8-flash) supporting the Interactions API
    with automatic fallback to models.generate_content + live API model discovery button
  • Independent looping Gemini AI vision analysis (default: 300 s / 5 min) targeting ~300 words
    covering Earth's weather, gravitational field, and ozone layer
  • Custom QPainter Telemetry Dials, Nadir Attitude Indicator, Multi-Trace Live Graphs,
    Equirectangular Orbital Ground-Track Map, and Capture Filmstrip Archive
  • Toggleable / floatable / dockable panels and asynchronous background auto-save
    (PNG snapshots + JSON telemetry + TXT AI reports + appending CSV mission log)

Dependencies:
  pip install -U PyQt6 skyfield numpy google-genai
"""

from __future__ import annotations

import base64
import csv
import datetime as dt
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PyQt6.QtCore import (
    QBuffer,
    QByteArray,
    QIODevice,
    QObject,
    QPointF,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Optional & Required Third-Party Imports
# ---------------------------------------------------------------------------
try:
    from skyfield.api import EarthSatellite, load, wgs84
except ImportError as exc:
    raise SystemExit(
        "Missing 'skyfield'. Install dependencies with:\n"
        "  pip install -U PyQt6 skyfield numpy google-genai"
    ) from exc

try:
    from google import genai
    from google.genai import types as genai_types

    HAS_GENAI = True
except ImportError:
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]
    HAS_GENAI = False


# ---------------------------------------------------------------------------
# Physical Constants & Built-in Satellite Catalog (Sample Reference TLEs)
# ---------------------------------------------------------------------------
EARTH_RADIUS_KM = 6378.137
EARTH_RADIUS_M = 6_378_137.0
MU_EARTH_M3_S2 = 3.986004418e14
J2_EARTH = 1.08262668e-3
SOLAR_CONSTANT_WM2 = 1361.0

DEFAULT_CAPTURE_INTERVAL_SEC = 600  # 10 minutes
DEFAULT_AI_INTERVAL_SEC = 300       # 5 minutes
MAX_HISTORY_POINTS = 180
MAX_FILMSTRIP_ITEMS = 60

# Representative fallback TLEs so the app launches immediately offline.
# Use "Refresh Live TLE" in the toolbar to pull current epochs from CelesTrak.
DEFAULT_SATELLITES: dict[str, dict[str, Any]] = {
    "ISS (ZARYA)": {
        "catnr": 25544,
        "line1": "1 25544U 98067A   26001.50000000  .00016717  00000-0  30150-3 0  9995",
        "line2": "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815000430001",
        "default_fov": 52.0,
    },
    "NOAA-20 (JPSS-1)": {
        "catnr": 43013,
        "line1": "1 43013U 17073A   26001.50000000  .00000112  00000-0  72000-4 0  9992",
        "line2": "2 43013  98.7420 212.1100 0001500  89.4000 270.7200 14.19550000400004",
        "default_fov": 50.0,
    },
    "SUOMI NPP": {
        "catnr": 37849,
        "line1": "1 37849U 11061A   26001.50000000  .00000108  00000-0  70000-4 0  9993",
        "line2": "2 37849  98.7200 185.4000 0001400  95.1000 265.0000 14.19570000720008",
        "default_fov": 50.0,
    },
    "SENTINEL-3A": {
        "catnr": 41335,
        "line1": "1 41335U 16011A   26001.50000000  .00000085  00000-0  42000-4 0  9996",
        "line2": "2 41335  98.6500 120.3000 0001200  90.1000 270.0000 14.26710000500007",
        "default_fov": 48.0,
    },
    "LANDSAT 9": {
        "catnr": 49260,
        "line1": "1 49260U 21088A   26001.50000000  .00000090  00000-0  31000-4 0  9991",
        "line2": "2 49260  98.2200 105.0000 0001300  88.0000 272.1000 14.57110000210005",
        "default_fov": 46.0,
    },
}

DEFAULT_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

EXCLUDED_MODEL_TOKENS = ("embedding", "imagen", "veo", "aqa", "tts")

# Simplified continent polygons (lon, lat) for zero-dependency Earth rendering.
# Used when no external equirectangular map texture is loaded.
CONTINENT_POLYGONS: list[list[tuple[float, float]]] = [
    # North & Central America
    [
        (-168, 66), (-162, 70), (-141, 70), (-125, 70), (-105, 69), (-88, 66),
        (-82, 60), (-78, 52), (-68, 58), (-56, 52), (-60, 46), (-70, 42),
        (-75, 35), (-81, 25), (-83, 29), (-92, 29), (-97, 26), (-96, 19),
        (-87, 21), (-84, 15), (-82, 9), (-78, 8), (-83, 8), (-88, 13),
        (-95, 16), (-105, 20), (-110, 26), (-114, 31), (-117, 33), (-123, 38),
        (-125, 48), (-132, 54), (-141, 60), (-153, 59), (-162, 55), (-166, 61),
    ],
    # Greenland
    [
        (-52, 60), (-42, 60), (-34, 66), (-20, 72), (-18, 81), (-36, 83),
        (-58, 81), (-70, 76), (-56, 68),
    ],
    # Cuba / Hispaniola hint
    [(-85, 22), (-74, 20), (-75, 21), (-83, 23)],
    # South America
    [
        (-78, 9), (-72, 11), (-62, 10), (-51, 2), (-40, -3), (-35, -7),
        (-39, -15), (-42, -23), (-49, -28), (-54, -34), (-64, -42), (-68, -55),
        (-73, -53), (-74, -43), (-72, -31), (-71, -18), (-81, -5), (-79, 2),
    ],
    # Europe + Scandinavia
    [
        (-9, 37), (-9, 43), (-2, 43), (-5, 48), (3, 51), (9, 54), (10, 58),
        (5, 61), (13, 66), (22, 70), (31, 70), (32, 64), (24, 60), (20, 55),
        (28, 45), (27, 40), (22, 37), (16, 40), (14, 45), (8, 44), (3, 41),
        (-2, 36), (-6, 36),
    ],
    # UK & Ireland
    [(-6, 50), (-5, 55), (-3, 58), (0, 56), (2, 52), (-1, 50)],
    [(-10, 52), (-6, 52), (-6, 55), (-9, 55)],
    # Iceland
    [(-24, 64), (-14, 64), (-14, 66), (-23, 66)],
    # Africa
    [
        (-17, 15), (-14, 26), (-6, 35), (10, 37), (16, 32), (25, 32),
        (33, 31), (37, 22), (43, 12), (51, 11), (45, 2), (40, -10),
        (36, -22), (31, -30), (20, -35), (16, -28), (12, -16), (11, -4),
        (8, 4), (-2, 5), (-8, 5), (-14, 9),
    ],
    # Madagascar
    [(44, -25), (47, -25), (50, -13), (47, -15), (44, -20)],
    # Eurasia (Asia + Arabia + India + SE Asia)
    [
        (26, 40), (36, 36), (40, 34), (36, 28), (43, 13), (53, 16), (59, 22),
        (50, 29), (57, 26), (67, 25), (72, 20), (77, 8), (82, 16), (89, 22),
        (95, 16), (99, 10), (104, 1), (106, 10), (109, 17), (114, 22), (122, 31),
        (120, 38), (126, 35), (129, 39), (135, 43), (141, 52), (156, 51), (162, 60),
        (178, 66), (165, 70), (135, 72), (105, 76), (72, 72), (55, 70), (32, 69),
        (30, 58), (28, 46),
    ],
    # Sri Lanka
    [(80, 6), (82, 6), (81, 10), (79, 8)],
    # Japan
    [(130, 31), (136, 34), (141, 38), (145, 44), (141, 44), (138, 37), (132, 34)],
    # Taiwan & Philippines
    [(120, 22), (122, 25), (121, 25), (120, 23)],
    [(120, 14), (124, 18), (126, 7), (122, 7), (121, 11)],
    # Indonesia & New Guinea
    [(95, 5), (105, -6), (116, -8), (115, -6), (106, -4), (97, 3)],
    [(109, 2), (118, 6), (119, 1), (115, -3), (110, -2)],
    [(132, -2), (141, -3), (150, -10), (142, -9), (134, -5)],
    # Australia & Tasmania
    [
        (114, -22), (122, -17), (131, -12), (136, -12), (142, -11), (148, -19),
        (153, -27), (150, -37), (141, -38), (131, -32), (115, -34), (113, -26),
    ],
    [(145, -41), (148, -41), (147, -43), (145, -43)],
    # New Zealand
    [(173, -35), (178, -38), (175, -41), (172, -37)],
    [(167, -46), (171, -43), (174, -41), (170, -45)],
    # Antarctica
    [
        (-180, -72), (-150, -74), (-120, -72), (-85, -72), (-62, -64), (-52, -72),
        (-25, -74), (0, -70), (30, -69), (65, -67), (95, -66), (130, -66),
        (165, -71), (180, -72), (180, -90), (-180, -90),
    ],
]

# Stylized population hubs (lon, lat, strength) for night-side urban glow
CITY_HUBS: list[tuple[float, float, float]] = [
    (-74.0, 40.7, 1.0), (-87.6, 41.8, 0.8), (-118.2, 34.0, 0.9), (-122.4, 37.7, 0.7),
    (-123.1, 49.3, 0.6), (-99.1, 19.4, 0.8), (-80.2, 25.8, 0.7), (-46.6, -23.5, 0.85),
    (-58.4, -34.6, 0.7), (-0.1, 51.5, 1.0), (2.3, 48.8, 0.95), (12.5, 41.9, 0.8),
    (13.4, 52.5, 0.8), (37.6, 55.7, 0.85), (29.0, 41.0, 0.8), (31.2, 30.0, 0.9),
    (3.4, 6.5, 0.65), (28.0, -26.2, 0.65), (55.3, 25.2, 0.8), (72.8, 19.1, 0.95),
    (77.2, 28.6, 1.0), (88.3, 22.6, 0.85), (103.8, 1.3, 0.8), (114.2, 22.3, 0.95),
    (121.5, 31.2, 1.0), (116.4, 39.9, 1.0), (127.0, 37.5, 0.9), (139.7, 35.7, 1.0),
    (151.2, -33.9, 0.7), (144.9, -37.8, 0.6),
]

DARK_AEROSPACE_QSS = """
QMainWindow, QWidget {
    background-color: #090e17;
    color: #dbe7f5;
    font-family: "Segoe UI", "Inter", "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
    font-size: 12px;
}
QMenuBar {
    background-color: #0d1522;
    border-bottom: 1px solid #1d2c42;
    padding: 2px;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #1f3b5c;
    color: #ffffff;
}
QMenu {
    background-color: #0f1827;
    border: 1px solid #263954;
}
QToolBar {
    background-color: #0d1522;
    border-bottom: 1px solid #1e2d44;
    spacing: 6px;
    padding: 4px 8px;
}
QDockWidget {
    color: #a9c6e8;
    font-weight: 600;
    titlebar-close-icon: none;
}
QDockWidget::title {
    background-color: #101b2c;
    border: 1px solid #1e2e45;
    border-bottom: 1px solid #274060;
    padding: 5px 10px;
    text-align: left;
    color: #7dd3fc;
    font-size: 11px;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}
QGroupBox {
    background-color: #0d1624;
    border: 1px solid #1e2e45;
    border-radius: 6px;
    margin-top: 10px;
    padding: 8px;
    font-weight: 600;
    color: #93c5fd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    background-color: #0d1624;
}
QPushButton {
    background-color: #162438;
    border: 1px solid #29415f;
    border-radius: 5px;
    color: #e2edf9;
    padding: 5px 11px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1f3552;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0ea5e9;
    color: #06101c;
}
QPushButton:disabled {
    background-color: #101824;
    border-color: #1d2838;
    color: #54657a;
}
QPushButton#primaryBtn {
    background-color: #0369a1;
    border: 1px solid #38bdf8;
    color: #ffffff;
}
QPushButton#primaryBtn:hover {
    background-color: #0284c7;
}
QPushButton#aiBtn {
    background-color: #4c1d95;
    border: 1px solid #a855f7;
    color: #f5f3ff;
}
QPushButton#aiBtn:hover {
    background-color: #6d28d9;
}
QPushButton#dangerBtn {
    background-color: #451a24;
    border: 1px solid #be123c;
    color: #fecdd3;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextBrowser {
    background-color: #0b121e;
    border: 1px solid #243752;
    border-radius: 5px;
    color: #e6f0fa;
    padding: 4px 7px;
    selection-background-color: #0284c7;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextBrowser:focus {
    border-color: #38bdf8;
}
QTabWidget::pane {
    border: 1px solid #1e2e45;
    background-color: #0b121e;
    border-radius: 4px;
}
QTabBar::tab {
    background-color: #101b2c;
    color: #8ca6c4;
    border: 1px solid #1d2d44;
    padding: 5px 12px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #162842;
    color: #38bdf8;
    border-bottom-color: #38bdf8;
}
QProgressBar {
    background-color: #0b121e;
    border: 1px solid #1f324a;
    border-radius: 4px;
    text-align: center;
    color: #cfe4ff;
    font-size: 10px;
    min-height: 14px;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:1 #38bdf8);
    border-radius: 3px;
}
QProgressBar#aiBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7e22ce, stop:1 #c084fc);
}
QTableWidget {
    background-color: #0a111c;
    gridline-color: #1a293d;
    border: 1px solid #1e2e45;
    font-size: 11px;
}
QHeaderView::section {
    background-color: #121f33;
    color: #8ec5fc;
    border: 1px solid #1e2e45;
    padding: 3px;
}
QListWidget {
    background-color: #0a111c;
    border: 1px solid #1e2e45;
    border-radius: 4px;
}
QListWidget::item {
    background-color: #111c2d;
    border: 1px solid #1f3149;
    border-radius: 5px;
    margin: 4px;
    padding: 4px;
    color: #c8daf0;
}
QListWidget::item:selected {
    background-color: #183252;
    border-color: #38bdf8;
    color: #ffffff;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #1b2c42;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 2px;
}
QCheckBox {
    spacing: 6px;
    color: #c9ddf2;
}
QStatusBar {
    background-color: #0b1320;
    border-top: 1px solid #1c2c42;
    color: #8ca8c7;
    font-size: 11px;
}
"""


# ---------------------------------------------------------------------------
# Gemini API Helpers (Interactions API + GenerateContent Compatibility Layer)
# ---------------------------------------------------------------------------
def normalize_model_id(raw_model: str) -> str:
    """Strip whitespace and optional 'models/' prefix for google-genai calls."""
    cleaned = (raw_model or "").strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned or DEFAULT_GEMINI_MODELS[0]


def extract_interaction_text(interaction: Any) -> str:
    """Extract text content cleanly from an Interactions API response object."""
    direct = getattr(interaction, "text", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    outputs = getattr(interaction, "outputs", None) or []
    chunks: list[str] = []
    for item in outputs:
        if isinstance(item, dict):
            if item.get("type") in (None, "text") and isinstance(item.get("text"), str):
                chunks.append(item["text"])
        else:
            item_type = getattr(item, "type", None)
            item_text = getattr(item, "text", None)
            if isinstance(item_text, str) and item_type in (None, "text"):
                chunks.append(item_text)
    return "\n".join(c.strip() for c in chunks if c.strip()).strip()


def run_gemini_vision_request(
    api_key: str,
    model_id: str,
    api_mode: str,
    png_bytes: bytes,
    prompt: str,
    system_instruction: str,
) -> tuple[str, str]:
    """Send image + telemetry prompt via Interactions API or GenerateContent.

    Returns (response_text, endpoint_label).
    """
    client = genai.Client(api_key=api_key)
    b64_png = base64.b64encode(png_bytes).decode("ascii")

    def call_interactions() -> str:
        interaction = client.interactions.create(
            model=model_id,
            input=[
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "data": b64_png,
                    "mime_type": "image/png",
                },
            ],
            system_instruction=system_instruction,
            generation_config={
                "temperature": 0.4,
                "max_output_tokens": 1500,
            },
        )
        return extract_interaction_text(interaction)

    def call_generate_content() -> str:
        resp = client.models.generate_content(
            model=model_id,
            contents=[
                genai_types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                prompt,
            ],
            config=genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.4,
                max_output_tokens=1500,
            ),
        )
        return (getattr(resp, "text", None) or "").strip()

    if api_mode == "generate_content":
        text = call_generate_content()
        endpoint = "generate_content"
    elif api_mode == "interactions":
        text = call_interactions()
        endpoint = "interactions"
    else:
        # Auto: prefer the recommended Interactions API, fall back cleanly if SDK/signature differs
        try:
            text = call_interactions()
            endpoint = "interactions"
            if not text:
                text = call_generate_content()
                endpoint = "generate_content (fallback)"
        except Exception as first_exc:
            try:
                text = call_generate_content()
                endpoint = "generate_content (fallback)"
            except Exception:
                raise first_exc

    if not text:
        raise RuntimeError(f"Gemini ({model_id} via {endpoint}) returned an empty text payload.")
    return text, endpoint


def fetch_available_gemini_models(api_key: str) -> list[str]:
    """Query the live Gemini API for text/multimodal models enabled on this key."""
    client = genai.Client(api_key=api_key)
    found: list[str] = []
    seen: set[str] = set()
    for m in client.models.list():
        raw_name = getattr(m, "name", "") or ""
        mid = normalize_model_id(raw_name)
        lower = mid.lower()
        if "gemini" not in lower:
            continue
        if any(tok in lower for tok in EXCLUDED_MODEL_TOKENS):
            continue
        if mid not in seen:
            seen.add(mid)
            found.append(mid)

    # Pin recommended default at the top when present
    if DEFAULT_GEMINI_MODELS[0] in found:
        found.remove(DEFAULT_GEMINI_MODELS[0])
        found.insert(0, DEFAULT_GEMINI_MODELS[0])
    return found


# ---------------------------------------------------------------------------
# Data Models & Orbital Physics Helpers
# ---------------------------------------------------------------------------
@dataclass
class OrbitalState:
    sat_name: str
    utc_dt: dt.datetime
    lat_deg: float
    lon_deg: float
    alt_km: float
    speed_kms: float
    period_min: float
    heading_deg: float
    footprint_radius_km: float
    surface_g_ms2: float
    orbital_g_ms2: float
    freefall_pct_of_surface: float
    gravity_anomaly_mgal: float
    ozone_du: float
    uv_index_est: float
    solar_elev_deg: float
    solar_flux_wm2: float
    subsolar_lat_deg: float
    subsolar_lon_deg: float
    sunlit: bool
    tle_epoch_iso: str


@dataclass
class RenderSettings:
    resolution: int = 680
    mode: str = "globe"  # "globe" or "perspective"
    fov_deg: float = 52.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    yaw_deg: float = 0.0
    exposure: float = 1.08
    show_clouds: bool = True
    show_city_lights: bool = True
    show_ozone: bool = False
    show_gravity: bool = False
    show_hud: bool = True
    image_source: str = "renderer"  # "renderer" or "url"
    live_url: str = ""


@dataclass
class CaptureRecord:
    frame_id: int
    state: OrbitalState
    image: QImage
    png_bytes: bytes
    source_label: str
    saved_path: Optional[str] = None
    ai_summary: Optional[str] = None


def compute_subsolar_point(utc_dt: dt.datetime) -> tuple[float, float]:
    """Low-precision Astronomical Almanac subsolar (lat, lon) in degrees (~0.01 deg)."""
    if utc_dt.tzinfo is None:
        utc_dt = utc_dt.replace(tzinfo=dt.timezone.utc)
    else:
        utc_dt = utc_dt.astimezone(dt.timezone.utc)

    j2000 = dt.datetime(2000, 1, 1, 12, 0, tzinfo=dt.timezone.utc)
    n = (utc_dt - j2000).total_seconds() / 86400.0

    mean_lon = (280.460 + 0.9856474 * n) % 360.0
    mean_anom = math.radians((357.528 + 0.9856003 * n) % 360.0)
    ecl_lon = math.radians(
        mean_lon + 1.915 * math.sin(mean_anom) + 0.020 * math.sin(2.0 * mean_anom)
    )
    obliquity = math.radians(23.439 - 0.0000004 * n)

    decl = math.degrees(math.asin(max(-1.0, min(1.0, math.sin(obliquity) * math.sin(ecl_lon)))))
    ra_deg = math.degrees(
        math.atan2(math.cos(obliquity) * math.sin(ecl_lon), math.cos(ecl_lon))
    ) % 360.0

    gmst = (280.46061837 + 360.98564736629 * n) % 360.0
    subsolar_lon = ((ra_deg - gmst + 180.0) % 360.0) - 180.0
    return decl, subsolar_lon


def gravity_anomaly_field_mgal(lat_deg: np.ndarray | float, lon_deg: np.ndarray | float) -> Any:
    """Analytical free-air/geoid anomaly proxy (mGal) for educational visualization."""
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    indian_low = -95.0 * np.exp(-(((lat - np.radians(4.0)) / 0.38) ** 2 + ((lon - np.radians(78.0)) / 0.45) ** 2))
    himalaya_high = 68.0 * np.exp(-(((lat - np.radians(32.0)) / 0.22) ** 2 + ((lon - np.radians(86.0)) / 0.34) ** 2))
    andes_high = 55.0 * np.exp(-(((lat - np.radians(-18.0)) / 0.38) ** 2 + ((lon - np.radians(-69.0)) / 0.16) ** 2))
    n_atl_high = 48.0 * np.exp(-(((lat - np.radians(60.0)) / 0.26) ** 2 + ((lon - np.radians(-28.0)) / 0.36) ** 2))
    harmonics = 18.0 * np.sin(2.0 * lon + 0.4) * np.cos(lat) ** 2 + 12.0 * np.cos(3.0 * lat - 0.3) * np.sin(lon)
    return indian_low + himalaya_high + andes_high + n_atl_high + harmonics


def ozone_column_field_du(lat_deg: np.ndarray | float, lon_deg: np.ndarray | float, day_of_year: int) -> Any:
    """Climatological Brewer-Dobson ozone column estimate (Dobson Units)."""
    lat_r = np.radians(lat_deg)
    lon_r = np.radians(lon_deg)
    seasonal = math.cos(2.0 * math.pi * (day_of_year - 80.0) / 365.25)

    base = 258.0 + 96.0 * (np.sin(lat_r) ** 2) + 28.0 * seasonal * np.sin(lat_r)

    spring_phase = math.exp(-(((day_of_year - 275.0) / 42.0) ** 2))
    antarctic_mask = np.clip((-lat_deg - 54.0) / 20.0, 0.0, 1.0)
    hole = -145.0 * spring_phase * (antarctic_mask ** 1.4)

    wave = 14.0 * np.sin(4.0 * lon_r + day_of_year * 0.06) * np.cos(lat_r)
    return np.clip(base + hole + wave, 110.0, 480.0)


def compute_gravity_metrics(alt_km: float, lat_deg: float) -> tuple[float, float, float]:
    """Return (WGS84 surface g0, orbital g(r,lat) with J2, orbital % of surface g)."""
    lat_r = math.radians(lat_deg)
    s2 = math.sin(lat_r) ** 2
    g0 = 9.7803253359 * (1.0 + 0.00193185265241 * s2) / math.sqrt(1.0 - 0.00669437999013 * s2)

    r_m = EARTH_RADIUS_M + max(0.0, alt_km) * 1000.0
    j2_term = 1.0 + 1.5 * J2_EARTH * ((EARTH_RADIUS_M / r_m) ** 2) * (1.0 - 3.0 * s2)
    g_orb = (MU_EARTH_M3_S2 / (r_m * r_m)) * j2_term
    pct = (g_orb / g0) * 100.0
    return g0, g_orb, pct


def qimage_to_png_bytes(img: QImage) -> bytes:
    """Encode QImage to PNG bytes cleanly in memory without external libraries."""
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(ba)


def build_land_mask(width: int = 1024, height: int = 512) -> np.ndarray:
    """Rasterize built-in simplified continent polygons into a (H, W) bool land mask."""
    img = QImage(width, height, QImage.Format.Format_Grayscale8)
    img.fill(0)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 255, 255))

    for poly in CONTINENT_POLYGONS:
        qpoly = QPolygonF()
        for lon, lat in poly:
            x = ((lon + 180.0) / 360.0) * width
            y = ((90.0 - lat) / 180.0) * height
            qpoly.append(QPointF(x, y))
        painter.drawPolygon(qpoly)
    painter.end()

    ptr = img.bits()
    ptr.setsize(img.sizeInBytes())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((height, img.bytesPerLine()))[:, :width]
    return (arr > 127).copy()


def load_texture_rgb(path: str, width: int = 1024, height: int = 512) -> Optional[np.ndarray]:
    """Load an external equirectangular Earth texture image into float32 RGB [0..1]."""
    qimg = QImage(path)
    if qimg.isNull():
        return None
    scaled = qimg.scaled(
        width,
        height,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    ).convertToFormat(QImage.Format.Format_RGB888)
    ptr = scaled.bits()
    ptr.setsize(scaled.sizeInBytes())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((height, scaled.bytesPerLine()))[:, : width * 3]
    return arr.reshape((height, width, 3)).astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# Thread-Safe Skyfield Orbital Engine
# ---------------------------------------------------------------------------
class SkyfieldEngine:
    """Thread-safe wrapper around Skyfield's SGP4 EarthSatellite propagator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ts = load.timescale()
        self._satellites: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in DEFAULT_SATELLITES.items()
        }
        self._active_name = next(iter(self._satellites))
        self._sat_obj = self._build_sat(self._active_name)

    def _build_sat(self, name: str) -> EarthSatellite:
        info = self._satellites[name]
        return EarthSatellite(info["line1"], info["line2"], name, self._ts)

    def satellite_names(self) -> list[str]:
        with self._lock:
            return list(self._satellites.keys())

    def get_active_name(self) -> str:
        with self._lock:
            return self._active_name

    def get_tle_lines(self, name: Optional[str] = None) -> tuple[str, str, str]:
        with self._lock:
            target = name or self._active_name
            info = self._satellites[target]
            return target, info["line1"], info["line2"]

    def select_satellite(self, name: str) -> float:
        with self._lock:
            if name not in self._satellites:
                raise KeyError(name)
            self._active_name = name
            self._sat_obj = self._build_sat(name)
            return float(self._satellites[name].get("default_fov", 52.0))

    def set_custom_tle(self, name: str, line1: str, line2: str, catnr: int = 0) -> None:
        sat = EarthSatellite(line1.strip(), line2.strip(), name.strip(), self._ts)
        with self._lock:
            self._satellites[name.strip()] = {
                "catnr": catnr,
                "line1": line1.strip(),
                "line2": line2.strip(),
                "default_fov": 52.0,
            }
            self._active_name = name.strip()
            self._sat_obj = sat

    def refresh_tle_from_celestrak(self, name: str) -> tuple[str, str]:
        """Download current TLE from CelesTrak GP endpoint for the selected NORAD ID."""
        with self._lock:
            catnr = int(self._satellites[name].get("catnr", 0))
        if catnr <= 0:
            raise ValueError(f"{name} has no NORAD catalog number configured.")
        url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={catnr}&FORMAT=TLE"
        req = urllib.request.Request(url, headers={"User-Agent": "OrbitalEarthStudio/1.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip().splitlines()
        lines = [ln.strip() for ln in raw if ln.strip()]
        if len(lines) < 3 or not lines[-2].startswith("1 ") or not lines[-1].startswith("2 "):
            raise ValueError("Unexpected TLE payload returned by CelesTrak.")
        l1, l2 = lines[-2], lines[-1]
        sat = EarthSatellite(l1, l2, name, self._ts)
        with self._lock:
            self._satellites[name]["line1"] = l1
            self._satellites[name]["line2"] = l2
            if self._active_name == name:
                self._sat_obj = sat
        return l1, l2

    def propagate_now(self, when: Optional[dt.datetime] = None) -> OrbitalState:
        now = when or dt.datetime.now(dt.timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=dt.timezone.utc)
        else:
            now = now.astimezone(dt.timezone.utc)

        with self._lock:
            sat = self._sat_obj
            name = self._active_name

        t = self._ts.from_datetime(now)
        t_next = self._ts.from_datetime(now + dt.timedelta(seconds=5))

        geoc = sat.at(t)
        geoc_next = sat.at(t_next)

        sub = wgs84.subpoint(geoc)
        sub_next = wgs84.subpoint(geoc_next)

        lat = float(sub.latitude.degrees)
        lon = float(sub.longitude.degrees)
        alt_km = float(sub.elevation.km)
        speed_kms = float(np.linalg.norm(geoc.velocity.km_per_s))

        lat1, lon1 = math.radians(lat), math.radians(lon)
        lat2 = math.radians(float(sub_next.latitude.degrees))
        lon2 = math.radians(float(sub_next.longitude.degrees))
        dlon = lon2 - lon1
        y = math.sin(dlon) * math.cos(lat2)
        x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        heading_deg = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0

        r_m = EARTH_RADIUS_M + max(0.0, alt_km) * 1000.0
        period_min = (2.0 * math.pi * math.sqrt((r_m ** 3) / MU_EARTH_M3_S2)) / 60.0

        ratio = max(-1.0, min(1.0, EARTH_RADIUS_KM / (EARTH_RADIUS_KM + max(1.0, alt_km))))
        footprint_km = EARTH_RADIUS_KM * math.acos(ratio)

        g0, g_orb, freefall_pct = compute_gravity_metrics(alt_km, lat)
        anom_mgal = float(gravity_anomaly_field_mgal(lat, lon))

        sub_sun_lat, sub_sun_lon = compute_subsolar_point(now)
        doy = now.timetuple().tm_yday
        ozone_du = float(ozone_column_field_du(lat, lon, doy))

        phi_s = math.radians(sub_sun_lat)
        ha = math.radians(lon - sub_sun_lon)
        sin_elev = max(
            -1.0,
            min(1.0, math.sin(lat1) * math.sin(phi_s) + math.cos(lat1) * math.cos(phi_s) * math.cos(ha)),
        )
        solar_elev = math.degrees(math.asin(sin_elev))
        sunlit = solar_elev > -6.0
        solar_flux = SOLAR_CONSTANT_WM2 * max(0.0, sin_elev)
        uv_index = max(0.0, 12.5 * (max(0.0, sin_elev) ** 1.25) * (300.0 / max(150.0, ozone_du)))

        epoch_iso = sat.epoch.utc_iso()

        return OrbitalState(
            sat_name=name,
            utc_dt=now,
            lat_deg=lat,
            lon_deg=lon,
            alt_km=max(0.0, alt_km),
            speed_kms=speed_kms,
            period_min=period_min,
            heading_deg=heading_deg,
            footprint_radius_km=footprint_km,
            surface_g_ms2=g0,
            orbital_g_ms2=g_orb,
            freefall_pct_of_surface=freefall_pct,
            gravity_anomaly_mgal=anom_mgal,
            ozone_du=ozone_du,
            uv_index_est=uv_index,
            solar_elev_deg=solar_elev,
            solar_flux_wm2=solar_flux,
            subsolar_lat_deg=sub_sun_lat,
            subsolar_lon_deg=sub_sun_lon,
            sunlit=sunlit,
            tle_epoch_iso=epoch_iso,
        )

    def ground_track(
        self, center_utc: dt.datetime, minutes_back: int = 40, minutes_ahead: int = 95, step_min: float = 2.0
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Compute (past_points, future_points) as lists of (lat, lon)."""
        with self._lock:
            sat = self._sat_obj

        def sample(start_m: float, end_m: float) -> list[tuple[float, float]]:
            pts: list[tuple[float, float]] = []
            m = start_m
            while m <= end_m + 1e-6:
                ts_val = self._ts.from_datetime(center_utc + dt.timedelta(minutes=m))
                sub = wgs84.subpoint(sat.at(ts_val))
                pts.append((float(sub.latitude.degrees), float(sub.longitude.degrees)))
                m += step_min
            return pts

        return sample(-minutes_back, 0.0), sample(0.0, minutes_ahead)


# ---------------------------------------------------------------------------
# Vectorized 3D Ray-Sphere Earth Renderer
# ---------------------------------------------------------------------------
class EarthRenderer:
    """Renders nadir-centered orbital views of Earth with scientific overlays."""

    def __init__(self, tex_w: int = 1024, tex_h: int = 512) -> None:
        self.tex_w = tex_w
        self.tex_h = tex_h
        self._lock = threading.Lock()
        self.land_mask = build_land_mask(tex_w, tex_h)
        self._custom_rgb: Optional[np.ndarray] = None
        self._base_rgb = self._build_procedural_albedo()
        self._city_map = self._build_city_light_map()

    def set_custom_texture(self, rgb: Optional[np.ndarray]) -> None:
        with self._lock:
            self._custom_rgb = rgb

    def get_land_mask(self) -> np.ndarray:
        return self.land_mask

    def get_map_qimage(self) -> QImage:
        with self._lock:
            src = self._custom_rgb if self._custom_rgb is not None else self._base_rgb
            rgb_u8 = np.ascontiguousarray(np.clip(src * 255.0, 0, 255).astype(np.uint8))
        h, w, _ = rgb_u8.shape
        return QImage(rgb_u8.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    def _build_procedural_albedo(self) -> np.ndarray:
        lats = np.linspace(90.0, -90.0, self.tex_h, dtype=np.float32)[:, None]
        lons = np.linspace(-180.0, 180.0, self.tex_w, dtype=np.float32)[None, :]
        lat_r = np.radians(lats)
        lon_r = np.radians(lons)

        detail = (
            0.50 * np.sin(lat_r * 9.0 + np.cos(lon_r * 6.0) * 1.4)
            + 0.30 * np.cos(lon_r * 13.0 - np.sin(lat_r * 11.0) * 1.2)
            + 0.20 * np.sin(lat_r * 23.0 + lon_r * 19.0)
        )
        detail = (detail + 1.0) * 0.5

        abs_lat = np.abs(lats)
        ocean = np.zeros((self.tex_h, self.tex_w, 3), dtype=np.float32)
        shelf = np.exp(-((abs_lat - 12.0) / 38.0) ** 2) * 0.14
        ocean[..., 0] = 0.025 + 0.02 * detail + shelf * 0.25
        ocean[..., 1] = 0.095 + 0.06 * detail + shelf * 0.65
        ocean[..., 2] = 0.235 + 0.10 * detail + shelf * 0.55

        land = np.zeros((self.tex_h, self.tex_w, 3), dtype=np.float32)
        forest = np.array([0.11, 0.28, 0.11], dtype=np.float32)
        desert = np.array([0.58, 0.49, 0.33], dtype=np.float32)
        boreal = np.array([0.17, 0.25, 0.16], dtype=np.float32)
        ice = np.array([0.84, 0.90, 0.94], dtype=np.float32)

        arid_band = np.exp(-((abs_lat - 24.0) / 11.5) ** 2)
        sahara = np.exp(-(((lats - 23.0) / 11.0) ** 2 + ((lons - 12.0) / 32.0) ** 2))
        arabia = np.exp(-(((lats - 23.0) / 9.0) ** 2 + ((lons - 47.0) / 15.0) ** 2))
        aus_outback = np.exp(-(((lats + 24.0) / 9.0) ** 2 + ((lons - 132.0) / 16.0) ** 2))
        desert_w = np.clip(0.35 * arid_band + 0.9 * sahara + 0.85 * arabia + 0.8 * aus_outback + 0.18 * (detail - 0.5), 0.0, 1.0)

        polar_w = np.clip((abs_lat - 61.0) / 11.0, 0.0, 1.0)
        boreal_w = np.clip((abs_lat - 44.0) / 14.0, 0.0, 1.0) * (1.0 - polar_w)

        for c in range(3):
            col = forest[c] * (1.0 - desert_w) + desert[c] * desert_w
            col = col * (1.0 - boreal_w) + boreal[c] * boreal_w
            col = col * (1.0 - polar_w) + ice[c] * polar_w
            land[..., c] = col * (0.86 + 0.28 * detail)

        mask = self.land_mask[..., None]
        albedo = np.where(mask, land, ocean)
        sea_ice = np.clip((abs_lat - 75.0) / 10.0, 0.0, 1.0)[..., None]
        albedo = albedo * (1.0 - sea_ice * 0.72) + ice * (sea_ice * 0.72)
        return np.clip(albedo, 0.0, 1.0)

    def _build_city_light_map(self) -> np.ndarray:
        lats = np.linspace(90.0, -90.0, self.tex_h, dtype=np.float32)[:, None]
        lons = np.linspace(-180.0, 180.0, self.tex_w, dtype=np.float32)[None, :]
        lights = np.zeros((self.tex_h, self.tex_w), dtype=np.float32)
        for clon, clat, strength in CITY_HUBS:
            d2 = ((lats - clat) / 3.4) ** 2 + ((lons - clon) / 4.2) ** 2
            lights += float(strength) * np.exp(-d2 * 1.6)
        sparkle = 0.55 + 0.45 * np.sin(lons * 29.0) * np.cos(lats * 31.0)
        lights = np.clip(lights * sparkle, 0.0, 1.4) * self.land_mask.astype(np.float32)
        return lights

    @staticmethod
    def _rot_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
        axis = axis / (np.linalg.norm(axis) + 1e-9)
        x, y, z = axis
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        t = 1.0 - c
        return np.array(
            [
                [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
            ],
            dtype=np.float32,
        )

    def render(self, state: OrbitalState, cfg: RenderSettings, frame_id: int) -> QImage:
        size = int(np.clip(cfg.resolution, 384, 1024))
        h = size
        w = size

        with self._lock:
            base_tex = self._custom_rgb if self._custom_rgb is not None else self._base_rgb

        lat0 = math.radians(state.lat_deg)
        lon0 = math.radians(state.lon_deg)
        u_vec = np.array(
            [math.cos(lat0) * math.cos(lon0), math.cos(lat0) * math.sin(lon0), math.sin(lat0)],
            dtype=np.float32,
        )
        east_vec = np.array([-math.sin(lon0), math.cos(lon0), 0.0], dtype=np.float32)
        north_vec = np.array(
            [-math.sin(lat0) * math.cos(lon0), -math.sin(lat0) * math.sin(lon0), math.cos(lat0)],
            dtype=np.float32,
        )

        fwd = -u_vec
        right = east_vec
        up = north_vec

        if abs(cfg.yaw_deg) > 0.01:
            ry = self._rot_matrix(fwd, math.radians(cfg.yaw_deg))
            right = ry @ right
            up = ry @ up
        if abs(cfg.pitch_deg) > 0.01:
            rp = self._rot_matrix(right, math.radians(cfg.pitch_deg))
            fwd = rp @ fwd
            up = rp @ up
        if abs(cfg.roll_deg) > 0.01:
            rr = self._rot_matrix(up, math.radians(cfg.roll_deg))
            fwd = rr @ fwd
            right = rr @ right

        if cfg.mode == "perspective":
            cam_dist = float(1.0 + max(180.0, state.alt_km) / EARTH_RADIUS_KM)
            tan_half = math.tan(math.radians(np.clip(cfg.fov_deg, 25.0, 95.0) * 0.72))
        else:
            cam_dist = 3.65
            tan_half = math.tan(math.radians(np.clip(cfg.fov_deg, 22.0, 75.0) * 0.36))

        cam_pos = cam_dist * u_vec

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sx = ((xx / (w - 1)) * 2.0 - 1.0) * tan_half
        sy = (1.0 - (yy / (h - 1)) * 2.0) * tan_half

        dx = sx * right[0] + sy * up[0] + fwd[0]
        dy = sx * right[1] + sy * up[1] + fwd[1]
        dz = sx * right[2] + sy * up[2] + fwd[2]
        inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)
        dx *= inv_len
        dy *= inv_len
        dz *= inv_len

        b = cam_pos[0] * dx + cam_pos[1] * dy + cam_pos[2] * dz
        c = cam_dist * cam_dist - 1.0
        disc = b * b - c
        hit = (disc >= 0.0) & (b < 0.0)

        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        tau = np.where(hit, -b - sqrt_disc, 0.0)

        px = cam_pos[0] + tau * dx
        py = cam_pos[1] + tau * dy
        pz = np.clip(cam_pos[2] + tau * dz, -1.0, 1.0)

        lat_pix = np.degrees(np.arcsin(pz))
        lon_pix = np.degrees(np.arctan2(py, px))

        tu = (np.floor(((lon_pix + 180.0) / 360.0) * self.tex_w).astype(np.int32)) % self.tex_w
        tv = np.clip(np.floor(((90.0 - lat_pix) / 180.0) * self.tex_h).astype(np.int32), 0, self.tex_h - 1)

        albedo = base_tex[tv, tu]
        is_land = self.land_mask[tv, tu]

        t_hours = state.utc_dt.timestamp() / 3600.0
        cloud_alpha = np.zeros((h, w), dtype=np.float32)
        if cfg.show_clouds:
            lat_r = np.radians(lat_pix)
            lon_r = np.radians(lon_pix)
            drift1 = t_hours * 0.045
            drift2 = t_hours * 0.085
            warp = 0.55 * np.sin(lat_r * 4.5 + lon_r * 3.0 - drift1)
            f1 = np.sin(lat_r * 6.0 + warp * 2.1) * np.cos(lon_r * 5.0 - drift1 * 1.3)
            f2 = np.cos(lat_r * 13.0 - lon_r * 9.0 + drift2) * 0.55
            f3 = np.sin(lat_r * 23.0 + lon_r * 17.0 - drift2 * 1.7) * 0.28
            band = 0.25 * np.exp(-((lat_pix) / 11.0) ** 2) + 0.20 * np.exp(-((np.abs(lat_pix) - 48.0) / 15.0) ** 2)
            raw_c = f1 * 0.52 + f2 + f3 + band
            cloud_alpha = np.clip((raw_c - 0.14) / 0.85, 0.0, 1.0) ** 1.15 * 0.86

        slat = math.radians(state.subsolar_lat_deg)
        slon = math.radians(state.subsolar_lon_deg)
        sx_l = math.cos(slat) * math.cos(slon)
        sy_l = math.cos(slat) * math.sin(slon)
        sz_l = math.sin(slat)

        ndotl = px * sx_l + py * sy_l + pz * sz_l
        day_diff = np.clip((ndotl + 0.06) / 1.06, 0.0, 1.0) ** 0.82
        twilight = np.exp(-((ndotl - 0.01) / 0.085) ** 2)
        night_fac = np.clip((-ndotl - 0.03) / 0.25, 0.0, 1.0)

        cloud_col = np.array([0.93, 0.96, 1.0], dtype=np.float32)
        surface = albedo * (1.0 - cloud_alpha[..., None]) + cloud_col * cloud_alpha[..., None]

        hx = sx_l - dx
        hy = sy_l - dy
        hz = sz_l - dz
        h_inv = 1.0 / np.sqrt(hx * hx + hy * hy + hz * hz + 1e-12)
        ndoth = np.clip((px * hx + py * hy + pz * hz) * h_inv, 0.0, 1.0)
        glint = (ndoth ** 36.0) * (~is_land) * (1.0 - cloud_alpha) * np.clip(ndotl, 0.0, 1.0) * 0.55

        ndotv = np.clip(-(px * dx + py * dy + pz * dz), 0.0, 1.0)
        fresnel = ((1.0 - ndotv) ** 3.2) * np.clip(ndotl + 0.25, 0.08, 1.0)
        rim_col = np.array([0.24, 0.62, 1.0], dtype=np.float32)

        ambient = 0.065
        rgb = surface * (ambient + day_diff[..., None] * 1.08 * cfg.exposure)
        rgb[..., 0] += twilight * 0.22
        rgb[..., 1] += twilight * 0.10
        rgb[..., 2] += twilight * 0.04
        rgb += rim_col * (fresnel[..., None] * 0.62)
        rgb += glint[..., None] * np.array([1.0, 0.96, 0.88], dtype=np.float32)

        if cfg.show_city_lights:
            lights = self._city_map[tv, tu] * night_fac * (1.0 - cloud_alpha * 0.85)
            rgb[..., 0] += lights * 1.05
            rgb[..., 1] += lights * 0.72
            rgb[..., 2] += lights * 0.30

        if cfg.show_ozone:
            du = ozone_column_field_du(lat_pix, lon_pix, state.utc_dt.timetuple().tm_yday)
            norm_oz = np.clip((du - 160.0) / 260.0, 0.0, 1.0)
            oz_r = (1.0 - norm_oz) * 0.85 + norm_oz * 0.08
            oz_g = np.sin(norm_oz * math.pi) * 0.75 + norm_oz * 0.45
            oz_b = (1.0 - norm_oz) * 0.95 + norm_oz * 0.65
            oz_rgb = np.stack([oz_r, oz_g, oz_b], axis=-1)
            rgb = rgb * 0.62 + oz_rgb * 0.38

        if cfg.show_gravity:
            anom = gravity_anomaly_field_mgal(lat_pix, lon_pix)
            norm_g = np.clip((anom + 90.0) / 160.0, 0.0, 1.0)
            g_r = np.clip(norm_g * 1.8 - 0.1, 0.0, 1.0)
            g_g = np.sin(norm_g * math.pi) * 0.72
            g_b = np.clip((1.0 - norm_g) * 1.6, 0.0, 1.0)
            g_rgb = np.stack([g_r, g_g, g_b], axis=-1)
            contour = np.exp(-((np.sin(anom * 0.25)) ** 2) * 38.0) * 0.35
            rgb = rgb * 0.66 + g_rgb * 0.34 + contour[..., None]

        r_min = np.sqrt(np.maximum(cam_dist * cam_dist - b * b, 1.0))
        halo = np.where((~hit) & (b < 0.0), np.exp(-np.maximum(r_min - 1.0, 0.0) / 0.028), 0.0)
        bg = np.zeros((h, w, 3), dtype=np.float32)
        bg[..., 0] = 0.012
        bg[..., 1] = 0.020
        bg[..., 2] = 0.038

        star_hash = np.sin(xx * 12.9898 + yy * 78.233) * 43758.5453
        star_frac = star_hash - np.floor(star_hash)
        stars = np.where(star_frac > 0.9978, (star_frac - 0.9978) / 0.0022, 0.0).astype(np.float32)
        bg += stars[..., None] * 0.92
        bg += halo[..., None] * np.array([0.22, 0.60, 1.0], dtype=np.float32) * 1.15

        final_rgb = np.where(hit[..., None], rgb, bg)
        rgb_u8 = np.ascontiguousarray(np.clip(final_rgb * 255.0, 0, 255).astype(np.uint8))
        qimg = QImage(rgb_u8.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

        if cfg.show_hud:
            self._paint_hud_overlay(qimg, state, cfg, frame_id)
        return qimg

    @staticmethod
    def _paint_hud_overlay(img: QImage, state: OrbitalState, cfg: RenderSettings, frame_id: int) -> None:
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = img.width(), img.height()
        cx, cy = w / 2.0, h / 2.0

        pen_br = QPen(QColor(56, 189, 248, 170), 1.6)
        p.setPen(pen_br)
        pad, leg = 18, 22
        for x0, y0, sx, sy in [
            (pad, pad, 1, 1),
            (w - pad, pad, -1, 1),
            (pad, h - pad, 1, -1),
            (w - pad, h - pad, -1, -1),
        ]:
            p.drawLine(x0, y0, x0 + sx * leg, y0)
            p.drawLine(x0, y0, x0, y0 + sy * leg)

        ret_pen = QPen(QColor(56, 189, 248, 145), 1.1)
        p.setPen(ret_pen)
        p.drawEllipse(QPointF(cx, cy), 18, 18)
        p.drawLine(QPointF(cx - 28, cy), QPointF(cx - 8, cy))
        p.drawLine(QPointF(cx + 8, cy), QPointF(cx + 28, cy))
        p.drawLine(QPointF(cx, cy - 28), QPointF(cx, cy - 8))
        p.drawLine(QPointF(cx, cy + 8), QPointF(cx, cy + 28))

        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSize(max(8, int(w / 72)))
        p.setFont(mono)

        p.setPen(QColor(218, 240, 255, 230))
        top_text = (
            f"FRM #{frame_id:04d}  |  {state.sat_name}  |  "
            f"{state.utc_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}"
        )
        p.fillRect(QRectF(24, 22, w - 48, 22), QColor(6, 12, 22, 145))
        p.drawText(QRectF(30, 22, w - 60, 22), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, top_text)

        lat_h = "N" if state.lat_deg >= 0 else "S"
        lon_h = "E" if state.lon_deg >= 0 else "W"
        mode_tag = "PERSPECTIVE" if cfg.mode == "perspective" else "FULL-DISK"
        layers = []
        if cfg.show_ozone:
            layers.append("OZONE")
        if cfg.show_gravity:
            layers.append("GRAVITY")
        layer_str = "+".join(layers) if layers else "OPTICAL"

        bot_text = (
            f"NADIR {abs(state.lat_deg):05.2f}{lat_h} {abs(state.lon_deg):06.2f}{lon_h}  |  "
            f"ALT {state.alt_km:6.1f} km  |  g {state.orbital_g_ms2:4.2f} m/s²  |  "
            f"O₃ {state.ozone_du:5.0f} DU  |  {mode_tag}/{layer_str}"
        )
        p.fillRect(QRectF(24, h - 44, w - 48, 22), QColor(6, 12, 22, 155))
        p.setPen(QColor(125, 211, 252, 235))
        p.drawText(QRectF(30, h - 44, w - 60, 22), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, bot_text)
        p.end()


# ---------------------------------------------------------------------------
# Asynchronous Workers (QRunnable + QObject Signals)
# ---------------------------------------------------------------------------
class WorkerSignals(QObject):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)


class TaskRunnable(QRunnable):
    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self.fn = fn
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            result = self.fn()
            self.signals.finished.emit(result)
        except Exception as exc:
            self.signals.error.emit(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Custom High-DPI PyQt6 Aerospace Widgets
# ---------------------------------------------------------------------------
class TelemetryDial(QWidget):
    """Smooth custom QPainter rotary arc gauge with live monospace readout."""

    def __init__(
        self,
        title: str,
        unit: str,
        min_val: float,
        max_val: float,
        accent_hex: str = "#38bdf8",
        fmt: str = "{:.1f}",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.unit = unit
        self.min_val = min_val
        self.max_val = max_val
        self.accent = QColor(accent_hex)
        self.fmt = fmt
        self._value = min_val
        self.setMinimumSize(124, 122)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def set_value(self, value: float) -> None:
        self._value = float(value)
        self.update()

    def set_range(self, min_val: float, max_val: float) -> None:
        self.min_val = min_val
        self.max_val = max_val
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        tile_rect = QRectF(2, 2, w - 4, h - 4)
        p.setBrush(QColor("#0d1624"))
        p.setPen(QPen(QColor("#1e2f48"), 1.0))
        p.drawRoundedRect(tile_rect, 8, 8)

        side = min(w - 18, h - 22)
        cx, cy = w / 2.0, h * 0.53
        radius = max(24.0, side / 2.0 - 4.0)
        arc_rect = QRectF(cx - radius, cy - radius, radius * 2.0, radius * 2.0)

        track_pen = QPen(QColor("#1e2e44"), max(5.0, radius * 0.14))
        track_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(track_pen)
        p.drawArc(arc_rect, 225 * 16, -270 * 16)

        p.setPen(QPen(QColor("#3c5574"), 1.2))
        for i in range(9):
            deg = 225.0 - (270.0 * i / 8.0)
            rad = math.radians(deg)
            r_in = radius - radius * 0.24
            r_out = radius - radius * 0.13
            p.drawLine(
                QPointF(cx + r_in * math.cos(rad), cy - r_in * math.sin(rad)),
                QPointF(cx + r_out * math.cos(rad), cy - r_out * math.sin(rad)),
            )

        span = max(1e-6, self.max_val - self.min_val)
        frac = max(0.0, min(1.0, (self._value - self.min_val) / span))
        if frac > 0.005:
            val_pen = QPen(self.accent, max(5.0, radius * 0.14))
            val_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(val_pen)
            p.drawArc(arc_rect, 225 * 16, int(-270 * 16 * frac))

        ndeg = 225.0 - 270.0 * frac
        nrad = math.radians(ndeg)
        p.setPen(QPen(QColor("#f8fafc"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(
            QPointF(cx, cy),
            QPointF(cx + (radius * 0.72) * math.cos(nrad), cy - (radius * 0.72) * math.sin(nrad)),
        )
        p.setBrush(self.accent)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(cx, cy), 4.0, 4.0)

        title_font = QFont()
        title_font.setPointSize(8)
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(QColor("#93b4d8"))
        p.drawText(QRectF(6, 5, w - 12, 16), Qt.AlignmentFlag.AlignCenter, self.title.upper())

        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSize(max(9, int(radius * 0.25)))
        mono.setBold(True)
        p.setFont(mono)
        p.setPen(QColor("#f1f5f9"))
        p.drawText(QRectF(6, h - 32, w - 12, 18), Qt.AlignmentFlag.AlignCenter, self.fmt.format(self._value))

        unit_font = QFont()
        unit_font.setPointSize(8)
        p.setFont(unit_font)
        p.setPen(self.accent)
        p.drawText(QRectF(6, h - 17, w - 12, 13), Qt.AlignmentFlag.AlignCenter, self.unit)


class NadirAttitudeWidget(QWidget):
    """Orbital heading compass + pitch/roll camera boresight reticle."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.heading_deg = 0.0
        self.pitch_deg = 0.0
        self.roll_deg = 0.0
        self.yaw_deg = 0.0
        self.solar_elev_deg = 0.0
        self.setMinimumSize(130, 122)

    def update_attitude(
        self, heading: float, pitch: float, roll: float, yaw: float, solar_elev: float
    ) -> None:
        self.heading_deg = heading
        self.pitch_deg = pitch
        self.roll_deg = roll
        self.yaw_deg = yaw
        self.solar_elev_deg = solar_elev
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        p.setBrush(QColor("#0d1624"))
        p.setPen(QPen(QColor("#1e2f48"), 1.0))
        p.drawRoundedRect(QRectF(2, 2, w - 4, h - 4), 8, 8)

        cx, cy = w / 2.0, h * 0.54
        r = max(26.0, min(w, h) * 0.36)

        p.setBrush(QColor("#08101c"))
        p.setPen(QPen(QColor("#2c4668"), 1.4))
        p.drawEllipse(QPointF(cx, cy), r, r)

        f_small = QFont()
        f_small.setPointSize(7)
        f_small.setBold(True)
        p.setFont(f_small)
        for lbl, deg in [("N", 90), ("E", 0), ("S", -90), ("W", 180)]:
            rad = math.radians(deg)
            p.setPen(QColor("#64748b") if lbl != "N" else QColor("#38bdf8"))
            p.drawText(
                QRectF(cx + (r - 10) * math.cos(rad) - 7, cy - (r - 10) * math.sin(rad) - 6, 14, 12),
                Qt.AlignmentFlag.AlignCenter,
                lbl,
            )

        h_rad = math.radians(90.0 - self.heading_deg)
        p.setPen(QPen(QColor("#22c55e"), 2.0))
        p.drawLine(
            QPointF(cx, cy),
            QPointF(cx + (r * 0.72) * math.cos(h_rad), cy - (r * 0.72) * math.sin(h_rad)),
        )

        ox = max(-r * 0.48, min(r * 0.48, (self.roll_deg / 35.0) * r * 0.48))
        oy = max(-r * 0.48, min(r * 0.48, (-self.pitch_deg / 35.0) * r * 0.48))
        p.setPen(QPen(QColor("#f59e0b"), 1.5))
        p.drawEllipse(QPointF(cx + ox, cy + oy), 6, 6)
        p.drawLine(QPointF(cx + ox - 9, cy + oy), QPointF(cx + ox + 9, cy + oy))
        p.drawLine(QPointF(cx + ox, cy + oy - 9), QPointF(cx + ox, cy + oy + 9))

        p.setPen(QColor("#93b4d8"))
        p.drawText(QRectF(6, 5, w - 12, 15), Qt.AlignmentFlag.AlignCenter, "TRACK / ATTITUDE")

        p.setPen(QColor("#cbd5e1"))
        p.drawText(
            QRectF(4, h - 18, w - 8, 14),
            Qt.AlignmentFlag.AlignCenter,
            f"HDG {self.heading_deg:05.1f}°  YAW {self.yaw_deg:+.0f}°",
        )


class MultiTraceGraphWidget(QWidget):
    """Anti-aliased live telemetry strip chart with dual series support."""

    def __init__(
        self,
        title: str,
        series_meta: list[tuple[str, str, str]],
        min_span: float = 1.0,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.series_meta = series_meta
        self.min_span = min_span
        self._data: dict[str, deque[float]] = {k: deque(maxlen=MAX_HISTORY_POINTS) for k, _, _ in series_meta}
        self.setMinimumSize(210, 140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def push(self, values: dict[str, float]) -> None:
        for k in self._data:
            if k in values:
                self._data[k].append(float(values[k]))
        self.update()

    def clear(self) -> None:
        for dq in self._data.values():
            dq.clear()
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        p.setBrush(QColor("#0a121f"))
        p.setPen(QPen(QColor("#1e2f48"), 1.0))
        p.drawRoundedRect(QRectF(1, 1, w - 2, h - 2), 6, 6)

        hf = QFont()
        hf.setPointSize(8)
        hf.setBold(True)
        p.setFont(hf)
        p.setPen(QColor("#8fc4f7"))
        p.drawText(QRectF(10, 5, w - 20, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.title)

        left, top, right, bottom = 46, 26, 12, 24
        pw = max(20.0, w - left - right)
        ph = max(20.0, h - top - bottom)
        plot_rect = QRectF(left, top, pw, ph)

        p.setPen(QPen(QColor("#18273c"), 1.0, Qt.PenStyle.DashLine))
        for i in range(5):
            gy = top + ph * i / 4.0
            p.drawLine(QPointF(left, gy), QPointF(left + pw, gy))

        lx = 10.0
        lf = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        lf.setPointSize(8)
        p.setFont(lf)
        for key, label, col_hex in self.series_meta:
            col = QColor(col_hex)
            dq = self._data[key]
            val_txt = f"{dq[-1]:.2f}" if dq else "--"
            p.setBrush(col)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(lx + 4, h - 11), 3.2, 3.2)
            p.setPen(QColor("#d0e3f7"))
            txt = f"{label}: {val_txt}"
            p.drawText(QPointF(lx + 11, h - 7), txt)
            lx += max(105.0, len(txt) * 6.8 + 20.0)

        any_points = any(len(dq) >= 2 for dq in self._data.values())
        if not any_points:
            p.setPen(QColor("#526982"))
            p.drawText(plot_rect, Qt.AlignmentFlag.AlignCenter, "Collecting orbital samples…")
            return

        for idx, (key, _label, col_hex) in enumerate(self.series_meta):
            dq = list(self._data[key])
            if len(dq) < 2:
                continue
            ymin, ymax = min(dq), max(dq)
            span = max(ymax - ymin, self.min_span)
            mid = (ymax + ymin) * 0.5
            lo = mid - span * 0.62
            hi = mid + span * 0.62

            if idx == 0:
                p.setPen(QColor("#6b85a3"))
                p.drawText(QRectF(2, top - 6, left - 6, 14), Qt.AlignmentFlag.AlignRight, f"{hi:.1f}")
                p.drawText(QRectF(2, top + ph / 2 - 7, left - 6, 14), Qt.AlignmentFlag.AlignRight, f"{mid:.1f}")
                p.drawText(QRectF(2, top + ph - 8, left - 6, 14), Qt.AlignmentFlag.AlignRight, f"{lo:.1f}")

            pts: list[QPointF] = []
            denom = max(1, len(dq) - 1)
            for i, v in enumerate(dq):
                x = left + pw * (i / denom)
                y = top + ph * (1.0 - (v - lo) / max(1e-6, hi - lo))
                pts.append(QPointF(x, y))

            col = QColor(col_hex)
            if idx == 0:
                fill_path = QPainterPath()
                fill_path.moveTo(pts[0].x(), top + ph)
                for pt in pts:
                    fill_path.lineTo(pt)
                fill_path.lineTo(pts[-1].x(), top + ph)
                fill_path.closeSubpath()
                grad = QLinearGradient(0, top, 0, top + ph)
                c_top = QColor(col)
                c_top.setAlpha(65)
                c_bot = QColor(col)
                c_bot.setAlpha(4)
                grad.setColorAt(0.0, c_top)
                grad.setColorAt(1.0, c_bot)
                p.fillPath(fill_path, QBrush(grad))

            p.setPen(QPen(col, 1.9))
            for i in range(len(pts) - 1):
                p.drawLine(pts[i], pts[i + 1])
            p.setBrush(col)
            p.setPen(QPen(QColor("#0a121f"), 1.0))
            p.drawEllipse(pts[-1], 3.4, 3.4)


class GroundTrackMapWidget(QWidget):
    """Equirectangular orbital ground-track map with real-time day/night terminator."""

    def __init__(self, base_map_img: QImage, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._base_map = base_map_img
        self._state: Optional[OrbitalState] = None
        self._past: list[tuple[float, float]] = []
        self._future: list[tuple[float, float]] = []
        self.setMinimumSize(360, 175)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_base_map(self, img: QImage) -> None:
        self._base_map = img
        self.update()

    def update_track(
        self,
        state: OrbitalState,
        past_pts: list[tuple[float, float]],
        future_pts: list[tuple[float, float]],
    ) -> None:
        self._state = state
        self._past = past_pts
        self._future = future_pts
        self.update()

    @staticmethod
    def _ll_to_xy(lat: float, lon: float, rect: QRectF) -> QPointF:
        x = rect.left() + ((lon + 180.0) / 360.0) * rect.width()
        y = rect.top() + ((90.0 - lat) / 180.0) * rect.height()
        return QPointF(x, y)

    def _draw_track_polyline(self, p: QPainter, pts: list[tuple[float, float]], rect: QRectF) -> None:
        if len(pts) < 2:
            return
        for i in range(len(pts) - 1):
            lat1, lon1 = pts[i]
            lat2, lon2 = pts[i + 1]
            if abs(lon2 - lon1) > 180.0:
                continue
            p.drawLine(self._ll_to_xy(lat1, lon1, rect), self._ll_to_xy(lat2, lon2, rect))

    def _build_terminator_overlay(self, sub_lat: float, sub_lon: float) -> QImage:
        gw, gh = 180, 90
        lats = np.linspace(90.0, -90.0, gh, dtype=np.float32)[:, None]
        lons = np.linspace(-180.0, 180.0, gw, dtype=np.float32)[None, :]
        lat_r = np.radians(lats)
        lon_r = np.radians(lons)
        slat = math.radians(sub_lat)
        slon = math.radians(sub_lon)
        dot = (
            np.cos(lat_r) * np.cos(lon_r) * (math.cos(slat) * math.cos(slon))
            + np.cos(lat_r) * np.sin(lon_r) * (math.cos(slat) * math.sin(slon))
            + np.sin(lat_r) * math.sin(slat)
        )
        night = np.clip((-dot + 0.04) / 0.24, 0.0, 1.0)
        rgba = np.zeros((gh, gw, 4), dtype=np.uint8)
        rgba[..., 0] = 28   # B
        rgba[..., 1] = 14   # G
        rgba[..., 2] = 6    # R
        rgba[..., 3] = (night * 145.0).astype(np.uint8)
        buf = np.ascontiguousarray(rgba)
        return QImage(buf.data, gw, gh, gw * 4, QImage.Format.Format_ARGB32).copy()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(4, 4, self.width() - 8, self.height() - 8)
        p.drawImage(rect, self._base_map)

        p.setPen(QPen(QColor(148, 195, 240, 42), 0.8))
        for lon in range(-150, 180, 30):
            x = rect.left() + ((lon + 180.0) / 360.0) * rect.width()
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        for lat in range(-60, 90, 30):
            y = rect.top() + ((90.0 - lat) / 180.0) * rect.height()
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

        if self._state is not None:
            term_img = self._build_terminator_overlay(
                self._state.subsolar_lat_deg, self._state.subsolar_lon_deg
            )
            p.drawImage(rect, term_img)

            sun_pt = self._ll_to_xy(self._state.subsolar_lat_deg, self._state.subsolar_lon_deg, rect)
            p.setBrush(QColor(250, 204, 21, 220))
            p.setPen(QPen(QColor(254, 240, 138), 1.4))
            p.drawEllipse(sun_pt, 5.5, 5.5)

            p.setPen(QPen(QColor(56, 189, 248, 180), 1.6))
            self._draw_track_polyline(p, self._past, rect)

            p.setPen(QPen(QColor(192, 132, 252, 210), 1.6, Qt.PenStyle.DashLine))
            self._draw_track_polyline(p, self._future, rect)

            sat_pt = self._ll_to_xy(self._state.lat_deg, self._state.lon_deg, rect)
            ang_deg = math.degrees(self._state.footprint_radius_km / EARTH_RADIUS_KM)
            rx = (ang_deg / 360.0) * rect.width() / max(0.25, math.cos(math.radians(self._state.lat_deg)))
            ry = (ang_deg / 180.0) * rect.height()
            p.setBrush(QColor(56, 189, 248, 32))
            p.setPen(QPen(QColor(56, 189, 248, 175), 1.2))
            p.drawEllipse(sat_pt, rx, ry)

            p.setBrush(QColor("#22c55e"))
            p.setPen(QPen(QColor("#ffffff"), 1.5))
            p.drawEllipse(sat_pt, 5.0, 5.0)

            lat_h = "N" if self._state.lat_deg >= 0 else "S"
            lon_h = "E" if self._state.lon_deg >= 0 else "W"
            badge = f"{self._state.sat_name}  •  {abs(self._state.lat_deg):.2f}°{lat_h}, {abs(self._state.lon_deg):.2f}°{lon_h}  •  FP {self._state.footprint_radius_km:.0f} km"
            p.fillRect(QRectF(rect.left() + 6, rect.bottom() - 22, min(rect.width() - 12, 360), 18), QColor(7, 13, 24, 190))
            p.setPen(QColor("#bae6fd"))
            f = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
            f.setPointSize(8)
            p.setFont(f)
            p.drawText(QRectF(rect.left() + 12, rect.bottom() - 22, 348, 18), Qt.AlignmentFlag.AlignVCenter, badge)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#263d5c"), 1.2))
        p.drawRect(rect)


class EarthViewportWidget(QWidget):
    """High-DPI image viewport with shutter flash animation & status corner pills."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QPixmap] = None
        self._source_text = "STANDBY"
        self._frame_info = "Waiting for initial capture…"
        self._flash_alpha = 0
        self._flash_timer = QTimer(self)
        self._flash_timer.timeout.connect(self._step_flash)
        self.setMinimumSize(420, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def display_image(self, img: QImage, source_label: str, frame_info: str, flash: bool = True) -> None:
        self._pixmap = QPixmap.fromImage(img)
        self._source_text = source_label
        self._frame_info = frame_info
        if flash:
            self._flash_alpha = 185
            self._flash_timer.start(25)
        self.update()

    def _step_flash(self) -> None:
        self._flash_alpha = max(0, self._flash_alpha - 28)
        if self._flash_alpha == 0:
            self._flash_timer.stop()
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#040810"))

        if self._pixmap is not None and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                w - 12,
                h - 12,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (w - scaled.width()) // 2
            y = (h - scaled.height()) // 2
            p.drawPixmap(x, y, scaled)
        else:
            p.setPen(QColor("#5b7899"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Initializing Orbital Imaging Frame…")

        f = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        f.setPointSize(8)
        p.setFont(f)
        pill_w = min(w - 20, max(160, len(self._source_text) * 7 + 22))
        p.fillRect(QRectF(10, 10, pill_w, 22), QColor(8, 16, 28, 200))
        p.setPen(QPen(QColor("#38bdf8"), 1.0))
        p.drawRect(QRectF(10, 10, pill_w, 22))
        p.setPen(QColor("#7dd3fc"))
        p.drawText(QRectF(16, 10, pill_w - 12, 22), Qt.AlignmentFlag.AlignVCenter, self._source_text)

        fw = min(w - 20, max(190, len(self._frame_info) * 7 + 22))
        p.fillRect(QRectF(w - fw - 10, h - 32, fw, 22), QColor(8, 16, 28, 200))
        p.setPen(QColor("#cbd5e1"))
        p.drawText(QRectF(w - fw - 4, h - 32, fw - 12, 22), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, self._frame_info)

        if self._flash_alpha > 0:
            p.fillRect(self.rect(), QColor(225, 244, 255, self._flash_alpha))


# ---------------------------------------------------------------------------
# Custom TLE Editor Dialog
# ---------------------------------------------------------------------------
class CustomTLEDialog(QDialog):
    def __init__(self, name: str, line1: str, line2: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Load Custom Satellite TLE")
        self.resize(560, 210)
        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.name_edit = QLineEdit(name)
        self.l1_edit = QLineEdit(line1)
        self.l2_edit = QLineEdit(line2)
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.l1_edit.setFont(mono)
        self.l2_edit.setFont(mono)
        form.addRow("Satellite Name:", self.name_edit)
        form.addRow("TLE Line 1:", self.l1_edit)
        form.addRow("TLE Line 2:", self.l2_edit)
        layout.addLayout(form)

        note = QLabel("Tip: Paste fresh 2-line orbital elements (SGP4 format) from CelesTrak or Space-Track.")
        note.setStyleSheet("color:#8ca8c7; font-size:11px;")
        layout.addWidget(note)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def values(self) -> tuple[str, str, str]:
        return self.name_edit.text().strip(), self.l1_edit.text().strip(), self.l2_edit.text().strip()


# ---------------------------------------------------------------------------
# Main Mission Control Window
# ---------------------------------------------------------------------------
class SatelliteMissionControlWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Orbital Earth Studio — Skyfield + PyQt6 + Gemini Telemetry & Imaging")
        self.resize(1520, 930)
        self.setDockNestingEnabled(True)

        self.engine = SkyfieldEngine()
        self.renderer = EarthRenderer()
        self.threadpool = QThreadPool.globalInstance()
        self.threadpool.setMaxThreadCount(4)

        self.frame_counter = 0
        self.capture_interval_sec = DEFAULT_CAPTURE_INTERVAL_SEC
        self.capture_countdown = self.capture_interval_sec
        self.capture_running = True
        self._capture_busy = False

        self.ai_interval_sec = DEFAULT_AI_INTERVAL_SEC
        self.ai_countdown = self.ai_interval_sec
        self.ai_running = True
        self._ai_busy = False
        self._closing = False

        self.save_dir = Path.cwd() / "orbital_captures"
        self.captures: list[CaptureRecord] = []
        self.latest_capture: Optional[CaptureRecord] = None
        self.ai_history: list[tuple[str, str]] = []
        self._track_tick = 0
        self._cached_past: list[tuple[float, float]] = []
        self._cached_future: list[tuple[float, float]] = []
        self._active_runnables: list[TaskRunnable] = []

        self._build_ui()
        self._build_menus_and_toolbar()
        self._setup_timers()

        self._on_telemetry_tick(force_track=True)
        QTimer.singleShot(150, lambda: self.trigger_capture(trigger_ai_if_first=True))

    # -----------------------------------------------------------------------
    # UI Construction
    # -----------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        c_layout = QVBoxLayout(central)
        c_layout.setContentsMargins(6, 6, 6, 6)
        c_layout.setSpacing(6)

        self.viewport = EarthViewportWidget()
        c_layout.addWidget(self.viewport, 1)

        strip = QFrame()
        strip.setStyleSheet("QFrame { background:#0d1624; border:1px solid #1e2f48; border-radius:6px; }")
        s_lay = QHBoxLayout(strip)
        s_lay.setContentsMargins(10, 6, 10, 6)
        s_lay.setSpacing(10)

        self.chk_clouds = QCheckBox("Clouds / Weather")
        self.chk_clouds.setChecked(True)
        self.chk_ozone = QCheckBox("Ozone Layer (O₃)")
        self.chk_gravity = QCheckBox("Gravity Field")
        self.chk_lights = QCheckBox("Night Lights")
        self.chk_lights.setChecked(True)
        self.chk_hud = QCheckBox("HUD Overlay")
        self.chk_hud.setChecked(True)
        for chk in (self.chk_clouds, self.chk_ozone, self.chk_gravity, self.chk_lights, self.chk_hud):
            s_lay.addWidget(chk)

        s_lay.addStretch()

        self.lbl_capture_cd = QLabel("Next Img: 10:00")
        self.lbl_capture_cd.setStyleSheet("color:#38bdf8; font-weight:700; font-family:monospace;")
        self.cap_progress = QProgressBar()
        self.cap_progress.setRange(0, self.capture_interval_sec)
        self.cap_progress.setValue(0)
        self.cap_progress.setFixedWidth(120)
        s_lay.addWidget(self.lbl_capture_cd)
        s_lay.addWidget(self.cap_progress)

        c_layout.addWidget(strip)
        self.setCentralWidget(central)

        self.dock_dials = self._build_dials_dock()
        self.dock_ai = self._build_ai_dock()
        self.dock_controls = self._build_controls_dock()
        self.dock_graphs = self._build_graphs_dock()
        self.dock_archive = self._build_archive_dock()

        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_dials)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_ai)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_controls)
        self.tabifyDockWidget(self.dock_ai, self.dock_controls)
        self.dock_ai.raise_()

        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_graphs)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_archive)
        self.tabifyDockWidget(self.dock_graphs, self.dock_archive)
        self.dock_graphs.raise_()

        self.resizeDocks([self.dock_dials], [305], Qt.Orientation.Horizontal)
        self.resizeDocks([self.dock_ai], [415], Qt.Orientation.Horizontal)
        self.resizeDocks([self.dock_graphs], [245], Qt.Orientation.Vertical)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready • Initializing Skyfield ephemeris propagator…")

    def _build_dials_dock(self) -> QDockWidget:
        dock = QDockWidget("Telemetry Dials & Orbital State", self)
        dock.setObjectName("DockDials")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.dial_alt = TelemetryDial("Altitude", "km", 300, 900, "#38bdf8", "{:.1f}")
        self.dial_vel = TelemetryDial("Velocity", "km/s", 6.5, 8.2, "#22c55e", "{:.3f}")
        self.dial_grav = TelemetryDial("Gravity g(r)", "m/s²", 7.2, 9.85, "#f59e0b", "{:.3f}")
        self.dial_ozone = TelemetryDial("Ozone Est.", "DU", 120, 460, "#c084fc", "{:.0f}")
        self.dial_solar = TelemetryDial("Solar Elev", "deg", -90, 90, "#facc15", "{:+.1f}")
        self.attitude_widget = NadirAttitudeWidget()

        grid.addWidget(self.dial_alt, 0, 0)
        grid.addWidget(self.dial_vel, 0, 1)
        grid.addWidget(self.dial_grav, 1, 0)
        grid.addWidget(self.dial_ozone, 1, 1)
        grid.addWidget(self.dial_solar, 2, 0)
        grid.addWidget(self.attitude_widget, 2, 1)
        lay.addLayout(grid)

        self.telemetry_table = QTableWidget(10, 2)
        self.telemetry_table.setHorizontalHeaderLabels(["Parameter", "Live Value"])
        self.telemetry_table.verticalHeader().setVisible(False)
        self.telemetry_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.telemetry_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.telemetry_table.setMinimumHeight(235)
        rows = [
            "Latitude / Longitude",
            "Orbital Period",
            "Footprint Radius",
            "Surface Gravity g₀",
            "Orbital % of g₀",
            "Gravity Anomaly (mod.)",
            "UV Index Proxy",
            "Solar Flux Proxy",
            "Illumination",
            "TLE Epoch (UTC)",
        ]
        for idx, name in enumerate(rows):
            self.telemetry_table.setItem(idx, 0, QTableWidgetItem(name))
            val_item = QTableWidgetItem("--")
            val_item.setForeground(QColor("#bae6fd"))
            self.telemetry_table.setItem(idx, 1, val_item)
        lay.addWidget(self.telemetry_table)
        lay.addStretch()

        scroll.setWidget(panel)
        dock.setWidget(scroll)
        return dock

    def _build_ai_dock(self) -> QDockWidget:
        dock = QDockWidget("Gemini AI Earth Analyst (~300 Words)", self)
        dock.setObjectName("DockAI")
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(7)

        key_group = QGroupBox("Gemini API Key & Endpoint")
        kg_lay = QVBoxLayout(key_group)
        kg_lay.setSpacing(5)

        key_row = QHBoxLayout()
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setPlaceholderText("Enter Gemini API key here…")
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.btn_show_key = QPushButton("Show")
        self.btn_show_key.setCheckable(True)
        self.btn_show_key.setFixedWidth(54)
        self.btn_show_key.toggled.connect(
            lambda checked: (
                self.api_key_edit.setEchoMode(
                    QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
                ),
                self.btn_show_key.setText("Hide" if checked else "Show"),
            )
        )
        key_row.addWidget(self.api_key_edit, 1)
        key_row.addWidget(self.btn_show_key)
        kg_lay.addLayout(key_row)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems(DEFAULT_GEMINI_MODELS)
        model_row.addWidget(self.model_combo, 1)

        self.btn_list_models = QPushButton("Models")
        self.btn_list_models.setToolTip("Fetch live Gemini models enabled for your API key")
        self.btn_list_models.setFixedWidth(64)
        self.btn_list_models.clicked.connect(self._refresh_gemini_models)
        model_row.addWidget(self.btn_list_models)
        kg_lay.addLayout(model_row)

        api_row = QHBoxLayout()
        api_row.addWidget(QLabel("API:"))
        self.api_mode_combo = QComboBox()
        self.api_mode_combo.addItem("Auto (Interactions → GenerateContent)", "auto")
        self.api_mode_combo.addItem("Interactions API only", "interactions")
        self.api_mode_combo.addItem("GenerateContent API only", "generate_content")
        api_row.addWidget(self.api_mode_combo, 1)

        sdk_badge = QLabel("SDK Ready" if HAS_GENAI else "Install google-genai")
        sdk_badge.setStyleSheet(
            f"color:{'#22c55e' if HAS_GENAI else '#f59e0b'}; font-weight:700; font-size:10px;"
        )
        api_row.addWidget(sdk_badge)
        kg_lay.addLayout(api_row)
        lay.addWidget(key_group)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("Interval (s):"))
        self.ai_interval_spin = QSpinBox()
        self.ai_interval_spin.setRange(30, 3600)
        self.ai_interval_spin.setSingleStep(30)
        self.ai_interval_spin.setValue(DEFAULT_AI_INTERVAL_SEC)
        self.ai_interval_spin.valueChanged.connect(self._on_ai_interval_changed)
        ctrl_row.addWidget(self.ai_interval_spin)

        self.btn_ai_toggle = QPushButton("Pause AI")
        self.btn_ai_toggle.clicked.connect(self._toggle_ai_loop)
        self.btn_analyze_now = QPushButton("Analyze Now")
        self.btn_analyze_now.setObjectName("aiBtn")
        self.btn_analyze_now.clicked.connect(self.trigger_ai_analysis)
        ctrl_row.addWidget(self.btn_ai_toggle)
        ctrl_row.addWidget(self.btn_analyze_now)
        lay.addLayout(ctrl_row)

        cd_row = QHBoxLayout()
        self.lbl_ai_cd = QLabel("Next AI: 05:00")
        self.lbl_ai_cd.setStyleSheet("color:#c084fc; font-weight:700; font-family:monospace;")
        self.ai_progress = QProgressBar()
        self.ai_progress.setObjectName("aiBar")
        self.ai_progress.setRange(0, self.ai_interval_sec)
        self.ai_progress.setValue(0)
        self.lbl_word_count = QLabel("0 words (target ~300)")
        self.lbl_word_count.setStyleSheet("color:#94a3b8; font-size:10px;")
        cd_row.addWidget(self.lbl_ai_cd)
        cd_row.addWidget(self.ai_progress, 1)
        cd_row.addWidget(self.lbl_word_count)
        lay.addLayout(cd_row)

        self.ai_output = QTextBrowser()
        self.ai_output.setOpenExternalLinks(True)
        self.ai_output.setPlaceholderText(
            "Enter your Gemini API key above and click 'Analyze Now' (or wait for the 5-minute auto-cycle) "
            "to receive a ~300-word scientific briefing analyzing Earth's weather systems, gravitational field, "
            "and ozone layer from the live orbital snapshot."
        )
        self.ai_output.setStyleSheet("QTextBrowser { font-size:12px; line-height:1.45; padding:8px; }")
        lay.addWidget(self.ai_output, 1)

        hist_row = QHBoxLayout()
        hist_row.addWidget(QLabel("History:"))
        self.ai_history_combo = QComboBox()
        self.ai_history_combo.currentIndexChanged.connect(self._on_ai_history_selected)
        hist_row.addWidget(self.ai_history_combo, 1)
        lay.addLayout(hist_row)

        dock.setWidget(panel)
        return dock

    def _build_controls_dock(self) -> QDockWidget:
        dock = QDockWidget("Camera Optics, Sequencer & Feed", self)
        dock.setObjectName("DockControls")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        seq_group = QGroupBox("Imaging Sequencer")
        sf = QFormLayout(seq_group)
        self.cap_interval_spin = QSpinBox()
        self.cap_interval_spin.setRange(10, 7200)
        self.cap_interval_spin.setSingleStep(30)
        self.cap_interval_spin.setValue(DEFAULT_CAPTURE_INTERVAL_SEC)
        self.cap_interval_spin.valueChanged.connect(self._on_capture_interval_changed)
        sf.addRow("Capture Interval (s):", self.cap_interval_spin)

        self.res_combo = QComboBox()
        self.res_combo.addItems(["512 px", "680 px", "840 px", "1024 px"])
        self.res_combo.setCurrentIndex(1)
        sf.addRow("Frame Resolution:", self.res_combo)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Full-Disk Orbital Globe", "LEO Horizon Perspective"])
        sf.addRow("Camera Projection:", self.mode_combo)

        self.chk_autosave = QCheckBox("Auto-save appending pictures & logs")
        self.chk_autosave.setChecked(True)
        sf.addRow(self.chk_autosave)

        dir_row = QHBoxLayout()
        self.save_dir_edit = QLineEdit(str(self.save_dir))
        self.save_dir_edit.setReadOnly(True)
        btn_dir = QPushButton("Folder…")
        btn_dir.clicked.connect(self._choose_save_dir)
        dir_row.addWidget(self.save_dir_edit, 1)
        dir_row.addWidget(btn_dir)
        sf.addRow("Output Folder:", dir_row)
        lay.addWidget(seq_group)

        cam_group = QGroupBox("Nadir Pointing & Exposure")
        cf = QFormLayout(cam_group)

        self.sld_fov = self._make_slider(24, 88, 52)
        self.sld_pitch = self._make_slider(-35, 35, 0)
        self.sld_roll = self._make_slider(-35, 35, 0)
        self.sld_yaw = self._make_slider(-180, 180, 0)
        self.sld_exp = self._make_slider(70, 150, 108)

        cf.addRow("Camera FOV (°):", self.sld_fov)
        cf.addRow("Pitch Slew (°):", self.sld_pitch)
        cf.addRow("Roll Slew (°):", self.sld_roll)
        cf.addRow("Yaw Rotation (°):", self.sld_yaw)
        cf.addRow("Exposure (%):", self.sld_exp)

        btn_reset_nadir = QPushButton("Reset Nadir Lock")
        btn_reset_nadir.clicked.connect(self._reset_nadir)
        cf.addRow(btn_reset_nadir)
        lay.addWidget(cam_group)

        src_group = QGroupBox("Image Source")
        srcl = QFormLayout(src_group)
        self.source_combo = QComboBox()
        self.source_combo.addItems(["Skyfield Orbital Renderer (Local)", "Optional Live HTTP Image URL"])
        srcl.addRow("Mode:", self.source_combo)
        self.live_url_edit = QLineEdit()
        self.live_url_edit.setPlaceholderText("https://... (direct PNG/JPEG image URL)")
        srcl.addRow("Feed URL:", self.live_url_edit)
        btn_tex = QPushButton("Load Custom Earth Texture…")
        btn_tex.clicked.connect(self._load_earth_texture)
        srcl.addRow(btn_tex)
        lay.addWidget(src_group)

        lay.addStretch()
        scroll.setWidget(panel)
        dock.setWidget(scroll)
        return dock

    def _build_graphs_dock(self) -> QDockWidget:
        dock = QDockWidget("Orbital Ground Track & Live Telemetry Graphs", self)
        dock.setObjectName("DockGraphs")

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.ground_map = GroundTrackMapWidget(self.renderer.get_map_qimage())
        splitter.addWidget(self.ground_map)

        graphs_holder = QWidget()
        gl = QHBoxLayout(graphs_holder)
        gl.setContentsMargins(2, 2, 2, 2)
        gl.setSpacing(6)

        self.graph_orbit = MultiTraceGraphWidget(
            "ALTITUDE (km) & SPEED (km/s)",
            [("alt", "ALT", "#38bdf8"), ("spd", "SPD", "#22c55e")],
            min_span=0.5,
        )
        self.graph_grav_oz = MultiTraceGraphWidget(
            "GRAVITY g (m/s²) & OZONE (DU)",
            [("g", "g(r)", "#f59e0b"), ("oz", "O₃", "#c084fc")],
            min_span=0.05,
        )
        self.graph_solar = MultiTraceGraphWidget(
            "SOLAR ELEV (°) & ANOMALY (mGal)",
            [("sun", "SUN°", "#facc15"), ("anom", "Δg", "#fb7185")],
            min_span=2.0,
        )
        gl.addWidget(self.graph_orbit)
        gl.addWidget(self.graph_grav_oz)
        gl.addWidget(self.graph_solar)

        splitter.addWidget(graphs_holder)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)

        dock.setWidget(splitter)
        return dock

    def _build_archive_dock(self) -> QDockWidget:
        dock = QDockWidget("Snapshot Archive (Appending Filmstrip)", self)
        dock.setObjectName("DockArchive")
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(6, 6, 6, 6)

        top_row = QHBoxLayout()
        self.lbl_archive_count = QLabel("0 captured frames")
        self.lbl_archive_count.setStyleSheet("color:#93c5fd; font-weight:600;")
        btn_save_sel = QPushButton("Save Selected…")
        btn_save_sel.clicked.connect(self._save_selected_capture)
        btn_export_csv = QPushButton("Export CSV Log…")
        btn_export_csv.clicked.connect(self._export_csv_log)
        btn_clear = QPushButton("Clear Filmstrip")
        btn_clear.setObjectName("dangerBtn")
        btn_clear.clicked.connect(self._clear_archive)

        top_row.addWidget(self.lbl_archive_count)
        top_row.addStretch()
        top_row.addWidget(btn_save_sel)
        top_row.addWidget(btn_export_csv)
        top_row.addWidget(btn_clear)
        lay.addLayout(top_row)

        self.filmstrip = QListWidget()
        self.filmstrip.setViewMode(QListWidget.ViewMode.IconMode)
        self.filmstrip.setFlow(QListWidget.Flow.LeftToRight)
        self.filmstrip.setWrapping(False)
        self.filmstrip.setIconSize(QSize(136, 136))
        self.filmstrip.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.filmstrip.setMinimumHeight(176)
        self.filmstrip.itemClicked.connect(self._on_filmstrip_clicked)
        lay.addWidget(self.filmstrip, 1)

        dock.setWidget(panel)
        return dock

    def _build_menus_and_toolbar(self) -> None:
        tb = QToolBar("Mission Command Bar")
        tb.setMovable(False)
        self.addToolBar(tb)

        tb.addWidget(QLabel("  Satellite: "))
        self.sat_combo = QComboBox()
        self.sat_combo.addItems(self.engine.satellite_names())
        self.sat_combo.currentTextChanged.connect(self._on_satellite_changed)
        self.sat_combo.setMinimumWidth(165)
        tb.addWidget(self.sat_combo)

        btn_refresh_tle = QPushButton("Refresh Live TLE")
        btn_refresh_tle.clicked.connect(self._refresh_live_tle)
        tb.addWidget(btn_refresh_tle)

        btn_custom_tle = QPushButton("Custom TLE…")
        btn_custom_tle.clicked.connect(self._open_custom_tle_dialog)
        tb.addWidget(btn_custom_tle)

        tb.addSeparator()

        self.btn_seq_toggle = QPushButton("Pause Loop")
        self.btn_seq_toggle.clicked.connect(self._toggle_capture_loop)
        tb.addWidget(self.btn_seq_toggle)

        btn_cap_now = QPushButton("Capture Now")
        btn_cap_now.setObjectName("primaryBtn")
        btn_cap_now.clicked.connect(lambda: self.trigger_capture(trigger_ai_if_first=False))
        tb.addWidget(btn_cap_now)

        btn_ai_tb = QPushButton("Analyze with Gemini")
        btn_ai_tb.setObjectName("aiBtn")
        btn_ai_tb.clicked.connect(self.trigger_ai_analysis)
        tb.addWidget(btn_ai_tb)

        btn_save = QPushButton("Save Snapshot…")
        btn_save.clicked.connect(self._save_current_snapshot)
        tb.addWidget(btn_save)

        tb.addSeparator()
        for label, dock in [
            ("Dials", self.dock_dials),
            ("Graphs", self.dock_graphs),
            ("Gemini AI", self.dock_ai),
            ("Optics", self.dock_controls),
            ("Archive", self.dock_archive),
        ]:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(True)
            btn.toggled.connect(dock.setVisible)
            dock.visibilityChanged.connect(btn.setChecked)
            tb.addWidget(btn)

        mb = self.menuBar()
        file_menu = mb.addMenu("&File")
        act_save = QAction("Save Current Snapshot…", self)
        act_save.triggered.connect(self._save_current_snapshot)
        act_dir = QAction("Choose Auto-Save Folder…", self)
        act_dir.triggered.connect(self._choose_save_dir)
        act_tex = QAction("Load Custom Earth Texture…", self)
        act_tex.triggered.connect(self._load_earth_texture)
        act_csv = QAction("Export Telemetry CSV…", self)
        act_csv.triggered.connect(self._export_csv_log)
        act_exit = QAction("Exit", self)
        act_exit.triggered.connect(self.close)
        for a in (act_save, act_dir, act_tex, act_csv):
            file_menu.addAction(a)
        file_menu.addSeparator()
        file_menu.addAction(act_exit)

        mission_menu = mb.addMenu("&Mission")
        act_cap = QAction("Capture Earth Image Now", self)
        act_cap.triggered.connect(lambda: self.trigger_capture(trigger_ai_if_first=False))
        act_ai = QAction("Run Gemini AI Analysis Now", self)
        act_ai.triggered.connect(self.trigger_ai_analysis)
        act_models = QAction("Refresh Available Gemini Models", self)
        act_models.triggered.connect(self._refresh_gemini_models)
        act_tle = QAction("Refresh Selected TLE from CelesTrak", self)
        act_tle.triggered.connect(self._refresh_live_tle)
        act_custom = QAction("Enter Custom TLE…", self)
        act_custom.triggered.connect(self._open_custom_tle_dialog)
        for a in (act_cap, act_ai, act_models, act_tle, act_custom):
            mission_menu.addAction(a)

        panels_menu = mb.addMenu("&Panels")
        for dock in (self.dock_dials, self.dock_graphs, self.dock_ai, self.dock_controls, self.dock_archive):
            panels_menu.addAction(dock.toggleViewAction())

        help_menu = mb.addMenu("&Help")
        act_about = QAction("About & Physics Notes", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    def _setup_timers(self) -> None:
        self.telemetry_timer = QTimer(self)
        self.telemetry_timer.timeout.connect(self._on_telemetry_tick)
        self.telemetry_timer.start(1000)

    @staticmethod
    def _make_slider(lo: int, hi: int, val: int) -> QSlider:
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    # -----------------------------------------------------------------------
    # Live 1 Hz Telemetry & Sequencer Countdown Tick
    # -----------------------------------------------------------------------
    def _on_telemetry_tick(self, force_track: bool = False) -> None:
        if self._closing:
            return
        try:
            state = self.engine.propagate_now()
        except Exception as exc:
            self.status_bar.showMessage(f"Skyfield propagation error: {exc}")
            return

        max_alt = 1200.0 if state.alt_km < 1100.0 else max(2000.0, state.alt_km * 1.15)
        if abs(self.dial_alt.max_val - max_alt) > 50.0:
            self.dial_alt.set_range(200.0, max_alt)

        self.dial_alt.set_value(state.alt_km)
        self.dial_vel.set_value(state.speed_kms)
        self.dial_grav.set_value(state.orbital_g_ms2)
        self.dial_ozone.set_value(state.ozone_du)
        self.dial_solar.set_value(state.solar_elev_deg)
        self.attitude_widget.update_attitude(
            state.heading_deg,
            float(self.sld_pitch.value()),
            float(self.sld_roll.value()),
            float(self.sld_yaw.value()),
            state.solar_elev_deg,
        )

        lat_h = "N" if state.lat_deg >= 0 else "S"
        lon_h = "E" if state.lon_deg >= 0 else "W"
        vals = [
            f"{abs(state.lat_deg):.3f}°{lat_h}, {abs(state.lon_deg):.3f}°{lon_h}",
            f"{state.period_min:.2f} min",
            f"{state.footprint_radius_km:.0f} km",
            f"{state.surface_g_ms2:.4f} m/s²",
            f"{state.freefall_pct_of_surface:.2f}%",
            f"{state.gravity_anomaly_mgal:+.1f} mGal",
            f"{state.uv_index_est:.1f}",
            f"{state.solar_flux_wm2:.0f} W/m²",
            "SUNLIT" if state.sunlit else "ECLIPSE",
            state.tle_epoch_iso[:19] + "Z",
        ]
        for idx, txt in enumerate(vals):
            self.telemetry_table.item(idx, 1).setText(txt)

        self.graph_orbit.push({"alt": state.alt_km, "spd": state.speed_kms})
        self.graph_grav_oz.push({"g": state.orbital_g_ms2, "oz": state.ozone_du})
        self.graph_solar.push({"sun": state.solar_elev_deg, "anom": state.gravity_anomaly_mgal})

        if force_track or self._track_tick % 15 == 0:
            self._cached_past, self._cached_future = self.engine.ground_track(state.utc_dt)
        self._track_tick += 1
        self.ground_map.update_track(state, self._cached_past, self._cached_future)

        if self.capture_running:
            self.capture_countdown -= 1
            if self.capture_countdown <= 0:
                self.capture_countdown = self.capture_interval_sec
                self.trigger_capture(trigger_ai_if_first=False)
        m, s = divmod(max(0, self.capture_countdown), 60)
        self.lbl_capture_cd.setText(f"Next Img: {m:02d}:{s:02d}" + ("" if self.capture_running else " [PAUSED]"))
        self.cap_progress.setValue(max(0, self.capture_interval_sec - self.capture_countdown))

        if self.ai_running:
            self.ai_countdown -= 1
            if self.ai_countdown <= 0:
                self.ai_countdown = self.ai_interval_sec
                if self.api_key_edit.text().strip():
                    self.trigger_ai_analysis()
        am, asec = divmod(max(0, self.ai_countdown), 60)
        self.lbl_ai_cd.setText(f"Next AI: {am:02d}:{asec:02d}" + ("" if self.ai_running else " [PAUSED]"))
        self.ai_progress.setValue(max(0, self.ai_interval_sec - self.ai_countdown))

    # -----------------------------------------------------------------------
    # Background Earth Capture & Rendering
    # -----------------------------------------------------------------------
    def _collect_render_settings(self) -> RenderSettings:
        res_str = self.res_combo.currentText().split()[0]
        return RenderSettings(
            resolution=int(res_str),
            mode="perspective" if self.mode_combo.currentIndex() == 1 else "globe",
            fov_deg=float(self.sld_fov.value()),
            pitch_deg=float(self.sld_pitch.value()),
            roll_deg=float(self.sld_roll.value()),
            yaw_deg=float(self.sld_yaw.value()),
            exposure=float(self.sld_exp.value()) / 100.0,
            show_clouds=self.chk_clouds.isChecked(),
            show_city_lights=self.chk_lights.isChecked(),
            show_ozone=self.chk_ozone.isChecked(),
            show_gravity=self.chk_gravity.isChecked(),
            show_hud=self.chk_hud.isChecked(),
            image_source="url" if self.source_combo.currentIndex() == 1 else "renderer",
            live_url=self.live_url_edit.text().strip(),
        )

    def _run_bg(self, fn: Callable[[], Any], on_done: Callable[[Any], None], on_err: Callable[[str], None]) -> None:
        task = TaskRunnable(fn)
        self._active_runnables.append(task)

        def cleanup_done(res: Any) -> None:
            if task in self._active_runnables:
                self._active_runnables.remove(task)
            if not self._closing:
                on_done(res)

        def cleanup_err(err: str) -> None:
            if task in self._active_runnables:
                self._active_runnables.remove(task)
            if not self._closing:
                on_err(err)

        task.signals.finished.connect(cleanup_done)
        task.signals.error.connect(cleanup_err)
        self.threadpool.start(task)

    def trigger_capture(self, trigger_ai_if_first: bool = False) -> None:
        if self._capture_busy or self._closing:
            return
        self._capture_busy = True
        self.frame_counter += 1
        fid = self.frame_counter
        cfg = self._collect_render_settings()
        self.capture_countdown = self.capture_interval_sec
        self.status_bar.showMessage(f"Capturing frame #{fid:04d}…")

        def job() -> CaptureRecord:
            state = self.engine.propagate_now()
            source_label = "SKYFIELD ORBITAL RENDER"
            img: Optional[QImage] = None

            if cfg.image_source == "url" and cfg.live_url:
                try:
                    req = urllib.request.Request(cfg.live_url, headers={"User-Agent": "OrbitalEarthStudio/1.0"})
                    with urllib.request.urlopen(req, timeout=12) as resp:
                        raw = resp.read()
                    fetched = QImage()
                    if fetched.loadFromData(raw) and not fetched.isNull():
                        img = fetched.convertToFormat(QImage.Format.Format_RGB888)
                        source_label = "LIVE HTTP SATELLITE FEED"
                    else:
                        source_label = "FALLBACK RENDER (BAD FEED IMG)"
                except Exception:
                    source_label = "FALLBACK RENDER (FEED UNREACHABLE)"

            if img is None:
                img = self.renderer.render(state, cfg, fid)

            png_bytes = qimage_to_png_bytes(img)
            return CaptureRecord(
                frame_id=fid,
                state=state,
                image=img,
                png_bytes=png_bytes,
                source_label=source_label,
            )

        def done(rec: CaptureRecord) -> None:
            self._capture_busy = False
            self.latest_capture = rec
            self.captures.append(rec)

            info = f"#{rec.frame_id:04d}  •  {rec.image.width()}×{rec.image.height()}  •  {rec.state.utc_dt.strftime('%H:%M:%S UTC')}"
            self.viewport.display_image(rec.image, rec.source_label, info, flash=True)
            self._append_filmstrip(rec)
            self.status_bar.showMessage(
                f"Frame #{rec.frame_id:04d} rendered ({rec.state.sat_name} @ "
                f"{rec.state.lat_deg:+.2f}°, {rec.state.lon_deg:+.2f}°, {rec.state.alt_km:.1f} km)"
            )

            if self.chk_autosave.isChecked():
                self._autosave_capture(rec)

            if trigger_ai_if_first and self.api_key_edit.text().strip():
                self.trigger_ai_analysis()

        def err(msg: str) -> None:
            self._capture_busy = False
            self.status_bar.showMessage(f"Capture failed: {msg}")

        self._run_bg(job, done, err)

    def _append_filmstrip(self, rec: CaptureRecord) -> None:
        thumb = rec.image.scaled(
            136, 136, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        item = QListWidgetItem(QIcon(QPixmap.fromImage(thumb)), f"#{rec.frame_id:04d} {rec.state.utc_dt.strftime('%H:%M UTC')}")
        item.setData(Qt.ItemDataRole.UserRole, rec.frame_id)
        item.setToolTip(
            f"{rec.state.sat_name}\n"
            f"UTC: {rec.state.utc_dt.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Nadir: {rec.state.lat_deg:.2f}°, {rec.state.lon_deg:.2f}° | Alt: {rec.state.alt_km:.1f} km"
        )
        self.filmstrip.addItem(item)
        self.filmstrip.scrollToBottom()

        if self.filmstrip.count() > MAX_FILMSTRIP_ITEMS:
            self.filmstrip.takeItem(0)
        self.lbl_archive_count.setText(f"{len(self.captures)} captured frame(s)")

    # -----------------------------------------------------------------------
    # Background Gemini Model Discovery & AI Analysis (~300 words, every 5 min)
    # -----------------------------------------------------------------------
    def _refresh_gemini_models(self) -> None:
        api_key = self.api_key_edit.text().strip()
        if not api_key:
            QMessageBox.information(self, "Gemini Models", "Enter your Gemini API key first.")
            return
        if not HAS_GENAI:
            QMessageBox.warning(self, "Missing SDK", "Install or upgrade the SDK with:\n  pip install -U google-genai")
            return

        self.btn_list_models.setEnabled(False)
        self.btn_list_models.setText("…")
        self.status_bar.showMessage("Querying Gemini API for available models…")

        def job() -> list[str]:
            return fetch_available_gemini_models(api_key)

        def done(models: list[str]) -> None:
            self.btn_list_models.setEnabled(True)
            self.btn_list_models.setText("Models")
            if not models:
                self.status_bar.showMessage("No Gemini models returned for this API key.")
                return
            current = normalize_model_id(self.model_combo.currentText())
            self.model_combo.blockSignals(True)
            self.model_combo.clear()
            self.model_combo.addItems(models)
            if current in models:
                self.model_combo.setCurrentText(current)
            else:
                self.model_combo.setCurrentIndex(0)
            self.model_combo.blockSignals(False)
            self.status_bar.showMessage(f"Loaded {len(models)} live Gemini model(s) from API.")

        def err(msg: str) -> None:
            self.btn_list_models.setEnabled(True)
            self.btn_list_models.setText("Models")
            QMessageBox.warning(self, "Failed to List Models", msg)
            self.status_bar.showMessage(f"Model list error: {msg}")

        self._run_bg(job, done, err)

    def trigger_ai_analysis(self) -> None:
        if self._ai_busy or self._closing:
            return
        if self.latest_capture is None:
            self.status_bar.showMessage("Waiting for an Earth frame before running AI analysis…")
            return

        api_key = self.api_key_edit.text().strip()
        rec = self.latest_capture
        model_id = normalize_model_id(self.model_combo.currentText())
        api_mode = str(self.api_mode_combo.currentData() or "auto")
        self.ai_countdown = self.ai_interval_sec

        if not api_key:
            self._render_no_key_telemetry_brief(rec)
            return
        if not HAS_GENAI:
            self.ai_output.setMarkdown(
                "### `google-genai` SDK Not Installed\n\n"
                "Install or upgrade the official SDK and restart:\n```bash\npip install -U google-genai\n```"
            )
            return

        self._ai_busy = True
        self.btn_analyze_now.setEnabled(False)
        self.btn_analyze_now.setText("Analyzing…")
        self.status_bar.showMessage(f"Sending frame #{rec.frame_id:04d} to Gemini ({model_id}, {api_mode})…")

        s = rec.state
        prompt = (
            f"Analyze this satellite-frame observation of Earth captured for telemetry desk review.\n\n"
            f"Frame metadata:\n"
            f"- Satellite: {s.sat_name} | Frame #{rec.frame_id:04d} | Source: {rec.source_label}\n"
            f"- Timestamp: {s.utc_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"- Sub-satellite nadir: {s.lat_deg:.2f}° lat, {s.lon_deg:.2f}° lon | Altitude: {s.alt_km:.1f} km\n"
            f"- Ground speed: {s.speed_kms:.3f} km/s | Period: {s.period_min:.1f} min | Solar elevation: {s.solar_elev_deg:+.1f}°\n"
            f"- Computed orbital gravity g(r,φ): {s.orbital_g_ms2:.3f} m/s² ({s.freefall_pct_of_surface:.1f}% of surface g₀={s.surface_g_ms2:.3f} m/s²)\n"
            f"- Modeled broad-scale gravity anomaly proxy: {s.gravity_anomaly_mgal:+.1f} mGal\n"
            f"- Modeled climatological ozone column: {s.ozone_du:.0f} DU | UV index proxy: {s.uv_index_est:.1f}\n\n"
            f"Write an authoritative, concise ~300-word scientific report (280–320 words) organized under three short Markdown headings:\n"
            f"### 1. Weather & Cloud Systems\n"
            f"### 2. Gravitational Field & Orbital Dynamics\n"
            f"### 3. Ozone Layer & Atmospheric Chemistry\n\n"
            f"Explicitly note where statements reflect rendered/modeled overlays versus real satellite meteorology or gravimetry."
        )
        system_instruction = (
            "You are an orbital Earth-observation scientist. Deliver crisp, technically accurate "
            "telemetry briefings totaling ~300 words across the three requested headings. "
            "Do not claim live spacecraft imagery when reviewing synthetic renders."
        )

        png_bytes = rec.png_bytes

        def job() -> tuple[str, float, str, str]:
            t0 = time.perf_counter()
            text, endpoint = run_gemini_vision_request(
                api_key=api_key,
                model_id=model_id,
                api_mode=api_mode,
                png_bytes=png_bytes,
                prompt=prompt,
                system_instruction=system_instruction,
            )
            elapsed = time.perf_counter() - t0
            return text, elapsed, model_id, endpoint

        def done(result: tuple[str, float, str, str]) -> None:
            self._ai_busy = False
            self.btn_analyze_now.setEnabled(True)
            self.btn_analyze_now.setText("Analyze Now")
            text, elapsed, used_model, endpoint = result
            words = len(text.split())
            stamp = f"{rec.state.utc_dt.strftime('%H:%M:%S UTC')} • #{rec.frame_id:04d} • {used_model} ({endpoint})"

            rec.ai_summary = text
            self.ai_output.setMarkdown(text)
            self.lbl_word_count.setText(f"{words} words • {elapsed:.1f}s")
            self.ai_history.append((stamp, text))
            self.ai_history_combo.blockSignals(True)
            self.ai_history_combo.addItem(stamp)
            self.ai_history_combo.setCurrentIndex(self.ai_history_combo.count() - 1)
            self.ai_history_combo.blockSignals(False)
            self.status_bar.showMessage(f"Gemini analysis complete ({words} words in {elapsed:.1f}s via {endpoint})")

            if self.chk_autosave.isChecked():
                self._save_ai_report(rec, text, f"{used_model} [{endpoint}]")

        def err(msg: str) -> None:
            self._ai_busy = False
            self.btn_analyze_now.setEnabled(True)
            self.btn_analyze_now.setText("Analyze Now")
            self.ai_output.setMarkdown(
                f"### Gemini API Request Error\n\n```text\n{msg}\n```\n\n"
                "Verify your API key, quota, network connection, or click **Models** to pick an active model ID "
                "(and run `pip install -U google-genai` if `interactions` is unavailable)."
            )
            self.status_bar.showMessage(f"Gemini analysis error: {msg}")

        self._run_bg(job, done, err)

    def _render_no_key_telemetry_brief(self, rec: CaptureRecord) -> None:
        s = rec.state
        brief = (
            f"### Local Telemetry Brief (No Gemini API Key Entered)\n\n"
            f"Enter a **Gemini API key** above to enable live multimodal vision analysis of Frame `#{rec.frame_id:04d}` "
            f"every 5 minutes.\n\n"
            f"* **Orbital State:** {s.sat_name} over **{s.lat_deg:+.2f}°, {s.lon_deg:+.2f}°** at **{s.alt_km:.1f} km** "
            f"({s.speed_kms:.3f} km/s, period {s.period_min:.1f} min).\n"
            f"* **Gravitational Field:** Orbital $g(r,\\phi)$ is **{s.orbital_g_ms2:.3f} m/s²** "
            f"({s.freefall_pct_of_surface:.1f}% of surface normal gravity {s.surface_g_ms2:.3f} m/s²). "
            f"Astronauts experience weightlessness due to continuous free-fall, not absence of gravity.\n"
            f"* **Ozone & Solar Illumination:** Climatological ozone estimate is **{s.ozone_du:.0f} DU** "
            f"(UV proxy {s.uv_index_est:.1f}) with solar elevation **{s.solar_elev_deg:+.1f}°** "
            f"({'sunlit' if s.sunlit else 'eclipse'})."
        )
        self.ai_output.setMarkdown(brief)
        self.lbl_word_count.setText("No API key")

    # -----------------------------------------------------------------------
    # Disk Persistence (Background Appending Pictures & Logs)
    # -----------------------------------------------------------------------
    def _autosave_capture(self, rec: CaptureRecord) -> None:
        out_dir = self.save_dir

        def job() -> str:
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_sat = "".join(ch if ch.isalnum() else "_" for ch in rec.state.sat_name).strip("_")
            stem = f"earth_{rec.state.utc_dt.strftime('%Y%m%d_%H%M%S_UTC')}_{rec.frame_id:04d}_{safe_sat}"
            png_path = out_dir / f"{stem}.png"
            json_path = out_dir / f"{stem}.json"
            png_path.write_bytes(rec.png_bytes)

            meta = {
                "frame_id": rec.frame_id,
                "satellite": rec.state.sat_name,
                "source": rec.source_label,
                "utc": rec.state.utc_dt.isoformat(),
                "lat_deg": round(rec.state.lat_deg, 5),
                "lon_deg": round(rec.state.lon_deg, 5),
                "alt_km": round(rec.state.alt_km, 3),
                "speed_kms": round(rec.state.speed_kms, 4),
                "period_min": round(rec.state.period_min, 3),
                "orbital_g_ms2": round(rec.state.orbital_g_ms2, 5),
                "surface_g_ms2": round(rec.state.surface_g_ms2, 5),
                "gravity_anomaly_proxy_mgal": round(rec.state.gravity_anomaly_mgal, 2),
                "ozone_estimate_du": round(rec.state.ozone_du, 1),
                "solar_elev_deg": round(rec.state.solar_elev_deg, 2),
                "solar_flux_wm2": round(rec.state.solar_flux_wm2, 1),
                "tle_epoch": rec.state.tle_epoch_iso,
            }
            json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            csv_path = out_dir / "mission_telemetry_log.csv"
            write_header = not csv_path.exists()
            with csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(meta.keys()))
                if write_header:
                    writer.writeheader()
                writer.writerow(meta)
            return str(png_path)

        def done(saved_path: str) -> None:
            rec.saved_path = saved_path

        self._run_bg(job, done, lambda e: self.status_bar.showMessage(f"Auto-save failed: {e}"))

    def _save_ai_report(self, rec: CaptureRecord, text: str, model_label: str) -> None:
        out_dir = self.save_dir

        def job() -> str:
            out_dir.mkdir(parents=True, exist_ok=True)
            txt_path = out_dir / f"ai_analysis_{rec.state.utc_dt.strftime('%Y%m%d_%H%M%S_UTC')}_{rec.frame_id:04d}.txt"
            header = (
                f"Satellite: {rec.state.sat_name} | Frame #{rec.frame_id:04d} | Model: {model_label}\n"
                f"UTC: {rec.state.utc_dt.isoformat()} | Nadir: {rec.state.lat_deg:.2f}, {rec.state.lon_deg:.2f}\n"
                f"{'=' * 70}\n\n"
            )
            txt_path.write_text(header + text + "\n", encoding="utf-8")
            return str(txt_path)

        self._run_bg(job, lambda _p: None, lambda e: self.status_bar.showMessage(f"AI save failed: {e}"))

    # -----------------------------------------------------------------------
    # UI Slots & Actions
    # -----------------------------------------------------------------------
    def _on_satellite_changed(self, name: str) -> None:
        if not name:
            return
        try:
            fov = self.engine.select_satellite(name)
            self.sld_fov.setValue(int(fov))
            self._on_telemetry_tick(force_track=True)
            self.trigger_capture(trigger_ai_if_first=False)
        except Exception as exc:
            QMessageBox.warning(self, "Satellite Error", str(exc))

    def _refresh_live_tle(self) -> None:
        name = self.engine.get_active_name()
        self.status_bar.showMessage(f"Fetching live TLE for {name} from CelesTrak…")

        def job() -> tuple[str, str]:
            return self.engine.refresh_tle_from_celestrak(name)

        def done(_lines: tuple[str, str]) -> None:
            self.status_bar.showMessage(f"Updated live TLE for {name} from CelesTrak.")
            self._on_telemetry_tick(force_track=True)
            self.trigger_capture(trigger_ai_if_first=False)

        def err(msg: str) -> None:
            QMessageBox.warning(self, "CelesTrak TLE Refresh Failed", msg)
            self.status_bar.showMessage(f"TLE refresh error: {msg}")

        self._run_bg(job, done, err)

    def _open_custom_tle_dialog(self) -> None:
        name, l1, l2 = self.engine.get_tle_lines()
        dlg = CustomTLEDialog(name, l1, l2, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            n, nl1, nl2 = dlg.values()
            try:
                self.engine.set_custom_tle(n, nl1, nl2)
                if self.sat_combo.findText(n) == -1:
                    self.sat_combo.addItem(n)
                self.sat_combo.setCurrentText(n)
                self.status_bar.showMessage(f"Loaded custom TLE for {n}")
            except Exception as exc:
                QMessageBox.critical(self, "Invalid TLE", f"Could not parse TLE:\n{exc}")

    def _toggle_capture_loop(self) -> None:
        self.capture_running = not self.capture_running
        self.btn_seq_toggle.setText("Pause Loop" if self.capture_running else "Resume Loop")

    def _toggle_ai_loop(self) -> None:
        self.ai_running = not self.ai_running
        self.btn_ai_toggle.setText("Pause AI" if self.ai_running else "Resume AI")

    def _on_capture_interval_changed(self, value: int) -> None:
        self.capture_interval_sec = int(value)
        self.capture_countdown = min(self.capture_countdown, self.capture_interval_sec)
        self.cap_progress.setRange(0, self.capture_interval_sec)

    def _on_ai_interval_changed(self, value: int) -> None:
        self.ai_interval_sec = int(value)
        self.ai_countdown = min(self.ai_countdown, self.ai_interval_sec)
        self.ai_progress.setRange(0, self.ai_interval_sec)

    def _reset_nadir(self) -> None:
        self.sld_pitch.setValue(0)
        self.sld_roll.setValue(0)
        self.sld_yaw.setValue(0)
        self.sld_fov.setValue(52)
        self.sld_exp.setValue(108)

    def _choose_save_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Capture Output Folder", str(self.save_dir))
        if chosen:
            self.save_dir = Path(chosen)
            self.save_dir_edit.setText(chosen)

    def _load_earth_texture(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Equirectangular Earth Texture", "", "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if not path:
            return
        rgb = load_texture_rgb(path, self.renderer.tex_w, self.renderer.tex_h)
        if rgb is None:
            QMessageBox.warning(self, "Texture Error", "Could not read image file.")
            return
        self.renderer.set_custom_texture(rgb)
        self.ground_map.set_base_map(self.renderer.get_map_qimage())
        self.trigger_capture(trigger_ai_if_first=False)

    def _save_current_snapshot(self) -> None:
        if self.latest_capture is None:
            return
        self._save_record_dialog(self.latest_capture)

    def _save_selected_capture(self) -> None:
        item = self.filmstrip.currentItem()
        if item is None:
            return
        fid = item.data(Qt.ItemDataRole.UserRole)
        rec = next((c for c in self.captures if c.frame_id == fid), None)
        if rec is not None:
            self._save_record_dialog(rec)

    def _save_record_dialog(self, rec: CaptureRecord) -> None:
        default_name = f"earth_{rec.state.utc_dt.strftime('%Y%m%d_%H%M%S_UTC')}_{rec.frame_id:04d}.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save Earth Snapshot", str(self.save_dir / default_name), "PNG Image (*.png)")
        if path:
            Path(path).write_bytes(rec.png_bytes)
            self.status_bar.showMessage(f"Saved snapshot to {path}")

    def _export_csv_log(self) -> None:
        if not self.captures:
            QMessageBox.information(self, "Export CSV", "No captures recorded yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Session Telemetry CSV", str(self.save_dir / "session_telemetry.csv"), "CSV Files (*.csv)"
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            fields = ["frame_id", "utc", "satellite", "lat_deg", "lon_deg", "alt_km", "speed_kms", "orbital_g_ms2", "ozone_du", "solar_elev_deg"]
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for c in self.captures:
                s = c.state
                w.writerow(
                    {
                        "frame_id": c.frame_id,
                        "utc": s.utc_dt.isoformat(),
                        "satellite": s.sat_name,
                        "lat_deg": round(s.lat_deg, 5),
                        "lon_deg": round(s.lon_deg, 5),
                        "alt_km": round(s.alt_km, 3),
                        "speed_kms": round(s.speed_kms, 4),
                        "orbital_g_ms2": round(s.orbital_g_ms2, 5),
                        "ozone_du": round(s.ozone_du, 1),
                        "solar_elev_deg": round(s.solar_elev_deg, 2),
                    }
                )
        self.status_bar.showMessage(f"Exported CSV telemetry to {path}")

    def _clear_archive(self) -> None:
        self.captures.clear()
        self.filmstrip.clear()
        self.lbl_archive_count.setText("0 captured frames")

    def _on_filmstrip_clicked(self, item: QListWidgetItem) -> None:
        fid = item.data(Qt.ItemDataRole.UserRole)
        rec = next((c for c in self.captures if c.frame_id == fid), None)
        if rec is None:
            return
        info = f"#{rec.frame_id:04d}  •  {rec.image.width()}×{rec.image.height()}  •  {rec.state.utc_dt.strftime('%H:%M:%S UTC')}"
        self.viewport.display_image(rec.image, rec.source_label, info, flash=False)

    def _on_ai_history_selected(self, idx: int) -> None:
        if 0 <= idx < len(self.ai_history):
            _, text = self.ai_history[idx]
            self.ai_output.setMarkdown(text)
            self.lbl_word_count.setText(f"{len(text.split())} words (archived)")

    def _show_about(self) -> None:
        QMessageBox.information(
            self,
            "About Orbital Earth Studio",
            "Skyfield + PyQt6 + Gemini Earth Observation Workstation\n\n"
            "• Skyfield computes SGP4 orbital positions, velocity, period, footprint, and ground tracks.\n"
            "• Gravity acceleration g(r,φ) uses WGS84 normal gravity + J2 radial correction.\n"
            "• Ozone column (DU) and gravity anomaly overlays are analytical/climatological models.\n"
            "• Built-in Earth renderer runs offline; load any equirectangular map texture or HTTP feed URL.\n"
            "• Default Gemini model: gemini-3.8-flash (Interactions API with GenerateContent fallback).\n"
            "• Gemini API key stays strictly in memory at runtime.",
        )

    def closeEvent(self, event: Any) -> None:
        self._closing = True
        self.telemetry_timer.stop()
        self.threadpool.waitForDone(2000)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_AEROSPACE_QSS)
    win = SatelliteMissionControlWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
