#!/usr/bin/env python3
"""
Orbital Earth Studio — Skyfield + PyQt6 + Gemini Mission Control GUI
==================================================================
Features:
  • Skyfield SGP4 orbital propagation (built-in fallback TLEs + live CelesTrak refresh + custom TLE editor)
  • Instant startup Earth capture + looping auto-capture sequencer (default: 600 s / 10 min)
  • Vectorized NumPy 3D ray-sphere Earth renderer (Full-Disk Globe & LEO Horizon Perspective modes)
    with dynamic clouds, solar terminator, twilight scattering, city lights, ozone & gravity overlays,
    optional equirectangular texture loader, and optional live HTTP satellite image URL feed
  • Upgraded Gemini API integration (default: gemini-3.8-flash) using the Interactions API
    (interaction.output_text) with automatic fallback to models.generate_content + live model discovery
  • Upgraded 300-Word AI Mission Briefing Dashboard:
      - Styled color-coded HTML cards (Executive Callout, Weather, Gravity, Ozone)
      - Custom QPainter WordTargetGauge (sweet-spot target band) + reading time & endpoint badges
      - Cards / Plain Text toggle, A-/A+ font zoom, History switcher, Copy, Save HTML/TXT
      - Full side-by-side Pop-Out Reader dialog pairing the Earth capture with the briefing
  • Custom QPainter KPI Header Bar, Telemetry Dials, Nadir Attitude Indicator, Multi-Trace Live Graphs,
    Equirectangular Orbital Ground-Track Map (day/night terminator + footprint), and Filmstrip Archive
  • Toggleable / floatable / dockable panels and asynchronous background auto-save
    (PNG snapshots + JSON telemetry + TXT/HTML AI reports + appending CSV mission log)

Dependencies:
  pip install -U PyQt6 skyfield numpy google-genai
"""

from __future__ import annotations

import base64
import csv
import datetime as dt
import html
import json
import math
import re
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
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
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
    QPlainTextEdit,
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
DEFAULT_TARGET_WORDS = 300
MAX_HISTORY_POINTS = 180
MAX_FILMSTRIP_ITEMS = 60
MAX_BRIEFING_HISTORY = 30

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
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

EXCLUDED_MODEL_TOKENS = ("embedding", "imagen", "veo", "aqa", "tts", "transcribe", "nano-banana")

# Simplified continent polygons (lon, lat) for zero-dependency Earth rendering.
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
    # Eurasia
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
    background-color: #070b12;
    color: #dbe7f5;
    font-family: "Segoe UI", "Inter", "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
    font-size: 12px;
}
QMenuBar {
    background-color: #0b121e;
    border-bottom: 1px solid #1a2940;
    padding: 2px 4px;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #1c3a5c;
    color: #ffffff;
}
QMenu {
    background-color: #0d1624;
    border: 1px solid #263954;
}
QToolBar {
    background-color: #0b121e;
    border-bottom: 1px solid #1c2c44;
    spacing: 6px;
    padding: 5px 8px;
}
QDockWidget {
    color: #b2cff0;
    font-weight: 600;
}
QDockWidget::title {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0f1a2b, stop:1 #132136);
    border: 1px solid #1e2e45;
    border-bottom: 2px solid #24456b;
    padding: 6px 10px;
    text-align: left;
    color: #7dd3fc;
    font-size: 11px;
    letter-spacing: 0.9px;
    text-transform: uppercase;
}
QGroupBox {
    background-color: #0c1421;
    border: 1px solid #1d2f48;
    border-radius: 7px;
    margin-top: 10px;
    padding: 8px;
    font-weight: 600;
    color: #93c5fd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    background-color: #0c1421;
}
QPushButton {
    background-color: #132236;
    border: 1px solid #284160;
    border-radius: 5px;
    color: #e2edf9;
    padding: 5px 10px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1d3554;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0ea5e9;
    color: #06101c;
}
QPushButton:checked {
    background-color: #0c4a6e;
    border-color: #38bdf8;
    color: #e0f2fe;
}
QPushButton:disabled {
    background-color: #0f1722;
    border-color: #1d2838;
    color: #4f6076;
}
QPushButton#primaryBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0369a1, stop:1 #0284c7);
    border: 1px solid #38bdf8;
    color: #ffffff;
}
QPushButton#primaryBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:1 #0ea5e9);
}
QPushButton#aiBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #5b21b6, stop:1 #7c3aed);
    border: 1px solid #c084fc;
    color: #faf5ff;
}
QPushButton#aiBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6d28d9, stop:1 #8b5cf6);
}
QPushButton#compactBtn {
    padding: 3px 7px;
    font-size: 11px;
    border-radius: 4px;
}
QPushButton#dangerBtn {
    background-color: #451a24;
    border: 1px solid #be123c;
    color: #fecdd3;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextBrowser {
    background-color: #09101b;
    border: 1px solid #223550;
    border-radius: 5px;
    color: #e6f0fa;
    padding: 4px 7px;
    selection-background-color: #0284c7;
}
QTextBrowser#briefingView {
    background-color: #080f1a;
    border: 1px solid #243957;
    border-radius: 7px;
    padding: 4px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextBrowser:focus {
    border-color: #38bdf8;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QScrollBar:vertical {
    background: #080f1a;
    width: 9px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #233854;
    min-height: 24px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #38bdf8;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QTabWidget::pane {
    border: 1px solid #1e2e45;
    background-color: #0b121e;
    border-radius: 4px;
}
QTabBar::tab {
    background-color: #0f1a2b;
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
    border-bottom: 2px solid #38bdf8;
}
QProgressBar {
    background-color: #09101b;
    border: 1px solid #1f324a;
    border-radius: 4px;
    text-align: center;
    color: #dbeafe;
    font-size: 10px;
    min-height: 15px;
    font-weight: 600;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:1 #38bdf8);
    border-radius: 3px;
}
QProgressBar#aiBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6d28d9, stop:1 #c084fc);
}
QTableWidget {
    background-color: #09101b;
    gridline-color: #18273b;
    border: 1px solid #1e2e45;
    font-size: 11px;
}
QHeaderView::section {
    background-color: #111e32;
    color: #8ec5fc;
    border: 1px solid #1e2e45;
    padding: 3px;
}
QListWidget {
    background-color: #09101b;
    border: 1px solid #1e2e45;
    border-radius: 4px;
}
QListWidget::item {
    background-color: #101b2d;
    border: 1px solid #1f3149;
    border-radius: 6px;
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
QFrame#kpiBar {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0a1220, stop:0.5 #0e192b, stop:1 #0a1220);
    border-bottom: 1px solid #1f334f;
}
QFrame#kpiCell {
    background-color: #0c1524;
    border: 1px solid #1d2f49;
    border-radius: 5px;
}
QFrame#briefingMetaBar {
    background-color: #0c1524;
    border: 1px solid #1e314d;
    border-radius: 6px;
}
QStatusBar {
    background-color: #0a111d;
    border-top: 1px solid #1c2c42;
    color: #8ca8c7;
    font-size: 11px;
}
"""


# ---------------------------------------------------------------------------
# Data Models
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
    resolution: int = 640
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


@dataclass
class BriefingRecord:
    briefing_id: int
    frame_id: int
    state: OrbitalState
    model_id: str
    endpoint: str
    raw_text: str
    html_text: str
    word_count: int
    target_words: int
    elapsed_sec: float
    generated_utc: dt.datetime
    image: Optional[QImage] = None


# ---------------------------------------------------------------------------
# Gemini API Helpers (Interactions API + GenerateContent Compatibility)
# ---------------------------------------------------------------------------
def normalize_model_id(raw_model: str) -> str:
    """Strip whitespace and optional 'models/' prefix for google-genai calls."""
    cleaned = (raw_model or "").strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned or DEFAULT_GEMINI_MODELS[0]


def extract_interaction_text(interaction: Any) -> str:
    """Extract text cleanly from an Interactions API response object."""
    # Preferred GA property in google-genai >= 2.3.0
    out_text = getattr(interaction, "output_text", None)
    if isinstance(out_text, str) and out_text.strip():
        return out_text.strip()

    direct = getattr(interaction, "text", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    chunks: list[str] = []

    outputs = getattr(interaction, "outputs", None) or []
    for item in outputs:
        if isinstance(item, dict):
            if item.get("type") in (None, "text") and isinstance(item.get("text"), str):
                chunks.append(item["text"])
        else:
            item_type = getattr(item, "type", None)
            item_text = getattr(item, "text", None)
            if isinstance(item_text, str) and item_type in (None, "text"):
                chunks.append(item_text)

    if not chunks:
        steps = getattr(interaction, "steps", None) or []
        for step in steps:
            s_text = getattr(step, "text", None)
            s_type = getattr(step, "type", None)
            if isinstance(s_text, str) and s_type in ("model_output", "text", None):
                chunks.append(s_text)
            for block in getattr(step, "content", None) or []:
                b_type = getattr(block, "type", None)
                b_text = getattr(block, "text", None)
                if isinstance(b_text, str) and b_type in (None, "text"):
                    chunks.append(b_text)

    return "\n".join(c.strip() for c in chunks if c.strip()).strip()


def run_gemini_vision_request(
    api_key: str,
    model_id: str,
    api_mode: str,
    png_bytes: bytes,
    prompt: str,
    system_instruction: str,
) -> tuple[str, str]:
    """Send image + telemetry prompt via Interactions API or GenerateContent."""
    if not HAS_GENAI or genai is None or genai_types is None:
        raise RuntimeError(
            "google-genai is not installed. Run:\n  pip install -U google-genai"
        )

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
                "max_output_tokens": 1600,
            },
        )
        return extract_interaction_text(interaction)

    def call_generate_content() -> str:
        resp = client.models.generate_content(
            model=model_id,
            contents=[
                prompt,
                genai_types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            ],
            config=genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.4,
                max_output_tokens=1600,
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
        raise RuntimeError(
            f"Gemini ({model_id} via {endpoint}) returned an empty text payload."
        )
    return text, endpoint


def fetch_available_gemini_models(api_key: str) -> list[str]:
    """Query live Gemini API for text/multimodal models enabled on this key."""
    if not HAS_GENAI or genai is None:
        raise RuntimeError("google-genai is not installed.")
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

    for preferred in reversed(DEFAULT_GEMINI_MODELS):
        if preferred in found:
            found.remove(preferred)
            found.insert(0, preferred)
    return found


def build_briefing_prompts(state: OrbitalState, target_words: int, source_label: str) -> tuple[str, str]:
    """Build system instruction & telemetry-grounded prompt for a crisp structured briefing."""
    w_weather = max(60, round(target_words * 0.34))
    w_gravity = max(55, round(target_words * 0.30))
    w_ozone = max(55, round(target_words * 0.30))
    exec_words = max(16, target_words - w_weather - w_gravity - w_ozone)

    system_instruction = (
        "You are Flight Dynamics & Earth Observation AI Analyst aboard Orbital Earth Studio. "
        "Deliver concise, scientifically rigorous, telemetry-grounded mission briefings. "
        "Distinguish clearly between visually observable features in the supplied image and "
        "physics/climatological model values. Never claim to command a real spacecraft camera."
    )

    prompt = (
        f"Analyze this satellite orbital snapshot ({source_label}) alongside the exact telemetry below. "
        f"Write a crisp mission briefing totaling approximately **{target_words} words** "
        f"(strictly aim for {target_words - 25} to {target_words + 25} words).\n\n"
        "Use this EXACT Markdown structure:\n"
        f"> **Executive Summary:** (1 tight sentence, ~{exec_words} words capturing the pass highlight)\n\n"
        f"### Weather & Cloud Systems\n(~{w_weather} words: cloud morphology, terminator lighting, "
        "convection/marine/polar cues visible in frame, surface insolation & storm watch note.)\n\n"
        f"### Gravitational Field & Orbital Dynamics\n(~{w_gravity} words: interpret WGS84 surface g, "
        "orbital J2-perturbed g, free-fall ratio, altitude/speed balance, and regional geoid/anomaly proxy.)\n\n"
        f"### Ozone Layer & Atmospheric Chemistry\n(~{w_ozone} words: assess Dobson Unit column level, "
        "seasonal Brewer-Dobson context, UV index estimate, and stratospheric shielding status.)\n\n"
        "### Telemetry Snapshot\n"
        f"- Spacecraft: {state.sat_name} (TLE epoch: {state.tle_epoch_iso})\n"
        f"- UTC Timestamp: {state.utc_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
        f"- Sub-satellite Point: {state.lat_deg:+.2f}°, {state.lon_deg:+.2f}° | Heading: {state.heading_deg:.1f}°\n"
        f"- Altitude: {state.alt_km:.2f} km | Speed: {state.speed_kms:.3f} km/s | Period: {state.period_min:.1f} min\n"
        f"- Footprint Radius: {state.footprint_radius_km:.0f} km\n"
        f"- Surface g₀ (WGS84): {state.surface_g_ms2:.4f} m/s² | Orbital g(r,φ): {state.orbital_g_ms2:.4f} m/s² "
        f"({state.freefall_pct_of_surface:.1f}% of surface g)\n"
        f"- Gravity Anomaly Proxy: {state.gravity_anomaly_mgal:+.1f} mGal\n"
        f"- Ozone Column Proxy: {state.ozone_du:.1f} DU | Est. UV Index: {state.uv_index_est:.1f}\n"
        f"- Solar Elevation: {state.solar_elev_deg:+.1f}° | Flux: {state.solar_flux_wm2:.0f} W/m² "
        f"| Lighting: {'Sunlit' if state.sunlit else 'Eclipse / Night'}\n"
    )
    return system_instruction, prompt


# ---------------------------------------------------------------------------
# Rich 300-Word HTML Briefing Formatter (Qt QTextBrowser-Compatible CSS/HTML)
# ---------------------------------------------------------------------------
def count_words(text: str) -> int:
    stripped = re.sub(r"[#>*_`~|\-]+", " ", text)
    words = re.findall(r"[A-Za-z0-9°µ₀₁₂₃₄₅₆₇₈₉'’\-]+", stripped)
    return len(words)


def _inline_md_to_html(text: str) -> str:
    """Convert minimal inline markdown (**bold**, *italic*, `code`) safely after escaping."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r'<b style="color:#f8fafc;">\1</b>', escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", escaped)
    escaped = re.sub(
        r"`([^`]+?)`",
        r'<span style="background-color:#13233a;color:#7dd3fc;font-family:Consolas,Menlo,monospace;">&nbsp;\1&nbsp;</span>',
        escaped,
    )
    return escaped


def _body_block_to_html(body: str, base_pt: int) -> str:
    """Render paragraphs and bullet lines cleanly into HTML fragments for QTextBrowser."""
    lines = [ln.rstrip() for ln in body.strip().splitlines()]
    parts: list[str] = []
    list_open = False
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            joined = " ".join(p.strip() for p in para_buf)
            parts.append(
                f'<p style="margin:0 0 8px 0;font-size:{base_pt}pt;line-height:148%;color:#dbeafe;">'
                f"{_inline_md_to_html(joined)}</p>"
            )
            para_buf.clear()

    def close_list() -> None:
        nonlocal list_open
        if list_open:
            parts.append("</ul>")
            list_open = False

    for ln in lines:
        s = ln.strip()
        if not s:
            flush_para()
            close_list()
            continue
        if re.match(r"^[-*•]\s+", s):
            flush_para()
            if not list_open:
                parts.append(
                    f'<ul style="margin:4px 0 8px 18px;padding:0;font-size:{base_pt}pt;'
                    'line-height:145%;color:#dbeafe;">'
                )
                list_open = True
            item_txt = re.sub(r"^[-*•]\s+", "", s)
            parts.append(f'<li style="margin-bottom:4px;">{_inline_md_to_html(item_txt)}</li>')
        else:
            close_list()
            para_buf.append(s)

    flush_para()
    close_list()
    return "".join(parts)


def parse_briefing_sections(raw_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Extract optional Executive Summary quote and ### headed sections."""
    exec_summary = ""
    remaining_lines: list[str] = []

    for line in raw_text.splitlines():
        if not exec_summary and line.lstrip().startswith(">"):
            candidate = line.lstrip()[1:].strip()
            candidate = re.sub(r"^\*{0,2}Executive Summary:?\*{0,2}\s*", "", candidate, flags=re.I)
            if candidate:
                exec_summary = candidate
                continue
        remaining_lines.append(line)

    text_body = "\n".join(remaining_lines).strip()
    matches = list(re.finditer(r"^\s{0,3}#{2,4}\s+(.+?)\s*$", text_body, flags=re.M))
    if not matches:
        return exec_summary, [("Orbital Observation Briefing", text_body)]

    sections: list[tuple[str, str]] = []
    preamble = text_body[: matches[0].start()].strip()
    if preamble:
        if not exec_summary and len(preamble.split()) <= 50:
            exec_summary = preamble
        else:
            sections.append(("Mission Overview", preamble))

    for i, m in enumerate(matches):
        title = m.group(1).strip().strip("*")
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text_body)
        body = text_body[start:end].strip()
        if body:
            sections.append((title, body))
    return exec_summary, sections


def _section_theme(title: str) -> tuple[str, str, str, str]:
    """Return (accent_hex, card_bg_hex, header_bg_hex, badge_label) for a domain heading."""
    low = title.lower()
    if any(k in low for k in ("weather", "cloud", "meteor", "storm", "climate")):
        return "#38bdf8", "#0a1626", "#0f233b", "METEOROLOGY"
    if any(k in low for k in ("gravit", "orbit", "geoid", "dynamic", "j2", "free-fall")):
        return "#c084fc", "#151026", "#231942", "GRAVITY & ORBIT"
    if any(k in low for k in ("ozone", "atmospher", "uv", "chemis", "dobson", "stratosph")):
        return "#34d399", "#091b18", "#0e2f29", "OZONE & UV"
    return "#60a5fa", "#0d1626", "#14243d", "BRIEFING"


def render_briefing_html(
    record: BriefingRecord,
    base_pt: int = 10,
) -> str:
    """Build a polished dark-glass aerospace HTML card dashboard for QTextBrowser."""
    st = record.state
    exec_sum, sections = parse_briefing_sections(record.raw_text)
    read_min = max(0.3, record.word_count / 225.0)
    sun_badge_bg = "#1e3a2f" if st.sunlit else "#1e2438"
    sun_badge_fg = "#6ee7b7" if st.sunlit else "#a5b4fc"
    sun_txt = "SUNLIT" if st.sunlit else "ECLIPSE"

    cards_html: list[str] = []

    # 1. Header Banner + Live Telemetry Chips
    header = f"""
    <table width="100%" cellspacing="0" cellpadding="8" style="background-color:#0d1a2e;border:1px solid #244063;margin-bottom:8px;">
      <tr>
        <td style="padding:9px 11px;">
          <div style="font-size:{max(10, base_pt + 2)}pt;font-weight:bold;color:#f1f5f9;letter-spacing:0.3px;">
            {html.escape(st.sat_name)} &nbsp;
            <span style="font-size:{max(8, base_pt - 2)}pt;background-color:#173252;color:#7dd3fc;font-weight:bold;">&nbsp;FRAME #{record.frame_id:04d}&nbsp;</span>
            &nbsp;
            <span style="font-size:{max(8, base_pt - 2)}pt;background-color:{sun_badge_bg};color:{sun_badge_fg};font-weight:bold;">&nbsp;{sun_txt}&nbsp;</span>
          </div>
          <div style="font-size:{max(8, base_pt - 2)}pt;color:#93c5fd;margin-top:3px;">
            {record.generated_utc.strftime('%Y-%m-%d %H:%M:%S UTC')} &nbsp;·&nbsp;
            Model: <b style="color:#e9d5ff;">{html.escape(record.model_id)}</b> &nbsp;·&nbsp;
            API: <span style="color:#c4b5fd;">{html.escape(record.endpoint)}</span> &nbsp;·&nbsp;
            {record.elapsed_sec:.1f}s &nbsp;·&nbsp;
            ~{read_min:.1f} min read
          </div>
          <table width="100%" cellspacing="3" cellpadding="4" style="margin-top:6px;">
            <tr>
              <td align="center" style="background-color:#081220;border:1px solid #1e3554;font-size:{max(7, base_pt - 2)}pt;color:#cbd5e1;">
                <span style="color:#64748b;">POS</span><br/><b style="color:#f8fafc;">{st.lat_deg:+.1f}°, {st.lon_deg:+.1f}°</b>
              </td>
              <td align="center" style="background-color:#081220;border:1px solid #1e3554;font-size:{max(7, base_pt - 2)}pt;color:#cbd5e1;">
                <span style="color:#64748b;">ALT</span><br/><b style="color:#38bdf8;">{st.alt_km:.0f} km</b>
              </td>
              <td align="center" style="background-color:#081220;border:1px solid #1e3554;font-size:{max(7, base_pt - 2)}pt;color:#cbd5e1;">
                <span style="color:#64748b;">VEL</span><br/><b style="color:#7dd3fc;">{st.speed_kms:.2f} km/s</b>
              </td>
              <td align="center" style="background-color:#081220;border:1px solid #1e3554;font-size:{max(7, base_pt - 2)}pt;color:#cbd5e1;">
                <span style="color:#64748b;">ORB g</span><br/><b style="color:#d8b4fe;">{st.orbital_g_ms2:.2f} m/s²</b>
              </td>
              <td align="center" style="background-color:#081220;border:1px solid #1e3554;font-size:{max(7, base_pt - 2)}pt;color:#cbd5e1;">
                <span style="color:#64748b;">O₃</span><br/><b style="color:#6ee7b7;">{st.ozone_du:.0f} DU</b>
              </td>
            </tr>
          </table>
        </td>
      </tr>
    </table>
    """
    cards_html.append(header)

    # 2. Executive Callout Box
    if exec_sum:
        cards_html.append(
            f"""
            <table width="100%" cellspacing="0" cellpadding="8" style="background-color:#0b1f33;border-left:4px solid #38bdf8;border-top:1px solid #1f3c5c;border-right:1px solid #1f3c5c;border-bottom:1px solid #1f3c5c;margin-bottom:8px;">
              <tr>
                <td style="padding:8px 11px;">
                  <div style="font-size:{max(7, base_pt - 2)}pt;font-weight:bold;color:#38bdf8;letter-spacing:0.8px;margin-bottom:2px;">
                    EXECUTIVE SUMMARY
                  </div>
                  <div style="font-size:{base_pt}pt;line-height:145%;color:#f0f9ff;font-weight:600;">
                    {_inline_md_to_html(exec_sum)}
                  </div>
                </td>
              </tr>
            </table>
            """
        )

    # 3. Domain Cards (Weather, Gravity, Ozone, or custom headings)
    for title, body in sections:
        accent, card_bg, hdr_bg, badge = _section_theme(title)
        sec_words = count_words(body)
        cards_html.append(
            f"""
            <table width="100%" cellspacing="0" cellpadding="0" style="background-color:{card_bg};border:1px solid #1f334f;border-left:4px solid {accent};margin-bottom:8px;">
              <tr>
                <td style="background-color:{hdr_bg};padding:5px 10px;border-bottom:1px solid #1f334f;">
                  <table width="100%" cellspacing="0" cellpadding="0">
                    <tr>
                      <td style="font-size:{max(9, base_pt)}pt;font-weight:bold;color:{accent};">
                        {html.escape(title)}
                      </td>
                      <td align="right" style="font-size:{max(7, base_pt - 2)}pt;color:#cbd5e1;">
                        <span style="color:{accent};font-weight:bold;">{badge}</span>
                        &nbsp;·&nbsp;{sec_words} w
                      </td>
                    </tr>
                  </table>
                </td>
              </tr>
              <tr>
                <td style="padding:9px 11px 4px 11px;">
                  {_body_block_to_html(body, base_pt)}
                </td>
              </tr>
            </table>
            """
        )

    # 4. Subtle Footer Metadata Line
    delta = record.word_count - record.target_words
    delta_str = f"{delta:+d} vs {record.target_words}-word target"
    delta_color = "#34d399" if abs(delta) <= 40 else "#fbbf24"
    cards_html.append(
        f"""
        <table width="100%" cellspacing="0" cellpadding="5" style="background-color:#09111d;border:1px solid #1a2a40;margin-top:2px;">
          <tr>
            <td style="font-size:{max(7, base_pt - 2)}pt;color:#7f9ab8;">
              Briefing #{record.briefing_id:03d} &nbsp;·&nbsp; Anom Proxy: {st.gravity_anomaly_mgal:+.1f} mGal
              &nbsp;·&nbsp; UV Est: {st.uv_index_est:.1f}
            </td>
            <td align="right" style="font-size:{max(7, base_pt - 2)}pt;color:{delta_color};font-weight:bold;">
              {record.word_count} words ({delta_str})
            </td>
          </tr>
        </table>
        """
    )

    return (
        '<html><body style="background-color:#080f1a;color:#dbeafe;'
        'font-family:Segoe UI,Inter,Helvetica Neue,Arial,sans-serif;margin:4px;padding:2px;">'
        + "".join(cards_html)
        + "</body></html>"
    )


def render_placeholder_html(title: str, subtitle: str, tip: str, base_pt: int = 10) -> str:
    return f"""
    <html>
      <body style="background-color:#080f1a;color:#94a3b8;font-family:Segoe UI,Inter,Arial,sans-serif;margin:10px;">
        <table width="100%" cellspacing="0" cellpadding="14" style="background-color:#0c1728;border:1px solid #203756;border-left:4px solid #7c3aed;">
          <tr>
            <td>
              <div style="font-size:{base_pt + 2}pt;font-weight:bold;color:#e2e8f0;margin-bottom:4px;">
                {html.escape(title)}
              </div>
              <div style="font-size:{base_pt}pt;color:#93c5fd;margin-bottom:10px;">
                {html.escape(subtitle)}
              </div>
              <div style="font-size:{max(8, base_pt - 1)}pt;line-height:150%;color:#cbd5e1;">
                {_inline_md_to_html(tip)}
              </div>
              <table width="100%" cellspacing="4" cellpadding="6" style="margin-top:12px;">
                <tr>
                  <td align="center" style="background-color:#0f233b;border-top:2px solid #38bdf8;font-size:{max(7, base_pt - 2)}pt;color:#7dd3fc;"><b>WEATHER</b><br/>Clouds &amp; Flux</td>
                  <td align="center" style="background-color:#231942;border-top:2px solid #c084fc;font-size:{max(7, base_pt - 2)}pt;color:#d8b4fe;"><b>GRAVITY</b><br/>WGS84 / J₂</td>
                  <td align="center" style="background-color:#0e2f29;border-top:2px solid #34d399;font-size:{max(7, base_pt - 2)}pt;color:#6ee7b7;"><b>OZONE</b><br/>DU &amp; UV Est</td>
                </tr>
              </table>
            </td>
          </tr>
        </table>
      </body>
    </html>
    """


# ---------------------------------------------------------------------------
# Orbital Physics Helpers
# ---------------------------------------------------------------------------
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
    ra_deg = (
        math.degrees(math.atan2(math.cos(obliquity) * math.sin(ecl_lon), math.cos(ecl_lon))) % 360.0
    )

    gmst = (280.46061837 + 360.98564736629 * n) % 360.0
    subsolar_lon = ((ra_deg - gmst + 180.0) % 360.0) - 180.0
    return decl, subsolar_lon


def gravity_anomaly_field_mgal(lat_deg: np.ndarray | float, lon_deg: np.ndarray | float) -> Any:
    """Analytical free-air/geoid anomaly proxy (mGal) for visualization."""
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
    """Encode QImage to PNG bytes cleanly in memory."""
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
    return arr.reshape((height, width, 3)).astype(np.float32).copy() / 255.0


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
        with self._lock:
            catnr = int(self._satellites[name].get("catnr", 0))
        if catnr <= 0:
            raise ValueError(f"{name} has no NORAD catalog number configured.")
        url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={catnr}&FORMAT=TLE"
        req = urllib.request.Request(url, headers={"User-Agent": "OrbitalEarthStudio/2.0"})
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
        self,
        center_dt: dt.datetime,
        minutes_back: int = 45,
        minutes_fwd: int = 60,
        step_sec: int = 90,
    ) -> list[tuple[float, float]]:
        """Compute (lon, lat) ground track points around center_dt."""
        with self._lock:
            sat = self._sat_obj
        offsets = list(range(-minutes_back * 60, minutes_fwd * 60 + 1, step_sec))
        pts: list[tuple[float, float]] = []
        base = center_dt.astimezone(dt.timezone.utc) if center_dt.tzinfo else center_dt.replace(tzinfo=dt.timezone.utc)
        for sec in offsets:
            t = self._ts.from_datetime(base + dt.timedelta(seconds=sec))
            sp = wgs84.subpoint(sat.at(t))
            pts.append((float(sp.longitude.degrees), float(sp.latitude.degrees)))
        return pts


# ---------------------------------------------------------------------------
# Vectorized NumPy 3D Ray-Sphere Earth Renderer
# ---------------------------------------------------------------------------
class EarthRenderer:
    """Fast CPU ray-sphere Earth renderer with atmospheric glow & overlays."""

    TEX_W = 1024
    TEX_H = 512

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._base_tex = self._build_procedural_earth_texture()
        self._custom_tex: Optional[np.ndarray] = None
        self._city_map = self._build_city_lights_map()

    def set_custom_texture(self, rgb: Optional[np.ndarray]) -> None:
        with self._lock:
            self._custom_tex = rgb

    def _build_procedural_earth_texture(self) -> np.ndarray:
        land = build_land_mask(self.TEX_W, self.TEX_H)
        lats = np.linspace(90.0, -90.0, self.TEX_H, dtype=np.float32)[:, None]
        lons = np.linspace(-180.0, 180.0, self.TEX_W, dtype=np.float32)[None, :]
        lat_r = np.radians(lats)
        lon_r = np.radians(lons)
        abs_lat = np.abs(lats)

        # Multi-frequency pseudo-topography noise
        n1 = np.sin(lon_r * 3.0 + 0.4) * np.cos(lat_r * 3.2)
        n2 = np.sin(lon_r * 7.5 - 1.1) * np.sin(lat_r * 6.0 + 0.7) * 0.5
        n3 = np.cos(lon_r * 15.0 + lat_r * 11.0) * 0.25
        tex_noise = np.clip((n1 + n2 + n3) * 0.5 + 0.5, 0.0, 1.0)

        # Ocean gradient: deeper abyssal navy in mid-oceans, cyan-teal near equators
        ocean_r = 0.03 + 0.04 * np.cos(lat_r) ** 2 + 0.02 * tex_noise
        ocean_g = 0.13 + 0.11 * np.cos(lat_r) ** 2 + 0.04 * tex_noise
        ocean_b = 0.28 + 0.18 * np.cos(lat_r) ** 2 + 0.06 * tex_noise
        ocean = np.stack([ocean_r, ocean_g, ocean_b], axis=-1)

        # Land biomes
        desert_band = np.exp(-(((abs_lat - 24.0) / 11.0) ** 2))
        polar_mask = np.clip((abs_lat - 64.0) / 14.0, 0.0, 1.0)
        forest_band = np.clip(1.0 - desert_band * 0.9 - polar_mask, 0.0, 1.0)

        land_r = 0.16 * forest_band + 0.58 * desert_band + 0.88 * polar_mask + 0.06 * (tex_noise - 0.5)
        land_g = 0.36 * forest_band + 0.50 * desert_band + 0.91 * polar_mask + 0.08 * (tex_noise - 0.5)
        land_b = 0.17 * forest_band + 0.33 * desert_band + 0.95 * polar_mask + 0.04 * (tex_noise - 0.5)
        land_rgb = np.stack([land_r, land_g, land_b], axis=-1)

        rgb = np.where(land[..., None], land_rgb, ocean)
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)

    def _build_city_lights_map(self) -> np.ndarray:
        lats = np.linspace(90.0, -90.0, self.TEX_H, dtype=np.float32)[:, None]
        lons = np.linspace(-180.0, 180.0, self.TEX_W, dtype=np.float32)[None, :]
        glow = np.zeros((self.TEX_H, self.TEX_W), dtype=np.float32)
        for clon, clat, strength in CITY_HUBS:
            dlat = (lats - clat) / 2.8
            dlon = (((lons - clon + 180.0) % 360.0) - 180.0) / 3.2
            glow += float(strength) * np.exp(-(dlat * dlat + dlon * dlon))
        return np.clip(glow, 0.0, 1.0)

    @staticmethod
    def _latlon_to_vec(lat_deg: float, lon_deg: float) -> np.ndarray:
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        return np.array(
            [
                math.cos(lat) * math.cos(lon),
                math.cos(lat) * math.sin(lon),
                math.sin(lat),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _ozone_colormap(du: np.ndarray) -> np.ndarray:
        """Map Dobson Units [120..460] to violet-cyan-emerald-yellow-red RGB."""
        t = np.clip((du - 130.0) / 320.0, 0.0, 1.0)
        r = np.clip(np.where(t < 0.5, 0.55 - 0.9 * t, (t - 0.5) * 2.0), 0.0, 1.0)
        g = np.clip(np.where(t < 0.5, 0.15 + 1.6 * t, 0.95 - 0.8 * (t - 0.5)), 0.0, 1.0)
        b = np.clip(np.where(t < 0.5, 0.92 - 0.4 * t, 0.72 - 1.4 * (t - 0.5)), 0.0, 1.0)
        return np.stack([r, g, b], axis=-1)

    @staticmethod
    def _gravity_colormap(mgal: np.ndarray) -> np.ndarray:
        """Diverging blue (low) -> neutral -> amber/red (high) colormap for mGal."""
        t = np.clip((mgal + 90.0) / 180.0, 0.0, 1.0)
        r = np.clip(np.where(t < 0.5, 0.12 + 1.56 * t, 0.95), 0.0, 1.0)
        g = np.clip(np.where(t < 0.5, 0.35 + 1.15 * t, 0.92 - 1.3 * (t - 0.5)), 0.0, 1.0)
        b = np.clip(np.where(t < 0.5, 0.95 - 0.15 * t, 0.88 - 1.6 * (t - 0.5)), 0.0, 1.0)
        return np.stack([r, g, b], axis=-1)

    def render(self, state: OrbitalState, cfg: RenderSettings) -> QImage:
        with self._lock:
            tex = self._custom_tex if self._custom_tex is not None else self._base_tex
        res = int(max(320, min(960, cfg.resolution)))
        w, h = res, res

        # Camera position in unit-Earth coordinates
        sat_dir = self._latlon_to_vec(state.lat_deg, state.lon_deg)
        if cfg.mode == "globe":
            cam_dist = 3.15
        else:
            # Exaggerated slightly for dramatic LEO horizon view
            cam_dist = 1.0 + max(0.08, (state.alt_km / EARTH_RADIUS_KM) * 2.15)
        cam_pos = sat_dir * cam_dist

        # Camera basis (default looking nadir towards Earth center)
        forward = -sat_dir
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(forward, world_up))) > 0.98:
            world_up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)

        # Apply yaw / pitch / roll rotations
        def rot_axis(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
            if abs(deg) < 1e-4:
                return v
            a = math.radians(deg)
            ca, sa = math.cos(a), math.sin(a)
            return v * ca + np.cross(axis, v) * sa + axis * np.dot(axis, v) * (1.0 - ca)

        if abs(cfg.yaw_deg) > 0.01:
            forward = rot_axis(forward, up, cfg.yaw_deg)
            right = rot_axis(right, up, cfg.yaw_deg)
        if abs(cfg.pitch_deg) > 0.01:
            forward = rot_axis(forward, right, cfg.pitch_deg)
            up = rot_axis(up, right, cfg.pitch_deg)
        if abs(cfg.roll_deg) > 0.01:
            right = rot_axis(right, forward, cfg.roll_deg)
            up = rot_axis(up, forward, cfg.roll_deg)

        half_fov = math.tan(math.radians(max(20.0, min(110.0, cfg.fov_deg)) * 0.5))
        if cfg.mode == "globe":
            half_fov = min(half_fov, 0.44)

        xs = np.linspace(-half_fov, half_fov, w, dtype=np.float32)[None, :]
        ys = np.linspace(half_fov, -half_fov, h, dtype=np.float32)[:, None]

        rd = (
            forward[None, None, :]
            + xs[..., None] * right[None, None, :]
            + ys[..., None] * up[None, None, :]
        )
        rd_norm = np.linalg.norm(rd, axis=-1, keepdims=True)
        rd = rd / rd_norm

        # Ray-sphere intersection (sphere centered at origin, radius = 1)
        b = np.sum(cam_pos[None, None, :] * rd, axis=-1)
        c = float(np.dot(cam_pos, cam_pos)) - 1.0
        disc = b * b - c
        hit = disc >= 0.0

        # Background deep space + subtle starfield
        canvas = np.zeros((h, w, 3), dtype=np.float32)
        canvas[..., 0] = 0.015
        canvas[..., 1] = 0.024
        canvas[..., 2] = 0.048
        star_seed = np.sin(xs * 412.3 + ys * 293.7) * np.cos(ys * 511.1 - xs * 197.9)
        stars = (star_seed > 0.9965) & (~hit)
        canvas[stars] = 0.85

        # Atmospheric outer rim glow
        closest_sq = np.maximum(0.0, float(np.dot(cam_pos, cam_pos)) - b * b)
        closest = np.sqrt(closest_sq)
        atmo_halo = np.exp(-((np.maximum(0.0, closest - 0.985) / 0.075) ** 1.4)) * (~hit) * (b < 0.0)
        canvas[..., 0] += atmo_halo * 0.14
        canvas[..., 1] += atmo_halo * 0.45
        canvas[..., 2] += atmo_halo * 0.95

        if np.any(hit):
            t_hit = -b[hit] - np.sqrt(np.maximum(0.0, disc[hit]))
            valid = t_hit > 0.0
            t_hit = np.where(valid, t_hit, -b[hit] + np.sqrt(np.maximum(0.0, disc[hit])))
            pts = cam_pos[None, :] + rd[hit] * t_hit[:, None]
            normals = pts / np.linalg.norm(pts, axis=-1, keepdims=True)

            lat_deg = np.degrees(np.arcsin(np.clip(normals[:, 2], -1.0, 1.0)))
            lon_deg = np.degrees(np.arctan2(normals[:, 1], normals[:, 0]))

            u = np.clip(((lon_deg + 180.0) / 360.0) * (self.TEX_W - 1), 0, self.TEX_W - 1).astype(np.int32)
            v = np.clip(((90.0 - lat_deg) / 180.0) * (self.TEX_H - 1), 0, self.TEX_H - 1).astype(np.int32)
            albedo = tex[v, u].copy()

            # Dynamic procedural clouds drifting with UTC time
            if cfg.show_clouds:
                drift = (state.utc_dt.timestamp() / 86400.0) * 14.0
                lat_r = np.radians(lat_deg)
                lon_r = np.radians(lon_deg + drift)
                c1 = np.sin(lon_r * 4.0 + np.cos(lat_r * 3.0) * 1.3)
                c2 = np.cos(lat_r * 7.0 - np.sin(lon_r * 5.0) * 1.1)
                c3 = np.sin(lon_r * 11.0 + lat_r * 9.0) * 0.45
                cloud_density = np.clip((c1 * 0.45 + c2 * 0.40 + c3 * 0.30 - 0.14) * 1.45, 0.0, 1.0)
                cloud_rgb = np.array([0.93, 0.96, 1.0], dtype=np.float32)
                albedo = albedo * (1.0 - cloud_density[:, None] * 0.72) + cloud_rgb * (cloud_density[:, None] * 0.72)

            # Analytical scientific overlays
            if cfg.show_ozone:
                doy = state.utc_dt.timetuple().tm_yday
                oz = ozone_column_field_du(lat_deg, lon_deg, doy)
                oz_rgb = self._ozone_colormap(oz)
                albedo = albedo * 0.48 + oz_rgb * 0.52

            if cfg.show_gravity:
                grav = gravity_anomaly_field_mgal(lat_deg, lon_deg)
                gr_rgb = self._gravity_colormap(grav)
                albedo = albedo * 0.48 + gr_rgb * 0.52

            # Solar lighting + smooth twilight terminator + Fresnel limb scattering
            sun_vec = self._latlon_to_vec(state.subsolar_lat_deg, state.subsolar_lon_deg)
            ndotl = np.sum(normals * sun_vec[None, :], axis=-1)
            day_factor = np.clip((ndotl + 0.08) / 0.28, 0.0, 1.0)
            diffuse = np.clip(ndotl, 0.0, 1.0) * 1.05 + 0.06

            # Warm golden-orange band right along the solar terminator
            twilight = np.exp(-((ndotl / 0.11) ** 2)) * 0.26
            twi_rgb = np.array([0.95, 0.42, 0.18], dtype=np.float32)

            lit = albedo * diffuse[:, None] * day_factor[:, None] + albedo * 0.07 * (1.0 - day_factor[:, None])
            lit += twilight[:, None] * twi_rgb * (0.4 + 0.6 * (1.0 - day_factor[:, None]))

            # Night-side urban lights
            if cfg.show_city_lights:
                city_intensity = self._city_map[v, u] * (1.0 - day_factor)
                city_rgb = np.array([1.0, 0.78, 0.36], dtype=np.float32)
                lit += city_intensity[:, None] * city_rgb * 1.15

            # Fresnel atmospheric blue limb scatter on the Earth sphere
            view_dir = -rd[hit]
            ndotv = np.clip(np.sum(normals * view_dir, axis=-1), 0.0, 1.0)
            fresnel = ((1.0 - ndotv) ** 2.8) * (0.35 + 0.65 * day_factor)
            limb_rgb = np.array([0.22, 0.60, 1.0], dtype=np.float32)
            lit = lit + fresnel[:, None] * limb_rgb * 0.85

            lit = np.clip(lit * float(cfg.exposure), 0.0, 1.0)
            canvas[hit] = lit

        rgb8 = (np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgb8_contig = np.ascontiguousarray(rgb8)
        qimg = QImage(rgb8_contig.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

        if cfg.show_hud:
            self._draw_hud_overlay(qimg, state, cfg)
        return qimg

    def _draw_hud_overlay(self, qimg: QImage, state: OrbitalState, cfg: RenderSettings) -> None:
        p = QPainter(qimg)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = qimg.width(), qimg.height()
        cx, cy = w * 0.5, h * 0.5

        # Subtle corner brackets
        p.setPen(QPen(QColor(56, 189, 248, 130), 1.5))
        b = 18
        m = 12
        for sx, sy in ((m, m), (w - m, m), (m, h - m), (w - m, h - m)):
            dx = b if sx == m else -b
            dy = b if sy == m else -b
            p.drawLine(sx, sy, sx + dx, sy)
            p.drawLine(sx, sy, sx, sy + dy)

        # Center nadir reticle
        p.setPen(QPen(QColor(125, 211, 252, 110), 1.0))
        r = 16
        p.drawEllipse(QPointF(cx, cy), r, r)
        p.drawLine(int(cx - 26), int(cy), int(cx - 8), int(cy))
        p.drawLine(int(cx + 8), int(cy), int(cx + 26), int(cy))
        p.drawLine(int(cx), int(cy - 26), int(cx), int(cy - 8))
        p.drawLine(int(cx), int(cy + 8), int(cx), int(cy + 26))

        # Top-left HUD block
        p.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        p.setPen(QColor(224, 242, 254, 225))
        p.drawText(20, 28, f"{state.sat_name}  |  {cfg.mode.upper()}")
        p.setFont(QFont("Consolas", 8))
        p.setPen(QColor(125, 211, 252, 210))
        p.drawText(20, 44, f"UTC  {state.utc_dt.strftime('%Y-%m-%d %H:%M:%S')}")
        p.drawText(20, 58, f"POS  {state.lat_deg:+.2f}° , {state.lon_deg:+.2f}°")
        p.drawText(20, 72, f"ALT  {state.alt_km:.1f} km   VEL {state.speed_kms:.2f} km/s")

        # Bottom-right overlay tags
        overlays: list[str] = []
        if cfg.show_ozone:
            overlays.append(f"O₃ {state.ozone_du:.0f} DU")
        if cfg.show_gravity:
            overlays.append(f"Δg {state.gravity_anomaly_mgal:+.0f} mGal")
        if not overlays:
            overlays.append(f"g={state.orbital_g_ms2:.2f} m/s²  O₃={state.ozone_du:.0f} DU")
        tag = "  |  ".join(overlays)
        p.setPen(QColor(167, 243, 208, 220))
        p.drawText(QRectF(16, h - 30, w - 34, 18), Qt.AlignmentFlag.AlignRight, tag)

        # Bottom-left solar status
        sun_txt = f"SOLAR {state.solar_elev_deg:+.1f}°  ({'SUNLIT' if state.sunlit else 'ECLIPSE'})"
        p.setPen(QColor(253, 230, 138, 215) if state.sunlit else QColor(165, 180, 252, 215))
        p.drawText(20, h - 16, sun_txt)

        p.end()


# ---------------------------------------------------------------------------
# Async Worker Infrastructure
# ---------------------------------------------------------------------------
class WorkerSignals(QObject):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)


class FunctionWorker(QRunnable):
    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self.fn = fn
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            res = self.fn()
            self.signals.finished.emit(res)
        except Exception as exc:
            self.signals.error.emit(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Custom High-DPI QPainter Aerospace Widgets
# ---------------------------------------------------------------------------
class KpiHeaderBar(QFrame):
    """Sleek mission-control KPI readout strip below the main toolbar."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("kpiBar")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 5, 10, 5)
        lay.setSpacing(6)

        self._cells: dict[str, QLabel] = {}
        specs = [
            ("frame", "FRAME", "#0000", "#38bdf8"),
            ("pos", "SUB-SAT (LAT, LON)", "—", "#f1f5f9"),
            ("alt", "ALTITUDE", "— km", "#38bdf8"),
            ("vel", "VELOCITY", "— km/s", "#7dd3fc"),
            ("grav", "ORBITAL g", "— m/s²", "#c084fc"),
            ("ozone", "OZONE (O₃)", "— DU", "#34d399"),
            ("sun", "ILLUMINATION", "—", "#fde68a"),
            ("utc", "MISSION CLOCK", "—", "#e2e8f0"),
        ]
        for key, label, initial, color in specs:
            cell = QFrame()
            cell.setObjectName("kpiCell")
            v = QVBoxLayout(cell)
            v.setContentsMargins(8, 3, 8, 3)
            v.setSpacing(0)
            hdr = QLabel(label)
            hdr.setStyleSheet("font-size:9px;color:#6c88a8;font-weight:700;letter-spacing:0.6px;")
            val = QLabel(initial)
            val.setStyleSheet(f"font-size:12px;color:{color};font-weight:700;font-family:Consolas,Menlo,monospace;")
            v.addWidget(hdr)
            v.addWidget(val)
            lay.addWidget(cell, 1 if key != "utc" else 2)
            self._cells[key] = val

    def update_state(self, st: OrbitalState, frame_id: int) -> None:
        self._cells["frame"].setText(f"#{frame_id:04d}")
        self._cells["pos"].setText(f"{st.lat_deg:+.2f}°, {st.lon_deg:+.2f}°")
        self._cells["alt"].setText(f"{st.alt_km:.1f} km")
        self._cells["vel"].setText(f"{st.speed_kms:.3f} km/s")
        self._cells["grav"].setText(f"{st.orbital_g_ms2:.3f} m/s²")
        self._cells["ozone"].setText(f"{st.ozone_du:.0f} DU")
        if st.sunlit:
            self._cells["sun"].setText(f"SUNLIT ({st.solar_elev_deg:+.0f}°)")
            self._cells["sun"].setStyleSheet("font-size:12px;color:#fcd34d;font-weight:700;font-family:Consolas,Menlo,monospace;")
        else:
            self._cells["sun"].setText(f"ECLIPSE ({st.solar_elev_deg:+.0f}°)")
            self._cells["sun"].setStyleSheet("font-size:12px;color:#a5b4fc;font-weight:700;font-family:Consolas,Menlo,monospace;")
        self._cells["utc"].setText(st.utc_dt.strftime("%Y-%m-%d %H:%M:%S UTC"))


class WordTargetGauge(QWidget):
    """Compact horizontal meter visualizing AI briefing word count vs target (default 300)."""

    def __init__(self) -> None:
        super().__init__()
        self._words = 0
        self._target = DEFAULT_TARGET_WORDS
        self.setMinimumHeight(26)
        self.setMaximumHeight(28)
        self.setMinimumWidth(140)

    def set_values(self, words: int, target: int) -> None:
        self._words = max(0, int(words))
        self._target = max(100, int(target))
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = self.width()
        h = self.height()
        pad = 2
        bar_rect = QRectF(pad, 3, w - 2 * pad, h - 6)
        max_scale = max(self._target * 1.4, float(self._words) + 20.0)

        # Background track
        p.setPen(QPen(QColor("#1f3554"), 1))
        p.setBrush(QColor("#09111d"))
        p.drawRoundedRect(bar_rect, 5, 5)

        # Sweet-spot band (target ± 13%)
        lo = (self._target * 0.87) / max_scale
        hi = (self._target * 1.13) / max_scale
        band = QRectF(
            bar_rect.left() + bar_rect.width() * lo,
            bar_rect.top() + 1,
            bar_rect.width() * (hi - lo),
            bar_rect.height() - 2,
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(16, 185, 129, 38))
        p.drawRect(band)

        # Filled progress
        if self._words > 0:
            frac = min(1.0, self._words / max_scale)
            fill_rect = QRectF(bar_rect.left() + 1, bar_rect.top() + 1, max(4.0, (bar_rect.width() - 2) * frac), bar_rect.height() - 2)
            diff = abs(self._words - self._target)
            if diff <= max(35, self._target * 0.13):
                c1, c2 = QColor("#059669"), QColor("#34d399")
            elif self._words < self._target:
                c1, c2 = QColor("#b45309"), QColor("#fbbf24")
            else:
                c1, c2 = QColor("#6d28d9"), QColor("#c084fc")
            grad = QLinearGradient(fill_rect.left(), 0, fill_rect.right(), 0)
            grad.setColorAt(0.0, c1)
            grad.setColorAt(1.0, c2)
            p.setBrush(grad)
            p.drawRoundedRect(fill_rect, 4, 4)

        # Target marker line
        tx = bar_rect.left() + bar_rect.width() * (self._target / max_scale)
        p.setPen(QPen(QColor("#f8fafc"), 1.5, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(tx, bar_rect.top()), QPointF(tx, bar_rect.bottom()))

        # Centered label
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.setPen(QColor("#f8fafc"))
        txt = f"{self._words} / {self._target} words" if self._words > 0 else f"Target: ~{self._target} words"
        p.drawText(bar_rect, Qt.AlignmentFlag.AlignCenter, txt)
        p.end()


class TelemetryDial(QWidget):
    """Custom aerospace circular arc gauge."""

    def __init__(
        self,
        title: str,
        unit: str,
        vmin: float,
        vmax: float,
        accent: str = "#38bdf8",
        fmt: str = "{:.1f}",
    ) -> None:
        super().__init__()
        self._title = title
        self._unit = unit
        self._vmin = vmin
        self._vmax = vmax
        self._value = vmin
        self._accent = QColor(accent)
        self._fmt = fmt
        self.setMinimumSize(118, 108)

    def set_value(self, val: float) -> None:
        self._value = float(val)
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        size = min(w, h) - 12
        rect = QRectF((w - size) * 0.5, 8, size, size)

        # Subtle background ring plate
        p.setPen(QPen(QColor("#1c2e48"), 1))
        p.setBrush(QColor("#0a1220"))
        p.drawEllipse(rect.adjusted(2, 2, -2, -2))

        arc_rect = rect.adjusted(9, 9, -9, -9)
        start_deg = 225.0
        span_deg = -270.0

        # Track arc
        track_pen = QPen(QColor("#1c314e"), 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(track_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(arc_rect, int(start_deg * 16), int(span_deg * 16))

        # Active arc
        frac = max(0.0, min(1.0, (self._value - self._vmin) / max(1e-6, self._vmax - self._vmin)))
        val_pen = QPen(self._accent, 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(val_pen)
        p.drawArc(arc_rect, int(start_deg * 16), int(span_deg * frac * 16))

        # Text readout
        p.setPen(QColor("#f1f5f9"))
        p.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
        p.drawText(rect.adjusted(0, -6, 0, -6), Qt.AlignmentFlag.AlignCenter, self._fmt.format(self._value))

        p.setPen(self._accent)
        p.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
        p.drawText(rect.adjusted(0, 14, 0, 14), Qt.AlignmentFlag.AlignCenter, self._unit)

        p.setPen(QColor("#93a8c3"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.drawText(QRectF(0, h - 18, w, 16), Qt.AlignmentFlag.AlignCenter, self._title.upper())
        p.end()


class AttitudeIndicator(QWidget):
    """Artificial horizon / nadir camera attitude indicator."""

    def __init__(self) -> None:
        super().__init__()
        self._pitch = 0.0
        self._roll = 0.0
        self.setMinimumSize(130, 118)

    def set_attitude(self, pitch_deg: float, roll_deg: float) -> None:
        self._pitch = float(pitch_deg)
        self._roll = float(roll_deg)
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        size = min(w, h) - 22
        cx, cy = w * 0.5, 10 + size * 0.5
        r = size * 0.5

        clip = QPainterPath()
        clip.addEllipse(QPointF(cx, cy), r, r)
        p.save()
        p.setClipPath(clip)

        p.translate(cx, cy)
        p.rotate(-self._roll)
        pitch_px = (self._pitch / 45.0) * (r * 0.7)

        sky = QLinearGradient(0, -r, 0, pitch_px)
        sky.setColorAt(0.0, QColor("#0c2d5e"))
        sky.setColorAt(1.0, QColor("#1d68a8"))
        p.fillRect(QRectF(-r * 2, -r * 2, r * 4, r * 2 + pitch_px), sky)

        ground = QLinearGradient(0, pitch_px, 0, r)
        ground.setColorAt(0.0, QColor("#3f2e1f"))
        ground.setColorAt(1.0, QColor("#1e1610"))
        p.fillRect(QRectF(-r * 2, pitch_px, r * 4, r * 2), ground)

        p.setPen(QPen(QColor("#e2e8f0"), 1.6))
        p.drawLine(QPointF(-r * 1.5, pitch_px), QPointF(r * 1.5, pitch_px))

        p.setPen(QPen(QColor(226, 232, 240, 140), 1))
        for deg in (-20, -10, 10, 20):
            yy = pitch_px - (deg / 45.0) * (r * 0.7)
            p.drawLine(QPointF(-14, yy), QPointF(14, yy))
        p.restore()

        p.setPen(QPen(QColor("#38bdf8"), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), r, r)

        # Fixed aircraft/nadir reticle
        p.setPen(QPen(QColor("#fbbf24"), 2))
        p.drawLine(QPointF(cx - 18, cy), QPointF(cx - 6, cy))
        p.drawLine(QPointF(cx + 6, cy), QPointF(cx + 18, cy))
        p.drawEllipse(QPointF(cx, cy), 2.5, 2.5)

        p.setPen(QColor("#93a8c3"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.drawText(QRectF(0, h - 18, w, 16), Qt.AlignmentFlag.AlignCenter, f"P {self._pitch:+.0f}°  R {self._roll:+.0f}°")
        p.end()


class TelemetryGraph(QWidget):
    """Dual-trace live aerospace strip chart."""

    def __init__(self, title: str, labels: tuple[str, str], colors: tuple[str, str]) -> None:
        super().__init__()
        self._title = title
        self._labels = labels
        self._colors = (QColor(colors[0]), QColor(colors[1]))
        self._s1: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)
        self._s2: deque[float] = deque(maxlen=MAX_HISTORY_POINTS)
        self.setMinimumHeight(112)

    def push(self, v1: float, v2: float) -> None:
        self._s1.append(float(v1))
        self._s2.append(float(v2))
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#09101b"))
        p.setPen(QPen(QColor("#1e2e45"), 1))
        p.drawRect(0, 0, w - 1, h - 1)

        pad_l, pad_r, pad_t, pad_b = 10, 10, 24, 10
        plot = QRectF(pad_l, pad_t, w - pad_l - pad_r, h - pad_t - pad_b)

        # Gridlines
        p.setPen(QPen(QColor("#162438"), 1, Qt.PenStyle.DotLine))
        for i in range(1, 4):
            yy = plot.top() + plot.height() * (i / 4.0)
            p.drawLine(QPointF(plot.left(), yy), QPointF(plot.right(), yy))

        # Title & legend
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.setPen(QColor("#93c5fd"))
        p.drawText(8, 15, self._title)

        def draw_series(data: deque[float], col: QColor) -> None:
            if len(data) < 2:
                return
            arr = list(data)
            mn, mx = min(arr), max(arr)
            if mx - mn < 1e-4:
                mn -= 1.0
                mx += 1.0
            step_x = plot.width() / max(1, len(arr) - 1)
            path = QPainterPath()
            for i, val in enumerate(arr):
                x = plot.left() + i * step_x
                y = plot.bottom() - ((val - mn) / (mx - mn)) * (plot.height() - 4) - 2
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            p.setPen(QPen(col, 1.8))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

        draw_series(self._s1, self._colors[0])
        draw_series(self._s2, self._colors[1])

        # Legend pills on top-right
        p.setFont(QFont("Consolas", 8))
        v1 = f"{self._s1[-1]:.2f}" if self._s1 else "—"
        v2 = f"{self._s2[-1]:.2f}" if self._s2 else "—"
        leg2 = f"{self._labels[1]}: {v2}"
        leg1 = f"{self._labels[0]}: {v1}"
        p.setPen(self._colors[1])
        p.drawText(QRectF(0, 4, w - 8, 16), Qt.AlignmentFlag.AlignRight, leg2)
        p.setPen(self._colors[0])
        p.drawText(QRectF(0, 4, w - 122, 16), Qt.AlignmentFlag.AlignRight, leg1)
        p.end()


class GroundTrackMap(QWidget):
    """Equirectangular world map with day/night shading, SGP4 ground track, and footprint."""

    def __init__(self) -> None:
        super().__init__()
        self._state: Optional[OrbitalState] = None
        self._track: list[tuple[float, float]] = []
        self.setMinimumSize(320, 175)

    def update_data(self, state: OrbitalState, track: list[tuple[float, float]]) -> None:
        self._state = state
        self._track = track
        self.update()

    def _to_xy(self, lon: float, lat: float, rect: QRectF) -> QPointF:
        x = rect.left() + ((lon + 180.0) / 360.0) * rect.width()
        y = rect.top() + ((90.0 - lat) / 180.0) * rect.height()
        return QPointF(x, y)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(4, 4, self.width() - 8, self.height() - 8)
        p.fillRect(rect, QColor("#071324"))

        # Lat/lon graticule
        p.setPen(QPen(QColor("#162c47"), 1, Qt.PenStyle.DotLine))
        for lon in range(-150, 180, 30):
            pt1 = self._to_xy(lon, 90, rect)
            pt2 = self._to_xy(lon, -90, rect)
            p.drawLine(pt1, pt2)
        for lat in range(-60, 90, 30):
            pt1 = self._to_xy(-180, lat, rect)
            pt2 = self._to_xy(180, lat, rect)
            p.drawLine(pt1, pt2)

        # Continents
        p.setPen(QPen(QColor("#2c5070"), 0.8))
        p.setBrush(QColor("#152c3f"))
        for poly in CONTINENT_POLYGONS:
            qp = QPolygonF([self._to_xy(lon, lat, rect) for lon, lat in poly])
            p.drawPolygon(qp)

        if self._state is not None:
            st = self._state
            # Day/night shadow polygon approximation (coarse vertical grid)
            sub_lat_r = math.radians(st.subsolar_lat_deg)
            sub_lon = st.subsolar_lon_deg
            night_pen = Qt.PenStyle.NoPen
            p.setPen(night_pen)
            p.setBrush(QColor(2, 6, 14, 92))
            cols = 48
            rows = 24
            cw = rect.width() / cols
            ch = rect.height() / rows
            for r in range(rows):
                lat = 90.0 - (r + 0.5) * (180.0 / rows)
                lat_r = math.radians(lat)
                for c in range(cols):
                    lon = -180.0 + (c + 0.5) * (360.0 / cols)
                    ha = math.radians(lon - sub_lon)
                    cos_z = math.sin(lat_r) * math.sin(sub_lat_r) + math.cos(lat_r) * math.cos(sub_lat_r) * math.cos(ha)
                    if cos_z < 0.0:
                        p.drawRect(QRectF(rect.left() + c * cw, rect.top() + r * ch, cw + 0.5, ch + 0.5))

            # Ground track polyline (break on antimeridian wrap)
            if len(self._track) >= 2:
                path = QPainterPath()
                prev_lon = None
                for lon, lat in self._track:
                    pt = self._to_xy(lon, lat, rect)
                    if prev_lon is None or abs(lon - prev_lon) > 180.0:
                        path.moveTo(pt)
                    else:
                        path.lineTo(pt)
                    prev_lon = lon
                p.setPen(QPen(QColor("#38bdf8"), 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)

            # Subsolar marker
            sun_pt = self._to_xy(st.subsolar_lon_deg, st.subsolar_lat_deg, rect)
            p.setPen(QPen(QColor("#f59e0b"), 1))
            p.setBrush(QColor("#fde047"))
            p.drawEllipse(sun_pt, 4.5, 4.5)

            # Satellite footprint circle (scaled visually from footprint_radius_km)
            sat_pt = self._to_xy(st.lon_deg, st.lat_deg, rect)
            fp_deg = math.degrees(st.footprint_radius_km / EARTH_RADIUS_KM)
            rx = (fp_deg / 360.0) * rect.width()
            ry = (fp_deg / 180.0) * rect.height()
            p.setPen(QPen(QColor(56, 189, 248, 175), 1.1, Qt.PenStyle.DashLine))
            p.setBrush(QColor(56, 189, 248, 36))
            p.drawEllipse(sat_pt, rx, ry)

            # Glowing satellite beacon
            rg = QRadialGradient(sat_pt, 10)
            rg.setColorAt(0.0, QColor("#e0f2fe"))
            rg.setColorAt(0.4, QColor("#c084fc"))
            rg.setColorAt(1.0, QColor(192, 132, 252, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(rg)
            p.drawEllipse(sat_pt, 10, 10)
            p.setBrush(QColor("#f8fafc"))
            p.drawEllipse(sat_pt, 3, 3)

        p.setPen(QPen(QColor("#233b5b"), 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(rect)
        p.end()


# ---------------------------------------------------------------------------
# Dialogs: Custom TLE Editor & Full Side-by-Side 300-Word Briefing Reader
# ---------------------------------------------------------------------------
class CustomTleDialog(QDialog):
    def __init__(self, name: str, line1: str, line2: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Load Custom NORAD TLE")
        self.resize(560, 260)
        lay = QVBoxLayout(self)

        form = QFormLayout()
        self.name_edit = QLineEdit(name)
        self.l1_edit = QLineEdit(line1)
        self.l2_edit = QLineEdit(line2)
        self.l1_edit.setFont(QFont("Consolas", 10))
        self.l2_edit.setFont(QFont("Consolas", 10))
        form.addRow("Satellite Name:", self.name_edit)
        form.addRow("TLE Line 1:", self.l1_edit)
        form.addRow("TLE Line 2:", self.l2_edit)
        lay.addLayout(form)

        note = QLabel("Paste a valid 2-line NORAD element set (lines starting with '1 ' and '2 ').")
        note.setStyleSheet("color:#8ca6c4;font-size:11px;")
        lay.addWidget(note)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def values(self) -> tuple[str, str, str]:
        return self.name_edit.text().strip(), self.l1_edit.text().strip(), self.l2_edit.text().strip()


class FullBriefingDialog(QDialog):
    """Spacious side-by-side reader dialog pairing the captured frame and the 300-word card briefing."""

    def __init__(self, record: BriefingRecord, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._record = record
        self._font_pt = 11
        self.setWindowTitle(
            f"Mission Briefing #{record.briefing_id:03d} — {record.state.sat_name} (Frame #{record.frame_id:04d})"
        )
        self.resize(1120, 680)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Toolbar strip
        top = QHBoxLayout()
        self.gauge = WordTargetGauge()
        self.gauge.set_values(record.word_count, record.target_words)
        self.gauge.setFixedWidth(220)
        top.addWidget(self.gauge)
        top.addStretch(1)

        btn_minus = QPushButton("A−")
        btn_plus = QPushButton("A+")
        btn_copy = QPushButton("Copy Text")
        btn_save_html = QPushButton("Save HTML…")
        btn_save_txt = QPushButton("Save TXT…")
        btn_close = QPushButton("Close")
        for b in (btn_minus, btn_plus, btn_copy, btn_save_html, btn_save_txt, btn_close):
            b.setObjectName("compactBtn")
            top.addWidget(b)
        root.addLayout(top)

        # Split view: snapshot left, spacious briefing cards right
        split = QSplitter(Qt.Orientation.Horizontal)
        img_panel = QFrame()
        img_panel.setStyleSheet("background-color:#070d17;border:1px solid #1e314d;border-radius:6px;")
        ilay = QVBoxLayout(img_panel)
        img_lbl = QLabel()
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if record.image is not None:
            pix = QPixmap.fromImage(record.image).scaled(
                440, 440, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            img_lbl.setPixmap(pix)
        else:
            img_lbl.setText("No Snapshot Attached")
        cap_lbl = QLabel(
            f"<b>{html.escape(record.state.sat_name)}</b><br/>"
            f"Frame #{record.frame_id:04d} · {record.state.utc_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}<br/>"
            f"Model: {html.escape(record.model_id)} ({html.escape(record.endpoint)})"
        )
        cap_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cap_lbl.setStyleSheet("color:#93c5fd;font-size:11px;padding:6px;")
        ilay.addWidget(img_lbl, 1)
        ilay.addWidget(cap_lbl)

        self.browser = QTextBrowser()
        self.browser.setObjectName("briefingView")
        self.browser.setOpenExternalLinks(False)
        self.browser.setHtml(render_briefing_html(record, self._font_pt))

        split.addWidget(img_panel)
        split.addWidget(self.browser)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        root.addWidget(split, 1)

        btn_minus.clicked.connect(lambda: self._zoom(-1))
        btn_plus.clicked.connect(lambda: self._zoom(+1))
        btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(record.raw_text))
        btn_save_html.clicked.connect(self._save_html)
        btn_save_txt.clicked.connect(self._save_txt)
        btn_close.clicked.connect(self.accept)

    def _zoom(self, delta: int) -> None:
        self._font_pt = max(8, min(16, self._font_pt + delta))
        self.browser.setHtml(render_briefing_html(self._record, self._font_pt))

    def _save_html(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Briefing HTML", f"mission_briefing_{self._record.briefing_id:03d}.html", "HTML (*.html)"
        )
        if path:
            Path(path).write_text(render_briefing_html(self._record, 11), encoding="utf-8")

    def _save_txt(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Briefing TXT", f"mission_briefing_{self._record.briefing_id:03d}.txt", "Text (*.txt)"
        )
        if path:
            Path(path).write_text(self._record.raw_text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Upgraded 300-Word Gemini AI Briefing Dock Panel
# ---------------------------------------------------------------------------
class BriefingViewerWidget(QWidget):
    """Rich interactive 300-word Gemini AI analyst panel with cards, zoom, gauge, and history."""

    analyze_requested = pyqtSignal()
    pause_toggled = pyqtSignal(bool)
    models_refresh_requested = pyqtSignal(str)
    ai_interval_changed = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self._font_pt = 10
        self._view_mode = "cards"  # "cards" or "plain"
        self._history: list[BriefingRecord] = []
        self._current_record: Optional[BriefingRecord] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # --- Compact API Config Group ---
        cfg_box = QGroupBox("Gemini API Key & Endpoint")
        cfg_lay = QVBoxLayout(cfg_box)
        cfg_lay.setSpacing(5)
        cfg_lay.setContentsMargins(8, 10, 8, 8)

        key_row = QHBoxLayout()
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("Paste Gemini API key (kept strictly in memory)")
        self.show_key_btn = QPushButton("Show")
        self.show_key_btn.setObjectName("compactBtn")
        self.show_key_btn.setCheckable(True)
        self.show_key_btn.toggled.connect(self._toggle_key_visibility)
        key_row.addWidget(self.api_key_edit, 1)
        key_row.addWidget(self.show_key_btn)
        cfg_lay.addLayout(key_row)

        model_row = QHBoxLayout()
        model_lbl = QLabel("Model:")
        model_lbl.setStyleSheet("color:#93a8c3;")
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems(DEFAULT_GEMINI_MODELS)
        self.refresh_models_btn = QPushButton("Models")
        self.refresh_models_btn.setObjectName("compactBtn")
        self.refresh_models_btn.setToolTip("Query active Gemini models enabled for this API key")
        self.refresh_models_btn.clicked.connect(
            lambda: self.models_refresh_requested.emit(self.api_key_edit.text().strip())
        )
        model_row.addWidget(model_lbl)
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(self.refresh_models_btn)
        cfg_lay.addLayout(model_row)

        ep_row = QHBoxLayout()
        ep_lbl = QLabel("API:")
        ep_lbl.setStyleSheet("color:#93a8c3;")
        self.api_mode_combo = QComboBox()
        self.api_mode_combo.addItem("Auto (Interactions → GenerateContent)", "auto")
        self.api_mode_combo.addItem("Interactions API", "interactions")
        self.api_mode_combo.addItem("GenerateContent API", "generate_content")
        w_lbl = QLabel("Words:")
        w_lbl.setStyleSheet("color:#93a8c3;")
        self.target_words_spin = QSpinBox()
        self.target_words_spin.setRange(150, 600)
        self.target_words_spin.setSingleStep(25)
        self.target_words_spin.setValue(DEFAULT_TARGET_WORDS)
        self.target_words_spin.setFixedWidth(64)
        self.target_words_spin.valueChanged.connect(self._on_target_changed)
        ep_row.addWidget(ep_lbl)
        ep_row.addWidget(self.api_mode_combo, 1)
        ep_row.addWidget(w_lbl)
        ep_row.addWidget(self.target_words_spin)
        cfg_lay.addLayout(ep_row)

        root.addWidget(cfg_box)

        # --- Action & Countdown Strip ---
        ctrl_row = QHBoxLayout()
        self.status_led = QLabel("●")
        self.status_led.setFixedWidth(14)
        self.status_led.setStyleSheet("color:#64748b;font-size:13px;")
        self.status_lbl = QLabel("NO KEY" if HAS_GENAI else "NO SDK")
        self.status_lbl.setStyleSheet("color:#93a8c3;font-size:11px;font-weight:700;")

        self.analyze_btn = QPushButton("Analyze Now")
        self.analyze_btn.setObjectName("aiBtn")
        self.analyze_btn.clicked.connect(self.analyze_requested.emit)

        self.pause_ai_btn = QPushButton("Pause AI")
        self.pause_ai_btn.setObjectName("compactBtn")
        self.pause_ai_btn.setCheckable(True)
        self.pause_ai_btn.toggled.connect(self._on_pause_toggled)

        ctrl_row.addWidget(self.status_led)
        ctrl_row.addWidget(self.status_lbl)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.pause_ai_btn)
        ctrl_row.addWidget(self.analyze_btn)
        root.addLayout(ctrl_row)

        self.ai_progress = QProgressBar()
        self.ai_progress.setObjectName("aiBar")
        self.ai_progress.setRange(0, DEFAULT_AI_INTERVAL_SEC)
        self.ai_progress.setValue(0)
        self.ai_progress.setFormat("Next AI briefing in 05:00")
        root.addWidget(self.ai_progress)

        # --- Rich 300-Word Response Meta & Controls Bar ---
        meta_bar = QFrame()
        meta_bar.setObjectName("briefingMetaBar")
        mlay = QVBoxLayout(meta_bar)
        mlay.setContentsMargins(6, 5, 6, 5)
        mlay.setSpacing(5)

        row1 = QHBoxLayout()
        self.word_gauge = WordTargetGauge()
        self.word_gauge.set_values(0, DEFAULT_TARGET_WORDS)
        self.history_combo = QComboBox()
        self.history_combo.setMinimumWidth(120)
        self.history_combo.addItem("History (0)")
        self.history_combo.currentIndexChanged.connect(self._on_history_selected)
        row1.addWidget(self.word_gauge, 1)
        row1.addWidget(self.history_combo)
        mlay.addLayout(row1)

        row2 = QHBoxLayout()
        self.cards_btn = QPushButton("Cards")
        self.plain_btn = QPushButton("Plain")
        self.cards_btn.setCheckable(True)
        self.plain_btn.setCheckable(True)
        self.cards_btn.setChecked(True)
        self.zoom_out_btn = QPushButton("A−")
        self.zoom_in_btn = QPushButton("A+")
        self.copy_btn = QPushButton("Copy")
        self.popout_btn = QPushButton("Pop Out")
        self.save_btn = QPushButton("Save…")
        for b in (
            self.cards_btn,
            self.plain_btn,
            self.zoom_out_btn,
            self.zoom_in_btn,
            self.copy_btn,
            self.popout_btn,
            self.save_btn,
        ):
            b.setObjectName("compactBtn")
            row2.addWidget(b)
        mlay.addLayout(row2)
        root.addWidget(meta_bar)

        self.cards_btn.clicked.connect(lambda: self._set_mode("cards"))
        self.plain_btn.clicked.connect(lambda: self._set_mode("plain"))
        self.zoom_out_btn.clicked.connect(lambda: self._zoom(-1))
        self.zoom_in_btn.clicked.connect(lambda: self._zoom(+1))
        self.copy_btn.clicked.connect(self._copy_current)
        self.popout_btn.clicked.connect(self._open_popout)
        self.save_btn.clicked.connect(self._save_current)

        # --- Rich HTML Briefing Viewer ---
        self.browser = QTextBrowser()
        self.browser.setObjectName("briefingView")
        self.browser.setOpenExternalLinks(False)
        self.browser.setHtml(
            render_placeholder_html(
                "300-Word AI Mission Briefing Console",
                "Awaiting Gemini API key & orbital snapshot analysis",
                "Paste your **Gemini API key** above and press **Analyze Now** (or let the 5-minute loop run automatically). "
                "Responses render as color-coded **Weather**, **Gravity & Orbit**, and **Ozone & UV** briefing cards with "
                "word-target metering, zoom controls, and a side-by-side **Pop Out** reader.",
                self._font_pt,
            )
        )
        root.addWidget(self.browser, 1)

        if not HAS_GENAI:
            self.set_status("Install google-genai", "#f43f5e")
            self.analyze_btn.setEnabled(False)
            self.refresh_models_btn.setEnabled(False)

    def _toggle_key_visibility(self, checked: bool) -> None:
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password)
        self.show_key_btn.setText("Hide" if checked else "Show")

    def _on_pause_toggled(self, checked: bool) -> None:
        self.pause_ai_btn.setText("Resume AI" if checked else "Pause AI")
        self.pause_toggled.emit(checked)

    def _on_target_changed(self, val: int) -> None:
        words = self._current_record.word_count if self._current_record else 0
        self.word_gauge.set_values(words, val)

    def _set_mode(self, mode: str) -> None:
        self._view_mode = mode
        self.cards_btn.setChecked(mode == "cards")
        self.plain_btn.setChecked(mode == "plain")
        self._refresh_view()

    def _zoom(self, delta: int) -> None:
        self._font_pt = max(8, min(15, self._font_pt + delta))
        self._refresh_view()

    def _refresh_view(self) -> None:
        if self._current_record is None:
            return
        if self._view_mode == "cards":
            self.browser.setHtml(render_briefing_html(self._current_record, self._font_pt))
        else:
            esc = html.escape(self._current_record.raw_text).replace("\n", "<br/>")
            self.browser.setHtml(
                f'<html><body style="background-color:#080f1a;color:#e2e8f0;'
                f'font-family:Consolas,Menlo,monospace;font-size:{self._font_pt}pt;'
                f'line-height:145%;padding:10px;">{esc}</body></html>'
            )

    def _on_history_selected(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._history):
            return
        # History stored newest-first
        rec = self._history[idx]
        self._current_record = rec
        self.word_gauge.set_values(rec.word_count, rec.target_words)
        self._refresh_view()

    def _copy_current(self) -> None:
        if self._current_record is None:
            return
        QApplication.clipboard().setText(self._current_record.raw_text)
        self.set_status("Copied!", "#34d399")

    def _open_popout(self) -> None:
        if self._current_record is None:
            QMessageBox.information(self, "No Briefing Yet", "Run an AI analysis first to open the full reader.")
            return
        dlg = FullBriefingDialog(self._current_record, self)
        dlg.exec()

    def _save_current(self) -> None:
        if self._current_record is None:
            return
        rec = self._current_record
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save AI Mission Briefing",
            f"mission_briefing_{rec.briefing_id:03d}.html",
            "HTML Dashboard (*.html);;Plain Text (*.txt)",
        )
        if not path:
            return
        if selected_filter.startswith("HTML") or path.lower().endswith(".html"):
            Path(path).write_text(render_briefing_html(rec, 11), encoding="utf-8")
        else:
            Path(path).write_text(rec.raw_text, encoding="utf-8")

    # Public getters & updates
    def api_key(self) -> str:
        return self.api_key_edit.text().strip()

    def selected_model(self) -> str:
        return normalize_model_id(self.model_combo.currentText())

    def api_mode(self) -> str:
        return str(self.api_mode_combo.currentData() or "auto")

    def target_words(self) -> int:
        return int(self.target_words_spin.value())

    def set_status(self, text: str, color: str = "#93c5fd") -> None:
        self.status_led.setStyleSheet(f"color:{color};font-size:13px;")
        self.status_lbl.setText(text.upper())
        self.status_lbl.setStyleSheet(f"color:{color};font-size:11px;font-weight:700;")

    def set_models(self, models: list[str]) -> None:
        if not models:
            return
        current = self.selected_model()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if current in models:
            self.model_combo.setCurrentText(current)
        else:
            self.model_combo.setCurrentIndex(0)
        self.model_combo.blockSignals(False)

    def update_countdown(self, remaining_sec: int, total_sec: int, paused: bool) -> None:
        self.ai_progress.setRange(0, max(1, total_sec))
        self.ai_progress.setValue(max(0, total_sec - remaining_sec))
        mm, ss = divmod(max(0, remaining_sec), 60)
        if paused:
            self.ai_progress.setFormat(f"AI Loop Paused ({mm:02d}:{ss:02d})")
        else:
            self.ai_progress.setFormat(f"Next 300-word AI briefing in {mm:02d}:{ss:02d}")

    def show_briefing(self, record: BriefingRecord) -> None:
        self._history.insert(0, record)
        if len(self._history) > MAX_BRIEFING_HISTORY:
            self._history = self._history[:MAX_BRIEFING_HISTORY]
        self._current_record = record

        self.history_combo.blockSignals(True)
        self.history_combo.clear()
        for r in self._history:
            self.history_combo.addItem(
                f"#{r.briefing_id:02d} · F{r.frame_id:04d} · {r.word_count}w ({r.generated_utc.strftime('%H:%M')})"
            )
        self.history_combo.setCurrentIndex(0)
        self.history_combo.blockSignals(False)

        self.word_gauge.set_values(record.word_count, record.target_words)
        self._refresh_view()
        self.set_status(f"OK · {record.endpoint.split()[0]}", "#34d399")

    def show_error(self, message: str) -> None:
        self.set_status("ERROR", "#fb7185")
        self.browser.setHtml(
            f"""
            <html><body style="background-color:#080f1a;font-family:Segoe UI,Arial,sans-serif;padding:10px;">
              <table width="100%" cellspacing="0" cellpadding="10" style="background-color:#231018;border:1px solid #9f1239;border-left:4px solid #f43f5e;">
                <tr>
                  <td>
                    <div style="color:#fda4af;font-weight:bold;font-size:{self._font_pt + 1}pt;margin-bottom:4px;">
                      Gemini Briefing Request Failed
                    </div>
                    <div style="color:#fecdd3;font-size:{max(8, self._font_pt - 1)}pt;line-height:145%;">
                      {html.escape(message)}
                    </div>
                    <div style="color:#cbd5e1;font-size:{max(8, self._font_pt - 2)}pt;margin-top:8px;">
                      Tip: Click <b>Models</b> to list active models on your API key, or upgrade the SDK with
                      <span style="font-family:Consolas,monospace;color:#7dd3fc;">pip install -U google-genai</span>.
                    </div>
                  </td>
                </tr>
              </table>
            </body></html>
            """
        )


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------
class OrbitalEarthStudio(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Orbital Earth Studio — Skyfield + PyQt6 + Gemini 300-Word Mission Control")
        self.resize(1540, 940)

        self.engine = SkyfieldEngine()
        self.renderer = EarthRenderer()
        self.pool = QThreadPool.globalInstance()
        self.pool.setMaxThreadCount(4)

        self._shutting_down = False
        self._frame_counter = 0
        self._briefing_counter = 0
        self._capture_busy = False
        self._ai_busy = False
        self._loop_paused = False
        self._ai_paused = False

        self._capture_interval = DEFAULT_CAPTURE_INTERVAL_SEC
        self._ai_interval = DEFAULT_AI_INTERVAL_SEC
        self._capture_remaining = DEFAULT_CAPTURE_INTERVAL_SEC
        self._ai_remaining = DEFAULT_AI_INTERVAL_SEC

        self._captures: list[CaptureRecord] = []
        self._selected_capture: Optional[CaptureRecord] = None
        self._save_dir = Path.cwd() / "orbital_captures"
        self._autosave_enabled = True
        self._last_state: Optional[OrbitalState] = None

        self._build_central_viewport()
        self._build_docks()
        self._build_toolbar_and_menus()
        self._build_kpi_bar()
        self._build_status_bar()

        # 1-second mission heartbeat timer
        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._on_mission_tick)
        self._tick_timer.start(1000)

        # Initial live telemetry propagation & instant startup Frame #0001
        self._refresh_telemetry_and_map()
        QTimer.singleShot(150, self.capture_now)

    # ---- UI Construction ----
    def _build_central_viewport(self) -> None:
        central = QWidget()
        v = QVBoxLayout(central)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)

        self.kpi_bar = KpiHeaderBar()
        v.addWidget(self.kpi_bar)

        # Frame header strip above viewport
        vhdr = QHBoxLayout()
        self.viewport_title = QLabel("ORBITAL OPTICAL VIEWPORT")
        self.viewport_title.setStyleSheet("color:#7dd3fc;font-weight:700;font-size:11px;letter-spacing:0.9px;")
        self.source_badge = QLabel("3D RAY-SPHERE RENDERER")
        self.source_badge.setStyleSheet(
            "background-color:#132a45;color:#7dd3fc;border:1px solid #285180;border-radius:4px;padding:2px 8px;font-size:10px;font-weight:700;"
        )
        self.frame_info_lbl = QLabel("Frame #0000")
        self.frame_info_lbl.setStyleSheet("color:#93a8c3;font-size:11px;font-family:Consolas,monospace;")
        vhdr.addWidget(self.viewport_title)
        vhdr.addWidget(self.source_badge)
        vhdr.addStretch(1)
        vhdr.addWidget(self.frame_info_lbl)
        v.addLayout(vhdr)

        # Resizable Earth image display
        frame = QFrame()
        frame.setStyleSheet("background-color:#040810;border:1px solid #1d324d;border-radius:8px;")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(6, 6, 6, 6)
        self.image_label = QLabel("Initializing Skyfield SGP4 & 3D Earth renderer…")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(420, 380)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        fl.addWidget(self.image_label, 1)
        v.addWidget(frame, 1)

        # Capture sequencer progress bar
        self.capture_progress = QProgressBar()
        self.capture_progress.setRange(0, self._capture_interval)
        self.capture_progress.setValue(0)
        self.capture_progress.setFormat("Next orbital capture in 10:00")
        v.addWidget(self.capture_progress)

        self.setCentralWidget(central)

    def _build_kpi_bar(self) -> None:
        # Attached inside central widget above viewport
        pass

    def _build_docks(self) -> None:
        self.setDockOptions(
            QMainWindow.DockOption.AllowTabbedDocks
            | QMainWindow.DockOption.AllowNestedDocks
            | QMainWindow.DockOption.AnimatedDocks
        )

        # 1. Dials Dock (Left)
        self.dock_dials = QDockWidget("Dials & Attitude", self)
        self.dock_dials.setObjectName("dock_dials")
        dials_scroll = QScrollArea()
        dials_scroll.setWidgetResizable(True)
        dials_w = QWidget()
        dg = QGridLayout(dials_w)
        dg.setContentsMargins(6, 6, 6, 6)
        dg.setSpacing(6)
        self.dial_alt = TelemetryDial("Altitude", "km", 200, 1200, "#38bdf8", "{:.0f}")
        self.dial_spd = TelemetryDial("Velocity", "km/s", 6.5, 8.2, "#7dd3fc", "{:.2f}")
        self.dial_grav = TelemetryDial("Orbital g", "m/s²", 6.5, 9.9, "#c084fc", "{:.2f}")
        self.dial_ozone = TelemetryDial("Ozone O₃", "DU", 120, 460, "#34d399", "{:.0f}")
        self.dial_sol = TelemetryDial("Solar Elev", "deg", -90, 90, "#fbbf24", "{:+.0f}")
        self.dial_uv = TelemetryDial("UV Index", "est", 0, 16, "#fb7185", "{:.1f}")
        self.attitude_ind = AttitudeIndicator()
        dg.addWidget(self.dial_alt, 0, 0)
        dg.addWidget(self.dial_spd, 0, 1)
        dg.addWidget(self.dial_grav, 1, 0)
        dg.addWidget(self.dial_ozone, 1, 1)
        dg.addWidget(self.dial_sol, 2, 0)
        dg.addWidget(self.dial_uv, 2, 1)
        dg.addWidget(self.attitude_ind, 3, 0, 1, 2)
        dials_scroll.setWidget(dials_w)
        self.dock_dials.setWidget(dials_scroll)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_dials)

        # 2. Ground Track Dock (Left, tabbed with Dials initially)
        self.dock_map = QDockWidget("Ground Track", self)
        self.dock_map.setObjectName("dock_map")
        map_w = QWidget()
        ml = QVBoxLayout(map_w)
        ml.setContentsMargins(6, 6, 6, 6)
        self.ground_map = GroundTrackMap()
        self.map_legend = QLabel("Cyan: SGP4 Orbit  ·  Dashed Ring: Footprint  ·  Yellow: Subsolar Point")
        self.map_legend.setStyleSheet("color:#8ca6c4;font-size:10px;")
        ml.addWidget(self.ground_map, 1)
        ml.addWidget(self.map_legend)
        self.dock_map.setWidget(map_w)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_map)
        self.tabifyDockWidget(self.dock_dials, self.dock_map)

        # 3. Graphs Dock (Left, tabbed)
        self.dock_graphs = QDockWidget("Graphs & Telemetry", self)
        self.dock_graphs.setObjectName("dock_graphs")
        gw = QWidget()
        gl = QVBoxLayout(gw)
        gl.setContentsMargins(6, 6, 6, 6)
        gl.setSpacing(6)
        self.graph_orb = TelemetryGraph("ORBITAL ALTITUDE & SPEED", ("ALT km", "VEL km/s"), ("#38bdf8", "#fbbf24"))
        self.graph_grav = TelemetryGraph("GRAVITY & GEOPOTENTIAL", ("g m/s²", "Δg mGal"), ("#c084fc", "#f472b6"))
        self.graph_atmo = TelemetryGraph("OZONE & UV ESTIMATE", ("O₃ DU", "UV"), ("#34d399", "#fb7185"))
        self.telem_table = QTableWidget(6, 2)
        self.telem_table.setHorizontalHeaderLabels(["Metric", "Live Value"])
        self.telem_table.verticalHeader().setVisible(False)
        self.telem_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.telem_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.telem_table.setFixedHeight(156)
        gl.addWidget(self.graph_orb)
        gl.addWidget(self.graph_grav)
        gl.addWidget(self.graph_atmo)
        gl.addWidget(self.telem_table)
        self.dock_graphs.setWidget(gw)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_graphs)
        self.tabifyDockWidget(self.dock_map, self.dock_graphs)
        self.dock_dials.raise_()

        # 4. Gemini AI 300-Word Mission Briefing Dock (Right — prominent width!)
        self.dock_ai = QDockWidget("Gemini AI · 300-Word Briefing", self)
        self.dock_ai.setObjectName("dock_ai")
        self.briefing_widget = BriefingViewerWidget()
        self.briefing_widget.analyze_requested.connect(self.analyze_now)
        self.briefing_widget.pause_toggled.connect(self._set_ai_paused)
        self.briefing_widget.models_refresh_requested.connect(self._refresh_models)
        self.dock_ai.setWidget(self.briefing_widget)
        self.dock_ai.setMinimumWidth(420)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_ai)

        # 5. Optics & Sequencer Dock (Right, tabbed with AI so AI stays uncluttered)
        self.dock_optics = QDockWidget("Optics & Sequencer", self)
        self.dock_optics.setObjectName("dock_optics")
        opt_scroll = QScrollArea()
        opt_scroll.setWidgetResizable(True)
        opt_w = QWidget()
        ol = QVBoxLayout(opt_w)
        ol.setContentsMargins(6, 6, 6, 6)
        ol.setSpacing(6)

        proj_box = QGroupBox("Projection & Camera Attitude")
        pf = QFormLayout(proj_box)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Full-Disk Orbital Globe", "globe")
        self.mode_combo.addItem("LEO Horizon Perspective", "perspective")
        self.res_spin = QSpinBox()
        self.res_spin.setRange(320, 960)
        self.res_spin.setSingleStep(40)
        self.res_spin.setValue(640)
        self.fov_slider = QSlider(Qt.Orientation.Horizontal)
        self.fov_slider.setRange(25, 100)
        self.fov_slider.setValue(52)
        self.pitch_slider = QSlider(Qt.Orientation.Horizontal)
        self.pitch_slider.setRange(-45, 45)
        self.pitch_slider.setValue(0)
        self.roll_slider = QSlider(Qt.Orientation.Horizontal)
        self.roll_slider.setRange(-45, 45)
        self.roll_slider.setValue(0)
        self.yaw_slider = QSlider(Qt.Orientation.Horizontal)
        self.yaw_slider.setRange(-90, 90)
        self.yaw_slider.setValue(0)
        self.exp_slider = QSlider(Qt.Orientation.Horizontal)
        self.exp_slider.setRange(60, 160)
        self.exp_slider.setValue(108)
        for sld in (self.pitch_slider, self.roll_slider):
            sld.valueChanged.connect(self._sync_attitude_indicator)
        pf.addRow("Mode:", self.mode_combo)
        pf.addRow("Resolution (px):", self.res_spin)
        pf.addRow("Camera FOV (°):", self.fov_slider)
        pf.addRow("Pitch (°):", self.pitch_slider)
        pf.addRow("Roll (°):", self.roll_slider)
        pf.addRow("Yaw (°):", self.yaw_slider)
        pf.addRow("Exposure (%):", self.exp_slider)
        ol.addWidget(proj_box)

        lyr_box = QGroupBox("Atmospheric & Analytical Layers")
        ll = QVBoxLayout(lyr_box)
        self.chk_clouds = QCheckBox("Dynamic Cloud Deck")
        self.chk_clouds.setChecked(True)
        self.chk_lights = QCheckBox("Night-Side City Lights")
        self.chk_lights.setChecked(True)
        self.chk_ozone = QCheckBox("Ozone Layer (O₃ Dobson Units)")
        self.chk_gravity = QCheckBox("Gravity Anomaly Proxy (mGal)")
        self.chk_hud = QCheckBox("HUD Reticle & Telemetry Overlay")
        self.chk_hud.setChecked(True)
        for c in (self.chk_clouds, self.chk_lights, self.chk_ozone, self.chk_gravity, self.chk_hud):
            ll.addWidget(c)
        ol.addWidget(lyr_box)

        src_box = QGroupBox("Image Source & Sequencer Intervals")
        sf = QFormLayout(src_box)
        self.img_src_combo = QComboBox()
        self.img_src_combo.addItem("3D Ray-Sphere Renderer", "renderer")
        self.img_src_combo.addItem("Optional Live HTTP Image URL", "url")
        self.live_url_edit = QLineEdit()
        self.live_url_edit.setPlaceholderText("https://.../earth_latest.png")
        self.cap_interval_spin = QSpinBox()
        self.cap_interval_spin.setRange(15, 3600)
        self.cap_interval_spin.setValue(DEFAULT_CAPTURE_INTERVAL_SEC)
        self.cap_interval_spin.valueChanged.connect(self._on_capture_interval_changed)
        self.ai_interval_spin = QSpinBox()
        self.ai_interval_spin.setRange(30, 3600)
        self.ai_interval_spin.setValue(DEFAULT_AI_INTERVAL_SEC)
        self.ai_interval_spin.valueChanged.connect(self._on_ai_interval_changed)
        self.autosave_chk = QCheckBox("Auto-save appending pictures & logs")
        self.autosave_chk.setChecked(True)
        self.autosave_chk.toggled.connect(lambda on: setattr(self, "_autosave_enabled", on))
        sf.addRow("Image Source:", self.img_src_combo)
        sf.addRow("Live HTTP URL:", self.live_url_edit)
        sf.addRow("Capture Interval (s):", self.cap_interval_spin)
        sf.addRow("AI Interval (s):", self.ai_interval_spin)
        sf.addRow("", self.autosave_chk)
        ol.addWidget(src_box)

        btn_tex = QPushButton("Load Custom Earth Texture…")
        btn_tex.clicked.connect(self._load_custom_texture)
        ol.addWidget(btn_tex)
        ol.addStretch(1)

        opt_scroll.setWidget(opt_w)
        self.dock_optics.setWidget(opt_scroll)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_optics)
        self.tabifyDockWidget(self.dock_ai, self.dock_optics)
        self.dock_ai.raise_()

        # 6. Filmstrip Archive Dock (Bottom)
        self.dock_archive = QDockWidget("Capture Filmstrip Archive", self)
        self.dock_archive.setObjectName("dock_archive")
        aw = QWidget()
        al = QHBoxLayout(aw)
        al.setContentsMargins(6, 4, 6, 4)
        self.filmstrip = QListWidget()
        self.filmstrip.setViewMode(QListWidget.ViewMode.IconMode)
        self.filmstrip.setFlow(QListWidget.Flow.LeftToRight)
        self.filmstrip.setWrapping(False)
        self.filmstrip.setIconSize(QSize(96, 96))
        self.filmstrip.setFixedHeight(132)
        self.filmstrip.setMovement(QListWidget.Movement.Static)
        self.filmstrip.currentRowChanged.connect(self._on_filmstrip_selected)

        ab = QVBoxLayout()
        btn_save_sel = QPushButton("Save Selected…")
        btn_export_csv = QPushButton("Export CSV Log…")
        btn_dir = QPushButton("Set Save Dir…")
        btn_save_sel.clicked.connect(self._save_selected_frame)
        btn_export_csv.clicked.connect(self._export_csv_log)
        btn_dir.clicked.connect(self._choose_save_dir)
        ab.addWidget(btn_save_sel)
        ab.addWidget(btn_export_csv)
        ab.addWidget(btn_dir)
        ab.addStretch(1)

        al.addWidget(self.filmstrip, 1)
        al.addLayout(ab)
        self.dock_archive.setWidget(aw)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_archive)

        # Balance initial dock sizes cleanly
        self.resizeDocks([self.dock_dials, self.dock_ai], [285, 480], Qt.Orientation.Horizontal)

    def _build_toolbar_and_menus(self) -> None:
        # Menus
        mb = self.menuBar()
        m_file = mb.addMenu("&File")
        act_tex = QAction("Load Custom Earth Texture…", self)
        act_tex.triggered.connect(self._load_custom_texture)
        act_dir = QAction("Set Auto-Save Folder…", self)
        act_dir.triggered.connect(self._choose_save_dir)
        act_csv = QAction("Export CSV Log…", self)
        act_csv.triggered.connect(self._export_csv_log)
        act_exit = QAction("Exit", self)
        act_exit.triggered.connect(self.close)
        m_file.addActions([act_tex, act_dir, act_csv])
        m_file.addSeparator()
        m_file.addAction(act_exit)

        m_panels = mb.addMenu("&Panels")
        for dock in (
            self.dock_dials,
            self.dock_map,
            self.dock_graphs,
            self.dock_ai,
            self.dock_optics,
            self.dock_archive,
        ):
            m_panels.addAction(dock.toggleViewAction())

        m_ai = mb.addMenu("&AI Briefing")
        act_an = QAction("Analyze Current Frame Now", self)
        act_an.triggered.connect(self.analyze_now)
        act_pop = QAction("Open Pop-Out Full Briefing Reader", self)
        act_pop.triggered.connect(self.briefing_widget._open_popout)
        m_ai.addActions([act_an, act_pop])

        m_help = mb.addMenu("&Help")
        act_about = QAction("About & Scientific Disclaimer", self)
        act_about.triggered.connect(self._show_about)
        m_help.addAction(act_about)

        # Toolbar
        tb = QToolBar("Mission Controls")
        tb.setMovable(False)
        self.addToolBar(tb)

        sat_lbl = QLabel(" Spacecraft: ")
        sat_lbl.setStyleSheet("color:#93c5fd;font-weight:700;")
        tb.addWidget(sat_lbl)

        self.sat_combo = QComboBox()
        self.sat_combo.addItems(self.engine.satellite_names())
        self.sat_combo.currentTextChanged.connect(self._on_satellite_changed)
        tb.addWidget(self.sat_combo)

        btn_tle = QPushButton("Refresh Live TLE")
        btn_tle.clicked.connect(self._refresh_live_tle)
        tb.addWidget(btn_tle)

        btn_custom = QPushButton("Custom TLE…")
        btn_custom.clicked.connect(self._open_custom_tle)
        tb.addWidget(btn_custom)

        tb.addSeparator()

        self.btn_capture = QPushButton("Capture Now")
        self.btn_capture.setObjectName("primaryBtn")
        self.btn_capture.clicked.connect(self.capture_now)
        tb.addWidget(self.btn_capture)

        self.btn_pause_loop = QPushButton("Pause Loop")
        self.btn_pause_loop.setCheckable(True)
        self.btn_pause_loop.toggled.connect(self._on_loop_pause_toggled)
        tb.addWidget(self.btn_pause_loop)

        btn_ai = QPushButton("Analyze Now")
        btn_ai.setObjectName("aiBtn")
        btn_ai.clicked.connect(self.analyze_now)
        tb.addWidget(btn_ai)

        tb.addSeparator()
        for label, dock in (
            ("Dials", self.dock_dials),
            ("Map", self.dock_map),
            ("Graphs", self.dock_graphs),
            ("Gemini AI", self.dock_ai),
            ("Optics", self.dock_optics),
            ("Archive", self.dock_archive),
        ):
            act = dock.toggleViewAction()
            act.setText(label)
            tb.addAction(act)

    def _build_status_bar(self) -> None:
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.status_msg = QLabel("Ready — Skyfield SGP4 active")
        self.save_dir_lbl = QLabel(f"Auto-save: {self._save_dir}")
        self.save_dir_lbl.setStyleSheet("color:#6c88a8;")
        sb.addWidget(self.status_msg, 1)
        sb.addPermanentWidget(self.save_dir_lbl)

    # ---- Periodic Mission Loop ----
    def _on_mission_tick(self) -> None:
        if self._shutting_down:
            return
        self._refresh_telemetry_and_map()

        if not self._loop_paused and not self._capture_busy:
            self._capture_remaining -= 1
            if self._capture_remaining <= 0:
                self._capture_remaining = self._capture_interval
                self.capture_now()
        mm, ss = divmod(max(0, self._capture_remaining), 60)
        self.capture_progress.setRange(0, max(1, self._capture_interval))
        self.capture_progress.setValue(max(0, self._capture_interval - self._capture_remaining))
        if self._loop_paused:
            self.capture_progress.setFormat(f"Capture Loop Paused ({mm:02d}:{ss:02d})")
        else:
            self.capture_progress.setFormat(f"Next orbital capture in {mm:02d}:{ss:02d}")

        if not self._ai_paused and not self._ai_busy:
            if self.briefing_widget.api_key() and HAS_GENAI:
                self._ai_remaining -= 1
                if self._ai_remaining <= 0:
                    self._ai_remaining = self._ai_interval
                    self.analyze_now()
        self.briefing_widget.update_countdown(self._ai_remaining, self._ai_interval, self._ai_paused)

    def _refresh_telemetry_and_map(self) -> None:
        try:
            st = self.engine.propagate_now()
        except Exception as exc:
            self.status_msg.setText(f"Propagation error: {exc}")
            return
        self._last_state = st

        self.kpi_bar.update_state(st, self._frame_counter)
        self.dial_alt.set_value(st.alt_km)
        self.dial_spd.set_value(st.speed_kms)
        self.dial_grav.set_value(st.orbital_g_ms2)
        self.dial_ozone.set_value(st.ozone_du)
        self.dial_sol.set_value(st.solar_elev_deg)
        self.dial_uv.set_value(st.uv_index_est)

        self.graph_orb.push(st.alt_km, st.speed_kms)
        self.graph_grav.push(st.orbital_g_ms2, st.gravity_anomaly_mgal)
        self.graph_atmo.push(st.ozone_du, st.uv_index_est)

        rows = [
            ("Period", f"{st.period_min:.2f} min"),
            ("Heading", f"{st.heading_deg:.1f}°"),
            ("Footprint Radius", f"{st.footprint_radius_km:.0f} km"),
            ("Surface g₀ / %", f"{st.surface_g_ms2:.3f} m/s² ({st.freefall_pct_of_surface:.1f}%)"),
            ("Solar Flux", f"{st.solar_flux_wm2:.0f} W/m²"),
            ("TLE Epoch", st.tle_epoch_iso),
        ]
        for i, (k, v) in enumerate(rows):
            self.telem_table.setItem(i, 0, QTableWidgetItem(k))
            self.telem_table.setItem(i, 1, QTableWidgetItem(v))

        # Update ground-track map smoothly (every second)
        try:
            track = self.engine.ground_track(st.utc_dt, minutes_back=45, minutes_fwd=65, step_sec=120)
            self.ground_map.update_data(st, track)
        except Exception:
            pass

    def _sync_attitude_indicator(self) -> None:
        self.attitude_ind.set_attitude(self.pitch_slider.value(), self.roll_slider.value())

    # ---- Optics Settings Helper ----
    def _current_render_settings(self) -> RenderSettings:
        return RenderSettings(
            resolution=int(self.res_spin.value()),
            mode=str(self.mode_combo.currentData() or "globe"),
            fov_deg=float(self.fov_slider.value()),
            pitch_deg=float(self.pitch_slider.value()),
            roll_deg=float(self.roll_slider.value()),
            yaw_deg=float(self.yaw_slider.value()),
            exposure=float(self.exp_slider.value()) / 100.0,
            show_clouds=self.chk_clouds.isChecked(),
            show_city_lights=self.chk_lights.isChecked(),
            show_ozone=self.chk_ozone.isChecked(),
            show_gravity=self.chk_gravity.isChecked(),
            show_hud=self.chk_hud.isChecked(),
            image_source=str(self.img_src_combo.currentData() or "renderer"),
            live_url=self.live_url_edit.text().strip(),
        )

    # ---- Capture Pipeline ----
    def capture_now(self) -> None:
        if self._capture_busy or self._shutting_down:
            return
        self._capture_busy = True
        self._capture_remaining = self._capture_interval
        self.btn_capture.setEnabled(False)
        self.status_msg.setText("Rendering orbital snapshot…")

        cfg = self._current_render_settings()
        fid = self._frame_counter + 1

        def task() -> CaptureRecord:
            st = self.engine.propagate_now()
            src_label = "3D Ray-Sphere Renderer"
            if cfg.image_source == "url" and cfg.live_url:
                req = urllib.request.Request(cfg.live_url, headers={"User-Agent": "OrbitalEarthStudio/2.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw = resp.read()
                img = QImage.fromData(raw)
                if img.isNull():
                    raise ValueError("Live HTTP URL did not return a readable image format.")
                img = img.convertToFormat(QImage.Format.Format_RGB888)
                src_label = "Live HTTP Image Feed"
            else:
                img = self.renderer.render(st, cfg)
            png_bytes = qimage_to_png_bytes(img)
            return CaptureRecord(
                frame_id=fid,
                state=st,
                image=img,
                png_bytes=png_bytes,
                source_label=src_label,
            )

        worker = FunctionWorker(task)
        worker.signals.finished.connect(self._on_capture_done)
        worker.signals.error.connect(self._on_capture_error)
        self.pool.start(worker)

    def _on_capture_done(self, rec: CaptureRecord) -> None:
        if self._shutting_down:
            return
        self._capture_busy = False
        self.btn_capture.setEnabled(True)
        self._frame_counter = rec.frame_id
        self._captures.append(rec)
        if len(self._captures) > MAX_FILMSTRIP_ITEMS:
            self._captures.pop(0)
            self.filmstrip.takeItem(0)

        self._selected_capture = rec
        self._display_image(rec.image)
        self.source_badge.setText(rec.source_label.upper())
        self.frame_info_lbl.setText(
            f"Frame #{rec.frame_id:04d}  ·  {rec.state.utc_dt.strftime('%H:%M:%S UTC')}  ·  {rec.state.sat_name}"
        )

        # Add thumbnail to Archive filmstrip
        thumb = QPixmap.fromImage(rec.image).scaled(
            92, 92, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        item = QListWidgetItem(
            QIcon(thumb),
            f"#{rec.frame_id:04d}\n{rec.state.utc_dt.strftime('%H:%M:%S')}",
        )
        self.filmstrip.addItem(item)
        self.filmstrip.setCurrentItem(item)

        self.kpi_bar.update_state(rec.state, self._frame_counter)
        self.status_msg.setText(
            f"Captured Frame #{rec.frame_id:04d} ({rec.state.sat_name} · {rec.state.lat_deg:+.1f}°, {rec.state.lon_deg:+.1f}°)"
        )

        if self._autosave_enabled:
            self._autosave_capture_async(rec)

    def _on_capture_error(self, err: str) -> None:
        if self._shutting_down:
            return
        self._capture_busy = False
        self.btn_capture.setEnabled(True)
        self.status_msg.setText(f"Capture failed: {err}")

    def _display_image(self, img: QImage) -> None:
        if img.isNull():
            return
        target = self.image_label.size()
        w = max(200, target.width() - 8)
        h = max(200, target.height() - 8)
        pix = QPixmap.fromImage(img).scaled(
            w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.image_label.setPixmap(pix)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._selected_capture is not None:
            self._display_image(self._selected_capture.image)

    # ---- Gemini AI 300-Word Mission Briefing Pipeline ----
    def analyze_now(self) -> None:
        if self._ai_busy or self._shutting_down:
            return
        if not HAS_GENAI:
            self.briefing_widget.show_error("google-genai is not installed. Run: pip install -U google-genai")
            return
        api_key = self.briefing_widget.api_key()
        if not api_key:
            self.briefing_widget.set_status("NEED API KEY", "#fbbf24")
            self.status_msg.setText("Paste a valid Gemini API key in the Gemini AI dock to analyze.")
            return
        rec = self._selected_capture
        if rec is None:
            self.status_msg.setText("Wait for Frame #0001 capture before running AI analysis.")
            return

        self._ai_busy = True
        self._ai_remaining = self._ai_interval
        model_id = self.briefing_widget.selected_model()
        api_mode = self.briefing_widget.api_mode()
        target_words = self.briefing_widget.target_words()
        bid = self._briefing_counter + 1

        self.briefing_widget.analyze_btn.setEnabled(False)
        self.briefing_widget.set_status(f"ANALYZING ({model_id})…", "#c084fc")
        self.status_msg.setText(f"Calling Gemini ({model_id} · {api_mode}) for ~{target_words}-word briefing…")

        sys_inst, prompt = build_briefing_prompts(rec.state, target_words, rec.source_label)
        png_bytes = rec.png_bytes
        state_snap = rec.state
        frame_img = rec.image.copy()
        frame_id = rec.frame_id

        def task() -> BriefingRecord:
            t0 = time.perf_counter()
            text, endpoint = run_gemini_vision_request(
                api_key=api_key,
                model_id=model_id,
                api_mode=api_mode,
                png_bytes=png_bytes,
                prompt=prompt,
                system_instruction=sys_inst,
            )
            elapsed = time.perf_counter() - t0
            wc = count_words(text)
            brief = BriefingRecord(
                briefing_id=bid,
                frame_id=frame_id,
                state=state_snap,
                model_id=model_id,
                endpoint=endpoint,
                raw_text=text,
                html_text="",
                word_count=wc,
                target_words=target_words,
                elapsed_sec=elapsed,
                generated_utc=dt.datetime.now(dt.timezone.utc),
                image=frame_img,
            )
            brief.html_text = render_briefing_html(brief, 10)
            return brief

        worker = FunctionWorker(task)
        worker.signals.finished.connect(self._on_ai_done)
        worker.signals.error.connect(self._on_ai_error)
        self.pool.start(worker)

    def _on_ai_done(self, brief: BriefingRecord) -> None:
        if self._shutting_down:
            return
        self._ai_busy = False
        self._briefing_counter = brief.briefing_id
        self.briefing_widget.analyze_btn.setEnabled(True)
        self.briefing_widget.show_briefing(brief)
        self.dock_ai.raise_()
        self.status_msg.setText(
            f"Briefing #{brief.briefing_id:03d} complete ({brief.word_count} words · {brief.endpoint} · {brief.elapsed_sec:.1f}s)"
        )
        if self._selected_capture and self._selected_capture.frame_id == brief.frame_id:
            self._selected_capture.ai_summary = brief.raw_text
        if self._autosave_enabled:
            self._autosave_briefing_async(brief)

    def _on_ai_error(self, err: str) -> None:
        if self._shutting_down:
            return
        self._ai_busy = False
        self.briefing_widget.analyze_btn.setEnabled(True)
        self.briefing_widget.show_error(err)
        self.status_msg.setText(f"Gemini error: {err}")

    def _refresh_models(self, api_key: str) -> None:
        if not api_key:
            self.briefing_widget.set_status("NEED API KEY", "#fbbf24")
            return
        self.briefing_widget.refresh_models_btn.setEnabled(False)
        self.briefing_widget.set_status("LISTING MODELS…", "#38bdf8")

        def task() -> list[str]:
            return fetch_available_gemini_models(api_key)

        worker = FunctionWorker(task)
        worker.signals.finished.connect(self._on_models_listed)
        worker.signals.error.connect(self._on_models_error)
        self.pool.start(worker)

    def _on_models_listed(self, models: list[str]) -> None:
        if self._shutting_down:
            return
        self.briefing_widget.refresh_models_btn.setEnabled(True)
        if models:
            self.briefing_widget.set_models(models)
            self.briefing_widget.set_status(f"{len(models)} MODELS READY", "#34d399")
            self.status_msg.setText(f"Loaded {len(models)} active Gemini models.")
        else:
            self.briefing_widget.set_status("NO MODELS FOUND", "#fbbf24")

    def _on_models_error(self, err: str) -> None:
        if self._shutting_down:
            return
        self.briefing_widget.refresh_models_btn.setEnabled(True)
        self.briefing_widget.set_status("MODEL LIST ERR", "#fb7185")
        self.status_msg.setText(f"Model lookup failed: {err}")

    # ---- Background Auto-Save Helpers ----
    def _autosave_capture_async(self, rec: CaptureRecord) -> None:
        out_dir = self._save_dir

        def task() -> str:
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = rec.state.utc_dt.strftime("%Y%m%d_%H%M%SZ")
            stem = f"earth_{rec.frame_id:04d}_{stamp}"
            png_path = out_dir / f"{stem}.png"
            json_path = out_dir / f"{stem}.json"
            csv_path = out_dir / "mission_telemetry_log.csv"

            png_path.write_bytes(rec.png_bytes)
            st = rec.state
            payload = {
                "frame_id": rec.frame_id,
                "source": rec.source_label,
                "sat_name": st.sat_name,
                "utc": st.utc_dt.isoformat(),
                "lat_deg": round(st.lat_deg, 5),
                "lon_deg": round(st.lon_deg, 5),
                "alt_km": round(st.alt_km, 3),
                "speed_kms": round(st.speed_kms, 4),
                "period_min": round(st.period_min, 3),
                "heading_deg": round(st.heading_deg, 2),
                "surface_g_ms2": round(st.surface_g_ms2, 5),
                "orbital_g_ms2": round(st.orbital_g_ms2, 5),
                "gravity_anomaly_mgal": round(st.gravity_anomaly_mgal, 2),
                "ozone_du": round(st.ozone_du, 2),
                "uv_index_est": round(st.uv_index_est, 2),
                "solar_elev_deg": round(st.solar_elev_deg, 2),
                "solar_flux_wm2": round(st.solar_flux_wm2, 1),
                "sunlit": st.sunlit,
                "tle_epoch_iso": st.tle_epoch_iso,
            }
            json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            write_hdr = not csv_path.exists() or csv_path.stat().st_size == 0
            with csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                if write_hdr:
                    writer.writerow(list(payload.keys()))
                writer.writerow(list(payload.values()))
            return str(png_path)

        worker = FunctionWorker(task)
        worker.signals.finished.connect(lambda p: setattr(rec, "saved_path", p))
        self.pool.start(worker)

    def _autosave_briefing_async(self, brief: BriefingRecord) -> None:
        out_dir = self._save_dir

        def task() -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = brief.generated_utc.strftime("%Y%m%d_%H%M%SZ")
            stem = f"ai_analysis_{brief.frame_id:04d}_{stamp}"
            (out_dir / f"{stem}.txt").write_text(brief.raw_text, encoding="utf-8")
            (out_dir / f"{stem}.html").write_text(render_briefing_html(brief, 11), encoding="utf-8")

        self.pool.start(FunctionWorker(task))

    # ---- Control Callbacks ----
    def _on_satellite_changed(self, name: str) -> None:
        if not name:
            return
        try:
            fov = self.engine.select_satellite(name)
            self.fov_slider.setValue(int(round(fov)))
            self._refresh_telemetry_and_map()
            self.status_msg.setText(f"Switched active spacecraft to {name}")
        except Exception as exc:
            self.status_msg.setText(f"Switch failed: {exc}")

    def _refresh_live_tle(self) -> None:
        sat_name = self.engine.get_active_name()
        self.status_msg.setText(f"Querying CelesTrak GP TLE for {sat_name}…")

        def task() -> tuple[str, str]:
            return self.engine.refresh_tle_from_celestrak(sat_name)

        worker = FunctionWorker(task)
        worker.signals.finished.connect(
            lambda _t: self.status_msg.setText(f"Updated live CelesTrak TLE for {sat_name}")
        )
        worker.signals.error.connect(lambda e: self.status_msg.setText(f"TLE refresh failed: {e}"))
        self.pool.start(worker)

    def _open_custom_tle(self) -> None:
        name, l1, l2 = self.engine.get_tle_lines()
        dlg = CustomTleDialog(name, l1, l2, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            nn, nl1, nl2 = dlg.values()
            if not nn or not nl1.startswith("1 ") or not nl2.startswith("2 "):
                QMessageBox.warning(self, "Invalid TLE", "Provide a name and valid TLE lines starting with '1 ' and '2 '.")
                return
            try:
                self.engine.set_custom_tle(nn, nl1, nl2)
                if self.sat_combo.findText(nn) == -1:
                    self.sat_combo.addItem(nn)
                self.sat_combo.setCurrentText(nn)
                self.status_msg.setText(f"Loaded custom TLE for {nn}")
            except Exception as exc:
                QMessageBox.critical(self, "TLE Error", str(exc))

    def _on_loop_pause_toggled(self, checked: bool) -> None:
        self._loop_paused = checked
        self.btn_pause_loop.setText("Resume Loop" if checked else "Pause Loop")

    def _set_ai_paused(self, paused: bool) -> None:
        self._ai_paused = paused

    def _on_capture_interval_changed(self, val: int) -> None:
        self._capture_interval = int(val)
        self._capture_remaining = min(self._capture_remaining, self._capture_interval)

    def _on_ai_interval_changed(self, val: int) -> None:
        self._ai_interval = int(val)
        self._ai_remaining = min(self._ai_remaining, self._ai_interval)

    def _load_custom_texture(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Equirectangular Earth Texture", "", "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if not path:
            return
        rgb = load_texture_rgb(path, EarthRenderer.TEX_W, EarthRenderer.TEX_H)
        if rgb is None:
            QMessageBox.warning(self, "Texture Error", "Could not read selected image file.")
            return
        self.renderer.set_custom_texture(rgb)
        self.status_msg.setText(f"Loaded custom Earth texture: {Path(path).name}")
        self.capture_now()

    def _on_filmstrip_selected(self, row: int) -> None:
        if 0 <= row < len(self._captures):
            rec = self._captures[row]
            self._selected_capture = rec
            self._display_image(rec.image)
            self.source_badge.setText(rec.source_label.upper())
            self.frame_info_lbl.setText(
                f"Frame #{rec.frame_id:04d}  ·  {rec.state.utc_dt.strftime('%H:%M:%S UTC')}  ·  {rec.state.sat_name}"
            )

    def _save_selected_frame(self) -> None:
        if self._selected_capture is None:
            return
        rec = self._selected_capture
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Selected Frame", f"earth_frame_{rec.frame_id:04d}.png", "PNG Image (*.png)"
        )
        if path:
            Path(path).write_bytes(rec.png_bytes)
            self.status_msg.setText(f"Saved frame to {path}")

    def _export_csv_log(self) -> None:
        src = self._save_dir / "mission_telemetry_log.csv"
        if not src.exists():
            QMessageBox.information(self, "No Log Yet", "Capture at least one frame with auto-save enabled first.")
            return
        dst, _ = QFileDialog.getSaveFileName(self, "Export CSV Telemetry Log", "mission_telemetry_log.csv", "CSV (*.csv)")
        if dst:
            Path(dst).write_bytes(src.read_bytes())
            self.status_msg.setText(f"Exported CSV log to {dst}")

    def _choose_save_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Auto-Save Directory", str(self._save_dir))
        if chosen:
            self._save_dir = Path(chosen)
            self.save_dir_lbl.setText(f"Auto-save: {self._save_dir}")

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "Orbital Earth Studio",
            "<b>Orbital Earth Studio</b><br/>"
            "Skyfield SGP4 + PyQt6 + NumPy 3D Ray-Sphere Renderer + Gemini API<br/><br/>"
            "<i>Scientific Note:</i> Skyfield propagates real satellite trajectories from TLE orbital "
            "elements—it does not command physical spacecraft cameras. Altitude, speed, period, solar "
            "illumination, and WGS84/J₂ gravity g(r,φ) are physics-based calculations. Ozone column (DU) "
            "and gravity anomaly (mGal) overlays use analytical/climatological proxy models.",
        )

    def closeEvent(self, event: Any) -> None:
        self._shutting_down = True
        self._tick_timer.stop()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_AEROSPACE_QSS)
    win = OrbitalEarthStudio()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
