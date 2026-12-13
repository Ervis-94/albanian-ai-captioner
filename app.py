"""
Albanian Captioner (Streamlit), local transcription + Gemini translation.

English video (upload or URL) -> faster-whisper (local, CPU) -> Gemini translation
to Albanian -> manual editing -> FFmpeg burn-in export (classic or TikTok/Reels style)
-> optional: automatic vertical 9:16 clips of the key moments.

Run:  streamlit run app.py
"""
from __future__ import annotations

import atexit
import base64
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
log = logging.getLogger("captioner")
CLIP_SYSTEM_PROMPT = (
    "You are a senior short-form video editor. You receive a chronological transcript "
    "split into numbered subtitle cues. A cue is only a timing fragment and is NOT "
    "necessarily a complete sentence or idea. Select up to target_clips genuinely "
    "engaging clips for TikTok, Reels and Shorts. The transcript includes original "
    "English and its Albanian translation; use BOTH to understand the full meaning. "
    "CRITICAL EDITING RULES: (1) Every clip must make complete sense to a viewer who "
    "has never seen the source video. (2) Start at the beginning of a complete thought, "
    "not halfway through a sentence, explanation, story or answer. If a strong line is "
    "an answer that depends on a question, include the question or enough preceding "
    "context. Include a short setup when needed; do not start with dangling words such "
    "as 'because', 'but', 'so', 'and', 'this', 'they', or an unexplained pronoun. "
    "(3) End only AFTER the thought is complete: include the full sentence and any "
    "essential conclusion, result or punchline. Never cut after an unfinished clause, "
    "before the answer, or in the middle of a sentence. Prefer cue boundaries that end "
    "with . ? ! or equivalent punctuation, but inspect the meaning because punctuation "
    "and cue boundaries may be imperfect. (4) Treat adjacent cues as one continuous "
    "spoken passage; read several cues before and after every candidate boundary. "
    "(5) Duration must be between min_seconds and max_seconds AFTER including the "
    "context needed for a complete clip. If no complete, understandable edit fits, "
    "skip it rather than making an incoherent short clip. (6) Clips must not overlap. "
    "Choose fewer excellent clips rather than filling the quota with weak or incomplete "
    "ones. Prefer a strong hook, a clear development and a satisfying ending. Avoid "
    "greetings, housekeeping, sponsor reads and filler. Rank by likely viewer retention. "
    "Return ONLY JSON: {\"clips\":[{\"start_id\":<int>,\"end_id\":<int>,"
    "\"title\":<short Albanian title, max 8 words>,\"reason\":<one English sentence>}]}. "
    "Use only cue IDs present in the input."
)
TRANSLATION_SYSTEM_PROMPT = (
    "You are a professional subtitle translator from English to Albanian "
    "(standard Albanian, Shqip). Use correct Albanian orthography, including "
    "the letters ë and ç. Translate each entry faithfully and concisely so it "
    "stays readable on screen. Keep proper names, brand names and numbers. "
    "The entries are consecutive subtitles from the same video, so use "
    "neighbouring entries for context, but never merge, split, drop or reorder "
    "entries. Respond ONLY with JSON of the form "
    '{"translations":[{"id":<int>,"text":"<Albanian text>"}]} containing '
    "exactly one item per input id."
)
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
import unicodedata
import wave
from neonui import apply_theme
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import streamlit as st
import yt_dlp
from yt_dlp.networking.impersonate import ImpersonateTarget
from google import genai
from google.genai import errors as genai_errors
from google.genai import types



MAX_CLIP_SECONDS = 180
PRE_ROLL = 0.35
POST_ROLL = 0.65
CLIP_W = 1080
CLIP_H = 1920
LAYOUTS = [
    "Blurred background (whole frame visible)",
    "Center crop (fills the screen)",
]
OUTPUT_ROOT = Path(__file__).resolve().parent / "clips"
WHISPER_SIZES = ["base", "small", "medium"]
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
TRANSLATION_BATCH_SIZE = 40
BURN_IN_LINE_WIDTH = 42
MAX_CUE_CHARS = 80
MAX_CUE_SECONDS = 6.0
RETRY_DELAYS = [15, 30, 60]
RETRY_CODES = (429, 500, 503, 504)
PLAYER_MAX_MB = 150
DOWNLOAD_MAX_MB = 500
MAX_GROUP_WORDS = 3
PREVIEW_SECONDS = 10
FONT_CHOICES = {
    "Impact": ("Impact", "impact.ttf", 0),
    "Arial Black": ("Arial Black", "ariblk.ttf", 0),
    "Arial Bold": ("Arial", "arialbd.ttf", -1),
}
FALLBACK_WIDTH_FACTOR = {"Impact": 0.47, "Arial Black": 0.62, "Arial Bold": 0.65}
HIGHLIGHT_COLORS = {
    "Yellow": "00E6FF",
    "Green": "14FF39",
    "Cyan": "FFE500",
    "Pink": "A040FF",
    "Orange": "008CFF",
}
POSITIONS = ["Lower-middle", "Center"]
def apply_professional_theme() -> None:
    if "theme_mode" not in st.session_state:
        st.session_state.theme_mode = "light"

    is_light = st.session_state.theme_mode == "light"
    theme_attr = "light" if is_light else "dark"

    bg = "#f8fafc" if is_light else "#071426"
    panel = "#ffffff" if is_light else "#0d1b30"
    border = "#e2e8f0" if is_light else "#203752"
    text = "#0f172a" if is_light else "#eaf2ff"
    muted = "#64748b" if is_light else "#a9bdd4"
    input_bg = "#ffffff" if is_light else "#0b1a2d"
    input_border = "#cbd5e1" if is_light else "#29435f"
    sidebar_bg = "#f1f0f8" if is_light else "#08172a"
    gradient_hero = "linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%)"
    gradient_btn = "linear-gradient(135deg, #6366f1, #8b5cf6)"
    card_shadow = "0 4px 24px rgba(0,0,0,0.06)" if is_light else "0 4px 24px rgba(0,0,0,0.4)"
    ambient_background = (
        "linear-gradient(135deg, #292957 0%, #1C1D42 42%, #12132E 72%, #090A1C 100%)"
        if not is_light else
        f"radial-gradient(ellipse at 8% 0%, rgba(99,102,241,0.12), transparent 34%), "
        f"radial-gradient(ellipse at 92% 8%, rgba(168,85,247,0.08), transparent 30%), "
        f"{bg}"
    )

    sidebar_background = (
        "linear-gradient(160deg, #25254D 0%, #191A3B 58%, #090A1C 100%)"
        if not is_light else
        f"linear-gradient(160deg, {sidebar_bg} 0%, {bg} 58%, {panel} 100%)"
    )

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    * {{ box-sizing: border-box; }}
    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif !important; }}
    .stApp {{ background: {bg}; color: {text}; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ max-width: 1600px; padding: clamp(1rem, 2.5vw, 2.5rem) clamp(1rem, 3vw, 3rem) 5rem; }}
    .stApp p, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ color: {text} !important; letter-spacing: -0.01em; }}
    .stApp [data-testid="stWidgetLabel"] label {{ color: {muted} !important; font-weight: 500; }}
    .stApp [data-testid="stCaptionContainer"] {{ color: {muted} !important; }}
    [data-testid="stSidebar"] {{ background: {sidebar_bg}; border-right: 1px solid {border}; }}
    [data-testid="stSidebar"] * {{ color: {text} !important; }}
    input, textarea {{ background: {input_bg} !important; color: {text} !important; border: 1px solid {input_border} !important; border-radius: 10px !important; padding: 0.7rem !important; }}
    input:focus, textarea:focus {{ border-color: #6366f1 !important; box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15) !important; }}
    [data-baseweb="select"] > div {{ background: {input_bg} !important; border-color: {input_border} !important; border-radius: 10px !important; }}
    [data-baseweb="select"] span, [data-baseweb="select"] div {{ color: {text} !important; }}
    [data-baseweb="tab-list"] {{ background: {panel}; border: 1px solid {border}; border-radius: 14px; padding: 6px; gap: 4px; }}
    [data-baseweb="tab"] {{ border-radius: 10px; font-weight: 600; color: {muted}; padding: 10px 24px; }}
    [data-baseweb="tab"][aria-selected="true"] {{ background: {gradient_btn} !important; color: #ffffff !important; }}
    [data-testid="stFileUploader"] {{ background: {panel}; border: 2px dashed {border}; border-radius: 16px; padding: 24px; transition: border 0.2s ease; }}
    [data-testid="stFileUploader"]:hover {{ border-color: #6366f1; }}
    video {{ border-radius: 20px; border: 1px solid {border}; box-shadow: {card_shadow}; }}
    [data-testid="stAlert"] {{ border-radius: 12px; border: 1px solid {border}; }}
    [data-testid="stAlert"] * {{ color: {text} !important; }}
    hr {{ border-color: {border}; margin: 2rem 0; }}
    @media (max-width: 768px) {{
        .block-container {{ padding: 1rem 0.75rem 4rem 0.75rem; }}
        h1 {{ font-size: 1.8rem !important; }}
        h2 {{ font-size: 1.4rem !important; }}
        .stButton > button {{ width: 100%; padding: 0.9rem 1rem; font-size: 1rem; }}
    }}
    ::-webkit-scrollbar {{ width: 8px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
    ::-webkit-scrollbar-thumb {{ background: {border}; border-radius: 4px; }}
    ::-webkit-scrollbar-thumb:hover {{ background: #6366f1; }}
    #MainMenu, footer {{ visibility: hidden; }}
    .hero-section {{ text-align: center; padding: 60px 20px 40px 20px; }}
    .hero-badge {{ display: inline-block; padding: 8px 16px; border-radius: 999px; background: rgba(99, 102, 241, 0.1); border: 1px solid rgba(99, 102, 241, 0.3); color: #818cf8; font-size: 13px; font-weight: 600; letter-spacing: 0.5px; margin-bottom: 24px; }}
    .hero-title {{ font-size: 64px; font-weight: 900; line-height: 1.1; letter-spacing: -0.03em; margin: 0 0 20px 0; background: {gradient_hero}; -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; }}
    .hero-sub {{ color: {muted}; font-size: 20px; max-width: 680px; margin: 0 auto 32px auto; line-height: 1.6; }}
    .hero-buttons {{ display: flex; gap: 12px; justify-content: center; flex-wrap: wrap; }}
    .feature-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 48px 0; }}
    @media (max-width: 900px) {{ .feature-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
    @media (max-width: 600px) {{ .feature-grid {{ grid-template-columns: 1fr; }} }}
    .feature-card {{ background: {panel}; border: 1px solid {border}; border-radius: 20px; padding: 28px; transition: all 0.3s ease; box-shadow: {card_shadow}; }}
    .feature-card:hover {{ transform: translateY(-4px); border-color: #6366f1; box-shadow: 0 12px 40px rgba(99, 102, 241, 0.2); }}
    .feature-icon {{ width: 52px; height: 52px; border-radius: 14px; display: flex; align-items: center; justify-content: center; background: {gradient_btn}; font-size: 24px; margin-bottom: 18px; }}
    .feature-card h3 {{ font-size: 18px; font-weight: 700; margin: 0 0 8px 0; color: {text}; }}
    .feature-card p {{ font-size: 14px; color: {muted}; margin: 0; line-height: 1.5; }}
    .video-demo {{ margin: 48px 0; text-align: center; }}
    .video-demo h2 {{ font-size: 36px; font-weight: 800; margin-bottom: 16px; color: {text}; }}
    .video-demo p {{ color: {muted}; font-size: 16px; margin-bottom: 32px; }}
    .video-placeholder {{ background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); border-radius: 24px; padding: 80px 40px; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 300px; border: 1px solid {border}; }}
    .video-play-btn {{ width: 80px; height: 80px; border-radius: 50%; background: {gradient_btn}; display: flex; align-items: center; justify-content: center; font-size: 32px; color: white; margin-bottom: 20px; box-shadow: 0 8px 30px rgba(99, 102, 241, 0.5); }}
    .video-placeholder p {{ color: #94a3b8; font-size: 16px; }}
    .brand-header {{
        display: flex;
        align-items: center;
        gap: 24px;
        padding: 16px 0 30px 0;
        margin-bottom: 30px;
        border-bottom: 1px solid {border};
    }}
    .brand-logo {{
        width: 104px;
        height: 104px;
        object-fit: contain;
        flex: 0 0 104px;
    }}
    .brand-name {{
        color: {text};
        font-size: 36px;
        font-weight: 850;
        line-height: 1.15;
        letter-spacing: -1.2px;
    }}
    .brand-subtitle {{
        color: {muted};
        font-size: 15px;
        margin-top: 8px;
        line-height: 1.5;
    }}
    @media (max-width: 900px) {{
        .brand-logo {{ width: 84px; height: 84px; flex-basis: 84px; }}
        .brand-name {{ font-size: 30px; }}
    }}
    @media (max-width: 700px) {{
        .block-container {{ padding: 1rem 0.85rem 3rem 0.85rem; }}
        .brand-header {{ gap: 16px; padding: 8px 0 20px 0; margin-bottom: 22px; }}
        .brand-logo {{ width: 72px; height: 72px; flex-basis: 72px; }}
        .brand-name {{ font-size: 24px; letter-spacing: -0.6px; }}
        .brand-subtitle {{ font-size: 12px; }}
        div[data-testid="stHorizontalBlock"] {{
            flex-direction: column;
            gap: 1rem;
        }}
        div[data-testid="column"] {{
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }}
        [data-baseweb="tab-list"] {{
            overflow-x: auto;
            flex-wrap: nowrap;
        }}
        [data-baseweb="tab"] {{
            white-space: nowrap;
            padding: 10px 14px;
        }}
        .stButton > button {{
            min-height: 46px;
        }}
        [data-testid="stFileUploader"] {{
            padding: 14px;
        }}
    }}

    /* ==========================================
       ALBANIAN CAPTIONER — PREMIUM UI LAYER
       Visual-only overrides. No app logic changes.
       ========================================== */

    .stApp {{
        background: {ambient_background};
        background-attachment: fixed;
    }}

    .block-container {{
        max-width: 1500px;
        padding-top: 1.5rem;
        padding-bottom: 4rem;
    }}

    /* Brand identity */
    .brand-header {{
        gap: 18px;
        padding: 8px 0 22px;
        margin-bottom: 24px;
        border-bottom: 1px solid {border};
    }}

    .brand-logo {{
        width: 68px;
        height: 68px;
        flex-basis: 68px;
    }}

    .brand-name {{
        font-size: 30px;
        font-weight: 800;
        letter-spacing: -1.1px;
    }}

    .brand-subtitle {{
        font-size: 13px;
        letter-spacing: 0.01em;
    }}

    /* Main workspace typography */
    .stApp h1 {{
        font-size: clamp(1.8rem, 3vw, 2.35rem);
        font-weight: 800;
        letter-spacing: -0.055em;
        line-height: 1.15;
        margin-bottom: 0.35rem;
    }}

    .stApp h2 {{
        font-size: 1.35rem;
        font-weight: 750;
        letter-spacing: -0.035em;
    }}

    .stApp h3 {{
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }}

    .stApp [data-testid="stCaptionContainer"] p {{
        font-size: 0.86rem;
        line-height: 1.6;
    }}

    /* Sidebar — visually integrated with the main studio */
    [data-testid="stSidebar"] {{
        background: {sidebar_background} !important;
        border-right: 1px solid {border};
    }}

    [data-testid="stSidebar"] > div:first-child {{
        background: transparent !important;
    }}

    [data-testid="stSidebarContent"] {{
        background: transparent !important;
    }}

    [data-testid="stSidebarContent"] {{
        padding: 1.2rem 1rem 2rem;
    }}

    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{
        margin-bottom: 0.25rem;
    }}

    [data-testid="stSidebar"] hr {{
        margin: 1.15rem 0;
        opacity: 0.7;
    }}

    [data-testid="stSidebar"] [data-testid="stSubheader"] {{
        margin-top: 0.5rem;
    }}

    /* SIDEBAR BRAND */
    .sidebar-brand {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 8px 22px;
        margin-bottom: 12px;
        border-bottom: 1px solid {border};
    }}

    .sidebar-brand-logo {{
        width: 46px;
        height: 46px;
        flex: 0 0 46px;
        object-fit: contain;
        display: block;
    }}

    .sidebar-brand-title {{
        color: {text} !important;
        font-size: 0.98rem;
        font-weight: 750;
        letter-spacing: -0.035em;
        line-height: 1.3;
    }}

    .sidebar-brand-caption {{
        color: {muted} !important;
        font-size: 0.61rem;
        font-weight: 750;
        letter-spacing: 0.13em;
        margin-top: 4px;
    }}

    .sidebar-section-label {{
        color: {muted} !important;
        font-size: 0.66rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        margin: 12px 0 9px 4px;
    }}

    /* WORKSPACE NAVIGATION */
    [data-testid="stSidebar"] [class*="st-key-studio_workspace_navigation"] {{
        margin-top: 0;
        margin-bottom: 12px;
    }}

    [data-testid="stSidebar"] [class*="st-key-studio_workspace_navigation"] [role="radiogroup"] {{
        gap: 7px;
    }}

    [data-testid="stSidebar"] [class*="st-key-studio_workspace_navigation"] [role="radiogroup"] > label {{
        display: flex;
        align-items: center;
        min-height: 47px;
        padding: 9px 12px;
        border: 1px solid transparent;
        border-radius: 11px;
        background: transparent;
        transition: background 0.18s ease, border-color 0.18s ease;
    }}

    [data-testid="stSidebar"] [class*="st-key-studio_workspace_navigation"] [role="radiogroup"] > label:hover {{
        background: rgba(129,140,248,0.08);
        border-color: rgba(129,140,248,0.18);
    }}

    [data-testid="stSidebar"] [class*="st-key-studio_workspace_navigation"] [role="radiogroup"] > label:has(input:checked) {{
        background: rgba(99,102,241,0.14);
        border: 1px solid rgba(129,140,248,0.34);
        box-shadow: inset 3px 0 0 #818cf8;
    }}

    [data-testid="stSidebar"] [class*="st-key-studio_workspace_navigation"] [role="radiogroup"] > label p {{
        font-size: 0.88rem;
        font-weight: 650;
        color: {text} !important;
    }}

    [data-testid="stSidebar"] [class*="st-key-studio_workspace_navigation"] [role="radiogroup"] > label:has(input:checked) p {{
        color: #818cf8 !important;
        font-weight: 750;
    }}

    /* SIDEBAR CONTROLS */
    [data-testid="stSidebar"] [data-testid="stTextInput"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] > div {{
        border-radius: 10px;
    }}

    [data-testid="stSidebar"] [data-testid="stSlider"] {{
        padding-top: 3px;
        padding-bottom: 5px;
    }}

    [data-testid="stSidebar"] [data-testid="stCheckbox"] {{
        padding: 3px 0;
    }}

    [data-testid="stSidebar"] .stButton > button {{
        min-height: 42px;
        border-radius: 10px;
    }}

    @media (max-width: 768px) {{
        [data-testid="stSidebarContent"] {{
            padding: 0.8rem 0.75rem 1.5rem;
        }}

        .sidebar-brand {{
            padding-bottom: 16px;
        }}
    }}

    /* Workspace tabs */
    [data-baseweb="tab-list"] {{
        padding: 5px;
        gap: 6px;
        border-radius: 14px;
        background: {panel};
        border: 1px solid {border};
        box-shadow: {card_shadow};
    }}

    [data-baseweb="tab"] {{
        min-height: 44px;
        border-radius: 10px;
        padding: 0.65rem 1.35rem;
        font-size: 0.9rem;
        font-weight: 650;
        transition: background 0.2s ease, color 0.2s ease;
    }}

    [data-baseweb="tab"][aria-selected="true"] {{
        background: {gradient_btn} !important;
        color: #ffffff !important;
        box-shadow: 0 3px 12px rgba(99,102,241,0.22);
    }}

    /* Inputs and selectors */
    [data-baseweb="select"] > div,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {{
        border-radius: 11px !important;
        min-height: 43px;
    }}

    [data-testid="stSlider"] {{
        padding-top: 0.35rem;
        padding-bottom: 0.35rem;
    }}

    /* Upload zone */
    [data-testid="stFileUploader"] {{
        border: 1px dashed rgba(129,140,248,0.55);
        border-radius: 15px;
        background: linear-gradient(135deg, rgba(99,102,241,0.10), rgba(168,85,247,0.055) 55%, {panel});
        padding: 18px;
        transition: border-color 0.2s ease, background 0.2s ease;
    }}

    [data-testid="stFileUploader"]:hover {{
        border-color: #818cf8;
        background: rgba(99,102,241,0.035);
    }}

    /* Containers and workspace surfaces */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        border-radius: 16px;
        border-color: {border} !important;
        background: linear-gradient(145deg, rgba(99,102,241,0.055), rgba(168,85,247,0.025) 48%, {panel});
        box-shadow: {card_shadow};
    }}

    [data-testid="stAlert"] {{
        border-radius: 12px;
    }}

    /* Video preview */
    [data-testid="stVideo"] {{
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid {border};
        background: #09090f;
        box-shadow: {card_shadow};
    }}

    video {{
        border-radius: 14px;
    }}

    /* Progress and status */
    [data-testid="stProgress"] > div > div {{
        background: {gradient_btn};
        border-radius: 99px;
    }}

    /* Responsive adjustments */
    @media (max-width: 900px) {{
        .block-container {{
            padding-left: 1.2rem;
            padding-right: 1.2rem;
        }}
    }}

    @media (max-width: 700px) {{
        .brand-header {{
            gap: 12px;
            padding-bottom: 16px;
        }}

        .brand-logo {{
            width: 58px;
            height: 58px;
            flex-basis: 58px;
        }}

        .brand-name {{
            font-size: 23px;
        }}

        .brand-subtitle {{
            font-size: 11px;
        }}

        [data-baseweb="tab"] {{
            padding: 0.6rem 0.8rem;
            font-size: 0.82rem;
        }}

        [data-testid="stVerticalBlockBorderWrapper"] {{
            border-radius: 13px;
        }}
    }}


    /* STUDIO SURFACE REFINEMENT V1 */


    .block-container {{
        max-width: 1540px;
        padding-top: 1.8rem;
        padding-bottom: 5rem;
    }}

    /* Studio page heading */
    .studio-workspace-heading {{
        position: relative;
        padding: 1.4rem 1.6rem 1.5rem;
        margin: 0 0 1.6rem;
        border: 1px solid {border};
        border-radius: 22px;
        background:
            linear-gradient(120deg, rgba(99,102,241,0.10), rgba(168,85,247,0.055) 55%, transparent),
            {panel};
        box-shadow: {card_shadow};
        overflow: hidden;
    }}

    .studio-workspace-heading::after {{
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 5px;
        height: 100%;
        background: {gradient_hero};
    }}

    .studio-workspace-heading .studio-eyebrow {{
        color: #8b5cf6 !important;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        margin-bottom: 0.55rem;
    }}

    .studio-workspace-heading h1 {{
        margin: 0;
        font-size: clamp(1.9rem, 3vw, 2.65rem);
        font-weight: 850;
        letter-spacing: -0.055em;
        line-height: 1.15;
    }}

    .studio-workspace-heading p {{
        color: {muted} !important;
        margin: 0.55rem 0 0;
        font-size: 0.96rem;
        line-height: 1.6;
    }}

    /* Main studio panels */
    .st-key-caption-source-panel,
    .st-key-caption-generation-panel,
    .st-key-caption-preview-panel,
    .st-key-caption-editor-panel,
    .st-key-summary-source-panel,
    .st-key-summary-settings-panel,
    .st-key-summary-generation-panel {{
        border: 1px solid rgba(129,140,248,0.28) !important;
        border-radius: 19px !important;
        background: linear-gradient(145deg, rgba(99,102,241,0.105), rgba(168,85,247,0.055) 52%, {panel}) !important;
        box-shadow: {card_shadow}, inset 0 1px 0 rgba(255,255,255,0.24);
        padding: 1.15rem 1.25rem !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }}

    .st-key-caption-source-panel:hover,
    .st-key-caption-generation-panel:hover,
    .st-key-summary-source-panel:hover,
    .st-key-summary-settings-panel:hover,
    .st-key-summary-generation-panel:hover {{
        border-color: rgba(129,140,248,0.55) !important;
        box-shadow: 0 8px 28px rgba(99,102,241,0.09);
    }}

    /* Section labels */
    .st-key-caption-source-panel h4,
    .st-key-caption-generation-panel h4,
    .st-key-caption-preview-panel h3,
    .st-key-caption-editor-panel h3,
    .st-key-summary-source-panel h3,
    .st-key-summary-settings-panel h3,
    .st-key-summary-generation-panel h3 {{
        font-weight: 750;
        letter-spacing: -0.025em;
    }}

    .studio-section-heading {{
        margin: 1.8rem 0 1.1rem;
        padding-bottom: 0.85rem;
        border-bottom: 1px solid {border};
    }}

    .studio-section-heading .studio-eyebrow {{
        color: #8b5cf6 !important;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        margin-bottom: 0.35rem;
    }}

    .studio-section-heading h2 {{
        font-size: clamp(1.35rem, 2.2vw, 1.8rem);
        font-weight: 800;
        letter-spacing: -0.045em;
        margin: 0;
    }}

    /* Upload area */
    [data-testid="stFileUploader"] {{
        border: 1.5px dashed rgba(129,140,248,0.55) !important;
        border-radius: 15px !important;
        background: rgba(99,102,241,0.035) !important;
        padding: 1rem !important;
    }}

    [data-testid="stFileUploader"]:hover {{
        border-color: #8b5cf6 !important;
        background: rgba(99,102,241,0.075) !important;
    }}

    /* Inputs */
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-baseweb="select"] > div {{
        border-radius: 12px !important;
    }}

    /* Video workspace */
    .st-key-caption-preview-panel [data-testid="stVideo"],
    .st-key-caption-preview-panel video,
    [data-testid="stVideo"] {{
        border-radius: 15px !important;
        overflow: hidden;
    }}

    /* Sidebar refinement */
    [data-testid="stSidebar"] {{
        box-shadow: 5px 0 28px rgba(15,23,42,0.035);
    }}

    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] label {{
        font-size: 0.83rem;
        font-weight: 650;
    }}

    @media (max-width: 700px) {{
        .studio-workspace-heading {{
            padding: 1.1rem 1rem 1.2rem;
            border-radius: 16px;
        }}

        .st-key-caption-source-panel,
        .st-key-caption-generation-panel,
        .st-key-caption-preview-panel,
        .st-key-caption-editor-panel,
        .st-key-summary-source-panel,
        .st-key-summary-settings-panel,
        .st-key-summary-generation-panel {{
            padding: 0.85rem !important;
            border-radius: 15px !important;
        }}
    }}

/* STUDIO WORKFLOW STEPPER V1 */

    /* STUDIO WORKFLOW STEPPER V1 */

    .studio-workflow {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding: 1rem 1.25rem;
        margin: 0.35rem 0 1.25rem;
        border: 1px solid {border};
        border-radius: 16px;
        background: {panel};
        box-shadow: {card_shadow};
    }}

    .studio-step {{
        display: flex;
        align-items: center;
        gap: 0.65rem;
        min-width: 0;
        color: {muted};
        font-size: 0.84rem;
        font-weight: 650;
        transition: color 0.2s ease;
    }}

    .studio-step-number {{
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        width: 32px;
        height: 32px;
        border: 1px solid {border};
        border-radius: 50%;
        background: {bg};
        font-size: 0.75rem;
        font-weight: 800;
    }}

    .studio-step--active {{
        color: #8b5cf6;
    }}

    .studio-step--active .studio-step-number {{
        color: white;
        background: linear-gradient(135deg, #6366f1, #a855f7);
        border-color: transparent;
        box-shadow: 0 3px 12px rgba(99,102,241,0.22);
    }}

    .studio-step--done {{
        color: #16a34a;
    }}

    .studio-step--done .studio-step-number {{
        color: white;
        background: #16a34a;
        border-color: #16a34a;
    }}

    .studio-step-line {{
        height: 1px;
        flex: 1;
        min-width: 12px;
        background: {border};
    }}

    @media (max-width: 700px) {{
        .studio-workflow {{
            align-items: flex-start;
            flex-direction: column;
            gap: 0.65rem;
            padding: 1rem;
        }}

        .studio-step-line {{
            width: 1px;
            height: 12px;
            margin-left: 15px;
            flex: none;
        }}
    }}

/* PREMIUM CUE EDITOR V1 */

    /* PREMIUM CUE EDITOR V1 */

    .cue-editor-meta {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        margin: 0.5rem 0 1rem;
        color: {muted};
        font-size: 0.78rem;
        font-weight: 650;
    }}

    [class*="st-key-cue-card-"] {{
        padding: 0.85rem 0.95rem !important;
        margin-bottom: 0.7rem;
        border-radius: 13px !important;
        border-color: rgba(129,140,248,0.25) !important;
        background: linear-gradient(135deg, rgba(99,102,241,0.085), rgba(168,85,247,0.035) 60%, {bg}) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.18);
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }}

    [class*="st-key-cue-card-"]:hover {{
        border-color: rgba(129,140,248,0.65) !important;
        box-shadow: 0 3px 14px rgba(99,102,241,0.07);
    }}

    .cue-card-heading {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.45rem;
    }}

    .cue-card-number {{
        color: #8b5cf6;
        font-size: 0.76rem;
        font-weight: 850;
        letter-spacing: 0.04em;
    }}

    .cue-card-time {{
        color: {muted};
        font-size: 0.72rem;
        font-weight: 650;
        font-variant-numeric: tabular-nums;
    }}

    [class*="st-key-cue-card-"] [data-testid="stWidgetLabel"] {{
        display: none;
    }}

    [class*="st-key-cue-card-"] textarea {{
        border-radius: 10px !important;
        line-height: 1.55 !important;
        font-size: 0.9rem !important;
    }}

    .cue-editor-meta + div [data-testid="stFormSubmitButton"] button {{
        min-height: 46px;
        border-radius: 12px;
    }}




    /* ==================================================
       UNIFIED BUTTON SYSTEM — LIGHT & DARK MODE
       Default: white / dark text
       Hover: blue / white text
       Focus after pointer exit: white / dark text
       ================================================== */

    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button,
    div[data-testid="stFormSubmitButton"] > button,
    .stButton > button,
    .stDownloadButton > button,
    button[data-testid^="stBaseButton-"] {{
        background: #ffffff !important;
        background-color: #ffffff !important;
        background-image: none !important;
        color: #1f2937 !important;
        border: 1px solid #d1d5db !important;
        border-radius: 12px !important;
        box-shadow: none !important;
        font-weight: 650 !important;
        min-height: 44px;
        transition:
            background-color 0.18s ease,
            color 0.18s ease,
            border-color 0.18s ease,
            box-shadow 0.18s ease !important;
    }}

    /* Default text color, including nested Streamlit elements */
    div[data-testid="stButton"] > button *,
    div[data-testid="stDownloadButton"] > button *,
    div[data-testid="stFormSubmitButton"] > button *,
    .stButton > button *,
    .stDownloadButton > button *,
    button[data-testid^="stBaseButton-"] * {{
        color: #1f2937 !important;
    }}

    /* Blue hover — applies equally to primary and secondary buttons */
    div[data-testid="stButton"] > button:not(:disabled):hover,
    div[data-testid="stDownloadButton"] > button:not(:disabled):hover,
    div[data-testid="stFormSubmitButton"] > button:not(:disabled):hover,
    .stButton > button:not(:disabled):hover,
    .stDownloadButton > button:not(:disabled):hover,
    button[data-testid^="stBaseButton-"]:not(:disabled):hover {{
        background: #2563eb !important;
        background-color: #2563eb !important;
        background-image: none !important;
        color: #ffffff !important;
        border-color: #2563eb !important;
        box-shadow: 0 4px 14px rgba(37,99,235,0.22) !important;
        transform: translateY(-1px);
    }}

    /* Force white text on every nested element while hovering */
    div[data-testid="stButton"] > button:not(:disabled):hover *,
    div[data-testid="stDownloadButton"] > button:not(:disabled):hover *,
    div[data-testid="stFormSubmitButton"] > button:not(:disabled):hover *,
    .stButton > button:not(:disabled):hover *,
    .stDownloadButton > button:not(:disabled):hover *,
    button[data-testid^="stBaseButton-"]:not(:disabled):hover * {{
        color: #ffffff !important;
    }}

    /* Focus must not keep the button blue after pointer exit */
    div[data-testid="stButton"] > button:focus:not(:hover),
    div[data-testid="stButton"] > button:active:not(:hover),
    div[data-testid="stDownloadButton"] > button:focus:not(:hover),
    div[data-testid="stDownloadButton"] > button:active:not(:hover),
    div[data-testid="stFormSubmitButton"] > button:focus:not(:hover),
    div[data-testid="stFormSubmitButton"] > button:active:not(:hover),
    .stButton > button:focus:not(:hover),
    .stButton > button:active:not(:hover),
    .stDownloadButton > button:focus:not(:hover),
    .stDownloadButton > button:active:not(:hover),
    button[data-testid^="stBaseButton-"]:focus:not(:hover),
    button[data-testid^="stBaseButton-"]:active:not(:hover) {{
        background: #ffffff !important;
        background-color: #ffffff !important;
        background-image: none !important;
        color: #1f2937 !important;
        border-color: #9ca3af !important;
        outline: 2px solid rgba(107,114,128,0.25) !important;
        outline-offset: 2px !important;
        box-shadow: none !important;
        transform: none !important;
    }}

    div[data-testid="stButton"] > button:focus:not(:hover) *,
    div[data-testid="stDownloadButton"] > button:focus:not(:hover) *,
    div[data-testid="stFormSubmitButton"] > button:focus:not(:hover) *,
    .stButton > button:focus:not(:hover) *,
    .stDownloadButton > button:focus:not(:hover) *,
    button[data-testid^="stBaseButton-"]:focus:not(:hover) * {{
        color: #1f2937 !important;
    }}

    /* Disabled buttons */
    div[data-testid="stButton"] > button:disabled,
    div[data-testid="stDownloadButton"] > button:disabled,
    div[data-testid="stFormSubmitButton"] > button:disabled,
    .stButton > button:disabled,
    .stDownloadButton > button:disabled,
    button[data-testid^="stBaseButton-"]:disabled {{
        background: #f3f4f6 !important;
        background-color: #f3f4f6 !important;
        background-image: none !important;
        color: #6b7280 !important;
        border-color: #d1d5db !important;
        box-shadow: none !important;
        outline: none !important;
        transform: none !important;
        opacity: 1 !important;
        cursor: not-allowed !important;
    }}

    div[data-testid="stButton"] > button:disabled *,
    div[data-testid="stDownloadButton"] > button:disabled *,
    div[data-testid="stFormSubmitButton"] > button:disabled *,
    .stButton > button:disabled *,
    .stDownloadButton > button:disabled *,
    button[data-testid^="stBaseButton-"]:disabled * {{
        color: #6b7280 !important;
    }}

</style>
    """, unsafe_allow_html=True)

    st.markdown(
        f"<script>document.documentElement.setAttribute('data-theme', '{theme_attr}');</script>",
        unsafe_allow_html=True,
    )

def render_brand_header() -> None:
    """Render the application logo without changing the browser favicon."""
    logo_html = ""
    logo_path = Path(__file__).resolve().parent / "icon.svg"

    try:
        if logo_path.is_file():
            encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
            logo_html = (
                f'<img class="brand-logo" '
                f'src="data:image/svg+xml;base64,{encoded}" '
                'alt="Albanian Captioner">'
            )
    except OSError:
        log.exception("Could not load application logo")

    subtitle = "AI-powered video captioning, editing and summary workspace"

    st.html(
        f"""
        <div class="brand-header">
            {logo_html}
            <div>
                <div class="brand-name">Albanian Captioner</div>
                <div class="brand-subtitle">{subtitle}</div>
            </div>
        </div>
        """
    )


UI_TEXT = {
    "AI Captioner & Clips": "AI Captioner & Clips",
    "AI Video Summary": "Përmbledhje AI e videos",
    "Albanian Captioner": "Albanian Captioner",
    "English video -> local Whisper transcript -> Gemini Albanian translation -> edit -> burn-in export": "Video në anglisht -> transkriptim lokal me Whisper -> përkthim në shqip me Gemini -> redaktim -> eksport",
    "Gemini API key": "Çelësi Gemini API",
    "Gemini model": "Modeli Gemini",
    "Whisper model size": "Madhësia e modelit Whisper",
    "Caption style": "Stili i titrave",
    "TikTok / Reels (word highlight)": "TikTok / Reels (theksim fjalësh)",
    "Classic subtitles": "Titra klasikë",
    "Font": "Fonti",
    "Text size (% of the shorter video side)": "Madhësia e tekstit (% e anës më të shkurtër të videos)",
    "UPPERCASE text": "Tekst ME SHKRONJA TË MËDHA",
    "Highlight colour": "Ngjyra e theksimit",
    "Position": "Pozicioni",
    "Burned-in font size": "Madhësia e fontit në video",
    "Free-tier Gemini data may be used by Google to improve its products. Avoid private videos.": "Google mund të përdorë të dhënat e nivelit falas të Gemini për përmirësimin e produkteve. Shmangni videot private.",
    "Upload a video (MP4/MOV)": "Ngarko video (MP4/MOV)",
    "...or paste a video URL (YouTube, TikTok, etc.)": "...ose vendos URL-në e videos (YouTube, TikTok, etj.)",
    "Generate Albanian subtitles": "Gjenero titrat në shqip",
    "Provide either an upload or a URL, not both.": "Jep ose një skedar të ngarkuar, ose një URL, jo të dyja.",
    "Upload a video or enter a URL first.": "Ngarko një video ose vendos fillimisht një URL.",
    "Missing Gemini API key. Set GEMINI_API_KEY or enter it in the sidebar.": "Mungon çelësi Gemini API. Vendos GEMINI_API_KEY ose shkruaje në panelin anësor.",
    "Enter a Gemini model name in the sidebar.": "Shkruaj emrin e modelit Gemini në panelin anësor.",
    "Subtitle editor": "Redaktori i titrave",
    "Preview & export": "Parapamje dhe eksport",
    "Save changes": "Ruaj ndryshimet",
    "Changes saved.": "Ndryshimet u ruajtën.",
    "Vertical clips (9:16)": "Klipe vertikale (9:16)",
    "Number of clips": "Numri i klipeve",
    "Min length (seconds)": "Kohëzgjatja minimale (sekonda)",
    "Max length (seconds)": "Kohëzgjatja maksimale (sekonda)",
    "Layout": "Paraqitja",
    "Find key moments": "Gjej momentet kryesore",
    "Proposed clips": "Klipet e propozuara",
    "Use": "Përdor",
    "Title": "Titulli",
    "Start cue": "Titri fillestar",
    "End cue": "Titri përfundimtar",
    "Render": "Gjenero",
    "Open clips folder": "Hap dosjen e klipeve",
    "Preview a clip": "Shiko një klip",
    "Choose a clip to preview": "Zgjidh një klip për parapamje",
    "Classic subtitles": "Titra klasikë",
    "Language": "Gjuha",
    "Shqip": "Shqip",
    "English": "English",
    "FFmpeg/ffprobe not found on PATH. Install FFmpeg and restart the terminal.": "FFmpeg/ffprobe nuk u gjet në PATH. Instalo FFmpeg dhe rinis terminalin.",
    "AI Video Summary": "Përmbledhje AI e videos",
    "Create a narrated 3, 4 or 5-minute video summary in Albanian and English.": "Krijo një përmbledhje video me narracion 3, 4 ose 5 minuta në shqip dhe anglisht.",
    "Source video": "Video burimore",
    "Upload source video (MP4/MOV)": "Ngarko videon burimore (MP4/MOV)",
    "Or video URL": "Ose URL e videos",
    "Target duration": "Kohëzgjatja e synuar",
    "Output aspect ratio": "Formati i videos",
    "Generate both summaries": "Gjenero të dyja përmbledhjet",
    "3 minutes": "3 minuta",
    "4 minutes": "4 minuta",
    "5 minutes": "5 minuta",
    "Landscape 16:9": "Horizontal 16:9",
    "Portrait 9:16": "Vertikal 9:16",
    "Summary outputs": "Përmbledhjet e krijuara",
    "Download Albanian summary": "Shkarko përmbledhjen shqip",
    "Download English summary": "Shkarko përmbledhjen anglisht",
    "The maximum length must be larger than the minimum length.": "Kohëzgjatja maksimale duhet të jetë më e madhe se ajo minimale.",
    "Missing Gemini API key.": "Mungon çelësi Gemini API.",
    "Asking Gemini to pick the best moments...": "Gemini po zgjedh momentet më të mira...",
    "The end cue is before the start cue.": "Titri përfundimtar është përpara titrit fillestar.",
    "Rendering is CPU-heavy: expect each clip to take about as long as it plays, or longer.": "Gjenerimi përdor shumë CPU: mund të zgjasë sa kohëzgjatja e klipit ose më shumë.",
    "Open clips folder": "Hap dosjen e klipeve",
    "Preview a clip": "Shiko një klip",
    "Choose a clip to preview": "Zgjidh një klip për parapamje",
    "Landscape 16:9": "Horizontal 16:9",
    "Portrait 9:16": "Vertikal 9:16",
    "minutes": "minuta",
    "Zëri shqip / Albanian voice": "Zëri në shqip",
    "English voice": "Zëri në anglisht",
    "Use only videos you own or are authorized to process. Video downloads may be restricted by platform terms or copyright.": "Përdor vetëm video që zotëron ose ke autorizim t'i përpunosh. Shkarkimi mund të kufizohet nga kushtet e platformës ose e drejta e autorit.",
    "Choose exactly one source: upload a video OR enter a URL.": "Zgjidh vetëm një burim: ngarko video OSE vendos URL.",
    "Both narrated summaries were generated successfully.": "Të dyja përmbledhjet me narracion u krijuan me sukses.",
    "File saved locally:": "Skedari u ruajt lokalisht:",
    "1) Find key moments, 2) adjust the proposals, 3) render. Clips use the Albanian text above (click Save changes first if you edited it) and are saved to a folder on this PC.": "1) Gjej momentet kryesore, 2) përshtat propozimet, 3) gjeneroji. Klipet përdorin tekstin shqip më sipër (kliko Ruaj ndryshimet nëse e ke redaktuar) dhe ruhen në një dosje në këtë kompjuter.",
    "Number of clips": "Numri i klipeve",
    "Min length (seconds)": "Kohëzgjatja minimale (sekonda)",
    "Max length (seconds)": "Kohëzgjatja maksimale (sekonda)",
    "Proposed clips": "Klipet e propozuara",
    "Use": "Përdor",
    "Title": "Titulli",
    "Start cue": "Titri fillestar",
    "End cue": "Titri përfundimtar",
    "Opens with: ": "Fillon me: ",
    "Preview style (first ": "Parapamje e stilit ( ",
    " s)": " sekondat e para)",
    "Render ": "Gjenero ",
    " clip(s)": " klip(e)",
    "Preview a clip": "Shiko një klip",
    "Choose a clip to preview": "Zgjidh një klip për parapamje",
    "Rendering clips...": "Po gjenerohen klipet...",
    "All clips rendered.": "Të gjitha klipet u gjeneruan.",
    "The transcription is saved: click Generate again with the same video to retry only the translation.": "Transkriptimi është ruajtur: kliko Gjenero përsëri me të njëjtën video për të provuar vetëm përkthimin.",
    "Render complete.": "Gjenerimi përfundoi.",
    "Rendering video with FFmpeg...": "Po gjenerohet video me FFmpeg...",
    "Rendering preview with FFmpeg...": "Po gjenerohet parapamja me FFmpeg...",
    "The source video is ": "Video burimore është ",
    " MB, so the in-page player is turned off to save memory.": " MB, ndaj player-i në faqe çaktivizohet për të kursyer memorien.",
    "The exported file is ": "Skedari i eksportuar është ",
    " MB; too large for a browser download. It is here: ": " MB; shumë i madh për shkarkim nga shfletuesi. Gjendet këtu: ",
    "This clip is longer than ": "Ky klip është më i gjatë se ",
    " seconds.": " sekonda.",
    "The end cue is before the start cue.": "Titri përfundimtar është përpara titrit fillestar.",
    "Missing Gemini API key. Set GEMINI_API_KEY or enter it in the sidebar.": "Mungon çelësi Gemini API. Vendos GEMINI_API_KEY ose shkruaje në panelin anësor.",
    "Enter a Gemini model name in the sidebar.": "Shkruaj emrin e modelit Gemini në panelin anësor.",
    "Provide either an upload or a URL, not both.": "Jep ose një skedar të ngarkuar, ose një URL, jo të dyja.",
    "Upload a video or enter a URL first.": "Ngarko një video ose vendos fillimisht një URL.",
    "The maximum length must be larger than the minimum length.": "Kohëzgjatja maksimale duhet të jetë më e madhe se ajo minimale.",
    "Unexpected error: ": "Gabim i papritur: ",
    "Preview style": "Parapamje e stilit",
    "Export full video with burned-in captions": "Eksporto videon e plotë me titrat e integruar",
    "Download MP4 with Albanian captions": "Shkarko MP4 me titra shqip",
    "Gemini API key loaded from environment.": "Çelësi Gemini API u lexua nga variablat e mjedisit.",
    "From Google AI Studio.": "Nga Google AI Studio.",
    "Cue ": "Titër ",
    "Classic subtitles": "Titra klasikë",
    "Center": "Qendër",
    "Lower-middle": "Poshtë në mes",
    "Lower-middle": "Poshtë në mes",
    "Yellow": "E verdhë",
    "Green": "Jeshile",
    "Cyan": "Cian",
    "Pink": "Rozë",
    "Orange": "Portokalli",
    "Impact": "Impact",
    "Arial Black": "Arial Black",
    "Arial Bold": "Arial Bold",
    "Language": "Gjuha / Language",
    "Rendering clips...": "Po gjenerohen klipet...",
    "Rendering clips": "Po gjenerohen klipet",
    "All clips rendered.": "Të gjitha klipet u gjeneruan.",
    "The player shows plain captions. The TikTok/Reels style only appears after rendering.": "Player-i shfaq titrat e thjeshtë. Stili TikTok/Reels shfaqet vetëm pas gjenerimit.",
    "Enable captions with the CC button in the player. MOV files may not preview in every browser; export still works.": "Aktivizo titrat me butonin CC në player. Skedarët MOV mund të mos shfaqen në çdo shfletues; eksporti funksionon gjithsesi.",
    "Click **Save changes** in the editor before previewing or exporting.": "Kliko **Ruaj ndryshimet** në redaktues përpara parapamjes ose eksportit.",
    "Export full video with burned-in captions": "Eksporto videon e plotë me titrat e integruar",
    "Download MP4 with Albanian captions": "Shkarko MP4 me titra shqip",
    "Find key moments": "Gjej momentet kryesore",
    "Crop position (0 = left edge, 100 = right edge)": "Pozicioni i prerjes (0 = skaji majtas, 100 = skaji djathtas)",
    "Proposed clips": "Klipet e propozuara",
    "Start cue": "Titri fillestar",
    "End cue": "Titri përfundimtar",
    "Opens with: ": "Fillon me: ",
    "Rendering clips...": "Po gjenerohen klipet...",
    "Saved ": "U ruajtën ",
    "clip(s) in: ": " klip(e) në: ",
    "Reusing the saved transcription of this video (skipping download and transcription).": "Po ripërdoret transkriptimi i ruajtur i kësaj videoje (pa shkarkim dhe transkriptim të ri).",
    "Downloading video with yt-dlp...": "Po shkarkohet video me yt-dlp...",
    "Extracting audio...": "Po nxirret audio...",
    "Transcribing English speech locally...": "Po transkriptohet lokalisht të folurit në anglisht...",
    "Translating to Albanian with Gemini...": "Po përkthehet në shqip me Gemini...",
    "Unexpected error: ": "Gabim i papritur: ",
    "Upload source video (MP4/MOV)": "Ngarko videon burimore (MP4/MOV)",
    "Or video URL": "Ose URL e videos",
    "Target duration": "Kohëzgjatja e synuar",
    "Output aspect ratio": "Formati i videos",
    "Generate both summaries": "Gjenero të dyja përmbledhjet",
    "Gemini is preparing both narration scripts and selecting footage...": "Gemini po përgatit të dy skenarët e narracionit dhe po zgjedh pamjet...",
    "Generating Albanian narration and video...": "Po gjenerohet narracioni dhe videoja në shqip...",
    "Albanian summary complete...": "Përmbledhja shqip përfundoi...",
    "English summary complete...": "Përmbledhja anglisht përfundoi...",
    "Transcribing source video locally with Whisper...": "Po transkriptohet lokalisht videoja burimore me Whisper...",
    "Transcribing source video...": "Po transkriptohet videoja burimore...",
    "Gemini quota or rate limit exceeded (free-tier limits). Wait a few minutes and retry.": "Është tejkaluar kuota ose kufiri i kërkesave të Gemini (niveli falas). Prit disa minuta dhe provo përsëri.",
    "Gemini rejected the request. Check the API key, and whether the free tier is available in your region.": "Gemini refuzoi kërkesën. Kontrollo çelësin API dhe nëse niveli falas është i disponueshëm në rajonin tënd.",
    "Gemini model not found. Change the model name in the sidebar.": "Modeli Gemini nuk u gjet. Ndrysho emrin e modelit në panelin anësor.",
    "min": "min",
    "minutes": "minuta",
    "Rendering clips...": "Po gjenerohen klipet...",
    "Render complete.": "Gjenerimi përfundoi.",
    "All clips rendered.": "Të gjitha klipet u gjeneruan.",
    "The transcription is saved: click Generate again with the same video to retry only the translation.": "Transkriptimi është ruajtur: kliko Gjenero përsëri me të njëjtën video për të provuar vetëm përkthimin.",
    "The maximum length must be larger than the minimum length.": "Kohëzgjatja maksimale duhet të jetë më e madhe se ajo minimale.",
    "Use only videos you own or are authorized to process. Video downloads may be restricted by platform terms or copyright.": "Përdor vetëm video që zotëron ose ke autorizim t'i përpunosh. Shkarkimi mund të kufizohet nga kushtet e platformës ose e drejta e autorit.",
    "Choose exactly one source: upload a video OR enter a URL.": "Zgjidh vetëm një burim: ngarko video OSE vendos URL.",
    "Both narrated summaries were generated successfully.": "Të dyja përmbledhjet me narracion u krijuan me sukses.",
    "Language": "Gjuha / Language",
    "Zëri shqip / Albanian voice": "Zëri në shqip",
    "English voice": "Zëri në anglisht",
    "The source video is ": "Video burimore është ",
    " MB, so the in-page player is turned off to save memory.": " MB, ndaj player-i në faqe çaktivizohet për të kursyer memorien.",
    "The exported file is ": "Skedari i eksportuar është ",
    " MB; too large for a browser download. It is here: ": " MB; shumë i madh për shkarkim nga shfletuesi. Gjendet këtu: ",
    "This clip is longer than ": "Ky klip është më i gjatë se ",
    " seconds.": " sekonda.",
    "Unexpected error: ": "Gabim i papritur: ",

    "Blurred background (whole frame visible)": "Sfond i turbullt (e gjithë pamja duket)",
    "Center crop (fills the screen)": "Prerje në qendër (mbush ekranin)",
    "Lower-middle": "Poshtë në mes",
    "Center": "Në qendër",
    "Yellow": "E verdhë",
    "Green": "Jeshile",
    "Cyan": "Cian",
    "Pink": "Rozë",
    "Orange": "Portokalli",
    "Preview style (first": "Parapamje e stilit (sekondat e para",
    "Proposed clips": "Klipet e propozuara",
    " (edit the title or the start/end cue numbers, untick to skip)": " (redakto titullin ose numrat e titrave fillestarë/përfundimtarë; hiq shenjën për ta anashkaluar)",
    "Number of clips": "Numri i klipeve",
    "Min length (seconds)": "Kohëzgjatja minimale (sekonda)",
    "Max length (seconds)": "Kohëzgjatja maksimale (sekonda)",
    "Rendering is CPU-heavy: expect each clip to take about as long as it plays, or longer.": "Gjenerimi përdor shumë CPU: mund të zgjasë sa kohëzgjatja e klipit ose më shumë.",
    "Saved ": "U ruajtën ",
    " clip(s) in: ": " klip(e) në: ",
    "Open clips folder": "Hap dosjen e klipeve",
    "Preview a clip": "Shiko një klip",
    "Choose a clip to preview": "Zgjidh një klip për parapamje",
    "Crop position (0 = left edge, 100 = right edge)": "Pozicioni i prerjes (0 = skaji majtas, 100 = skaji djathtas)",
    "The player shows plain captions. The TikTok/Reels style only appears after rendering.": "Player-i shfaq titrat e thjeshtë. Stili TikTok/Reels shfaqet vetëm pas gjenerimit.",
    "Enable captions with the CC button in the player. MOV files may not preview in every browser; export still works.": "Aktivizo titrat me butonin CC në player. Skedarët MOV mund të mos shfaqen në çdo shfletues; eksporti funksionon gjithsesi.",
    "Click **Save changes** in the editor before previewing or exporting.": "Kliko **Ruaj ndryshimet** në redaktues përpara parapamjes ose eksportit.",
    "Export full video with burned-in captions": "Eksporto videon e plotë me titrat e integruar",
    "Download MP4 with Albanian captions": "Shkarko MP4 me titra shqip",
    "Upload source video (MP4/MOV)": "Ngarko videon burimore (MP4/MOV)",
    "Or video URL": "Ose URL e videos",
    "Target duration": "Kohëzgjatja e synuar",
    "Output aspect ratio": "Formati i videos",
    "Generate both summaries": "Gjenero të dyja përmbledhjet",
    "Summary outputs": "Përmbledhjet e krijuara",
    "Download Albanian summary": "Shkarko përmbledhjen shqip",
    "Download English summary": "Shkarko përmbledhjen anglisht",

}

def T(value: str) -> str:
    """Translate a UI string using the current session language."""
    if st.session_state.get("ui_language", "en") == "en":
        return value
    if value in UI_TEXT:
        return UI_TEXT[value]
    if value.startswith("The source video is ") and " MB, so the in-page player is turned off to save memory." in value:
        middle = value[len("The source video is "):].split(" MB, so the in-page player is turned off to save memory.", 1)[0]
        return f"Video burimore është {middle} MB, ndaj player-i në faqe çaktivizohet për të kursyer memorien."
    if value.startswith("The exported file is ") and " MB; too large for a browser download. It is here: " in value:
        middle = value[len("The exported file is "):].split(" MB; too large for a browser download. It is here: ", 1)
        return f"Skedari i eksportuar është {middle[0]} MB; shumë i madh për shkarkim nga shfletuesi. Gjendet këtu: {middle[1]}"
    if value.startswith("This clip is longer than ") and value.endswith(" seconds."):
        middle = value[len("This clip is longer than "):-len(" seconds.")]
        return f"Ky klip është më i gjatë se {middle} sekonda."
    # Prefix translations cover messages that include dynamic numbers or paths.
    prefixes = (
        ("The source video is ", "Video burimore është "),
        ("The exported file is ", "Skedari i eksportuar është "),
        ("This clip is longer than ", "Ky klip është më i gjatë se "),
        ("Unexpected error: ", "Gabim i papritur: "),
        ("Rendering ", "Po gjenerohet "),
        ("Transcribing English speech locally...", "Po transkriptohet lokalisht të folurit në anglisht..."),
        ("Translating to Albanian with Gemini...", "Po përkthehet në shqip me Gemini..."),
        ("Transcribing source video...", "Po transkriptohet videoja burimore..."),
    )
    for source, target in prefixes:
        if value.startswith(source):
            return target + value[len(source):]
    return value


# --------------------------------------------------------------------------- #
# Data model + SRT building
# --------------------------------------------------------------------------- #
@dataclass
class Cue:
    index: int
    start: str  # "HH:MM:SS,mmm"
    end: str
    en: str     # original English (read-only reference)
    text: str   # editable Albanian
    t0: float = 0.0                              # cue start, seconds
    t1: float = 0.0                              # cue end, seconds
    wt: list = field(default_factory=list)       # start time of each English word, seconds


@dataclass
class TikTokStyle:
    font: str
    size_pct: float
    uppercase: bool
    color: str
    position: str


def format_ts(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(cues: list[Cue], wrap: bool = True) -> str:
    out: list[str] = []
    n = 0
    for c in cues:
        text = c.text.strip()
        if not text:
            continue
        if wrap:
            text = "\n".join(
                textwrap.fill(line, BURN_IN_LINE_WIDTH) for line in text.splitlines() if line.strip()
            )
        n += 1
        out.append(f"{n}\n{c.start} --> {c.end}\n{text}\n")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# TikTok / Reels style: ASS captions, one event per highlighted word
# --------------------------------------------------------------------------- #
def format_ass_time(cs: int) -> str:
    cs = max(0, cs)
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def clean_ass_word(word: str, uppercase: bool) -> str:
    word = re.sub(r"[{}\\]", "", word).strip()
    return word.upper() if uppercase else word


def albanian_word_times(cue: Cue, n: int) -> list[float]:
    """Estimate start times for n Albanian words from the English word start times."""
    ws = list(cue.wt) or [cue.t0]
    m = len(ws)
    starts: list[float] = []
    for i in range(n):
        p = i * m / n
        lo = min(int(p), m - 1)
        frac = p - lo
        a = ws[lo]
        b = ws[lo + 1] if lo + 1 < m else cue.t1
        starts.append(a + frac * max(0.0, b - a))
    return starts


def caption_word_times(cue: Cue, n: int, language: str = "sq") -> list[float]:
    """Use native Whisper word timings for English and estimated timings for Albanian."""
    if n <= 0:
        return []

    if language == "en" and len(cue.wt) == n:
        return list(cue.wt)

    return albanian_word_times(cue, n)


def make_measure(font_file: Path | None, font_label: str, size: int) -> Callable[[str], float]:
    """Return a function that estimates the rendered pixel width of a text."""
    try:
        from PIL import ImageFont

        if font_file is not None and font_file.exists():
            big = ImageFont.truetype(str(font_file), 1000)
            ascent, descent = big.getmetrics()
            # libass sizes fonts so that (ascent + descent) equals the ASS font size
            ratio = 1000.0 / max(1, ascent + descent)
            fnt = ImageFont.truetype(str(font_file), max(1, round(size * ratio)))
            return lambda text: float(fnt.getlength(text))
    except Exception:  # Pillow missing or font unreadable: fall back to an estimate
        log.warning("Could not measure text with the font file; using a rough estimate.")
    factor = FALLBACK_WIDTH_FACTOR.get(font_label, 0.65)
    return lambda text: len(text) * size * factor


def group_words(words: list[str], measure: Callable[[str], float], max_width: float) -> list[list[int]]:
    """Group words so that every group fits on ONE line."""
    groups: list[list[int]] = []
    cur: list[int] = []
    for i in range(len(words)):
        candidate = " ".join(words[j] for j in cur + [i])
        if cur and (len(cur) >= MAX_GROUP_WORDS or measure(candidate) > max_width):
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def build_readable_ass(
    cues: list[Cue],
    width: int,
    height: int,
    style: TikTokStyle,
    font_file: Path | None = None,
    bottom_margin_frac: float = 0.30,
    caption_language: str = "sq",
) -> str:
    """
    Fixed-font subtitles with exactly two visual rows.

    Standard layout: 3 + 3 words.
    Compact layout: 2 + 2 words.

    Odd word counts are handled by visually binding a
    neighboring pair with a non-breaking space.
    """

    fontname, _, bold = FONT_CHOICES[style.font]

    # Fixed font size for the complete video.
    size = max(
        12,
        round(min(width, height) * style.size_pct / 100)
    )

    outline = max(2, round(size * 0.09))
    margin_lr = round(width * 0.07)

    if style.position == "Center":
        align, margin_v = 5, 0
        pos_tag = "{\\an5\\pos(%d,%d)}" % (
            width // 2, height // 2
        )
    else:
        align, margin_v = 2, round(height * bottom_margin_frac)
        pos_tag = "{\\an2\\pos(%d,%d)}" % (
            width // 2, height - margin_v
        )

    caption_colour = HIGHLIGHT_COLORS[style.color]

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Tik,{fontname},{size},&H00{caption_colour},"
        f"&H00{caption_colour},&H00000000,&H80000000,{bold},0,0,0,"
        f"100,100,0,0,1,{outline},0,{align},{margin_lr},"
        f"{margin_lr},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text",
    ]

    # -----------------------------------------------------
    # 1. Create Albanian word tokens with estimated timing.
    # -----------------------------------------------------

    tokens = []

    for cue in cues:
        words = [
            clean_ass_word(word, style.uppercase)
            for word in cue.text.split()
        ]
        words = [word for word in words if word]

        if not words:
            continue

        cue_start = max(0.0, float(cue.t0))
        cue_end = max(float(cue.t1), cue_start + 0.20)

        starts = caption_word_times(cue, len(words), caption_language)

        normalized = []
        previous = cue_start

        for value in starts:
            value = max(cue_start, min(float(value), cue_end))
            value = max(previous, value)
            normalized.append(value)
            previous = value

        for i, word in enumerate(words):
            word_start = normalized[i]

            if i + 1 < len(normalized):
                word_end = normalized[i + 1]
            else:
                word_end = cue_end

            word_end = max(word_start + 0.05, word_end)

            tokens.append([
                word_start,
                word_end,
                word,
            ])

    tokens.sort(key=lambda item: item[0])

    # -----------------------------------------------------
    # 2. Split into continuous speech runs.
    #    Do not combine captions across long silences.
    # -----------------------------------------------------

    runs = []
    current_run = []
    max_speech_gap = 1.8

    for token in tokens:
        if current_run:
            gap = token[0] - current_run[-1][1]

            if gap > max_speech_gap:
                runs.append(current_run)
                current_run = []

        current_run.append(token)

    if current_run:
        runs.append(current_run)

    # -----------------------------------------------------
    # 3. Make odd runs even without deleting any words.
    #
    #    Example:
    #    "I want to go home" becomes
    #    "I want" + "to<NBSP>go" + "home"
    #    where the paired words stay visually together.
    # -----------------------------------------------------

    prepared_runs = []

    for run in runs:
        run = [list(token) for token in run]

        if len(run) % 2 == 1 and len(run) >= 5:
            best_index = None
            best_score = None

            for i in range(len(run) - 1):
                gap = max(0.0, run[i + 1][0] - run[i][1])
                char_count = len(run[i][2]) + len(run[i + 1][2])

                score = (
                    gap,
                    char_count,
                )

                if best_score is None or score < best_score:
                    best_score = score
                    best_index = i

            if best_index is not None:
                i = best_index

                merged = [
                    run[i][0],
                    run[i + 1][1],
                    run[i][2] + "\u00a0" + run[i + 1][2],
                ]

                run[i:i + 2] = [merged]

        prepared_runs.append(run)

    # -----------------------------------------------------
    # 4. Partition into groups of 4 or 6 visual units.
    #
    #    6 units = 3 + 3
    #    4 units = 2 + 2
    #
    #    Prefer groups of 6 when possible.
    # -----------------------------------------------------

    groups = []

    def partition_size(count: int) -> list[int] | None:
        if count < 4 or count % 2 != 0:
            return None

        result = []
        remaining = count

        while remaining > 0:
            if remaining >= 6 and (remaining - 6 == 0 or remaining - 6 >= 4):
                result.append(6)
                remaining -= 6
            elif remaining >= 4:
                result.append(4)
                remaining -= 4
            else:
                return None

        return result

    for run in prepared_runs:
        sizes = partition_size(len(run))

        if sizes is None:
            # A run with fewer than four usable visual units
            # cannot form two rows of at least two units.
            continue

        position = 0

        for group_size in sizes:
            group = run[position:position + group_size]
            position += group_size

            if len(group) in (4, 6):
                groups.append(group)

    # -----------------------------------------------------
    # 5. Render each group as exactly two rows.
    # -----------------------------------------------------

    for index, group in enumerate(groups):
        if len(group) == 6:
            first_row = " ".join(item[2] for item in group[:3])
            second_row = " ".join(item[2] for item in group[3:])

        elif len(group) == 4:
            first_row = " ".join(item[2] for item in group[:2])
            second_row = " ".join(item[2] for item in group[2:])

        else:
            continue

        group_start = max(0.0, group[0][0])
        group_end = max(group[-1][1], group_start + 0.35)

        # Avoid overlapping consecutive caption events.
        if index + 1 < len(groups):
            next_start = groups[index + 1][0][0]

            if next_start > group_start:
                group_end = min(group_end, next_start)

        group_end = max(group_end, group_start + 0.10)

        start_cs = int(round(group_start * 100))
        end_cs = max(
            start_cs + 10,
            int(round(group_end * 100))
        )

        caption_text = (
            pos_tag
            + first_row
            + r"\N"
            + second_row
        )

        lines.append(
            "Dialogue: 0,%s,%s,Tik,,0,0,0,,%s"
            % (
                format_ass_time(start_cs),
                format_ass_time(end_cs),
                caption_text,
            )
        )

    return "\n".join(lines) + "\n"




def build_ass(
    cues: list[Cue],
    width: int,
    height: int,
    style: TikTokStyle,
    font_file: Path | None = None,
    bottom_margin_frac: float = 0.30,
    min_word_step: float = 0.0,
    caption_language: str = "sq",
) -> str:
    fontname, _, bold = FONT_CHOICES[style.font]
    size = max(12, round(min(width, height) * style.size_pct / 100))
    outline = max(2, round(size * 0.09))
    margin_lr = round(width * 0.07)
    max_text_width = (width - 2 * margin_lr) * 0.92 - 2 * outline
    measure = make_measure(font_file, style.font, size)

    # Every event gets an explicit \pos: libass never stacks/shifts events that have one.
    if style.position == "Center":
        align, margin_v = 5, 0
        pos_tag = "{\\an5\\pos(%d,%d)}" % (width // 2, height // 2)
    else:
        align, margin_v = 2, round(height * bottom_margin_frac)
        pos_tag = "{\\an2\\pos(%d,%d)}" % (width // 2, height - margin_v)
    hl = HIGHLIGHT_COLORS[style.color]

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Tik,{fontname},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
        f"{bold},0,0,0,100,100,0,0,1,{outline},0,{align},{margin_lr},{margin_lr},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[tuple[int, int, str]] = []
    for cue in cues:
        words = [clean_ass_word(w, style.uppercase) for w in cue.text.split()]
        words = [w for w in words if w]
        if not words:
            continue
        n = len(words)
        starts = caption_word_times(cue, n, caption_language)

        # Summary-only readability adjustment:
        # keep word highlights readable without exceeding the caption interval.
        if min_word_step > 0 and n > 1 and cue.t1 > cue.t0:
            available = cue.t1 - cue.t0
            step = min(min_word_step, available / (n - 1))

            for i in range(1, n):
                lower = starts[i - 1] + step
                upper = cue.t1 - (n - 1 - i) * step
                starts[i] = min(max(starts[i], lower), upper)

        ends = starts[1:] + [max(cue.t1, starts[-1] + 0.25)]
        for group in group_words(words, measure, max_text_width):
            for i in group:
                parts = []
                for j in group:
                    if j == i:
                        parts.append("{\\1c&H" + hl + "&}" + words[j] + "{\\1c&HFFFFFF&}")
                    else:
                        parts.append(words[j])
                s_cs = int(round(starts[i] * 100))
                e_cs = max(int(round(ends[i] * 100)), s_cs + 3)
                events.append((s_cs, e_cs, pos_tag + " ".join(parts)))

    # No two events may overlap in time: clip every event at the start of the next one.
    events.sort(key=lambda e: e[0])
    for k, (s_cs, e_cs, text) in enumerate(events):
        if k + 1 < len(events):
            e_cs = min(e_cs, events[k + 1][0])
        if e_cs - s_cs < 2:
            continue
        lines.append(
            "Dialogue: 0,%s,%s,Tik,,0,0,0,,%s" % (format_ass_time(s_cs), format_ass_time(e_cs), text)
        )
    return "\n".join(lines) + "\n"


def prepare_font(workdir: Path, font_label: str) -> Path | None:
    """Copy the chosen Windows font next to the ASS file so FFmpeg/libass can find it."""
    _, filename, _ = FONT_CHOICES[font_label]
    src = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / filename
    if not src.exists():
        return None
    dest = workdir / filename
    shutil.copy2(src, dest)
    return dest


# --------------------------------------------------------------------------- #
# Temp directory handling
# --------------------------------------------------------------------------- #
def new_workdir() -> Path:
    """Create a fresh per-job temp dir; remove the previous one. Also cleaned at process exit."""
    old = st.session_state.get("workdir")
    if old:
        shutil.rmtree(old, ignore_errors=True)
    path = tempfile.mkdtemp(prefix="sq_captioner_")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    st.session_state.workdir = path
    return Path(path)


# --------------------------------------------------------------------------- #
# FFmpeg / yt-dlp helpers
# --------------------------------------------------------------------------- #
def run_checked(cmd: list[str], what: str) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError as e:
        raise RuntimeError(f"{what}: executable not found ({cmd[0]}).") from e
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"{what} failed:\n{tail}")
    return proc.stdout


def probe_duration(path: Path) -> float:
    out = run_checked(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        "Reading video duration",
    )
    try:
        return float(out.strip())
    except ValueError:
        return 0.0


def probe_display_size(path: Path) -> tuple[int, int]:
    """Width and height as displayed (rotation metadata applied)."""
    out = run_checked(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)],
        "Reading video size",
    )
    try:
        info = json.loads(out)["streams"][0]
        width, height = int(info["width"]), int(info["height"])
    except (KeyError, IndexError, ValueError, TypeError) as e:
        raise RuntimeError("Could not read the video size (is there a video stream?).") from e
    rotation = 0
    try:
        rotation = int(float((info.get("tags") or {}).get("rotate", 0)))
    except (ValueError, TypeError):
        pass
    for side in info.get("side_data_list") or []:
        if "rotation" in side:
            try:
                rotation = int(float(side["rotation"]))
            except (ValueError, TypeError):
                pass
    if abs(rotation) % 180 == 90:
        width, height = height, width
    return width, height


def extract_audio(video: Path, workdir: Path) -> Path:
    audio = workdir / "audio.wav"
    run_checked(
        ["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(audio)],
        "Audio extraction",
    )
    if not audio.exists() or audio.stat().st_size < 1024:
        raise RuntimeError("Audio extraction produced no output. Does the video have an audio track?")
    return audio


def load_audio_array(path: Path):
    """Read the 16 kHz mono 16-bit WAV as float32 samples (bypasses PyAV decoding)."""
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
            raise RuntimeError("Unexpected audio format after extraction (expected 16 kHz mono 16-bit).")
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0



class PlatformBlockedError(RuntimeError):
    """Download refused by the platform (HTTP 403/429); retrying will not help."""


def _classify_download_error(url: str, message: str) -> str | None:
    """Return a user-facing explanation for known platform blocks, else None."""
    host = (urlparse(url).hostname or "").lower()
    low = message.lower()
    upload_hint = (
        "Download the video on your own device and use the upload box above "
        "(MP4 or MOV) instead."
    )
    if host.endswith(("youtube.com", "youtu.be")) and "403" in low:
        return (
            "YouTube refused the video download (HTTP 403). The app could read the "
            "video's metadata, but YouTube blocked the media stream. This usually "
            "happens when requests come from a cloud data-center IP, as on "
            "Streamlit Cloud, and it cannot be fixed with settings alone. "
            + upload_hint
        )
    if host.endswith("instagram.com") and ("429" in low or "login" in low or "rate-limit" in low):
        return (
            "Instagram refused the request (HTTP 429, too many requests). "
            "Instagram rate-limits and often requires a login for requests coming "
            "from cloud data-center IPs such as Streamlit Cloud. Retrying "
            "immediately will make this worse. " + upload_hint
        )
    return None


import contextlib as _contextlib
import sys as _sys

_BGUTIL_INSTALL_LOCK = threading.Lock()
_BGUTIL_INSTALL_TRIED = False
_ENV_HIDE_LOCK = threading.Lock()
_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def _is_youtube_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host.endswith(("youtube.com", "youtu.be"))


def _ensure_bgutil_deps(server_home: Path) -> None:
    """Install BGUtil's locked npm dependencies once per process.

    Streamlit Cloud only receives the sources, so node_modules is missing.
    Uses deno.lock with --frozen (exact versions, integrity hashes, no upgrades)
    and a minimal environment so install scripts never see API keys.
    """
    global _BGUTIL_INSTALL_TRIED
    if (server_home / "node_modules" / "commander").is_dir():
        return
    with _BGUTIL_INSTALL_LOCK:
        if _BGUTIL_INSTALL_TRIED or (server_home / "node_modules" / "commander").is_dir():
            return
        _BGUTIL_INSTALL_TRIED = True
        deno = shutil.which("deno") or str(Path(_sys.executable).parent / "deno")
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ}
        env["DENO_NO_UPDATE_CHECK"] = "1"
        try:
            result = subprocess.run(
                [deno, "install", "--frozen"],
                cwd=str(server_home), env=env, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=240, check=False,
            )
            print(f"[BGUtil] deno install finished with exit code {result.returncode}")
            if result.returncode != 0:
                print(f"[BGUtil] deno install stderr (tail): {result.stderr[-500:]}")
        except Exception as exc:
            print(f"[BGUtil] deno install failed: {type(exc).__name__}: {exc}")


@_contextlib.contextmanager
def _secrets_hidden_from_env():
    """Hide secret-looking environment variables while third-party JS runs.

    The yt-dlp BGUtil plugin starts a Deno script with a copy of os.environ and
    --allow-env --allow-net, so API keys must not be present during that window.
    """
    with _ENV_HIDE_LOCK:
        hidden = {
            k: v for k, v in os.environ.items()
            if any(m in k.upper() for m in _SECRET_ENV_MARKERS)
        }
        for k in hidden:
            os.environ.pop(k, None)
        try:
            yield
        finally:
            os.environ.update(hidden)


def download_video(url: str, workdir: Path) -> Path:
    import urllib.request
    import json

    try:
        with urllib.request.urlopen("https://api.ipify.org", timeout=10) as response:
            public_ip = response.read(100).decode("ascii").strip()
        print(f"[network diagnostic] Public egress IP: {public_ip}")
    except Exception as exc:
        print(f"[network diagnostic] Public IP lookup failed: {type(exc).__name__}: {exc}")

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a valid http(s) URL.")

    bgutil_url = "http://127.0.0.1:4416"
    http_bgutil_available = False

    try:
        with urllib.request.urlopen(f"{bgutil_url}/ping", timeout=5) as response:
            server_info = json.loads(response.read().decode("utf-8"))

        if server_info.get("version"):
            http_bgutil_available = True
            print(
                f"[BGUtil HTTP] Server available: "
                f"{bgutil_url} (version {server_info['version']})"
            )
    except Exception as exc:
        print(
            f"[BGUtil HTTP] Server unavailable: "
            f"{type(exc).__name__}: {exc}"
        )

    if http_bgutil_available:
        player_client = "mweb"
        extractor_args = {
            "youtube": {"player_client": [player_client]},
        }
        print("[YouTube] Using mweb with BGUtil HTTP.")
    else:
        player_client = "web_embedded"
        server_home = Path(__file__).resolve().parent / "bgutil" / "server"

        if not server_home.is_dir():
            raise RuntimeError(
                f"BGUtil script directory not found: {server_home}"
            )

        extractor_args = {
            "youtube": {"player_client": [player_client]},
            "youtubepot-bgutilscript": {
                "server_home": [str(server_home)]
            },
        }
        print(
            f"[YouTube] Using {player_client} with BGUtil Deno. "
            f"Server home: {server_home}"
        )

    is_youtube = _is_youtube_url(url)
    if is_youtube and not http_bgutil_available:
        _ensure_bgutil_deps(server_home)

    opts = {
        "outtmpl": str(workdir / "source.%(ext)s"),
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "source_address": "0.0.0.0",
        "force_ipv4": True,
        "impersonate": ImpersonateTarget.from_str("chrome-152:windows-10"),
        "quiet": False,
        "no_warnings": False,
        "verbose": True,
        "extractor_args": extractor_args,
    }

    try:
        with (_secrets_hidden_from_env() if is_youtube else _contextlib.nullcontext()):
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
    except yt_dlp.utils.DownloadError as exc:
        explanation = _classify_download_error(url, str(exc))
        if explanation:
            raise PlatformBlockedError(f"{explanation}\n\nTechnical details: {exc}") from exc
        raise RuntimeError(
            "Could not download the video. Check that the URL is public and correct.\n"
            f"Details: {exc}"
        ) from exc

    candidates = [
        path for path in workdir.glob("source.*")
        if path.suffix not in (".part", ".ytdl")
    ]

    if not candidates:
        raise RuntimeError("Download finished but no video file was found.")

    candidates.sort(
        key=lambda path: (path.suffix != ".mp4", -path.stat().st_size)
    )
    return candidates[0]


def burn_subtitles(
    video: Path,
    cues: list[Cue],
    workdir: Path,
    style: TikTokStyle | None,
    classic_font_size: int,
    on_progress: Callable[[float], None],
    preview: bool = False,
    caption_language: str = "sq",
) -> tuple[Path, str]:
    """Burn captions into the video. style=None -> classic subtitles. Returns (path, note)."""
    note = ""
    scale = "scale=trunc(iw/2)*2:trunc(ih/2)*2"

    if style is None:
        srt_text = build_srt(cues, wrap=True)
        if not srt_text.strip():
            raise ValueError("There are no non-empty subtitles to burn in.")
        (workdir / "subs.srt").write_text(srt_text, encoding="utf-8")
        classic_style = (
            f"FontName=Arial,FontSize={classic_font_size},PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=0,MarginV=30"
        )
        # Relative filename + cwd=workdir avoids Windows drive-letter/colon escaping problems.
        vf = f"{scale},subtitles=subs.srt:charenc=UTF-8:force_style='{classic_style}'"
    else:
        width, height = probe_display_size(video)
        font_file = prepare_font(workdir, style.font)
        if font_file is None:
            note = (
                f"The font file for '{style.font}' was not found in the Windows Fonts folder, "
                "so FFmpeg used a fallback font."
            )
        ass_text = build_readable_ass(
            cues, width, height, style, font_file,
            caption_language=caption_language,
        )
        if "Dialogue:" not in ass_text:
            raise ValueError("There are no non-empty subtitles to burn in.")
        (workdir / "captions.ass").write_text(ass_text, encoding="utf-8")
        vf = f"{scale},ass=captions.ass:fontsdir=."

    out = workdir / ("preview.mp4" if preview else "captioned.mp4")
    if out.exists():
        out.unlink()
    log_path = workdir / "ffmpeg.log"
    duration = probe_duration(video)
    if preview and duration > 0:
        duration = min(duration, float(PREVIEW_SECONDS))

    cmd = ["ffmpeg", "-y", "-i", str(video)]
    if preview:
        cmd += ["-t", str(PREVIEW_SECONDS)]
    cmd += [
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
        "-progress", "pipe:1", "-nostats", str(out),
    ]
    with open(log_path, "w", encoding="utf-8") as logf:
        try:
            proc = subprocess.Popen(
                cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=logf,
                text=True, encoding="utf-8", errors="replace",
            )
        except FileNotFoundError as e:
            raise RuntimeError("ffmpeg executable not found.") from e
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("out_time_ms=") and duration > 0:
                try:
                    seconds = int(line.split("=", 1)[1]) / 1_000_000  # value is in microseconds
                    on_progress(max(0.0, min(seconds / duration, 1.0)))
                except ValueError:
                    pass
        proc.wait()
    if proc.returncode != 0 or not out.exists():
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-10:])
        raise RuntimeError(
            "FFmpeg failed while burning subtitles. Your build may lack libass "
            f"(the 'subtitles'/'ass' filters).\n{tail}"
        )
    return out, note


# --------------------------------------------------------------------------- #
# Vertical clips: selection, layout and rendering
# --------------------------------------------------------------------------- #
def slugify(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", ascii_text).strip("-").lower()[:40]
    return slug or "clip"


_SENTENCE_END_RE = re.compile(r"[.!?…][\"'’”\)\]]*$")


def _cue_ends_complete_sentence(cue: Cue) -> bool:
    """Check both source and translated text for a clear sentence ending."""
    # English is the source speech transcript, so its punctuation is authoritative.
    # Use Albanian only as a fallback if the source text is unavailable.
    source = (cue.en or "").strip()
    translated = (cue.text or "").strip()
    if source:
        return bool(_SENTENCE_END_RE.search(source))
    return bool(_SENTENCE_END_RE.search(translated))


def expand_to_semantic_boundaries(
    cues: list[Cue], start_id: int, end_id: int, max_seconds: float = MAX_CLIP_SECONDS
) -> tuple[int, int]:
    """Expand proposed cue IDs so the edit does not begin/end mid-sentence."""
    pos = {c.index: i for i, c in enumerate(cues)}
    if start_id not in pos or end_id not in pos:
        raise ValueError("The selected clip refers to a cue that does not exist.")
    s, e = pos[start_id], pos[end_id]
    if e < s:
        raise ValueError("The clip end is before its start.")

    # If the previous cue is an unfinished fragment, include it as context.
    while s > 0 and not _cue_ends_complete_sentence(cues[s - 1]):
        s -= 1

    # Carry the ending forward until the current sentence/thought is closed.
    while e < len(cues) - 1 and not _cue_ends_complete_sentence(cues[e]):
        e += 1

    duration = cues[e].t1 - cues[s].t0
    if duration > max_seconds:
        raise ValueError(
            f"The complete thought needs {duration:.1f}s, exceeding the {max_seconds:.0f}s limit. "
            "Choose a different moment or allow a longer maximum clip length."
        )
    return cues[s].index, cues[e].index


def normalize_clips(
    items: list, cues: list[Cue], n_clips: int, min_s: float, max_s: float
) -> list[dict]:
    """Validate clip proposals, preserve valid clips and log rejection reasons."""
    pos = {c.index: p for p, c in enumerate(cues)}
    plan: list[dict] = []
    rejected: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    if not isinstance(items, list):
        raise ValueError("Gemini returned an invalid clips structure.")

    for it in items:
        if not isinstance(it, dict):
            reject("invalid_structure")
            continue

        try:
            raw_start = int(it["start_id"])
            raw_end = int(it["end_id"])
        except (KeyError, ValueError, TypeError, OverflowError):
            reject("invalid_ids")
            continue

        if raw_start not in pos or raw_end not in pos:
            reject("unknown_cue_ids")
            continue

        if pos[raw_end] < pos[raw_start]:
            raw_start, raw_end = raw_end, raw_start

        try:
            start_id, end_id = expand_to_semantic_boundaries(
                cues, raw_start, raw_end, max_s
            )
        except ValueError as e:
            if "exceeding" in str(e).lower():
                reject("semantic_expansion_exceeds_max")
            else:
                reject("invalid_boundaries")
            continue

        s, e = pos[start_id], pos[end_id]
        duration = cues[e].t1 - cues[s].t0

        if duration < min_s * 0.75:
            reject("too_short")
            continue
        if duration > max_s:
            reject("too_long")
            continue

        plan.append({
            "title": str(it.get("title") or "Clip").strip()[:80],
            "reason": str(it.get("reason") or "").strip(),
            "start_id": start_id,
            "end_id": end_id,
        })

    plan.sort(key=lambda d: pos[d["start_id"]])

    out: list[dict] = []
    last_end_pos = -1

    for item in plan:
        start_pos = pos[item["start_id"]]
        end_pos = pos[item["end_id"]]

        if start_pos <= last_end_pos:
            reject("overlapping_clips")
            continue

        out.append(item)
        last_end_pos = end_pos

        if len(out) >= n_clips:
            break

    if rejected:
        log.warning(
            "Clip validation: accepted=%d rejected=%s",
            len(out), rejected
        )

    return out


def select_clips(
    client: genai.Client, model: str, cues: list[Cue],
    n_clips: int, min_s: float, max_s: float
) -> list[dict]:
    """Select clips and make one supplemental request if valid clips are missing."""
    if not cues:
        raise ValueError("No transcript captions are available for clip selection.")

    usable_cues = [
        c for c in cues
        if (c.en or "").strip() or (c.text or "").strip()
    ]
    if not usable_cues:
        raise ValueError(
            "The transcript contains no usable text. Generate the subtitles again."
        )

    transcript_start = min(c.t0 for c in usable_cues)
    transcript_end = max(c.t1 for c in usable_cues)
    transcript_duration = transcript_end - transcript_start

    if transcript_duration < min_s * 0.75:
        raise ValueError(
            f"The transcript is only {transcript_duration:.1f} seconds long. "
            f"At least {min_s * 0.75:.1f} seconds are needed for the selected minimum clip length."
        )

    payload = {
        "target_clips": n_clips,
        "min_seconds": min_s,
        "max_seconds": max_s,
        "cues": [
            {
                "id": c.index,
                "start": round(c.t0, 1),
                "end": round(c.t1, 1),
                "en": " ".join(c.en.split()),
                "sq": " ".join(c.text.split()),
            }
            for c in usable_cues
        ],
    }

    contents = json.dumps(payload, ensure_ascii=False)
    raw = _generate_json(client, model, CLIP_SYSTEM_PROMPT, contents)

    try:
        data = _parse_json(raw)
    except (ValueError, TypeError) as e:
        log.warning("Gemini returned invalid clip JSON: %s", e)
        raise RuntimeError(
            "Gemini returned an unreadable clip proposal. Please try again."
        ) from e

    items = data.get("clips") if isinstance(data, dict) else data

    if not isinstance(items, list):
        raise RuntimeError(
            "Gemini's response did not contain a valid list of clips."
        )

    plan = normalize_clips(items, usable_cues, n_clips, min_s, max_s)

    # Map cue IDs to positions for ordering and overlap checks.
    cue_pos = {c.index: i for i, c in enumerate(usable_cues)}

    # If Gemini returned fewer valid clips, make one supplemental request.
    missing = n_clips - len(plan)

    if missing > 0:

        excluded_clips = [
            {
                "start_id": clip["start_id"],
                "end_id": clip["end_id"],
                "start": round(usable_cues[cue_pos[clip["start_id"]]].t0, 1),
                "end": round(usable_cues[cue_pos[clip["end_id"]]].t1, 1),
            }
            for clip in plan
        ]

        retry_payload = dict(payload)
        retry_payload["target_clips"] = missing
        retry_payload["excluded_clips"] = excluded_clips

        supplemental_prompt = (
            CLIP_SYSTEM_PROMPT
            + " This is a supplemental request to fill missing clip slots. "
            + "Return up to target_clips NEW clips only. "
            + "Do not repeat or overlap any interval listed in excluded_clips. "
            + "Every start_id and end_id must be an integer matching an exact cue ID "
            + "in the supplied cues. Do not invent, modify or guess cue IDs. "
            + "Return only the same JSON structure."
        )

        try:
            log.info(
                "Requesting %d supplemental clip(s); already accepted=%d.",
                missing, len(plan)
            )

            supplemental_raw = _generate_json(
                client,
                model,
                supplemental_prompt,
                json.dumps(retry_payload, ensure_ascii=False),
            )

            supplemental_data = _parse_json(supplemental_raw)
            supplemental_items = (
                supplemental_data.get("clips")
                if isinstance(supplemental_data, dict)
                else supplemental_data
            )

            if not isinstance(supplemental_items, list):
                raise ValueError("Supplemental response did not contain a clip list.")

            candidates = normalize_clips(
                supplemental_items,
                usable_cues,
                max(1, len(supplemental_items)),
                min_s,
                max_s,
            )

            used_ranges = [
                (cue_pos[clip["start_id"]], cue_pos[clip["end_id"]])
                for clip in plan
            ]

            for candidate in candidates:
                candidate_start = cue_pos[candidate["start_id"]]
                candidate_end = cue_pos[candidate["end_id"]]

                overlaps = any(
                    candidate_start <= used_end
                    and candidate_end >= used_start
                    for used_start, used_end in used_ranges
                )

                if overlaps:
                    log.warning(
                        "Supplemental clip rejected because it overlaps an existing clip."
                    )
                    continue

                plan.append(candidate)
                used_ranges.append((candidate_start, candidate_end))

                if len(plan) >= n_clips:
                    break

        except Exception as e:
            log.warning(
                "Supplemental clip selection failed; keeping %d valid clip(s): %s",
                len(plan), e
            )

    plan.sort(key=lambda clip: cue_pos[clip["start_id"]])

    if not plan:
        raise RuntimeError(
            "Gemini did not find any usable clips. The proposed moments may "
            "be too short, incomplete, overlapping, or outside the selected "
            "duration limits. Try a longer video or adjust the clip lengths."
        )

    log.info(
        "Clip selection completed: %d valid clip(s) out of %d requested.",
        len(plan), n_clips
    )
    return plan

def shift_cues(cues: list[Cue], offset: float) -> list[Cue]:
    return [
        replace(c, t0=c.t0 - offset, t1=c.t1 - offset, wt=[w - offset for w in c.wt])
        for c in cues
    ]


def clip_video_filter(layout: str, x_offset_pct: float) -> str:
    """Filter chain that turns any frame into 1080x1920 (before the captions are added)."""
    if layout.startswith("Center"):
        x = max(0.0, min(1.0, x_offset_pct / 100.0))
        return (
            "crop=w='min(iw,ih*9/16)':h='min(ih,iw*16/9)':x='(iw-out_w)*%.3f':y='(ih-out_h)/2',"
            "scale=%d:%d:flags=lanczos,setsar=1" % (x, CLIP_W, CLIP_H)
        )
    return (
        "split=2[a][b];"
        "[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=8:2,"
        "scale=%d:%d[bg];"
        "[b]scale=w=%d:h=%d:force_original_aspect_ratio=decrease:force_divisible_by=2[fg];"
        "[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1" % (CLIP_W, CLIP_H, CLIP_W, CLIP_H)
    )


def run_ffmpeg_progress(
    cmd: list[str], cwd: Path, duration: float, on_progress: Callable[[float], None], log_path: Path
) -> None:
    with open(log_path, "w", encoding="utf-8") as logf:
        try:
            proc = subprocess.Popen(
                cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=logf,
                text=True, encoding="utf-8", errors="replace",
            )
        except FileNotFoundError as e:
            raise RuntimeError("ffmpeg executable not found.") from e
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("out_time_ms=") and duration > 0:
                try:
                    seconds = int(line.split("=", 1)[1]) / 1_000_000
                    on_progress(max(0.0, min(seconds / duration, 1.0)))
                except ValueError:
                    pass
        proc.wait()
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-10:])
        raise RuntimeError(f"FFmpeg failed while rendering a clip.\n{tail}")


def render_clip(
    video: Path,
    cues: list[Cue],
    start_id: int,
    end_id: int,
    workdir: Path,
    style: TikTokStyle,
    layout: str,
    x_offset_pct: float,
    out_path: Path,
    video_duration: float,
    on_progress: Callable[[float], None],
    caption_language: str = "sq",
) -> str:
    """Render one vertical 1080x1920 clip with captions. Returns a note (may be empty)."""
    start_id, end_id = expand_to_semantic_boundaries(
        cues, start_id, end_id, MAX_CLIP_SECONDS
    )
    sel = cues[start_id - 1:end_id]
    if not sel:
        raise ValueError("The selected cue range is empty.")
    clip_start = max(0.0, sel[0].t0 - PRE_ROLL)
    clip_end = sel[-1].t1 + POST_ROLL
    if video_duration > 0:
        clip_end = min(clip_end, video_duration)
    duration = clip_end - clip_start
    if duration < 1.0:
        raise ValueError("The selected clip is shorter than one second.")
    if duration > MAX_CLIP_SECONDS:
        raise ValueError(f"A clip may not be longer than {MAX_CLIP_SECONDS} seconds.")

    note = ""
    font_file = prepare_font(workdir, style.font)
    if font_file is None:
        note = f"The font file for '{style.font}' was not found, so a fallback font was used."
    bottom_frac = 0.25 if layout.startswith("Blurred") else 0.30
    ass_text = build_ass(
        shift_cues(sel, clip_start), CLIP_W, CLIP_H, style, font_file,
        bottom_frac, caption_language=caption_language,
    )
    if "Dialogue:" not in ass_text:
        raise ValueError("The selected cues contain no text to show.")
    (workdir / "clip_captions.ass").write_text(ass_text, encoding="utf-8")

    vf = clip_video_filter(layout, x_offset_pct) + ",ass=clip_captions.ass:fontsdir=."
    cmd = [
        "ffmpeg", "-y", "-ss", f"{clip_start:.3f}", "-i", str(video), "-t", f"{duration:.3f}",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
        "-progress", "pipe:1", "-nostats", str(out_path),
    ]
    run_ffmpeg_progress(cmd, workdir, duration, on_progress, workdir / "ffmpeg_clip.log")
    if not out_path.exists():
        raise RuntimeError("FFmpeg finished but the clip file was not created.")
    return note


# --------------------------------------------------------------------------- #
# Local transcription (faster-whisper)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_whisper(size: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise RuntimeError(
            "faster-whisper is not installed. Run: .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        ) from e
    return WhisperModel(size, device="cpu", compute_type="int8")


def segment_to_cues(seg) -> list[tuple[float, float, str, list[float]]]:
    """Split one Whisper segment into subtitle-sized pieces using word timestamps."""
    words = getattr(seg, "words", None) or []
    if not words:
        text = seg.text.strip()
        return [(seg.start, seg.end, text, [seg.start])] if text else []
    out: list[tuple[float, float, str, list[float]]] = []
    cur: list = []

    def flush() -> None:
        if cur:
            text = "".join(w.word for w in cur).strip()
            if text:
                out.append((cur[0].start, cur[-1].end, text, [w.start for w in cur]))
            cur.clear()

    for w in words:
        cur.append(w)
        text = "".join(x.word for x in cur).strip()
        dur = cur[-1].end - cur[0].start
        if (
            len(text) >= MAX_CUE_CHARS
            or dur >= MAX_CUE_SECONDS
            or (len(text) >= 35 and text.endswith((".", "?", "!")))
        ):
            flush()
    flush()
    return out


def transcribe_local(audio: Path, size: str, on_progress: Callable[[float], None]) -> list[Cue]:
    model = load_whisper(size)
    samples = load_audio_array(audio)
    segments, info = model.transcribe(
        samples, language="en", beam_size=5, vad_filter=True, word_timestamps=True
    )
    total = float(getattr(info, "duration", 0.0) or 0.0)
    raw: list[tuple[float, float, str, list[float]]] = []
    for seg in segments:
        raw.extend(segment_to_cues(seg))
        if total > 0:
            on_progress(max(0.0, min(seg.end / total, 1.0)))
    if not raw:
        raise ValueError("No speech was detected in the audio (silent or unsupported audio?).")
    cues: list[Cue] = []
    for i, (s, e, t, wts) in enumerate(raw, start=1):
        if e <= s:
            e = s + 0.5
        cues.append(Cue(i, format_ts(s), format_ts(e), t, "", t0=s, t1=e, wt=list(wts)))
    return cues


# --------------------------------------------------------------------------- #
# Gemini (translation and clip selection)
# --------------------------------------------------------------------------- #
def _generate_json(client: genai.Client, model: str, system_prompt: str, contents: str) -> str:
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            return resp.text or ""
        except genai_errors.APIError as e:
            if e.code in RETRY_CODES and attempt < len(RETRY_DELAYS):
                log.warning("Gemini error %s, retrying in %ss", e.code, RETRY_DELAYS[attempt])
                time.sleep(RETRY_DELAYS[attempt])
                continue
            raise
    return ""


def _call_gemini(client: genai.Client, model: str, payload: list[dict]) -> str:
    return _generate_json(
        client, model, TRANSLATION_SYSTEM_PROMPT,
        json.dumps({"entries": payload}, ensure_ascii=False),
    )


def _parse_json(text: str):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    return json.loads(cleaned)


def _translate_batch(client: genai.Client, batch: list[Cue], model: str) -> dict[int, str]:
    payload = [{"id": c.index, "text": " ".join(c.en.split())} for c in batch]
    last_err: Exception | None = None
    for _ in range(3):
        raw = _call_gemini(client, model, payload)
        try:
            data = _parse_json(raw)
            items = data["translations"] if isinstance(data, dict) else data
            mapping = {int(e["id"]): str(e["text"]).strip() for e in items}
            missing = [c.index for c in batch if c.index not in mapping]
            if missing:
                raise ValueError(f"missing ids {missing[:5]}")
            return {c.index: mapping[c.index] for c in batch}
        except (ValueError, KeyError, TypeError) as e:  # JSONDecodeError is a ValueError
            last_err = e
            log.warning("Malformed translation batch, retrying: %s", e)
    raise RuntimeError(f"The translation model returned malformed output 3 times: {last_err}")


def translate_cues(
    client: genai.Client, cues: list[Cue], model: str, on_progress: Callable[[float], None]
) -> dict[int, str]:
    result: dict[int, str] = {}
    total = len(cues)
    for start in range(0, total, TRANSLATION_BATCH_SIZE):
        batch = cues[start:start + TRANSLATION_BATCH_SIZE]
        result.update(_translate_batch(client, batch, model))
        on_progress(min(start + TRANSLATION_BATCH_SIZE, total) / total)
    return result


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_caption_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="caption-worker"
    )


def source_key(
    upload_name: str | None,
    upload_size: int | None,
    upload_hash: str | None,
    url: str,
    whisper_size: str,
) -> str:
    if upload_name is not None:
        return f"file:{upload_name}:{upload_size}:{upload_hash}:{whisper_size}"
    return f"url:{url}:{whisper_size}"


def _set_caption_progress(
    progress: dict,
    lock,
    stage: str,
    value: float = 0.0,
) -> None:
    with lock:
        progress["stage"] = stage
        progress["value"] = max(0.0, min(float(value), 1.0))


def run_pipeline_worker(
    client: genai.Client | None,
    upload_path: str | None,
    upload_name: str | None,
    upload_size: int | None,
    upload_hash: str | None,
    url: str,
    whisper_size: str,
    gemini_model: str,
    cached_transcript: dict | None,
    progress: dict,
    progress_lock,
    target_language: str = "sq",
) -> dict:
    """Run caption generation without accessing Streamlit or session state."""

    key = source_key(
        upload_name, upload_size, upload_hash, url, whisper_size
    )

    cache = cached_transcript
    if (
        cache
        and cache.get("key") == key
        and Path(cache.get("video_path", "")).exists()
    ):
        video = Path(cache["video_path"])
        workdir = video.parent
        cues = [replace(c, text="") for c in cache["cues"]]

        with progress_lock:
            progress["transcript_cache"] = cache

    else:
        if upload_path is not None:
            workdir = Path(upload_path).parent
            suffix = Path(upload_name or upload_path).suffix.lower()

            if suffix not in (".mp4", ".mov"):
                raise ValueError("Only MP4 and MOV uploads are supported.")

            video = Path(upload_path)
            if not video.exists():
                raise FileNotFoundError("The uploaded video file is missing.")

        else:
            workdir = Path(tempfile.mkdtemp(prefix="sq_captioner_"))
            atexit.register(shutil.rmtree, workdir, ignore_errors=True)

            _set_caption_progress(progress, progress_lock, "download")
            video = download_video(url, workdir)

        _set_caption_progress(progress, progress_lock, "extract")
        audio = extract_audio(video, workdir)

        _set_caption_progress(progress, progress_lock, "whisper_load")
        load_whisper(whisper_size)

        _set_caption_progress(progress, progress_lock, "transcribe")

        cues = transcribe_local(
            audio,
            whisper_size,
            lambda p: _set_caption_progress(
                progress, progress_lock, "transcribe", p
            ),
        )

        cache = {
            "key": key,
            "video_path": str(video),
            "cues": [replace(c, text="") for c in cues],
        }

        with progress_lock:
            progress["transcript_cache"] = cache

    if target_language == "sq":
        if client is None:
            raise ValueError("Gemini client is required for Albanian translation.")

        _set_caption_progress(progress, progress_lock, "translate")

        translated = translate_cues(
            client,
            cues,
            gemini_model,
            lambda p: _set_caption_progress(
                progress, progress_lock, "translate", p
            ),
        )

        for cue in cues:
            cue.text = translated[cue.index]

    elif target_language == "en":
        # English captions use the original Whisper transcript in cue.en.
        for cue in cues:
            cue.text = ""

    else:
        raise ValueError(f"Unsupported caption language: {target_language}")

    _set_caption_progress(progress, progress_lock, "done", 1.0)

    return {
        "video_path": str(video),
        "workdir": str(workdir),
        "cues": cues,
        "transcript_cache": cache,
        "target_language": target_language,
    }


# --------------------------------------------------------------------------- #
# UI
# ---------------------------------------------------------------------------
def init_state() -> None:
    for key, default in {
        "workdir": None, "video_path": None, "cues": [], "job_id": 0,
        "export_path": None, "preview_path": None, "transcript_cache": None,
        "clip_plan": [], "clip_plan_id": 0, "clip_outputs": [], "ui_language": "en",
        "summary_outputs": {}, "caption_job": None, "caption_error": None,
        "caption_language": "sq", "english_edits": {}, "albanian_edits": {},
        "caption_source_key": None,
    }.items():
        st.session_state.setdefault(key, default)


def get_caption_cues(cues: list[Cue], language: str) -> list[Cue]:
    """Return independent cue copies with the selected language in .text."""
    if language == "en":
        edits = st.session_state.get("english_edits", {})
        return [replace(c, text=edits.get(c.index, c.en)) for c in cues]

    edits = st.session_state.get("albanian_edits", {})
    return [replace(c, text=edits.get(c.index, c.text)) for c in cues]



def get_api_key(widget_key: str = "gemini_api_key") -> str:
    env_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

    if not env_key:
        try:
            env_key = str(st.secrets.get("GEMINI_API_KEY", "") or "").strip()
        except Exception:
            env_key = ""

    if env_key:
        st.sidebar.success(
            "Gemini API key loaded securely."
            if st.session_state.get("ui_language", "en") == "en"
            else "Çelësi Gemini API u lexua në mënyrë të sigurt."
        )
        return env_key

    return st.sidebar.text_input(
        T("Gemini API key"),
        type="password",
        key=widget_key,
        help="From Google AI Studio."
        if st.session_state.get("ui_language", "en") == "en"
        else "Nga Google AI Studio."
    ).strip()

def render_editor(
    cues: list[Cue],
    job_id: int,
    language: str = "sq",
) -> None:
    is_english = language == "en"

    st.caption(
        T("Edit each subtitle individually. Your changes are applied when saved.")
    )

    st.markdown(
        f'<div class="cue-editor-meta">'
        f'<span>{len(cues)} subtitles</span>'
        f'<span>{"English" if is_english else "Albanian"} edition</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    with st.form(f"subtitle_editor_{language}"):
        with st.container(height=650):
            for i, c in enumerate(cues):
                albanian_text = st.session_state.get("albanian_edits", {}).get(
                    c.index, c.text
                )

                if is_english:
                    reference = (
                        f"Albanian: {albanian_text}"
                        if albanian_text else "Albanian: —"
                    )
                    value = st.session_state.get(
                        "english_edits", {}
                    ).get(c.index, c.en)
                else:
                    reference = f"EN: {c.en}"
                    value = albanian_text

                with st.container(
                    border=True,
                    key=f"cue-card-{language}-{job_id}-{i}",
                ):
                    st.markdown(
                        f'<div class="cue-card-heading">'
                        f'<span class="cue-card-number">#{c.index:03d}</span>'
                        f'<span class="cue-card-time">'
                        f'{c.start[:-4]} → {c.end[:-4]}'
                        f'</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    st.caption(reference)

                    st.text_area(
                        f"Cue {c.index}" if is_english else f"Titër {c.index}",
                        value=value,
                        key=f"cue_{language}_{job_id}_{i}",
                        height=85,
                        label_visibility="collapsed",
                    )

        saved = st.form_submit_button(
            T("Save changes"),
            type="primary",
            use_container_width=True,
        )

    if saved:
        if is_english:
            edits = dict(st.session_state.get("english_edits", {}))
            for i, c in enumerate(cues):
                edits[c.index] = st.session_state[
                    f"cue_en_{job_id}_{i}"
                ].strip()
            st.session_state.english_edits = edits
        else:
            edits = dict(st.session_state.get("albanian_edits", {}))
            for i, c in enumerate(cues):
                edits[c.index] = st.session_state[
                    f"cue_sq_{job_id}_{i}"
                ].strip()
            st.session_state.albanian_edits = edits

        st.session_state.export_path = None
        st.session_state.preview_path = None
        st.session_state.clip_outputs = []
        st.success(T("Changes saved."))


def run_render(
    video_path: Path,
    cues: list[Cue],
    style: TikTokStyle | None,
    classic_size: int,
    preview: bool,
    caption_language: str = "sq",
) -> None:
    label = "preview" if preview else "video"
    bar = st.progress(0.0, text=T(f"Rendering {label} with FFmpeg..."))
    try:
        out, note = burn_subtitles(
            video_path,
            cues,
            Path(st.session_state.workdir),
            style,
            classic_size,
            lambda p: bar.progress(p, text=T(f"Rendering {label}... {p:.0%}")),
            preview=preview,
            caption_language=caption_language,
        )
        bar.progress(1.0, text=T("Render complete."))
        if preview:
            st.session_state.preview_path = str(out)
        else:
            st.session_state.export_path = str(out)
        if note:
            st.warning(note)
    except (ValueError, RuntimeError) as e:
        bar.empty()
        st.error(str(e))



def render_player_and_export(
    cues: list[Cue],
    style: TikTokStyle | None,
    classic_size: int,
    caption_language: str = "sq",
) -> None:
    is_english = caption_language == "en"
    video_path = Path(st.session_state.video_path)
    size_mb = video_path.stat().st_size / 1_048_576

    if size_mb > PLAYER_MAX_MB:
        st.warning(T(f"The source video is {size_mb:.0f} MB, so the in-page player is turned off to save memory."))
    else:
        preview_srt = build_srt(cues, wrap=False).encode("utf-8")
        subtitle_label = "English" if is_english else "Shqip"
        try:
            st.video(str(video_path), subtitles={subtitle_label: preview_srt})
        except Exception:
            st.video(str(video_path))
        st.caption(T("Enable captions with the CC button in the player. MOV files may not preview in every browser; export still works."))

    if style is not None:
        st.caption(T("The player shows plain captions. The TikTok/Reels style only appears after rendering."))

    st.info(T("Click **Save changes** in the editor before previewing or exporting."))

    if style is not None:
        if st.button((f"Preview style (first {PREVIEW_SECONDS} s)" if st.session_state.get("ui_language") == "en" else f"Parapamje e stilit ( {PREVIEW_SECONDS} sekondat e para)")):
            run_render(
                video_path, cues, style, classic_size,
                preview=True, caption_language=caption_language,
            )

        preview_path = st.session_state.preview_path
        if preview_path and Path(preview_path).exists():
            st.video(preview_path)

    if st.button(T("Export full video with burned-in captions"), type="primary"):
        run_render(
            video_path, cues, style, classic_size,
            preview=False, caption_language=caption_language,
        )

    export_path = st.session_state.export_path
    if export_path and Path(export_path).exists():
        export_size_mb = Path(export_path).stat().st_size / 1_048_576
        if export_size_mb > DOWNLOAD_MAX_MB:
            st.warning(T("This video exceeds the 500 MB download limit."))
        else:
            with open(export_path, "rb") as f:
                st.download_button(
                    "Download MP4 with English captions" if is_english else "Download MP4 with Albanian captions",
                    data=f,
                    file_name="captioned_en.mp4" if is_english else "captioned_sq.mp4",
                    mime="video/mp4",
                )



def retry_hint() -> str:
    if st.session_state.get("transcript_cache"):
        return "\n\n" + T("The transcription is saved: click Generate again with the same video to retry only the translation.")
    return ""


def explain_gemini_error(e: genai_errors.APIError) -> str:
    msg = getattr(e, "message", None) or str(e)
    if e.code == 429:
        base = "Gemini quota or rate limit exceeded (free-tier limits). Wait a few minutes and retry."
    elif e.code in (400, 401, 403):
        base = "Gemini rejected the request. Check the API key, and whether the free tier is available in your region."
    elif e.code == 404:
        base = "Gemini model not found. Change the model name in the sidebar."
    elif e.code in (500, 503, 504):
        base = f"Gemini is overloaded or timed out (error {e.code}). Try again later or choose another model."
    else:
        base = f"Gemini API error {e.code}"
    return T(base) + "\n" + msg


def run_clip_render(
    video_path: Path,
    cues: list[Cue],
    picks: list[tuple[str, int, int]],
    clip_style: TikTokStyle,
    layout: str,
    x_off: float,
    caption_language: str = "sq",
) -> None:
    out_dir = OUTPUT_ROOT / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = Path(st.session_state.workdir)
    video_duration = probe_duration(video_path)
    overall = st.progress(0.0, text=T("Rendering clips..."))
    results: list[dict] = []
    notes: set[str] = set()
    try:
        for k, (title, s_id, e_id) in enumerate(picks, start=1):
            def on_p(p: float, k: int = k) -> None:
                overall.progress(
                    min(1.0, ((k - 1) + p) / len(picks)),
                    text=f"Rendering clip {k} of {len(picks)}... {p:.0%}",
                )

            out_path = out_dir / f"{k:02d}_{slugify(title)}.mp4"
            note = render_clip(
                video_path, cues, s_id, e_id, workdir, clip_style, layout, x_off,
                out_path, video_duration, on_p,
                caption_language=caption_language,
            )
            if note:
                notes.add(note)
            results.append({"title": title, "path": str(out_path)})
        overall.progress(1.0, text="All clips rendered.")
    except (ValueError, RuntimeError) as e:
        overall.empty()
        st.error(str(e))
    st.session_state.clip_outputs = results
    for n in notes:
        st.warning(n)


def render_clips_section(
    cues: list[Cue],
    style: TikTokStyle | None,
    api_key: str,
    gemini_model: str,
    caption_language: str = "sq",
) -> None:
    st.divider()
    st.subheader(T("Vertical clips (9:16)"))
    clip_caption_help = (
        "1) Find key moments, 2) adjust the proposals, 3) render. Clips use the selected English captions above (click Save changes first if you edited them) and are saved to a folder on this PC."
        if caption_language == "en"
        else "1) Find key moments, 2) adjust the proposals, 3) render. Clips use the Albanian text above (click Save changes first if you edited it) and are saved to a folder on this PC."
    )
    st.caption(T(clip_caption_help))
    if style is None:
        st.info("Clips always use the TikTok/Reels caption style (default settings, because 'Classic subtitles' is selected)." if st.session_state.get("ui_language") == "en" else "Klipet përdorin gjithmonë stilin TikTok/Reels (cilësimet standarde, sepse janë zgjedhur titrat klasikë).")
    clip_style = style or TikTokStyle("Impact", 9.0, True, "Yellow", "Lower-middle")

    video_path = Path(st.session_state.video_path)
    video_duration = None
    max_allowed_clips = 0

    try:
        if not video_path.is_file():
            raise RuntimeError("Video file not found. Please upload the video again.")

        video_duration = probe_duration(video_path)

        if video_duration >= 90:
            max_allowed_clips = int(video_duration // 60) + 1

    except (ValueError, RuntimeError) as e:
        st.error(str(e))

    c1, c2, c3 = st.columns(3)
    if max_allowed_clips > 1:
        n_clips = c1.slider(
            T("Number of clips"),
            min_value=1,
            max_value=max_allowed_clips,
            value=min(4, max_allowed_clips),
        )
    elif max_allowed_clips == 1:
        n_clips = 1
        c1.caption(T("Number of clips") + ": 1")
    else:
        n_clips = 0
        st.warning(
            "Videoja duhet të jetë të paktën 1 minutë e 30 sekonda për të gjeneruar klipe."
            if st.session_state.get("ui_language") != "en"
            else "The video must be at least 1 minute and 30 seconds long to generate clips."
        )
    min_s = c2.number_input(T("Min length (seconds)"), min_value=10, max_value=120, value=25, step=5)
    max_s = c3.number_input(T("Max length (seconds)"), min_value=20, max_value=MAX_CLIP_SECONDS, value=60, step=5)
    layout = st.radio(T("Layout"), LAYOUTS, horizontal=True, format_func=T)
    x_off = 50
    if layout.startswith("Center"):
        x_off = st.slider(T("Crop position (0 = left edge, 100 = right edge)"), 0, 100, 50)

    if st.button(T("Find key moments"), disabled=(max_allowed_clips < 1)):
        st.session_state.clip_plan = []
        st.session_state.clip_outputs = []

        if max_s <= min_s:
            st.error(T("The maximum length must be larger than the minimum length."))
        elif max_allowed_clips < 1:
            st.warning(
                "Videoja është shumë e shkurtër për të gjeneruar klipe."
                if st.session_state.get("ui_language") != "en"
                else "The video is too short to generate clips."
            )
        elif not api_key:
            st.error(T("Missing Gemini API key."))
        else:
            try:
                current_duration = probe_duration(video_path)

                if current_duration < 90:
                    st.warning(
                        "Videoja duhet të jetë të paktën 1 minutë e 30 sekonda."
                        if st.session_state.get("ui_language") != "en"
                        else "The video must be at least 1 minute and 30 seconds long."
                    )
                else:
                    current_max_clips = int(current_duration // 60) + 1
                    actual_n_clips = min(int(n_clips), current_max_clips)

                    if actual_n_clips < n_clips:
                        st.warning(
                            f"Numri i klipeve u kufizua në {actual_n_clips}."
                            if st.session_state.get("ui_language") != "en"
                            else f"The number of clips was limited to {actual_n_clips}."
                        )

                    client = genai.Client(
                        api_key=api_key,
                        http_options=types.HttpOptions(timeout=180_000)
                    )

                    with st.spinner(T("Asking Gemini to pick the best moments...")):
                        plan = select_clips(
                            client,
                            gemini_model,
                            cues,
                            actual_n_clips,
                            float(min_s),
                            float(max_s),
                        )

                    st.session_state.clip_plan = plan
                    st.session_state.clip_plan_id += 1

            except genai_errors.APIError as e:
                st.error(explain_gemini_error(e))
            except (ValueError, RuntimeError) as e:
                st.error(str(e))
            except Exception as e:
                log.exception("Unexpected failure while selecting clips")
                st.error(T(f"Unexpected error: {e}"))
    plan = st.session_state.clip_plan
    if not plan:
        return

    st.markdown("**Proposed clips** (edit the title or the start/end cue numbers, untick to skip)" if st.session_state.get("ui_language") == "en" else "**Klipet e propozuara** (redakto titullin ose numrat e titrave fillestarë/përfundimtarë; hiq shenjën për ta anashkaluar)")
    total = len(cues)
    picks: list[tuple[str, int, int]] = []
    for i, d in enumerate(plan):
        key = f"{st.session_state.clip_plan_id}_{i}"
        with st.container(border=True):
            col_a, col_b, col_c, col_d = st.columns([1, 4, 2, 2])
            use = col_a.checkbox(T("Use"), value=True, key=f"clip_use_{key}")
            title = col_b.text_input(T("Title"), value=d["title"], key=f"clip_title_{key}")
            s_id = int(col_c.number_input(
                T("Start cue"), min_value=1, max_value=total, value=int(d["start_id"]), key=f"clip_s_{key}"))
            e_id = int(col_d.number_input(
                T("End cue"), min_value=1, max_value=total, value=int(d["end_id"]), key=f"clip_e_{key}"))
            valid = e_id >= s_id
            if not valid:
                st.warning(T("The end cue is before the start cue."))
            else:
                dur = cues[e_id - 1].t1 - cues[s_id - 1].t0
                st.caption(
                    f"{format_ts(cues[s_id - 1].t0)[:-4]} -> {format_ts(cues[e_id - 1].t1)[:-4]}"
                    f"  |  {dur:.0f} s  |  {d['reason']}"
                )
                opening_cue = cues[s_id - 1]
                opening_text = (
                    st.session_state.get("english_edits", {}).get(
                        opening_cue.index, opening_cue.en
                    )
                    if caption_language == "en"
                    else st.session_state.get("albanian_edits", {}).get(
                        opening_cue.index, opening_cue.text
                    )
                )
                st.caption(T("Opens with: ") + (opening_text or opening_cue.en))
                if dur > MAX_CLIP_SECONDS:
                    st.warning(f"This clip is longer than {MAX_CLIP_SECONDS} seconds.")
                    valid = False
            if use and valid and title.strip():
                picks.append((title.strip(), s_id, e_id))

    st.info(T("Rendering is CPU-heavy: expect each clip to take about as long as it plays, or longer."))
    if st.button((f"Render {len(picks)} clip(s)" if st.session_state.get("ui_language") == "en" else f"Gjenero {len(picks)} klip(e)"), type="primary", disabled=not picks):
        active_cues = get_caption_cues(cues, caption_language)
        run_clip_render(
            Path(st.session_state.video_path),
            active_cues,
            picks,
            clip_style,
            layout,
            float(x_off),
            caption_language=caption_language,
        )

    outputs = st.session_state.clip_outputs
    if outputs:
        folder = Path(outputs[0]["path"]).parent
        st.success((f"Saved {len(outputs)} clip(s) in: {folder}" if st.session_state.get("ui_language") == "en" else f"U ruajtën {len(outputs)} klip(e) në: {folder}"))
        if hasattr(os, "startfile") and st.button(T("Open clips folder")):
            os.startfile(str(folder))  # type: ignore[attr-defined]
        for k, o in enumerate(outputs, start=1):
            clip_path = Path(o["path"])
            if clip_path.is_file():
                clip_size_mb = clip_path.stat().st_size / 1_048_576
                if clip_size_mb > DOWNLOAD_MAX_MB:
                    st.warning(
                        T(f"Clip {k} exceeds the 500 MB download limit.")
                    )
                else:
                    with clip_path.open("rb") as clip_file:
                        st.download_button(
                            (
                                f"Download clip {k}: {o['title']}"
                                if st.session_state.get("ui_language") == "en"
                                else f"Shkarko klipin {k}: {o['title']}"
                            ),
                            data=clip_file,
                            file_name=clip_path.name,
                            mime="video/mp4",
                            key=f"download_clip_{k}",
                        )

        labels = {f"{k:02d}  {o['title']}": o["path"] for k, o in enumerate(outputs, start=1)}
        choice = st.selectbox(T("Preview a clip"), list(labels), index=None, placeholder=T("Choose a clip to preview"))
        if choice and Path(labels[choice]).exists():
            st.video(labels[choice])


@st.fragment(run_every="1s")
def render_caption_job_status() -> None:
    job = st.session_state.get("caption_job")

    if job is None:
        error = st.session_state.get("caption_error")
        if error:
            st.error(error)
        return

    future = job["future"]
    progress = job["progress"]
    lock = job["lock"]

    with lock:
        stage = progress.get("stage", "starting")
        value = float(progress.get("value", 0.0))
        cached = progress.get("transcript_cache")

    if cached:
        st.session_state.transcript_cache = cached

    stage_labels = {
        "starting": "Preparing the transcription...",
        "download": "Downloading video with yt-dlp...",
        "extract": "Extracting audio...",
        "whisper_load": "Loading the Whisper model...",
        "transcribe": "Transcribing English speech locally...",
        "translate": "Translating to Albanian with Gemini...",
        "done": "Finishing subtitle generation...",
    }

    label = T(stage_labels.get(stage, "Processing video..."))

    if stage in ("transcribe", "translate"):
        label += f" {value:.0%}"

    st.info(label)
    st.progress(value, text=label)

    if future.done():
        try:
            result = future.result()

            st.session_state.video_path = result["video_path"]
            st.session_state.workdir = result["workdir"]
            st.session_state.cues = result["cues"]
            st.session_state.caption_language = result["target_language"]

            if result["target_language"] == "sq":
                st.session_state.albanian_edits = {
                    c.index: c.text for c in result["cues"]
                }
            st.session_state.transcript_cache = result["transcript_cache"]
            st.session_state.job_id += 1
            st.session_state.caption_error = None
            st.session_state.export_path = None
            st.session_state.preview_path = None
            st.session_state.clip_plan = []
            st.session_state.clip_outputs = []

        except genai_errors.APIError as e:
            st.session_state.caption_error = explain_gemini_error(e) + retry_hint()

        except (ValueError, RuntimeError) as e:
            st.session_state.caption_error = str(e) + retry_hint()

        except Exception as e:
            log.exception("Unexpected background caption failure")
            st.session_state.caption_error = f"Unexpected error: {e}" + retry_hint()

        finally:
            st.session_state.caption_job = None

        st.rerun()

def render_captioner_ui(api_key: str, gemini_model: str, whisper_size: str, shared_style: TikTokStyle | None, shared_classic_size: int) -> None:
    st.markdown(
        """
        <div class="studio-workspace-heading">
            <div class="studio-eyebrow">AI VIDEO WORKSPACE</div>
            <h1>Caption Studio</h1>
            <p>Transform, edit and export your video subtitles.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        st.error(T("FFmpeg/ffprobe not found on PATH. Install FFmpeg and restart the terminal."))
        st.stop()

    # Shared subtitle appearance settings are provided by main().
    style = shared_style
    classic_size = shared_classic_size


    with st.container(border=True, key="caption-source-panel"):
        st.markdown("#### 01 · " + T("Source video"))
        st.caption(
            T("Upload a video file or paste a supported video URL. Choose one source only.")
        )

        col_a, col_b = st.columns([1, 1])

        with col_a:
            uploaded = st.file_uploader(
                T("Upload a video (MP4/MOV)"),
                type=["mp4", "mov"],
                key="caption_upload",
            )

        with col_b:
            url = st.text_input(
                T("...or paste a video URL (YouTube, TikTok, etc.)"),
                key="caption_url",
            ).strip()

    active_job = st.session_state.get("caption_job")

    source_ready = uploaded is not None or bool(url)
    has_output = bool(
        st.session_state.get("cues")
        and st.session_state.get("video_path")
    )

    step_1 = "done" if source_ready else "active"
    step_2 = (
        "done" if has_output
        else "active" if source_ready
        else "pending"
    )
    step_3 = "active" if has_output else "pending"

    workflow_html = (
        '<div class="studio-workflow">'
        '<div class="studio-step studio-step--' + step_1 + '">'
        '<span class="studio-step-number">01</span>'
        '<span class="studio-step-label">' + T("Source video") + '</span>'
        '</div>'
        '<div class="studio-step-line"></div>'
        '<div class="studio-step studio-step--' + step_2 + '">'
        '<span class="studio-step-number">02</span>'
        '<span class="studio-step-label">' + T("Generate subtitles") + '</span>'
        '</div>'
        '<div class="studio-step-line"></div>'
        '<div class="studio-step studio-step--' + step_3 + '">'
        '<span class="studio-step-number">03</span>'
        '<span class="studio-step-label">' + T("Edit & Export") + '</span>'
        '</div>'
        '</div>'
    )

    st.markdown(workflow_html, unsafe_allow_html=True)

    with st.container(border=True, key="caption-generation-panel"):
        st.markdown("#### 02 · " + T("Generate subtitles"))
        st.caption(T("Choose the subtitle language for your video."))

        gen_sq_col, gen_en_col = st.columns(2)

        with gen_sq_col:
            generate_sq = st.button(
                T("Generate Albanian subtitles"),
                type="primary",
                disabled=active_job is not None,
                use_container_width=True,
            )

        with gen_en_col:
            generate_en = st.button(
                T("Generate English subtitles"),
                disabled=active_job is not None,
                use_container_width=True,
            )

    target_language = "sq" if generate_sq else "en" if generate_en else None

    if target_language is not None:
        if uploaded is not None and url:
            st.error(T("Provide either an upload or a URL, not both."))
        elif uploaded is None and not url:
            st.error(T("Upload a video or enter a URL first."))
        elif target_language == "sq" and not api_key:
            st.error(T("Missing Gemini API key. Set GEMINI_API_KEY or enter it in the sidebar."))
        elif target_language == "sq" and not gemini_model:
            st.error(T("Enter a Gemini model name in the sidebar."))
        elif uploaded is not None and Path(uploaded.name).suffix.lower() not in (".mp4", ".mov"):
            st.error(T("Only MP4 and MOV uploads are supported."))
        else:
            try:
                upload_path = None
                upload_name = uploaded.name if uploaded is not None else None
                upload_size = uploaded.size if uploaded is not None else None
                upload_hash = None

                if uploaded is not None:
                    raw_upload = uploaded.getbuffer()
                    upload_hash = hashlib.sha256(raw_upload).hexdigest()[:20]

                    job_workdir = Path(tempfile.mkdtemp(prefix="sq_captioner_"))
                    atexit.register(shutil.rmtree, job_workdir, ignore_errors=True)
                    upload_path = str(job_workdir / f"source{Path(upload_name).suffix.lower()}")
                    Path(upload_path).write_bytes(raw_upload)

                key = source_key(
                    upload_name,
                    upload_size,
                    upload_hash,
                    url,
                    whisper_size,
                )

                cached = st.session_state.get("transcript_cache")
                if not (
                    cached
                    and cached.get("key") == key
                    and Path(cached.get("video_path", "")).exists()
                ):
                    cached = None
                    st.session_state.transcript_cache = None

                if st.session_state.get("caption_source_key") != key:
                    st.session_state.english_edits = {}
                    st.session_state.albanian_edits = {}
                st.session_state.caption_source_key = key
                st.session_state.caption_language = target_language

                client = None
                if target_language == "sq":
                    client = genai.Client(
                        api_key=api_key,
                        http_options=types.HttpOptions(timeout=120_000),
                    )

                progress = {
                    "stage": "starting",
                    "value": 0.0,
                    "transcript_cache": None,
                }
                progress_lock = threading.Lock()

                st.session_state.video_path = None
                st.session_state.cues = []
                st.session_state.export_path = None
                st.session_state.preview_path = None
                st.session_state.clip_plan = []
                st.session_state.clip_outputs = []
                st.session_state.caption_error = None

                future = get_caption_executor().submit(
                    run_pipeline_worker,
                    client,
                    upload_path,
                    upload_name,
                    upload_size,
                    upload_hash,
                    url,
                    whisper_size,
                    gemini_model,
                    cached,
                    progress,
                    progress_lock,
                    target_language,
                )

                st.session_state.caption_job = {
                    "future": future,
                    "progress": progress,
                    "lock": progress_lock,
                }

            except Exception as e:
                log.exception("Could not start caption worker")
                st.session_state.caption_error = f"Could not start processing: {e}"
                st.error(st.session_state.caption_error)

    render_caption_job_status()
    cues: list[Cue] = st.session_state.cues
    if cues and st.session_state.video_path:
        st.divider()
        st.markdown(
            '<div class="studio-section-heading">'
            '<div class="studio-eyebrow">03 · EDITING WORKSPACE</div>'
            '<h2>' + T("Preview & export") + ' &nbsp; / &nbsp; '
            + T("Subtitle editor") + '</h2></div>',
            unsafe_allow_html=True,
        )

        preview_col, editor_col = st.columns([1.2, 0.8], gap="large")

        with preview_col:
            with st.container(border=True, key="caption-preview-panel"):
                st.subheader(T("Preview & export"))
                active_language = st.session_state.get("caption_language", "sq")
                active_cues = get_caption_cues(cues, active_language)
                render_player_and_export(
                    active_cues,
                    style,
                    classic_size,
                    caption_language=active_language,
                )

        with editor_col:
            with st.container(border=True, key="caption-editor-panel"):
                st.subheader(T("Subtitle editor"))
                render_editor(
                    cues,
                    st.session_state.job_id,
                    language=st.session_state.get("caption_language", "sq"),
                )
        render_clips_section(
            cues,
            style,
            api_key,
            gemini_model,
            caption_language=st.session_state.get("caption_language", "sq"),
        )


# --------------------------------------------------------------------------- #
# AI Video Summary: persistent, isolated working directory and dual narration
# --------------------------------------------------------------------------- #
def summary_source_id(video: Path) -> str:
    """Content-addressed cache key; hashes incrementally to keep RAM usage low."""
    h = hashlib.sha256()
    with video.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:20]


def valid_video_file(path: Path) -> bool:
    """Return True only when a non-trivial video file can be probed successfully."""
    try:
        return path.exists() and path.stat().st_size > 100_000 and probe_duration(path) > 0.5
    except Exception:
        return False


def summary_dir(source_id: str) -> Path:
    root = Path(__file__).resolve().parent / "summaries" / source_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def save_cues_json(path: Path, cues: list[Cue]) -> None:
    data = [dict(index=c.index, start=c.start, end=c.end, en=c.en, text=c.text,
                 t0=c.t0, t1=c.t1, wt=c.wt) for c in cues]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_cues_json(path: Path) -> list[Cue]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Cue(**x) for x in data]


def get_summary_transcript(
    video: Path,
    work: Path,
    whisper_size: str,
    progress_callback=None
) -> list[Cue]:
    cache_file = work / "transcript.json"
    if cache_file.exists():
        try:
            return load_cues_json(cache_file)
        except Exception:
            log.warning("Summary transcript cache was invalid; rebuilding it.")
    # Reuse the current Captioner transcript when it is the same source file.
    current = st.session_state.get("video_path")
    if current and Path(current).exists():
        try:
            same_source = Path(current).resolve() == video.resolve()
            if not same_source:
                try:
                    same_source = summary_source_id(Path(current)) == work.name
                except OSError:
                    same_source = False
            if same_source and st.session_state.get("cues"):
                cues = [replace(c) for c in st.session_state.cues]
                save_cues_json(cache_file, cues)
                return cues
        except OSError:
            pass
    audio = work / "summary_audio.wav"
    if not audio.exists():
        extract_audio(video, work)
        made = work / "audio.wav"
        if made.exists() and made != audio:
            shutil.copy2(made, audio)
    if callable(progress_callback):
        cues = transcribe_local(
            audio,
            whisper_size,
            lambda v: progress_callback(v)
        )
    else:
        bar = st.progress(
            0.0,
            text=T("Transcribing source video locally with Whisper...")
        )
        cues = transcribe_local(
            audio,
            whisper_size,
            lambda v: bar.progress(
                v,
                text=T(f"Transcribing source video... {v:.0%}")
            )
        )
        bar.empty()
    save_cues_json(cache_file, cues)
    return cues



def create_summary_plan(client: genai.Client, model: str, cues: list[Cue]) -> dict:
    """Create one English narration script and select relevant source footage."""

    if not cues:
        raise ValueError("The source transcript is empty.")

    lines = [
        f"[{c.t0:.2f}-{c.t1:.2f}] {c.en}"
        for c in cues if c.en.strip()
    ]

    transcript = "\n".join(lines)

    if not transcript.strip():
        raise ValueError("The source transcript contains no usable text.")

    # Preserve the entire transcript by summarizing large sections separately.
    if len(transcript) > 85000:
        chunks = []
        current = []
        current_length = 0

        for line in lines:
            if current and current_length + len(line) > 60000:
                chunks.append("\n".join(current))

                overlap = current[-8:]
                current = overlap
                current_length = sum(len(x) for x in current)

            current.append(line)
            current_length += len(line)

        if current:
            chunks.append("\n".join(current))

        notes = []

        for index, chunk in enumerate(chunks, 1):
            prompt = (
                f"Analyze section {index} of {len(chunks)} of a video transcript.\n"
                "Extract the important facts, explanations, examples, causes, "
                "consequences and conclusions.\n"
                "Preserve relevant timestamps in your notes.\n"
                "Do not invent information or omit important details.\n"
                "Return JSON with one key: notes.\n\n"
                "TRANSCRIPT SECTION:\n" + chunk
            )

            raw = _generate_json(
                client,
                model,
                "You are an expert documentary researcher. Return valid JSON only.",
                prompt
            )

            data = _parse_json(raw)
            section_notes = str(data.get("notes", "")).strip()

            if not section_notes:
                raise RuntimeError(
                    f"Gemini returned empty research notes for section {index}."
                )

            notes.append(section_notes)

        transcript = "\n\n".join(notes)

    system_prompt = (
        "You are an expert documentary editor and English scriptwriter. "
        "Create accurate, engaging and natural spoken English narration. "
        "Preserve factual accuracy. Never invent information."
    )

    base_prompt = (
        "Create a high-quality original video summary from the source transcript.\n\n"
        "NARRATION REQUIREMENTS:\n"
        "- Write the narration ONLY in natural English.\n"
        "- Do not generate an Albanian narration script.\n"
        "- Determine the appropriate narration length from the source content.\n"
        "- There is no predetermined duration or fixed word-count target.\n"
        "- Do not make the summary artificially short.\n"
        "- Do not add filler to make it longer.\n"
        "- Explain important facts, context, causes, implications, examples "
        "and conclusions.\n"
        "- Preserve the original meaning and factual accuracy.\n"
        "- Avoid unnecessary repetition.\n"
        "- Write naturally for spoken narration.\n\n"
        "FOOTAGE SELECTION:\n"
        "- Select 8-30 relevant source-video intervals.\n"
        "- Use timestamps from the transcript.\n"
        "- Keep intervals in chronological order and non-overlapping.\n"
        "- Each interval must have start, end and reason.\n\n"
        "Return ONLY valid JSON in this format:\n"
        "{\n"
        '  "script_en": "Complete English narration",\n'
        '  "segments": [\n'
        '    {"start": 0.0, "end": 10.0, "reason": "Explanation"}\n'
        "  ]\n"
        "}\n\n"
        "SOURCE TRANSCRIPT:\n" + transcript
    )

    last_issue = ""

    for attempt in range(3):
        prompt = base_prompt

        if attempt:
            prompt += (
                "\n\nYour previous response failed validation. "
                f"Problem: {last_issue}. "
                "Generate the complete English narration and valid segments again. "
                "Return valid JSON only."
            )

        raw = _generate_json(
            client,
            model,
            system_prompt,
            prompt
        )

        try:
            candidate = _parse_json(raw)
        except Exception as exc:
            last_issue = f"Invalid JSON: {exc}"
            continue

        if not isinstance(candidate, dict):
            last_issue = "Response is not a JSON object."
            continue

        script = str(candidate.get("script_en", "")).strip()
        raw_segments = candidate.get("segments")

        if not script:
            last_issue = "English narration is empty."
            continue

        if not isinstance(raw_segments, list):
            last_issue = "Segments must be a list."
            continue

        duration = max((c.t1 for c in cues), default=0.0)
        valid = []

        for seg in raw_segments:
            try:
                start = float(seg["start"])
                end = float(seg["end"])

                if 0 <= start < end <= duration and end - start >= 2:
                    valid.append({
                        "start": start,
                        "end": end,
                        "reason": str(seg.get("reason", ""))
                    })

            except (KeyError, TypeError, ValueError):
                continue

        valid.sort(key=lambda x: x["start"])

        cleaned = []
        previous_end = 0.0

        for seg in valid:
            if seg["start"] < previous_end:
                continue

            cleaned.append(seg)
            previous_end = seg["end"]

        if not cleaned:
            last_issue = "No usable video segments were selected."
            continue

        return {
            "script_en": script,
            "segments": cleaned
        }

    raise ValueError(
        "Gemini could not generate a valid English summary after 3 attempts. "
        f"Last issue: {last_issue}"
    )

def build_summary_montage(video: Path, segments: list[dict], out: Path, aspect: str) -> None:
    """Render and validate a new montage before replacing the existing file."""
    work = out.parent / "segments"
    work.mkdir(parents=True, exist_ok=True)

    temp_out = out.with_name(out.stem + ".building" + out.suffix)

    try:
        files = []

        for i, seg in enumerate(segments):
            a, b = float(seg["start"]), float(seg["end"])
            piece = work / f"part_{i:02d}.mp4"

            if aspect == "9:16":
                vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
            else:
                vf = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2"

            run_checked(
                [
                    "ffmpeg", "-y", "-ss", f"{a:.3f}", "-i", str(video),
                    "-t", f"{b-a:.3f}", "-an", "-vf", vf, "-r", "30",
                    "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "23", "-pix_fmt", "yuv420p", str(piece)
                ],
                "Rendering summary footage"
            )
            files.append(piece)

        if not files:
            raise RuntimeError("No valid footage segments were provided for the summary montage.")

        concat = work / "concat.txt"
        concat.write_text(
            "\n".join(
                "file '" + x.resolve().as_posix().replace("'", "'\\''") + "'"
                for x in files
            ),
            encoding="utf-8"
        )

        temp_out.unlink(missing_ok=True)

        run_checked(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", str(concat), "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "22",
                "-pix_fmt", "yuv420p", str(temp_out)
            ],
            "Joining summary footage"
        )

        if not valid_video_file(temp_out):
            raise RuntimeError("The newly rendered summary montage is invalid.")

        temp_out.replace(out)

    finally:
        temp_out.unlink(missing_ok=True)
def make_tts(
    script: str,
    voice: str,
    audio_path: Path,
    subtitle_path: Path,
    whisper_size: str,
) -> None:
    """Generate English narration and synchronized English subtitle timings."""

    try:
        import edge_tts
    except ImportError as e:
        raise RuntimeError(
            "edge-tts is missing. Install it with: python -m pip install edge-tts"
        ) from e

    boundaries = []

    async def _run():
        comm = edge_tts.Communicate(script, voice, boundary="WordBoundary")

        with audio_path.open("wb") as audio_file:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    audio_file.write(chunk["data"])

                elif chunk["type"] == "WordBoundary":
                    text = str(chunk.get("text", "")).strip()

                    if text:
                        start = int(chunk["offset"] / 10_000)
                        end = int(
                            (chunk["offset"] + chunk["duration"]) / 10_000
                        )

                        boundaries.append({
                            "start": start,
                            "end": max(end, start + 100),
                            "text": text,
                        })

    asyncio.run(_run())

    if not audio_path.exists() or audio_path.stat().st_size < 1024:
        raise RuntimeError("Text-to-speech did not create a valid audio file.")

    # Fallback: transcribe the actual generated English audio.
    # Decode through FFmpeg to avoid the PyAV metadata_errors issue.
    if not boundaries:
        log.warning(
            "Edge TTS returned no word timings. Falling back to Faster-Whisper."
        )

        wav_path = audio_path.with_name(
            audio_path.stem + "_whisper_fallback.wav"
        )

        try:
            run_checked(
                [
                    "ffmpeg", "-y",
                    "-i", str(audio_path),
                    "-vn",
                    "-ac", "1",
                    "-ar", "16000",
                    "-sample_fmt", "s16",
                    str(wav_path)
                ],
                "Preparing English narration for subtitle synchronization"
            )

            whisper = load_whisper(whisper_size)
            samples = load_audio_array(wav_path)

            segments, info = whisper.transcribe(
                samples,
                language="en",
                beam_size=5,
                vad_filter=True,
                word_timestamps=True,
            )

            for segment in segments:
                words = getattr(segment, "words", None) or []

                if words:
                    for word in words:
                        word_text = str(word.word or "").strip()

                        if not word_text:
                            continue

                        start = int(float(word.start) * 1000)
                        end = int(float(word.end) * 1000)

                        boundaries.append({
                            "start": start,
                            "end": max(end, start + 100),
                            "text": word_text,
                        })

                else:
                    parts = str(segment.text or "").split()

                    if not parts:
                        continue

                    seg_start = float(segment.start)
                    seg_end = max(float(segment.end), seg_start + 0.1)

                    weights = [max(1, len(w)) for w in parts]
                    total_weight = sum(weights)
                    cursor = seg_start

                    for part, weight in zip(parts, weights):
                        duration = (
                            (seg_end - seg_start) * weight / total_weight
                        )

                        start = int(cursor * 1000)
                        cursor += duration
                        end = int(cursor * 1000)

                        boundaries.append({
                            "start": start,
                            "end": max(end, start + 100),
                            "text": part,
                        })

        except Exception as e:
            log.exception("Whisper subtitle fallback failed")

            raise RuntimeError(
                f"Could not synchronize English subtitles using Whisper: {e}"
            ) from e

        finally:
            wav_path.unlink(missing_ok=True)

    if not boundaries:
        raise RuntimeError(
            "Neither Edge TTS nor Whisper returned usable subtitle timings."
        )

    def stamp(ms: int) -> str:
        ms = max(0, ms)
        h, rem = divmod(ms, 3_600_000)
        m, rem = divmod(rem, 60_000)
        sec, milli = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{sec:02d},{milli:03d}"

    groups = []
    group = []

    for word in boundaries:
        candidate = group + [word]
        candidate_text = " ".join(x["text"] for x in candidate)

        if group and (
            len(group) >= 7 or len(candidate_text) > 46
        ):
            groups.append(group)
            group = []

        group.append(word)

    if group:
        groups.append(group)

    lines = []

    for idx, words in enumerate(groups, 1):
        start = words[0]["start"]
        end = max(words[-1]["end"], start + 250)
        caption = " ".join(x["text"] for x in words)

        lines.append(
            f"{idx}\n{stamp(start)} --> {stamp(end)}\n{caption}\n"
        )

    subtitle_path.write_text(
        "\n".join(lines),
        encoding="utf-8-sig"
    )

    subtitle_path.with_suffix(".words.json").write_text(
        json.dumps(boundaries, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    log.info(
        "English subtitle timings created: %s words, %s captions.",
        len(boundaries),
        len(groups)
    )

def translate_summary_cues_resilient(client, cues, model):
    """Translate Summary captions with automatic batch splitting on malformed output."""
    result = {}

    def translate_batch(batch):
        if not batch:
            return

        try:
            translated_part = _translate_batch(client, batch, model)
            missing = [
                cue.index for cue in batch
                if cue.index not in translated_part
                or not str(translated_part[cue.index]).strip()
            ]

            if missing:
                raise RuntimeError(
                    f"Translation response missing or empty IDs: {missing}"
                )

            result.update(translated_part)

        except Exception as exc:
            if len(batch) == 1:
                raise RuntimeError(
                    f"Summary translation failed for caption ID {batch[0].index}: {exc}"
                ) from exc

            middle = len(batch) // 2
            logging.warning(
                "Summary translation batch failed (%s captions). Splitting into %s + %s.",
                len(batch), middle, len(batch) - middle
            )

            translate_batch(batch[:middle])
            translate_batch(batch[middle:])

    batch_size = 8
    for start in range(0, len(cues), batch_size):
        translate_batch(cues[start:start + batch_size])

    return result


def translate_summary_srt(
    client: genai.Client,
    model: str,
    english_srt: Path,
    albanian_srt: Path
) -> list[Cue]:
    """Translate complete English caption groups and preserve word timings."""

    content = english_srt.read_text(encoding="utf-8-sig")
    pattern = re.compile(
        r"(\d+)\s*\n"
        r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*"
        r"(\d{2}:\d{2}:\d{2},\d{3})\s*\n"
        r"(.*?)(?=\n\s*\n|\Z)",
        re.DOTALL
    )
    matches = list(pattern.finditer(content))

    if not matches:
        raise RuntimeError("Could not read the English subtitle file.")

    def to_seconds(value: str) -> float:
        h, m, rest = value.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

    words_path = english_srt.with_suffix(".words.json")
    if not words_path.exists():
        raise RuntimeError("English word-timing cache is missing. Regenerate narration.")

    boundaries = json.loads(words_path.read_text(encoding="utf-8"))
    cues = []

    for index, match in enumerate(matches, 1):
        start = match.group(2)
        end = match.group(3)
        english = " ".join(match.group(4).split())

        if not english:
            continue

        t0 = to_seconds(start)
        t1 = to_seconds(end)

        word_times = [
            float(item["start"]) / 1000
            for item in boundaries
            if t0 - 0.08 <= float(item["start"]) / 1000 < t1 + 0.08
        ]

        if not word_times:
            word_times = [t0]

        cues.append(
            Cue(
                index, start, end, english, "",
                t0=t0, t1=t1, wt=word_times
            )
        )

    if not cues:
        raise RuntimeError("No usable English subtitle captions were found.")

    translated = translate_summary_cues_resilient(
        client, cues, model
    )

    output = []
    cache = []

    for cue in cues:
        text = translated.get(cue.index, "").strip()
        if not text:
            raise RuntimeError(
                f"Albanian translation missing for caption {cue.index}."
            )

        cue.text = text
        output.append(
            f"{cue.index}\n{cue.start} --> {cue.end}\n{text}\n"
        )
        cache.append({
            "index": cue.index,
            "start": cue.start,
            "end": cue.end,
            "en": cue.en,
            "text": cue.text,
            "t0": cue.t0,
            "t1": cue.t1,
            "wt": cue.wt
        })

    albanian_srt.write_text("\n".join(output), encoding="utf-8-sig")
    albanian_srt.with_suffix(".cues.json").write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    log.info("Albanian subtitles created: %s captions.", len(output))
    return cues


def build_summary_ass(
    cues: list[Cue],
    width: int,
    height: int,
    style: TikTokStyle,
    font_file: Path | None = None,
    bottom_margin_frac: float = 0.30,
) -> str:
    """
    Summary captions:
    Maximum 2 rows, maximum 3 words per row.
    Longer cues are displayed in sequential groups of up to 6 words.
    """
    fontname, _, bold = FONT_CHOICES[style.font]
    size = max(12, round(min(width, height) * style.size_pct / 100))
    outline = max(2, round(size * 0.09))
    margin_lr = round(width * 0.07)
    max_text_width = (width - 2 * margin_lr) * 0.92 - 2 * outline

    if style.position == "Center":
        align, margin_v = 5, 0
        pos_tag = "{\\an5\\pos(%d,%d)}" % (width // 2, height // 2)
    else:
        align, margin_v = 2, round(height * bottom_margin_frac)
        pos_tag = "{\\an2\\pos(%d,%d)}" % (
            width // 2, height - margin_v
        )

    highlight = HIGHLIGHT_COLORS[style.color]

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Tik,{fontname},{size},&H00{highlight},&H00FFFFFF,"
        f"&H00000000,&H80000000,{bold},0,0,0,100,100,0,0,1,"
        f"{outline},0,{align},{margin_lr},{margin_lr},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text",
    ]

    for cue in cues:
        words = [
            clean_ass_word(word, style.uppercase)
            for word in cue.text.split()
        ]
        words = [word for word in words if word]

        if not words:
            continue

        cue_start = max(0.0, float(cue.t0))
        cue_end = max(float(cue.t1), cue_start + 0.12)
        total_cs = max(1, int(round((cue_end - cue_start) * 100)))

        starts = albanian_word_times(cue, len(words))
        starts = [
            min(cue_end, max(cue_start, float(value)))
            for value in starts
        ]

        raw_durations = []
        for i in range(len(words)):
            next_time = (
                starts[i + 1]
                if i + 1 < len(words)
                else cue_end
            )
            raw_durations.append(max(0.01, next_time - starts[i]))

        min_cs = min(10, max(1, total_cs // len(words)))
        weight_sum = sum(raw_durations)

        durations = [
            max(
                min_cs,
                int(round(total_cs * duration / weight_sum))
            )
            for duration in raw_durations
        ]

        difference = total_cs - sum(durations)

        if difference > 0:
            durations[-1] += difference
        elif difference < 0:
            remaining = -difference
            for i in sorted(
                range(len(durations)),
                key=lambda j: durations[j],
                reverse=True
            ):
                available = max(0, durations[i] - min_cs)
                reduction = min(available, remaining)
                durations[i] -= reduction
                remaining -= reduction
                if remaining == 0:
                    break

        # Display no more than 6 words at once.
        # Each event has at most 2 rows and 3 words per row.
        cue_start_cs = max(0, int(round(cue_start * 100)))
        word_offset = 0

        while word_offset < len(words):
            chunk_end = min(word_offset + 6, len(words))
            chunk_indices = list(range(word_offset, chunk_end))
            chunk_count = len(chunk_indices)

            # Balance the two rows when there are 4 or 5 words.
            if chunk_count <= 3:
                first_row_count = chunk_count
            elif chunk_count == 4:
                first_row_count = 2
            else:
                first_row_count = 3

            first_row = chunk_indices[:first_row_count]
            second_row = chunk_indices[first_row_count:]

            rendered_rows = []

            for row in (first_row, second_row):
                if not row:
                    continue

                rendered_words = []
                for word_index in row:
                    duration_cs = max(1, durations[word_index])
                    rendered_words.append(
                        "{\\k" + str(duration_cs) + "}" +
                        words[word_index]
                    )

                rendered_rows.append(" ".join(rendered_words))

            caption_text = pos_tag + r"\N".join(rendered_rows)

            elapsed_before = sum(durations[:word_offset])
            chunk_duration = sum(durations[word_offset:chunk_end])

            event_start_cs = cue_start_cs + elapsed_before
            event_end_cs = event_start_cs + max(1, chunk_duration)

            lines.append(
                "Dialogue: 0,%s,%s,Tik,,0,0,0,,%s"
                % (
                    format_ass_time(event_start_cs),
                    format_ass_time(event_end_cs),
                    caption_text
                )
            )

            word_offset = chunk_end

    return "\n".join(lines) + "\n"

def render_summary_video(
    montage: Path,
    audio: Path,
    subtitles: Path,
    output: Path,
    aspect: str,
    cues: list[Cue],
    style: TikTokStyle | None,
    classic_font_size: int,
    caption_language: str = "sq"
) -> None:
    """Render English narration with selected-language captions using Captioner styles."""

    workdir = output.parent
    scale = "scale=trunc(iw/2)*2:trunc(ih/2)*2"

    if style is None:
        srt_path = workdir / "summary_subtitles.srt"
        srt_path.write_text(build_srt(cues, wrap=True), encoding="utf-8")

        classic_style = (
            f"FontName=Arial,FontSize={classic_font_size},"
            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
            "BorderStyle=1,Outline=2,Shadow=0,MarginV=30"
        )
        vf = (
            f"{scale},subtitles=summary_subtitles.srt:"
            f"charenc=UTF-8:force_style='{classic_style}'"
        )
    else:
        width, height = probe_display_size(montage)
        font_file = prepare_font(workdir, style.font)
        ass_text = build_readable_ass(
            cues,
            width,
            height,
            style,
            font_file,
            caption_language=caption_language
        )
        ass_path = workdir / "summary_captions.ass"
        ass_path.write_text(ass_text, encoding="utf-8")
        vf = f"{scale},ass=summary_captions.ass:fontsdir=."

    cmd = [
        "ffmpeg", "-y",
        "-stream_loop", "-1", "-i", str(montage.resolve()),
        "-i", str(audio.resolve()),
        "-vf", vf,
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-c:a", "aac",
        "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output.resolve())
    ]

    result = subprocess.run(
        cmd,
        cwd=str(workdir),
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg summary rendering failed:\n"
            + (result.stderr[-5000:] if result.stderr else "Unknown FFmpeg error")
        )



def run_summary(
    video: Path,
    client: genai.Client,
    model: str,
    whisper_size: str,
    aspect: str,
    voices: dict[str, str],
    style: TikTokStyle | None,
    classic_font_size: int,
    progress_callback=None,
    subtitle_language: str = "sq"
) -> dict[str, Path]:

    if subtitle_language not in ("en", "sq"):
        raise ValueError("Unsupported subtitle language.")

    def report_progress(value: float, message: str) -> None:
        if callable(progress_callback):
            progress_callback(
                max(0.0, min(1.0, float(value))),
                message
            )

    sid = summary_source_id(video)
    work = summary_dir(sid)

    plan_path = work / f"plan_english_sq_subtitles_v3_{slugify(model)}.json"

    if plan_path.exists():
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if not plan.get("script_en") or not plan.get("segments"):
                plan = None
        except Exception:
            plan = None
    else:
        plan = None

    if plan is None:
        report_progress(0.03, "Preparing source transcript...")

        source_cues = get_summary_transcript(
            video,
            work,
            whisper_size,
            progress_callback=lambda v: report_progress(
                0.05 + 0.20 * float(v),
                f"Transcribing source video... {float(v):.0%}"
            )
        )

        report_progress(0.28, "Preparing English summary with Gemini...")

        with st.spinner(
            T("Gemini is preparing the English narration and selecting footage...")
        ):
            plan = create_summary_plan(client, model, source_cues)

        plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        report_progress(0.38, "English summary plan completed.")
    else:
        report_progress(0.38, "Using the saved English summary plan.")

    voice = voices["en"]
    voice_sig = hashlib.sha256(voice.encode()).hexdigest()[:8]

    render_dir = work / (
        f"english_audio_sq_subtitles_"
        f"{aspect.replace(':', 'x')}_{voice_sig}"
    )
    render_dir.mkdir(parents=True, exist_ok=True)

    montage = render_dir / "montage.mp4"
    if not valid_video_file(montage):
        report_progress(0.40, "Building video montage...")
        build_summary_montage(video, plan["segments"], montage, aspect)

    report_progress(0.52, "Video montage ready.")

    audio = render_dir / "narration_en.mp3"
    english_srt = render_dir / "captions_en.srt"
    albanian_srt = render_dir / "captions_sq.srt"
    word_cache = english_srt.with_suffix(".words.json")
    cue_cache = albanian_srt.with_suffix(".cues.json")
    boundary_marker = render_dir / ".edge_wordboundary_v2"

    if style is None:
        style_data = {
            "mode": "classic",
            "font_size": int(classic_font_size)
        }
    else:
        style_data = {
            "mode": "tiktok",
            "font": style.font,
            "size_pct": style.size_pct,
            "uppercase": style.uppercase,
            "color": style.color,
            "position": style.position
        }

    style_data["summary_caption_engine"] = "readable_static_v8"

    style_sig = hashlib.sha256(
        json.dumps(style_data, sort_keys=True).encode()
    ).hexdigest()[:10]

    output = render_dir / (
        f"summary_en_audio_{subtitle_language}_subtitles_{style_sig}.mp4"
    )

    if not valid_video_file(output):
        output.unlink(missing_ok=True)

        if (
            not audio.exists()
            or audio.stat().st_size < 1024
            or not english_srt.exists()
            or english_srt.stat().st_size < 20
            or not word_cache.exists()
            or not boundary_marker.exists()
        ):
            report_progress(0.55, "Generating English narration...")
            make_tts(
                plan["script_en"],
                voice,
                audio,
                english_srt,
                whisper_size
            )
            boundary_marker.write_text(
                "Explicit Edge TTS WordBoundary enabled", encoding="utf-8"
            )

        report_progress(0.70, "English narration ready.")

        if subtitle_language == "sq":
            if (
                not albanian_srt.exists()
                or albanian_srt.stat().st_size < 20
                or not cue_cache.exists()
            ):
                report_progress(0.73, "Translating subtitles into Albanian...")
                translate_summary_srt(
                    client, model, english_srt, albanian_srt
                )

            if not cue_cache.exists():
                raise RuntimeError(
                    "Translated subtitle timing cache was not created."
                )

            saved_cues = json.loads(
                cue_cache.read_text(encoding="utf-8")
            )
            cues = [
                Cue(
                    int(item["index"]),
                    item["start"],
                    item["end"],
                    item["en"],
                    item["text"],
                    t0=float(item["t0"]),
                    t1=float(item["t1"]),
                    wt=[float(x) for x in item.get("wt", [])]
                )
                for item in saved_cues
            ]
            subtitles = albanian_srt
            report_progress(0.84, "Albanian subtitles ready.")

        else:
            content = english_srt.read_text(encoding="utf-8-sig")
            pattern = re.compile(
                r"(\d+)\s*\n"
                r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*"
                r"(\d{2}:\d{2}:\d{2},\d{3})\s*\n"
                r"(.*?)(?=\n\s*\n|\Z)",
                re.DOTALL
            )
            matches = list(pattern.finditer(content))

            if not matches:
                raise RuntimeError(
                    "Could not read the English subtitle file."
                )

            if not word_cache.exists():
                raise RuntimeError(
                    "English word-timing cache is missing."
                )

            boundaries = json.loads(
                word_cache.read_text(encoding="utf-8")
            )

            def to_seconds(value: str) -> float:
                h, m, rest = value.split(":")
                sec, ms = rest.split(",")
                return (
                    int(h) * 3600
                    + int(m) * 60
                    + int(sec)
                    + int(ms) / 1000
                )

            cues = []

            for match in matches:
                index = int(match.group(1))
                start = match.group(2)
                end = match.group(3)
                english = " ".join(match.group(4).split())

                if not english:
                    continue

                t0 = to_seconds(start)
                t1 = to_seconds(end)

                word_times = [
                    float(item["start"]) / 1000
                    for item in boundaries
                    if t0 - 0.08
                    <= float(item["start"]) / 1000
                    < t1 + 0.08
                ]

                if not word_times:
                    word_times = [t0]

                cues.append(
                    Cue(
                        index,
                        start,
                        end,
                        english,
                        english,
                        t0=t0,
                        t1=t1,
                        wt=word_times
                    )
                )

            if not cues:
                raise RuntimeError(
                    "No usable English subtitle captions were found."
                )

            subtitles = english_srt
            report_progress(0.84, "English subtitles ready.")

        report_progress(0.87, "Rendering final summary video...")

        render_summary_video(
            montage,
            audio,
            subtitles,
            output,
            aspect,
            cues,
            style,
            classic_font_size,
            caption_language=subtitle_language
        )

        if not valid_video_file(output):
            language_name = (
                "English" if subtitle_language == "en" else "Albanian"
            )
            raise RuntimeError(
                f"The English narration with {language_name} subtitles "
                "did not produce a valid video."
            )

    report_progress(1.0, "Summary video completed.")
    return {"summary": output}


def render_summary_ui(api_key: str, model: str, whisper_size: str, shared_style: TikTokStyle | None, shared_classic_size: int) -> None:

    st.markdown(
        """
        <div class="studio-workspace-heading">
            <div class="studio-eyebrow">AI VIDEO WORKSPACE</div>
            <h1>Summary Studio</h1>
            <p>Create concise narrated video summaries with synchronized subtitles.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        T(
            "Use only videos you own or are authorized to process. "
            "Video downloads may be restricted by platform terms or copyright."
        )
    )

    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        st.error(
            T("FFmpeg/ffprobe not found on PATH. Install FFmpeg and restart the terminal.")
        )
        return

    with st.container(border=True, key="summary-source-panel"):
        st.markdown("**01 · SOURCE VIDEO**")
        st.subheader(T("Source video"))
        st.caption(T("Upload a video file or provide a video URL. Choose one source only."))

        c1, c2 = st.columns(2, gap="large")

        with c1:
            uploaded = st.file_uploader(
                T("Upload source video (MP4/MOV)"),
                type=["mp4", "mov"],
                key="summary_upload"
            )

        with c2:
            url = st.text_input(
                T("Or video URL"),
                key="summary_url"
            ).strip()

    with st.container(border=True, key="summary-settings-panel"):
        st.markdown("**02 · VIDEO CONFIGURATION**")
        st.subheader(T("Video settings"))
        st.caption(T("Configure the output format and English narration voice."))

        settings_col1, settings_col2 = st.columns(2, gap="large")

        with settings_col1:
            aspect = st.selectbox(
                T("Output aspect ratio"),
                ["16:9", "9:16"],
                format_func=lambda x: (
                    T("Landscape 16:9")
                    if x == "16:9"
                    else T("Portrait 9:16")
                )
            )

        with settings_col2:
            voice = st.selectbox(
                T("English narrator voice"),
                [
                    "en-US-GuyNeural",
                    "en-US-JennyNeural",
                    "en-GB-RyanNeural"
                ],
                index=0
            )

    # Use the same subtitle appearance configuration as AI Captioner & Clips.
    summary_style = shared_style
    summary_classic_size = shared_classic_size

    with st.container(border=True, key="summary-generation-panel"):
        st.markdown("**03 · GENERATION**")
        st.subheader(T("Generate video"))
        st.caption(
            T(
                "Choose the subtitle language. The generated narration remains in English."
            )
        )

        button_en, button_sq = st.columns(2, gap="large")

        with button_en:
            generate_english = st.button(
                T("Generate video with English subtitles"),
                type="primary",
                key="summary_generate_en",
                use_container_width=True
            )

        with button_sq:
            generate_albanian = st.button(
                T("Generate video with Albanian subtitles"),
                key="summary_generate_sq",
                use_container_width=True
            )


    if generate_english or generate_albanian:
        selected_subtitle_language = (
            "en" if generate_english else "sq"
        )

        st.session_state.summary_outputs = {}

        if bool(uploaded) == bool(url):
            st.error(
                T("Choose exactly one source: upload a video OR enter a URL.")
            )

        elif not api_key or not model:
            st.error(
                T("Missing Gemini API key. Set GEMINI_API_KEY or enter it in the sidebar.")
            )

        else:
            temp = (
                Path(__file__).resolve().parent
                / "summaries"
                / "_incoming"
            )

            temp.mkdir(parents=True, exist_ok=True)

            progress_bar = st.progress(
                0.0,
                text=T("Preparing AI Video Summary...")
            )

            def update_summary_progress(value: float, message: str) -> None:
                progress_bar.progress(
                    value,
                    text=T(message)
                )

            try:
                update_summary_progress(0.02, "Preparing source video...")

                if uploaded is not None:
                    suffix = Path(uploaded.name).suffix.lower()

                    if suffix not in (".mp4", ".mov"):
                        raise ValueError(
                            "Only MP4 and MOV files are supported."
                        )

                    raw = uploaded.getbuffer()
                    digest = hashlib.sha256(raw).hexdigest()[:20]

                    video = temp / f"upload_{digest}{suffix}"

                    if not video.exists():
                        video.write_bytes(raw)

                else:
                    url_id = hashlib.sha256(
                        url.encode()
                    ).hexdigest()[:20]

                    video = temp / f"url_{url_id}.mp4"

                    if not valid_video_file(video):
                        video.unlink(missing_ok=True)

                        dl = temp / f"download_{url_id}"
                        dl.mkdir(parents=True, exist_ok=True)

                        update_summary_progress(
                            0.02,
                            "Downloading source video..."
                        )
                        got = download_video(url, dl)
                        shutil.copy2(got, video)

                client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=240_000)
                )

                outputs = run_summary(
                    video,
                    client,
                    model,
                    whisper_size,
                    aspect,
                    {"en": voice},
                    summary_style,
                    summary_classic_size,
                    progress_callback=update_summary_progress,
                    subtitle_language=selected_subtitle_language
                )

                st.session_state.summary_outputs = {
                    "summary": str(outputs["summary"]),
                    "subtitle_language": selected_subtitle_language
                }

                if selected_subtitle_language == "en":
                    st.success(
                        T(
                            "Your English narrated summary with English subtitles "
                            "was generated successfully."
                        )
                    )
                else:
                    st.success(
                        T(
                            "Your English narrated summary with Albanian subtitles "
                            "was generated successfully."
                        )
                    )

            except genai_errors.APIError as e:
                st.error(explain_gemini_error(e))

            except Exception as e:
                log.exception("AI Video Summary failed")
                st.error(str(e))

            finally:
                progress_bar.empty()

    outputs = st.session_state.get("summary_outputs", {})

    if outputs and outputs.get("summary"):
        st.divider()
        st.subheader(T("Summary output"))

        path = Path(outputs["summary"])
        subtitle_language = outputs.get("subtitle_language", "sq")

        if path.is_file():
            st.video(str(path))

            summary_size_mb = path.stat().st_size / 1_048_576
            if summary_size_mb > DOWNLOAD_MAX_MB:
                st.warning(T("The summary video exceeds the 500 MB download limit."))
            else:
                if subtitle_language == "en":
                    download_label = (
                        "Download English video with English subtitles"
                        if st.session_state.get("ui_language") == "en"
                        else "Shkarko videon me narrator dhe titra anglisht"
                    )
                    download_filename = "summary_english_audio_english_subtitles.mp4"
                    download_key = "download_summary_en_en"
                else:
                    download_label = (
                        "Download English video with Albanian subtitles"
                        if st.session_state.get("ui_language") == "en"
                        else "Shkarko videon me narrator anglisht dhe titra shqip"
                    )
                    download_filename = "summary_english_audio_albanian_subtitles.mp4"
                    download_key = "download_summary_en_sq"

                with path.open("rb") as f:
                    st.download_button(
                        download_label,
                        f,
                        file_name=download_filename,
                        mime="video/mp4",
                        key=download_key
                    )

def main() -> None:
    st.set_page_config(
        page_title="Albanian Captioner",
        page_icon="favicon.png",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    apply_professional_theme()

    init_state()
    st.session_state.ui_language = "en"

    # Sidebar brand and workspace navigation.
    with st.sidebar:
        sidebar_logo_html = ""
        sidebar_logo_path = Path(__file__).resolve().parent / "icon.svg"

        try:
            if sidebar_logo_path.is_file():
                sidebar_logo_encoded = base64.b64encode(
                    sidebar_logo_path.read_bytes()
                ).decode("ascii")
                sidebar_logo_html = (
                    f'<img class="sidebar-brand-logo" '
                    f'src="data:image/svg+xml;base64,{sidebar_logo_encoded}" '
                    f'alt="Albanian Captioner">'
                )
        except OSError:
            log.exception("Could not load sidebar application logo")

        st.html(
            f"""
            <div class="sidebar-brand">
                {sidebar_logo_html}
                <div>
                    <div class="sidebar-brand-title">Albanian Captioner</div>
                    <div class="sidebar-brand-caption">CREATIVE WORKSPACE</div>
                </div>
            </div>
            """
        )
        st.markdown('<div class="sidebar-section-label">WORKSPACE</div>', unsafe_allow_html=True)

        workspace_options = ["AI Captioner & Clips", "AI Video Summary"]
        selected_workspace = st.radio(
            "Workspace",
            workspace_options,
            format_func=lambda value: T(value),
            key="studio_workspace_navigation",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div class="sidebar-section-label">AI CONFIGURATION</div>', unsafe_allow_html=True)

    # Shared Gemini/Whisper configuration.
    api_key = get_api_key("shared_gemini_api_key")
    gemini_model = st.sidebar.text_input(
        T("Gemini model"), value=DEFAULT_GEMINI_MODEL, key="shared_gemini_model"
    ).strip()
    whisper_size = st.sidebar.selectbox(
        T("Whisper model size"), WHISPER_SIZES, index=0, key="shared_whisper_size"
    )

    # One shared subtitle appearance panel for both studio modules.
    st.sidebar.divider()
    st.sidebar.subheader(T("Subtitle appearance"))

    shared_mode = st.sidebar.radio(
        T("Caption style"),
        ["TikTok / Reels (word highlight)", "Classic subtitles"],
        format_func=T,
        key="shared_caption_mode"
    )

    shared_style: TikTokStyle | None = None
    shared_classic_size = 18

    if shared_mode.startswith("TikTok"):
        shared_font = st.sidebar.selectbox(
            T("Font"), list(FONT_CHOICES), index=0, key="shared_caption_font"
        )
        shared_size = st.sidebar.slider(
            T("Text size (% of the shorter video side)"),
            4, 8, 6, key="shared_caption_size"
        )
        shared_uppercase = st.sidebar.checkbox(
            T("UPPERCASE text"), value=True, key="shared_caption_uppercase"
        )
        shared_color = st.sidebar.selectbox(
            T("Highlight colour"),
            list(HIGHLIGHT_COLORS),
            index=0,
            format_func=T,
            key="shared_caption_color"
        )
        shared_position = st.sidebar.selectbox(
            T("Position"),
            POSITIONS,
            index=0,
            format_func=T,
            key="shared_caption_position"
        )
        shared_style = TikTokStyle(
            shared_font,
            float(shared_size),
            shared_uppercase,
            shared_color,
            shared_position
        )
    else:
        shared_classic_size = st.sidebar.slider(
            T("Burned-in font size"),
            12, 40, 18,
            key="shared_classic_size"
        )

    st.sidebar.caption(
        T("These subtitle settings are shared by AI Captioner, Clips and AI Video Summary.")
    )

    st.sidebar.divider()
    st.sidebar.markdown('<div class="sidebar-section-label">PREFERENCES</div>', unsafe_allow_html=True)


    btn_label = "☀️ Light" if st.session_state.get("theme_mode", "dark") == "dark" else "🌙 Dark"
    if st.sidebar.button(btn_label, key="theme_toggle", use_container_width=True):
        st.session_state.theme_mode = "light" if st.session_state.get("theme_mode", "dark") == "dark" else "dark"
        st.rerun()

    render_brand_header()

    # Keep both workspaces mounted to preserve Streamlit widget state.
    active_page_class = (
        "caption-workspace-page"
        if selected_workspace == "AI Captioner & Clips"
        else "summary-workspace-page"
    )
    inactive_page_class = (
        "summary-workspace-page"
        if selected_workspace == "AI Captioner & Clips"
        else "caption-workspace-page"
    )

    st.markdown(
        f"""
        <style>
        .st-key-{active_page_class} {{
            display: block !important;
        }}
        .st-key-{inactive_page_class} {{
            display: none !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="caption-workspace-page"):
        render_captioner_ui(
            api_key, gemini_model, whisper_size, shared_style, shared_classic_size
        )

    with st.container(key="summary-workspace-page"):
        render_summary_ui(
            api_key, gemini_model, whisper_size, shared_style, shared_classic_size
        )

    # Proprietary studio footer — shared by both workspaces.
    footer_is_light = st.session_state.get("theme_mode", "dark") == "light"
    footer_border = "#e2e8f0" if footer_is_light else "#203752"
    footer_text = "#0f172a" if footer_is_light else "#eaf2ff"
    footer_muted = "#64748b" if footer_is_light else "#a9bdd4"
    st.html(f"""
        <style>
            .studio-footer {{
                margin-top: 3.5rem;
                padding: 25px 12px 18px;
                border-top: 1px solid {footer_border};
                color: {footer_muted};
                text-align: center;
                font-family: inherit;
            }}
            .studio-footer-brand {{
                color: {footer_text};
                font-size: 15px;
                font-weight: 750;
                letter-spacing: -0.02em;
            }}
            .studio-footer-badge {{
                display: inline-block;
                margin-left: 8px;
                padding: 4px 9px;
                border-radius: 20px;
                background: rgba(99, 102, 241, 0.12);
                border: 1px solid rgba(99, 102, 241, 0.25);
                color: #818cf8;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 0.04em;
                vertical-align: middle;
            }}
            .studio-footer-copyright {{
                margin-top: 12px;
                font-size: 12px;
                color: {footer_muted};
            }}
            .studio-footer-legal {{
                max-width: 760px;
                margin: 12px auto;
                font-size: 11px;
                line-height: 1.7;
                color: {footer_muted};
            }}
            .studio-footer-credit {{
                margin-top: 14px;
                font-size: 12px;
                font-weight: 650;
                color: {footer_text};
            }}
            .studio-footer-ai {{
                margin-top: 6px;
                font-size: 10px;
                color: {footer_muted};
            }}
            @media (max-width: 600px) {{
                .studio-footer {{
                    margin-top: 2.5rem;
                    padding: 22px 8px 16px;
                }}
                .studio-footer-legal {{
                    font-size: 10px;
                }}
            }}
        </style>

        <div class="studio-footer">
            <div>
                <span class="studio-footer-brand">Albanian Captioner</span>
                <span class="studio-footer-badge">Proprietary</span>
            </div>
            <div class="studio-footer-copyright">
                ©️ 2026 Albanian Captioner. All rights reserved.
            </div>
            <div class="studio-footer-legal">
                All software, source code, design, branding and original content
                are the intellectual property of the owner of Albanian Captioner.
                Unauthorized copying, reproduction, modification, redistribution
                or commercial use is prohibited without prior written permission.
            </div>
            <div class="studio-footer-credit">
                Designed &amp; Developed by Ervis Maxhari
            </div>
            <div class="studio-footer-ai">
                AI-assisted development with ChatGPT by OpenAI.
            </div>
        </div>
    """)


if __name__ == "__main__":
    main()
