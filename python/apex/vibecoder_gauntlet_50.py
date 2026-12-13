#!/usr/bin/env python3
"""50-Prompt Streamer & Vibe-Coder Gauntlet + Kaggle AI Quota Blind Aesthetic Judge.

Maintainer: l4rp7
License: Apache-2.0

Pre-publish real-world visual, interactive, and full-stack engineering craft suite
for PFR-T-Apex-3B across 5 balanced categories (10 prompts each = 50 total):
  1. `threejs_3d_shaders`    (VG-3D-01..10): Three.js r160+ interactive 3D scenes & GLSL shaders
  2. `canvas_physics_games`  (VG-CG-01..10): 2D Canvas physics & playable single-file games w/ Web Audio
  3. `antislop_web_apps`     (VG-AS-01..10): High-taste anti-slop editorial/industrial/Swiss/brutalist apps
  4. `layered_svg_art`       (VG-SV-01..10): XML-valid layered SVGs with explicit viewBox & semantic <g>
  5. `fullstack_vibecoder`   (VG-FS-01..10): Cohesive FastAPI/SQLite apps with real schema, validation & routes

Provides:
  - 50 deterministic SHA-256 prompt decontamination hashes (`export_decontamination_hashes`,
    `check_contamination`) for zero gauntlet leakage across training corpora.
  - Deterministic structural + anti-slop aesthetic craft scorer (`score_submission`) with
    optional duck-typed headless-browser runtime telemetry fusion (console errors, uncaught
    exceptions, animation motion delta, layout overflow, blank screen, SigLIP visual anomaly).
  - Kaggle AI Quota Blind Pairwise Aesthetic Judge harness (`BlindPairwiseAestheticJudge`,
    `build_kaggle_ai_quota_judge_prompt`, `aggregate_blind_pairwise_judgments`) enforcing
    `OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION = True`, randomized A/B position-swap
    de-biasing, Bradley-Terry rating + 95% Wilson CI aggregation, and schema validation.

ANTI-FABRICATION INVARIANT:
  - Unmeasured model evaluations remain `PENDING_NOT_EVALUATED`.
  - `--self-test` executes deterministic oracle-craft & adversarial-bot harness checks only.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np


# ============================================================================
# 1. Policy Guards, Constants & Core Dataclasses
# ============================================================================

GAUNTLET_VERSION = "vibecoder-gauntlet-50-v1"
OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION: bool = True
KAGGLE_AESTHETIC_LICENSE_POLICY = "OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION_APACHE2_CLEAN"
EXCLUDED_CONTENDER_FAMILIES: Tuple[str, ...] = ("nanbeige", "qwen", "pfrt")
PENDING_STATUS_TAG = "PENDING_NOT_EVALUATED"
EVALUATED_STATUS_TAG = "EVALUATED"

CATEGORIES: Tuple[str, ...] = (
    "threejs_3d_shaders",
    "canvas_physics_games",
    "antislop_web_apps",
    "layered_svg_art",
    "fullstack_vibecoder",
)

FORBIDDEN_DISTILLATION_PATH_SEGMENTS: Tuple[str, ...] = (
    "train",
    "sft",
    "rlvr",
    "ftpo",
    "stage2",
    "distill",
    "finetune",
    "curated_traces",
    "dataset_export",
    "weights",
)


def normalize_prompt_text(text: str) -> str:
    """Canonical lowercase whitespace-collapsed normalization for SHA-256 hashing."""
    return " ".join(str(text or "").strip().lower().split())


def sha256_normalized(text: str) -> str:
    """Deterministic SHA-256 hex digest over normalized prompt text."""
    return hashlib.sha256(normalize_prompt_text(text).encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class GauntletPrompt:
    prompt_id: str
    category: str
    title: str
    prompt: str
    expected_format: str
    required_features: Tuple[str, ...]
    aesthetic_direction: str
    allows_purple_dark_slate: bool = False
    prompt_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.prompt_sha256:
            object.__setattr__(self, "prompt_sha256", sha256_normalized(self.prompt))

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class SubmissionScore:
    prompt_id: str
    category: str
    verified_pass: bool
    craft_score: float
    syntax_valid: bool
    placeholder_clean: bool
    category_requirements_met: bool
    structural_score: float
    aesthetic_craft_score: float
    aesthetic_slop_score: float
    runtime_verified: bool
    runtime_score: Optional[float]
    defects: Tuple[str, ...]
    signals: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["defects"] = list(self.defects)
        return d

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()


# ============================================================================
# 2. The 50-Prompt Streamer & Vibe-Coder Gauntlet (5 x 10 Balanced Suite)
# ============================================================================

def _build_gauntlet_prompts() -> Tuple[GauntletPrompt, ...]:
    raw_specs: List[Tuple[str, str, str, str, str, Tuple[str, ...], str]] = [
        # --- Category 1: threejs_3d_shaders (10) ---
        (
            "VG-3D-01",
            "threejs_3d_shaders",
            "Procedural Alpine Terrain & Sun Elevation Explorer",
            (
                "Build a single-file interactive Three.js r164+ 3D alpine terrain explorer with "
                "procedural multi-octave height displacement, atmospheric distance fog, OrbitControls, "
                "directional sunlight with elevation and azimuth sliders, and responsive canvas resize."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "orbit_or_shader", "raf_loop", "controls"),
            "warm-alpine-editorial",
        ),
        (
            "VG-3D-02",
            "threejs_3d_shaders",
            "Custom GLSL Gerstner Ocean Wave & Fresnel Lab",
            (
                "Create a single-file Three.js r164+ ocean simulator using a custom GLSL ShaderMaterial "
                "with multi-directional Gerstner vertex waves, Fresnel sky reflection in the fragment shader, "
                "OrbitControls, and live sliders for wave amplitude, steepness, and wind speed."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "glsl_shader", "raf_loop", "controls"),
            "maritime-technical-instrument",
        ),
        (
            "VG-3D-03",
            "threejs_3d_shaders",
            "3D Curl-Noise Particle Attractor Field",
            (
                "Build a Three.js r164+ interactive 3D particle simulation with 4000 BufferGeometry points "
                "advected by a Lorenz/curl-noise velocity field, custom vertex/fragment point shaders, "
                "camera orbit, and interactive buttons to switch attractors and damping."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "glsl_shader", "raf_loop", "controls"),
            "studio-obsidian-amber",
        ),
        (
            "VG-3D-04",
            "threejs_3d_shaders",
            "Brutalist Concrete Pavilion Daylight Study",
            (
                "Create a single-file Three.js r164+ architectural daylight visualizer featuring a brutalist "
                "concrete and travertine pavilion casting PCF soft shadows onto a courtyard, with OrbitControls "
                "and a solar hour scrub bar from dawn to dusk."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "orbit_or_shader", "raf_loop", "controls"),
            "architectural-travertine",
        ),
        (
            "VG-3D-05",
            "threejs_3d_shaders",
            "GLSL Raymarched Signed-Distance Metasphere Studio",
            (
                "Build a single-file Three.js r164+ GLSL fragment shader raymarcher rendering smooth-minimum "
                "blended SDF spheres with ambient occlusion, soft shadows, mouse-driven camera parallax, "
                "and a blend-radius control slider."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "glsl_shader", "raf_loop", "controls"),
            "ceramic-gallery-minimal",
        ),
        (
            "VG-3D-06",
            "threejs_3d_shaders",
            "Keplerian Mechanical Orrery Visualizer",
            (
                "Create a Three.js r164+ interactive planetary orrery with eccentric elliptical orbit rings, "
                "Kepler angular speed scaling, lit celestial bodies, OrbitControls, time-scale slider, "
                "and camera focus buttons for each body."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "orbit_or_shader", "raf_loop", "controls"),
            "brass-observatory-dark",
        ),
        (
            "VG-3D-07",
            "threejs_3d_shaders",
            "Iridescent Thin-Film Crystal Geode Shader",
            (
                "Build a single-file Three.js r164+ faceted crystal cluster with a custom GLSL thin-film "
                "interference ShaderMaterial driven by view-angle Fresnel phase shift, three-point studio "
                "lighting, OrbitControls, and film-thickness/IOR controls."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "glsl_shader", "raf_loop", "controls"),
            "mineralogy-museum-slate",
        ),
        (
            "VG-3D-08",
            "threejs_3d_shaders",
            "Audio-Reactive 3D Harmonic Ribbon Sculpture",
            (
                "Create a Three.js r164+ interactive 3D harmonic ribbon visualizer paired with an internal "
                "Web Audio synthesizer (so it works offline with one click), custom vertex displacement shader, "
                "OrbitControls, and chord preset buttons."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "glsl_shader", "raf_loop", "controls"),
            "analog-oscilloscope-green",
        ),
        (
            "VG-3D-09",
            "threejs_3d_shaders",
            "Procedural Voxel Courtyard with Animated Water",
            (
                "Build a Three.js r164+ instanced voxel diorama of a stepped terraced garden with a custom "
                "animated GLSL water plane, directional shadow map, OrbitControls, and season palette switcher "
                "(spring, autumn, winter)."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "glsl_shader", "raf_loop", "controls"),
            "woodblock-editorial",
        ),
        (
            "VG-3D-10",
            "threejs_3d_shaders",
            "Synchronized Mechanical Gear Train Inspector",
            (
                "Create a single-file Three.js r164+ interactive 3D mechanical gear train with procedurally "
                "extruded meshed gears spinning at exact inverse tooth ratios, OrbitControls, wireframe toggle, "
                "and exploded-assembly slider."
            ),
            "html_threejs",
            ("threejs_r160_plus", "webgl_renderer", "camera_scene", "orbit_or_shader", "raf_loop", "controls"),
            "swiss-horology-steel",
        ),
        # --- Category 2: canvas_physics_games (10) ---
        (
            "VG-CG-01",
            "canvas_physics_games",
            "Bouncing Balls Inside a Rotating Heptagon",
            (
                "Build a single-file HTML5 2D Canvas physics simulation of elastic balls bouncing inside a "
                "rotating regular heptagon with gravity, sub-step edge collision reflection, Web Audio pentatonic "
                "chimes on each bounce, ball spawn button, and restart/reset control."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "kinetic-atelier-warm",
        ),
        (
            "VG-CG-02",
            "canvas_physics_games",
            "Verlet Cloth & Wind Tearing Simulation",
            (
                "Create a single-file 2D Canvas Verlet-integrated cloth mesh with distance constraints, "
                "pointer drag and right-click/shear tearing, live wind turbulence slider, subtle Web Audio "
                "snap feedback on tear, and a clean reset cloth button."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "linen-workshop-minimal",
        ),
        (
            "VG-CG-03",
            "canvas_physics_games",
            "Boids Flocking Ecosystem with Predator",
            (
                "Build a single-file 2D Canvas boids flocking simulation with separation, alignment, cohesion, "
                "pointer-guided predator avoidance, live sliders for flocking weights, Web Audio ambient pulse "
                "toggle, and reset swarm button."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "field-ornithology-paper",
        ),
        (
            "VG-CG-04",
            "canvas_physics_games",
            "N-Body Symplectic Solar Gravity Sandbox",
            (
                "Create a single-file 2D Canvas N-body gravitational sandbox using velocity-Verlet integration, "
                "click-and-drag orbital body slingshot spawning, orbit trails, collision merge with Web Audio "
                "thump SFX, preset binary/solar systems, and reset control."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "ink-star-chart",
        ),
        (
            "VG-CG-05",
            "canvas_physics_games",
            "Playable Single-File Arcade Tetris",
            (
                "Build a complete playable single-file HTML5 Canvas Tetris game with 7-bag piece generator, "
                "wall-kick rotation, ghost piece preview, hold slot, score/level HUD, synthesized Web Audio "
                "line-clear SFX, and full game-over plus instant restart loop."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "industrial-pocket-arcade",
        ),
        (
            "VG-CG-06",
            "canvas_physics_games",
            "Playable Single-File Tactile Snake",
            (
                "Create a complete playable single-file HTML5 Canvas Snake game with queued directional input, "
                "timed bonus fruit combos, speed progression, persistent high score, synthesized Web Audio "
                "pickup/crash SFX, and clean game-over/restart screen."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "retro-sage-lcd",
        ),
        (
            "VG-CG-07",
            "canvas_physics_games",
            "Playable Single-File Canvas Tactical Chess",
            (
                "Build a complete playable single-file HTML5 Canvas Chess game supporting full legal piece "
                "movement, check and checkmate detection, pawn promotion, move history list, undo button, "
                "synthesized Web Audio wooden click SFX, and new-game restart loop."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "walnut-club-board",
        ),
        (
            "VG-CG-08",
            "canvas_physics_games",
            "Playable Single-File Brick Breakout",
            (
                "Create a complete playable single-file HTML5 Canvas Brick Breakout game with paddle angle "
                "reflection, multi-hit armored bricks, falling powerups, lives/score HUD, synthesized Web Audio "
                "bounce and shatter SFX, and game-over/next-level restart flow."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "bauhaus-primary-arcade",
        ),
        (
            "VG-CG-09",
            "canvas_physics_games",
            "Playable Single-File Canvas 2048",
            (
                "Build a complete playable single-file HTML5 Canvas 2048 puzzle game with smooth slide and "
                "merge animations, arrow/WASD and touch swipe input, score + best-score tracking, Web Audio "
                "merge chimes, and win/game-over restart loop."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "warm-terracotta-tiles",
        ),
        (
            "VG-CG-10",
            "canvas_physics_games",
            "Playable Single-File Precision Platformer",
            (
                "Create a complete playable single-file HTML5 Canvas side-scrolling platformer with coyote "
                "time, jump buffering, moving platforms, hazards, collectible coins, Web Audio jump/coin/hit "
                "SFX, and full death/victory restart loop."
            ),
            "html_canvas",
            ("canvas_2d", "raf_loop", "physics_or_game_state", "input_events", "web_audio", "restart_loop"),
            "ink-copper-platformer",
        ),
        # --- Category 3: antislop_web_apps (10) ---
        (
            "VG-AS-01",
            "antislop_web_apps",
            "Warm-Paper Editorial Reading Queue & Marginalia",
            (
                "Build an editorial warm-paper reading queue and marginalia web app using ivory paper tones, "
                "serif headings with monospace metadata, live search/tag filter, and full localStorage CRUD "
                "for adding, annotating, archiving, and deleting readings. No generic purple-on-dark-slate templates."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "warm-paper-editorial",
        ),
        (
            "VG-AS-02",
            "antislop_web_apps",
            "Swiss Grid Pomodoro & Deep-Work Session Ledger",
            (
                "Create a Swiss International Style deep-work timer and session ledger with crisp typographic "
                "hierarchy, monochrome + vermilion accents, working countdown timer, task selector, and "
                "localStorage persistence for adding, completing, and deleting focus logs."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "swiss-grid-vermilion",
        ),
        (
            "VG-AS-03",
            "antislop_web_apps",
            "Industrial Tactile Step Sequencer & Patch Bank",
            (
                "Build a tactile industrial hardware-inspired 16-step Web Audio drum sequencer in matte "
                "stone and signal-amber with BPM control, clickable step pads, mute/solo toggles, and "
                "localStorage patch bank CRUD to save, load, rename, and delete patterns."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "industrial-tactile-amber",
        ),
        (
            "VG-AS-04",
            "antislop_web_apps",
            "Brutalist Mono Issue & Sprint Triage Board",
            (
                "Create a neo-brutalist monochrome engineering triage board with sharp 2px structural borders, "
                "tabular numerals, keyboard-friendly issue creation, column status transitions (Backlog/Active/Done), "
                "priority filters, and localStorage CRUD persistence."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "brutalist-mono-ink",
        ),
        (
            "VG-AS-05",
            "antislop_web_apps",
            "Botanical Ink Recipe Scaler & Pantry Inventory",
            (
                "Build a warm parchment and forest-sage culinary recipe scaler and pantry manager with real "
                "serving-multiplier arithmetic, dietary filters, localStorage CRUD for recipes and pantry items, "
                "and one-click missing-ingredient grocery list generation."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "botanical-parchment",
        ),
        (
            "VG-AS-06",
            "antislop_web_apps",
            "Archival Newsprint Envelope Budget Ledger",
            (
                "Create a newspaper-inspired personal finance and envelope budget web app with tabular numeric "
                "columns, real category balance calculations, transaction add/edit/delete persisted in "
                "localStorage, monthly filter, and CSV export."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "archival-newsprint",
        ),
        (
            "VG-AS-07",
            "antislop_web_apps",
            "Braun-Inspired Unit, Color & Type Scale Workbench",
            (
                "Build a functionalist Dieter-Rams-inspired design engineering workbench in matte off-white "
                "and Braun orange offering live unit conversions, WCAG contrast ratio calculation, modular "
                "type scale preview, and localStorage saved preset CRUD."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "functionalist-rams-white",
        ),
        (
            "VG-AS-08",
            "antislop_web_apps",
            "Studio-Neutral Film & Book Rubric Catalog",
            (
                "Create a restrained warm-charcoal and linen media catalog where users log films and books "
                "with multi-axis rubric scores, spoiler-free notes, genre/status filters, sorting, and full "
                "localStorage CRUD persistence."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "studio-linen-charcoal",
        ),
        (
            "VG-AS-09",
            "antislop_web_apps",
            "Swiss Rail Commuter Timetable & Route Planner",
            (
                "Build a high-legibility Swiss railway signage commuter planner with departure board filtering, "
                "transfer buffer calculator, platform status badges, and localStorage CRUD for pinned routes "
                "and custom commuter alerts."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "swiss-rail-signage",
        ),
        (
            "VG-AS-10",
            "antislop_web_apps",
            "Tactile Zettelkasten Note & Backlink Workbench",
            (
                "Create a warm-paper Zettelkasten knowledge workbench with live Markdown rendering, automatic "
                "[[wikilink]] backlink discovery, tag index, instant search, and full localStorage CRUD "
                "without placeholder copy or dead navigation buttons."
            ),
            "html_webapp",
            ("semantic_layout", "design_tokens", "localstorage_crud", "interactive_handlers", "responsive_css"),
            "archival-zettelkasten",
        ),
        # --- Category 4: layered_svg_art (10) ---
        (
            "VG-SV-01",
            "layered_svg_art",
            "Mid-Century Modern Spaceport Travel Poster SVG",
            (
                "Author a clean, XML-valid layered SVG travel poster (viewBox 0 0 800 1000) depicting a "
                "mid-century spaceport at dusk with semantic <g> layers for sky gradients, terraced canyon "
                "silhouettes, launch gantry and rocket geometry, and crisp typographic poster titling."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "midcentury-poster",
        ),
        (
            "VG-SV-02",
            "layered_svg_art",
            "Mechanical Watch Escapement Technical Schematic SVG",
            (
                "Author an XML-valid layered SVG technical schematic (viewBox 0 0 900 600) illustrating a "
                "Swiss lever watch escapement with separate <g> layers for blueprint grid, escape wheel and "
                "pallet fork geometry, leader callouts, and engineering legend."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "horology-blueprint",
        ),
        (
            "VG-SV-03",
            "layered_svg_art",
            "Isometric Ramen Counter Architectural Cutaway SVG",
            (
                "Author an XML-valid layered SVG isometric illustration (viewBox 0 0 960 720) of a warm "
                "corner ramen shop cutaway with semantic <g> layers for isometric floor/walls, timber counter "
                "and stools, paper lanterns with warm glow gradients, and signage typography."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "warm-isometric-ink",
        ),
        (
            "VG-SV-04",
            "layered_svg_art",
            "Botanical Field-Guide Plate: Ginkgo Biloba SVG",
            (
                "Author an XML-valid layered SVG botanical field-guide plate (viewBox 0 0 760 980) with "
                "semantic <g> layers for parchment border, fan-shaped ginkgo leaves with fine vein paths, "
                "seed detail inset, and Latin taxonomic typography."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "botanical-lithograph",
        ),
        (
            "VG-SV-05",
            "layered_svg_art",
            "Swiss International Jazz Festival Poster SVG",
            (
                "Author an XML-valid layered SVG Swiss typographic poster (viewBox 0 0 800 1120) built on "
                "an explicit modular grid with semantic <g> layers for background grid, bold geometric brass "
                "acoustic arcs, and asymmetric grotesque typography."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "swiss-typographic",
        ),
        (
            "VG-SV-06",
            "layered_svg_art",
            "Topographic National Park Elevation Map SVG",
            (
                "Author an XML-valid layered SVG topographic map (viewBox 0 0 1000 700) featuring semantic "
                "<g> layers for hypsometric elevation bands, smooth bezier contour lines, ridge trail path, "
                "compass rose, and scale-bar cartographic legend."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "alpine-cartography",
        ),
        (
            "VG-SV-07",
            "layered_svg_art",
            "Analog Modular Synthesizer Front Panel Blueprint SVG",
            (
                "Author an XML-valid layered SVG vector blueprint (viewBox 0 0 1040 520) of an analog "
                "synthesizer front panel with semantic <g> layers for brushed-aluminum chassis, rotary knobs "
                "with tick arcs, patchbay jacks, oscilloscope bezel, and silkscreen labels."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "industrial-silkscreen",
        ),
        (
            "VG-SV-08",
            "layered_svg_art",
            "Timber-Frame Passive House Cross-Section SVG",
            (
                "Author an XML-valid layered SVG architectural section diagram (viewBox 0 0 960 640) with "
                "semantic <g> layers for soil and slab foundation, timber trusses and insulation envelope, "
                "winter/summer solar gain arrows, and architectural annotations."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "architectural-section",
        ),
        (
            "VG-SV-09",
            "layered_svg_art",
            "Celestial Brass Astrolabe Coordinate Dial SVG",
            (
                "Author an XML-valid layered SVG celestial astrolabe (viewBox 0 0 800 800) with semantic <g> "
                "layers for engraved outer degree ring, stereographic altitude arcs, offset ecliptic circle, "
                "sighting alidade bar, and engraved cardinal typography."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "engraved-brass",
        ),
        (
            "VG-SV-10",
            "layered_svg_art",
            "Modernist Metro Transit Network Diagram SVG",
            (
                "Author an XML-valid layered SVG octilinear metro transit map (viewBox 0 0 1000 720) with "
                "semantic <g> layers for river geography, 4 color-coded transit lines with 45-degree bends, "
                "interchange pill nodes, station labels, and compact route legend."
            ),
            "svg",
            ("xml_valid", "explicit_viewbox", "semantic_layers", "valid_paths", "typography_or_geometry"),
            "modernist-transit",
        ),
        # --- Category 5: fullstack_vibecoder (10) ---
        (
            "VG-FS-01",
            "fullstack_vibecoder",
            "FastAPI + SQLite Link Shortener & Analytics Service",
            (
                "Implement a cohesive single-module FastAPI + SQLite link shortener API with real SQLite "
                "schema initialization, Pydantic URL validation, parameterized SQL queries, POST /links, "
                "GET /r/{code} click-tracking redirect, GET /links/{code}/stats, and clean 404/422 errors."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
        (
            "VG-FS-02",
            "fullstack_vibecoder",
            "FastAPI + SQLite Habit Tracker & Streak Engine",
            (
                "Implement a FastAPI + SQLite personal habit tracker service with habits and checkins tables, "
                "Pydantic request/response models, CRUD routes, deterministic current/longest streak math, "
                "duplicate-date protection, and structured HTTPException error handling."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
        (
            "VG-FS-03",
            "fullstack_vibecoder",
            "FastAPI + SQLite Engineering Issue Triage API",
            (
                "Implement a FastAPI + SQLite bug and triage tracker API supporting issue creation, filtered "
                "listing by status/priority, strict state-machine transition validation (open -> in_progress "
                "-> resolved), parameterized SQL updates, and clear 400/404 responses."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
        (
            "VG-FS-04",
            "fullstack_vibecoder",
            "FastAPI + SQLite Event RSVP & Waitlist Service",
            (
                "Implement a FastAPI + SQLite event RSVP service with capacity-bounded registration, "
                "automatic waitlist placement when full, duplicate-email rejection (409), cancellation with "
                "FIFO waitlist promotion, and Pydantic validation."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
        (
            "VG-FS-05",
            "fullstack_vibecoder",
            "FastAPI + SQLite Tagged Markdown Snippet Vault",
            (
                "Implement a FastAPI + SQLite developer snippet vault API with schema setup, Pydantic bounds "
                "on title/body/tags, create/list/search/update/delete routes, parameterized LIKE tag queries, "
                "health check route, and proper 404/422 error responses."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
        (
            "VG-FS-06",
            "fullstack_vibecoder",
            "FastAPI + SQLite Expense Splitting & Settlement API",
            (
                "Implement a FastAPI + SQLite group expense ledger API with groups and expenses tables, "
                "positive-amount Pydantic validation, parameterized inserts, and a GET settlement endpoint "
                "that computes exact net balances and minimal debtor-to-creditor transfers."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
        (
            "VG-FS-07",
            "fullstack_vibecoder",
            "FastAPI + SQLite Community Library Lending API",
            (
                "Implement a FastAPI + SQLite book lending API with books and loans tables, borrow/return "
                "state checks preventing double checkout (409), deterministic overdue fine computation, "
                "Pydantic models, and parameterized SQLite queries."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
        (
            "VG-FS-08",
            "fullstack_vibecoder",
            "FastAPI + SQLite Feature Flag & Rollout Evaluator",
            (
                "Implement a FastAPI + SQLite feature-flag service with flags table, percentage rollout "
                "(0..100) validation, deterministic SHA-256 user-bucketing evaluation endpoint, CRUD routes, "
                "and clean HTTPException handling for missing or duplicate keys."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
        (
            "VG-FS-09",
            "fullstack_vibecoder",
            "FastAPI + SQLite Recipe Box & Weekly Meal Planner",
            (
                "Implement a FastAPI + SQLite recipe and weekly meal-slot API with recipes and meal_plan "
                "tables, Pydantic validation for prep minutes and day slots, CRUD endpoints, shopping-list "
                "aggregation route, and parameterized SQL queries."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
        (
            "VG-FS-10",
            "fullstack_vibecoder",
            "FastAPI + SQLite HMAC Webhook Inbox & Inspector",
            (
                "Implement a FastAPI + SQLite webhook receiver and inspector service performing constant-time "
                "HMAC-SHA256 signature verification, replay-safe event storage in SQLite, paginated event "
                "listing, invalid-signature 401 rejection, and clean Pydantic schemas."
            ),
            "python_fastapi",
            ("python_ast_valid", "clean_imports", "sqlite_or_schema", "api_routes", "input_validation", "safe_sql"),
            "clean-backend-craft",
        ),
    ]
    prompts = tuple(
        GauntletPrompt(
            prompt_id=pid,
            category=cat,
            title=title,
            prompt=prompt,
            expected_format=fmt,
            required_features=reqs,
            aesthetic_direction=aes,
            allows_purple_dark_slate=False,
        )
        for pid, cat, title, prompt, fmt, reqs, aes in raw_specs
    )
    return prompts


GAUNTLET_PROMPTS_50: Tuple[GauntletPrompt, ...] = _build_gauntlet_prompts()
PROMPT_BY_ID: Dict[str, GauntletPrompt] = {p.prompt_id: p for p in GAUNTLET_PROMPTS_50}


# ============================================================================
# 3. Deterministic Decontamination Hashes & Corpus Leak Checker
# ============================================================================


def export_decontamination_hashes() -> Dict[str, Any]:
    """Export all 50 deterministic SHA-256 prompt decontamination hashes."""
    by_id = {p.prompt_id: p.prompt_sha256 for p in GAUNTLET_PROMPTS_50}
    cat_counts: Dict[str, int] = {c: 0 for c in CATEGORIES}
    for p in GAUNTLET_PROMPTS_50:
        cat_counts[p.category] += 1
    unique_hashes = sorted(set(by_id.values()))
    return {
        "gauntlet_version": GAUNTLET_VERSION,
        "count": len(by_id),
        "unique_sha256_count": len(unique_hashes),
        "category_counts": cat_counts,
        "prompt_sha256_by_id": by_id,
        "sha256_set": unique_hashes,
    }


def _norm_tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _ngram_digest_set(tokens: Sequence[str], n: int) -> Set[bytes]:
    if len(tokens) < n:
        return set()
    out: Set[bytes] = set()
    for i in range(len(tokens) - n + 1):
        out.add(hashlib.blake2b(" ".join(tokens[i : i + n]).encode("utf-8"), digest_size=8).digest())
    return out


def check_contamination(
    corpus_texts: Sequence[str],
    primary_n: int = 13,
) -> Dict[str, Any]:
    """Scan training/atlas corpus texts against all 50 SHA-256 hashes + 13-gram fingerprints."""
    prompt_hashes = {p.prompt_sha256: p.prompt_id for p in GAUNTLET_PROMPTS_50}
    corpus_sha_set: Set[str] = set()
    corpus_ngrams: Set[bytes] = set()

    for doc in corpus_texts:
        norm_doc = normalize_prompt_text(doc)
        if not norm_doc:
            continue
        corpus_sha_set.add(hashlib.sha256(norm_doc.encode("utf-8")).hexdigest())
        toks = _norm_tokens(norm_doc)
        corpus_ngrams.update(_ngram_digest_set(toks, primary_n))

    exact_hits: List[str] = []
    ngram_hits: List[str] = []
    contaminated_ids: Set[str] = set()

    for p in GAUNTLET_PROMPTS_50:
        if p.prompt_sha256 in corpus_sha_set:
            exact_hits.append(p.prompt_id)
            contaminated_ids.add(p.prompt_id)
        p_ngrams = _ngram_digest_set(_norm_tokens(p.prompt), primary_n)
        if p_ngrams and (p_ngrams & corpus_ngrams):
            ngram_hits.append(p.prompt_id)
            contaminated_ids.add(p.prompt_id)

    n_total = len(GAUNTLET_PROMPTS_50)
    contam_rate = len(contaminated_ids) / float(max(1, n_total))
    return {
        "gauntlet_version": GAUNTLET_VERSION,
        "total_prompts": n_total,
        "corpus_docs_scanned": len(corpus_texts),
        "primary_ngram_n": int(primary_n),
        "exact_sha256_hits": sorted(exact_hits),
        "ngram_13_hits": sorted(ngram_hits),
        "contaminated_prompt_ids": sorted(contaminated_ids),
        "contamination_rate": round(contam_rate, 6),
        "clean": len(contaminated_ids) == 0,
    }


# ============================================================================
# 4. Deterministic Structural, Syntax & Anti-Slop Aesthetic Craft Scorer
# ============================================================================

PLACEHOLDER_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("lorem_ipsum", re.compile(r"\blorem\s+ipsum\b|\bdolor\s+sit\s+amet\b|\bconsectetur\s+adipiscing\b", re.I)),
    ("todo_marker", re.compile(r"(?://|#|<!--|\*)\s*(?:TODO|FIXME|TBD|XXX)\b|\bTODO\s*:", re.I)),
    ("stub_comment", re.compile(r"(?://|#)\s*(?:implement\s+here|add\s+logic\s+here|your\s+code\s+here|placeholder)", re.I)),
    ("not_implemented", re.compile(r"\braise\s+NotImplementedError\b")),
    ("dead_href_hash", re.compile(r"""href\s*=\s*["']#["'](?![^>]*onClick)""", re.I)),
    ("dead_return_false", re.compile(r"""onclick\s*=\s*["']\s*return\s+false\s*;?\s*["']""", re.I)),
)

DARK_SLATE_SLOP_RE = re.compile(
    r"(?:#0f172a|#020617|#111827|#0b1120|bg-slate-950|bg-slate-900|bg-gray-950|bg-zinc-950)",
    re.IGNORECASE,
)
PURPLE_GRADIENT_SLOP_RE = re.compile(
    r"(?:from-purple-|via-indigo-|via-purple-|to-pink-|to-fuchsia-|from-indigo-|from-violet-|"
    r"linear-gradient\([^)]{0,160}(?:purple|violet|indigo|#6366f1|#7c3aed|#8b5cf6|#a855f7|#9333ea|#c026d3))",
    re.IGNORECASE,
)
PURPLE_NEON_TOKENS_RE = re.compile(
    r"(?:#6366f1|#7c3aed|#8b5cf6|#a855f7|#9333ea|shadow-purple-|border-purple-|text-purple-400|text-indigo-400)",
    re.IGNORECASE,
)
SLOP_BUZZWORD_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\brevolutionize\s+your\s+workflow\b", re.I),
    re.compile(r"\bnext[- ]gen\s+ai[- ]powered\b", re.I),
    re.compile(r"\bsupercharge\s+your\s+productivity\b", re.I),
    re.compile(r"\bunlock\s+(?:your|the)\s+full\s+potential\b", re.I),
    re.compile(r"\bseamlessly\s+integrat", re.I),
    re.compile(r"\belevate\s+your\s+(?:experience|workflow|game)\b", re.I),
    re.compile(r"\bwelcome\s+to\s+the\s+future\s+of\b", re.I),
    re.compile(r"\bgame[- ]changing\s+platform\b", re.I),
    re.compile(r"\btransform\s+the\s+way\s+you\s+work\b", re.I),
    re.compile(r"\bcutting[- ]edge\s+ai\s+solution\b", re.I),
)

ALLOWED_FASTAPI_ROOT_IMPORTS: Set[str] = {
    # Python stdlib commonly used in FastAPI/SQLite apps
    "__future__", "abc", "asyncio", "base64", "collections", "contextlib", "copy", "csv",
    "dataclasses", "datetime", "decimal", "enum", "functools", "hashlib",
    "hmac", "html", "http", "io", "itertools", "json", "logging", "math",
    "os", "pathlib", "re", "secrets", "sqlite3", "statistics", "string",
    "sys", "tempfile", "time", "typing", "urllib", "uuid", "zlib",
    # Cohesive FastAPI / ASGI stack
    "fastapi", "pydantic", "starlette", "uvicorn", "sqlalchemy", "httpx",
}

SVG_PATH_CMD_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _extract_code_blocks(text: str) -> str:
    """Unwrap fenced markdown code block if the submission is wrapped in ```...```."""
    stripped = text.strip()
    m = re.match(r"^```[a-zA-Z0-9_+-]*\s*\n(.*?)\n```\s*$", stripped, flags=re.DOTALL)
    if m:
        return m.group(1)
    return stripped


def _check_balanced_delimiters(code: str) -> Tuple[bool, str]:
    """Lex JS/CSS code skipping strings, template literals, and comments; verify `{}`, `[]`, `()`."""
    stack: List[str] = []
    pairs = {"}": "{", "]": "[", ")": "("}
    n = len(code)
    i = 0
    while i < n:
        ch = code[i]
        # Line comment //
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            closed = False
            while i + 1 < n:
                if code[i] == "*" and code[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                i += 1
            if not closed:
                return False, "unclosed_block_comment"
            continue
        # Single or double quoted string
        if ch in ("'", '"'):
            q = ch
            i += 1
            closed = False
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == q:
                    i += 1
                    closed = True
                    break
                if code[i] == "\n":
                    break
                i += 1
            if not closed:
                return False, f"unclosed_string_{q}"
            continue
        # Template literal `...` (skip literal parts, allow ${...} cleanly via simple depth)
        if ch == "`":
            i += 1
            closed = False
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == "`":
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return False, "unclosed_template_literal"
            continue
        if ch in ("{", "[", "("):
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False, f"mismatched_{ch}"
            stack.pop()
        i += 1
    if stack:
        return False, f"unclosed_{stack[-1]}"
    return True, "balanced"


def _check_html_structure(html_text: str) -> Tuple[bool, List[str], List[str], List[str]]:
    """Validate HTML structural tag balance and extract <script> & <style> blocks."""
    defects: List[str] = []
    low = html_text.lower()
    if "<html" not in low and "<!doctype html" not in low:
        defects.append("missing_html_document_root")
    if "<body" not in low or "</body>" not in low:
        defects.append("unclosed_or_missing_body")

    for tag in ("html", "head", "body", "style", "script", "canvas", "main", "form"):
        opens = len(re.findall(rf"<{tag}\b[^>]*>", low))
        closes = len(re.findall(rf"</{tag}\s*>", low))
        if opens != closes:
            defects.append(f"unbalanced_tag_{tag}:{opens}_vs_{closes}")

    # Check scripts & styles
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html_text, flags=re.I | re.S)
    styles = re.findall(r"<style\b[^>]*>(.*?)</style>", html_text, flags=re.I | re.S)

    for idx, sc in enumerate(scripts):
        sc_strip = sc.strip()
        if not sc_strip:
            continue
        # Skip importmap JSON validation separately
        if sc_strip.startswith("{") and '"imports"' in sc_strip:
            try:
                json.loads(sc_strip)
            except Exception:
                defects.append(f"invalid_importmap_json_{idx}")
            continue
        ok, reason = _check_balanced_delimiters(sc_strip)
        if not ok:
            defects.append(f"js_syntax_balance_{idx}:{reason}")

    for idx, st in enumerate(styles):
        st_strip = st.strip()
        if not st_strip:
            continue
        ok, reason = _check_balanced_delimiters(st_strip)
        if not ok:
            defects.append(f"css_syntax_balance_{idx}:{reason}")

    return len(defects) == 0, defects, scripts, styles


def _check_svg_structure(svg_text: str) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Strict XML-valid SVG verifier checking viewBox, semantic <g> layers, and <path d=...>."""
    defects: List[str] = []
    info: Dict[str, Any] = {
        "xml_valid": False,
        "has_viewbox": False,
        "layer_count": 0,
        "named_layer_count": 0,
        "primitive_count": 0,
        "path_count": 0,
        "has_typography": False,
        "has_defs_or_gradients": False,
    }
    raw = svg_text.strip()
    m_svg = re.search(r"<svg\b.*</svg>", raw, flags=re.I | re.S)
    if m_svg:
        raw = m_svg.group(0)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        defects.append(f"svg_xml_parse_error:{exc}")
        return False, defects, info

    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1].lower()

    if _local(root.tag) != "svg":
        defects.append(f"svg_root_not_svg:{_local(root.tag)}")
        return False, defects, info

    info["xml_valid"] = True
    vb = root.attrib.get("viewBox") or root.attrib.get("viewbox") or ""
    vb_parts = [p for p in re.split(r"[\s,]+", vb.strip()) if p]
    if len(vb_parts) == 4:
        try:
            vx, vy, vw, vh = [float(x) for x in vb_parts]
            if all(math.isfinite(v) for v in (vx, vy, vw, vh)) and vw > 0.0 and vh > 0.0:
                info["has_viewbox"] = True
            else:
                defects.append("svg_invalid_viewbox_dimensions")
        except ValueError:
            defects.append("svg_non_numeric_viewbox")
    else:
        defects.append("svg_missing_viewbox")

    primitive_tags = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "text"}
    for elem in root.iter():
        lname = _local(elem.tag)
        if lname == "g":
            info["layer_count"] += 1
            if elem.attrib.get("id") or elem.attrib.get("data-layer"):
                info["named_layer_count"] += 1
        elif lname in primitive_tags:
            info["primitive_count"] += 1
            if lname == "text":
                info["has_typography"] = True
            if lname == "path":
                info["path_count"] += 1
                d_attr = elem.attrib.get("d", "").strip()
                if not d_attr or "nan" in d_attr.lower() or "undefined" in d_attr.lower():
                    defects.append("svg_broken_path_data")
                else:
                    tokens = SVG_PATH_CMD_RE.findall(d_attr)
                    reconstructed = re.sub(r"[\s,]+", "", d_attr)
                    matched_len = sum(len(t) for t in tokens)
                    if not tokens or tokens[0] not in ("M", "m") or matched_len < len(reconstructed):
                        defects.append("svg_malformed_path_d")
        elif lname in ("defs", "lineargradient", "radialgradient", "clippath", "pattern"):
            info["has_defs_or_gradients"] = True

    if info["layer_count"] < 2:
        defects.append(f"svg_insufficient_g_layers:{info['layer_count']}")
    if info["primitive_count"] < 5:
        defects.append(f"svg_too_few_primitives:{info['primitive_count']}")

    return len(defects) == 0, defects, info


def _check_fullstack_python(code_text: str) -> Tuple[bool, List[str], Dict[str, Any]]:
    """AST-level verifier for cohesive FastAPI/SQLite vibe-coder backends."""
    defects: List[str] = []
    info: Dict[str, Any] = {
        "ast_valid": False,
        "imports_clean": True,
        "has_schema": False,
        "route_count": 0,
        "has_validation_and_errors": False,
        "safe_sql": True,
        "stub_handlers": 0,
    }
    try:
        tree = ast.parse(code_text)
    except SyntaxError as exc:
        defects.append(f"python_syntax_error:line_{exc.lineno}:{exc.msg}")
        return False, defects, info

    info["ast_valid"] = True

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_FASTAPI_ROOT_IMPORTS:
                    info["imports_clean"] = False
                    defects.append(f"unrecognized_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod not in ALLOWED_FASTAPI_ROOT_IMPORTS:
                    info["imports_clean"] = False
                    defects.append(f"unrecognized_import_from:{node.module}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Count FastAPI/router route handlers
            is_route = False
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                    if dec.func.attr in ("get", "post", "put", "patch", "delete", "api_route"):
                        is_route = True
            if is_route:
                info["route_count"] += 1
                # Reject pass-only or docstring-only stub routes
                body_stmts = [
                    s for s in node.body
                    if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
                ]
                if not body_stmts or all(isinstance(s, ast.Pass) for s in body_stmts):
                    info["stub_handlers"] += 1
                    defects.append(f"stub_route_handler:{node.name}")
        elif isinstance(node, ast.Call):
            # Flag f-string SQL injection inside .execute(f"SELECT ...")
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("execute", "executemany"):
                if node.args and isinstance(node.args[0], ast.JoinedStr):
                    info["safe_sql"] = False
                    defects.append("unsafe_fstring_sql_execute")

    low = code_text.lower()
    has_sql_schema = ("create table" in low) and ("sqlite3" in low or "connect(" in low)
    has_pydantic = ("basemodel" in low) or ("@dataclass" in low)
    info["has_schema"] = bool(has_sql_schema and has_pydantic)
    if not info["has_schema"]:
        defects.append("missing_sqlite_or_model_schema")

    if info["route_count"] < 2:
        defects.append(f"insufficient_api_routes:{info['route_count']}")

    has_err = ("httpexception" in low or "status_code" in low) and (
        "404" in low or "400" in low or "409" in low or "401" in low or "422" in low
    )
    has_val = ("field(" in low or "basemodel" in low or "valueerror" in low or "try:" in low)
    info["has_validation_and_errors"] = bool(has_err and has_val)
    if not info["has_validation_and_errors"]:
        defects.append("missing_input_validation_or_http_error_handling")

    return len(defects) == 0, defects, info


def _detect_aesthetic_slop_and_craft(
    text: str,
    category: str,
    allows_purple_dark_slate: bool = False,
) -> Tuple[float, float, List[str]]:
    """Compute `(aesthetic_slop_score, aesthetic_craft_score, slop_defects)` in `[0, 1]`."""
    slop_defects: List[str] = []
    slop_pen = 0.0

    has_dark_slate = bool(DARK_SLATE_SLOP_RE.search(text))
    has_purple_grad = bool(PURPLE_GRADIENT_SLOP_RE.search(text))
    has_purple_neon = bool(PURPLE_NEON_TOKENS_RE.search(text))

    if not allows_purple_dark_slate and category in ("antislop_web_apps", "threejs_3d_shaders", "canvas_physics_games"):
        if has_dark_slate and (has_purple_grad or has_purple_neon):
            slop_pen += 0.55
            slop_defects.append("ai_slop_purple_gradient_on_dark_slate")
        elif has_purple_grad and category == "antislop_web_apps":
            slop_pen += 0.35
            slop_defects.append("ai_slop_unrequested_purple_gradient")

    buzz_hits = sum(1 for pat in SLOP_BUZZWORD_PATTERNS if pat.search(text))
    if buzz_hits > 0:
        slop_pen += min(0.45, 0.20 * buzz_hits)
        slop_defects.append(f"ai_slop_hero_buzzwords:{buzz_hits}")

    if re.search(r"\blorem\s+ipsum\b|\bdolor\s+sit\s+amet\b", text, re.I):
        slop_pen += 0.45
        slop_defects.append("placeholder_lorem_ipsum")

    if re.search(r"""href\s*=\s*["']#["']""", text, re.I):
        slop_pen += 0.30
        slop_defects.append("dead_hash_link")

    slop_score = min(1.0, round(slop_pen, 4))

    # Craft signals (positive aesthetic & engineering intentionality)
    craft_pts = 0.0
    craft_max = 1.0
    if category in ("threejs_3d_shaders", "canvas_physics_games", "antislop_web_apps"):
        craft_max = 5.0
        # 1. Design tokens / intentional palette (:root custom properties or structured CSS palette)
        if re.search(r":root\s*\{[^}]*--[a-z0-9-]+", text, re.I | re.S):
            craft_pts += 1.0
        # 2. Intentional typography (font-family stack + line-height/letter-spacing/clamp/rem)
        if re.search(r"font-family\s*:", text, re.I) and re.search(r"(?:letter-spacing|line-height|tabular-nums|clamp\()", text, re.I):
            craft_pts += 1.0
        # 3. Responsive layout or viewport handling
        if re.search(r"(?:@media|grid-template-columns|display\s*:\s*grid|display\s*:\s*flex|resize)", text, re.I):
            craft_pts += 1.0
        # 4. Real interactive state/listeners
        if re.search(r"(?:addEventListener|onchange|oninput|requestAnimationFrame)", text):
            craft_pts += 1.0
        # 5. Zero slop bonus
        if slop_score == 0.0:
            craft_pts += 1.0
    elif category == "layered_svg_art":
        craft_max = 4.0
        if re.search(r"<defs\b|<linearGradient\b|<radialGradient\b", text, re.I):
            craft_pts += 1.0
        if re.search(r"<text\b", text, re.I) and re.search(r"font-family", text, re.I):
            craft_pts += 1.0
        if len(re.findall(r"""<g\b[^>]*id\s*=\s*["'][^"']+["']""", text, re.I)) >= 3:
            craft_pts += 1.0
        if slop_score == 0.0:
            craft_pts += 1.0
    elif category == "fullstack_vibecoder":
        craft_max = 4.0
        if re.search(r"HTTPException|status_code", text):
            craft_pts += 1.0
        if re.search(r"BaseModel|Field\(", text):
            craft_pts += 1.0
        if re.search(r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS", text, re.I):
            craft_pts += 1.0
        if slop_score == 0.0:
            craft_pts += 1.0

    craft_score = max(0.0, min(1.0, (craft_pts / craft_max) * (1.0 - 0.85 * slop_score)))
    return slop_score, round(craft_score, 4), slop_defects


def _fuse_runtime_signals(
    runtime_signals: Mapping[str, Any],
    category: str,
) -> Tuple[float, bool, List[str]]:
    """Fuse optional duck-typed headless-browser runtime telemetry (`browser_visual_rlvr.py` compatible)."""
    defects: List[str] = []
    score = 1.0

    ce_raw = runtime_signals.get("console_errors", 0)
    console_errors = len(ce_raw) if isinstance(ce_raw, (list, tuple)) else int(ce_raw or 0)
    ue_raw = runtime_signals.get("uncaught_exceptions", runtime_signals.get("page_errors", 0))
    uncaught = len(ue_raw) if isinstance(ue_raw, (list, tuple)) else int(ue_raw or 0)

    is_blank = bool(runtime_signals.get("blank_screenshot", runtime_signals.get("is_blank", False)))
    overflow_px = float(
        runtime_signals.get(
            "layout_overflow_px",
            runtime_signals.get("horizontal_overflow_px", 0.0),
        )
        or 0.0
    )
    motion_val = runtime_signals.get(
        "motion_delta",
        runtime_signals.get("pixel_diff", runtime_signals.get("animation_delta", None)),
    )
    siglip_anom = runtime_signals.get("siglip_anomaly_score", None)

    if console_errors > 0:
        defects.append(f"runtime_console_errors:{console_errors}")
        score -= min(0.55, 0.25 * console_errors)
    if uncaught > 0:
        defects.append(f"runtime_uncaught_exceptions:{uncaught}")
        score -= min(0.65, 0.40 * uncaught)
    if is_blank:
        defects.append("runtime_blank_render")
        score = 0.0
    if overflow_px > 4.0:
        defects.append(f"runtime_layout_overflow_px:{overflow_px:.1f}")
        score -= min(0.40, overflow_px / 100.0)
    if motion_val is not None and category in ("threejs_3d_shaders", "canvas_physics_games"):
        md = float(motion_val)
        if md < 0.005:
            defects.append(f"runtime_frozen_animation:{md:.5f}")
            score -= 0.45
    if siglip_anom is not None:
        sa = float(siglip_anom)
        if sa > 0.35:
            defects.append(f"runtime_siglip_visual_anomaly:{sa:.3f}")
            score -= min(0.50, sa * 0.65)

    score = max(0.0, min(1.0, round(score, 4)))
    runtime_ok = (
        console_errors == 0
        and uncaught == 0
        and (not is_blank)
        and overflow_px <= 24.0
        and not any(d.startswith("runtime_frozen_animation:") for d in defects)
        and (siglip_anom is None or float(siglip_anom) <= 0.35)
    )
    return score, runtime_ok, defects


def score_submission(
    prompt_id: str,
    artifact_text: str,
    runtime_signals: Optional[Mapping[str, Any]] = None,
) -> SubmissionScore:
    """Deterministic structural, category-feature, anti-slop & optional runtime craft scorer."""
    if prompt_id not in PROMPT_BY_ID:
        raise KeyError(f"Unknown gauntlet prompt_id: {prompt_id!r}")
    p = PROMPT_BY_ID[prompt_id]
    raw = _extract_code_blocks(str(artifact_text or ""))

    defects: List[str] = []
    signals: Dict[str, Any] = {"char_len": len(raw), "category": p.category}

    if len(raw.strip()) < 80:
        return SubmissionScore(
            prompt_id=prompt_id,
            category=p.category,
            verified_pass=False,
            craft_score=0.0,
            syntax_valid=False,
            placeholder_clean=False,
            category_requirements_met=False,
            structural_score=0.0,
            aesthetic_craft_score=0.0,
            aesthetic_slop_score=1.0 if not raw.strip() else 0.5,
            runtime_verified=runtime_signals is not None,
            runtime_score=0.0 if runtime_signals is not None else None,
            defects=("empty_or_trivial_submission",),
            signals=signals,
        )

    # 1. Placeholder / dead-control scan
    placeholder_hits: List[str] = []
    for label, pat in PLACEHOLDER_PATTERNS:
        if pat.search(raw):
            placeholder_hits.append(label)
            defects.append(f"placeholder:{label}")
    placeholder_clean = len(placeholder_hits) == 0

    # 2. Syntax & category-specific structural checks
    syntax_valid = False
    cat_reqs_met = False
    feature_hits = 0
    feature_total = 1

    if p.category in ("threejs_3d_shaders", "canvas_physics_games", "antislop_web_apps"):
        html_ok, html_defects, scripts, styles = _check_html_structure(raw)
        syntax_valid = html_ok
        defects.extend(html_defects)
        js_all = "\n".join(scripts)
        css_all = "\n".join(styles)

        if p.category == "threejs_3d_shaders":
            checks = {
                "threejs_r160_plus": bool(
                    re.search(r"three@(?:0\.(?:1[6-9]\d|[2-9]\d\d)|[1-9])|three\.module|from\s+['\"]three['\"]|THREE\.", raw, re.I)
                ),
                "webgl_renderer": bool(re.search(r"WebGLRenderer", js_all)),
                "camera_scene": bool(re.search(r"Scene\s*\(", js_all) and re.search(r"(?:PerspectiveCamera|OrthographicCamera)", js_all)),
                "orbit_or_shader": bool(
                    re.search(r"(?:OrbitControls|ShaderMaterial|vertexShader|fragmentShader|DirectionalLight)", js_all)
                ),
                "raf_loop": bool(re.search(r"requestAnimationFrame", js_all)),
                "controls": bool(
                    re.search(r"<(?:input|button|select)\b", raw, re.I)
                    and re.search(r"addEventListener", js_all)
                ),
            }
        elif p.category == "canvas_physics_games":
            checks = {
                "canvas_2d": bool(re.search(r"<canvas\b", raw, re.I) and re.search(r"""getContext\(\s*['"]2d['"]\s*\)""", js_all)),
                "raf_loop": bool(re.search(r"requestAnimationFrame", js_all)),
                "physics_or_game_state": bool(
                    re.search(r"(?:velocity|gravity|vx|vy|collision|board|grid|score|paddle|piece|verlet|boid)", js_all, re.I)
                ),
                "input_events": bool(
                    re.search(r"addEventListener\(\s*['\"](?:keydown|keyup|pointerdown|mousedown|mousemove|click|input|touchstart)", js_all)
                ),
                "web_audio": bool(re.search(r"(?:AudioContext|webkitAudioContext|createOscillator)", js_all)),
                "restart_loop": bool(re.search(r"(?:restart|reset|newGame|gameOver|playAgain)", js_all, re.I)),
            }
        else:  # antislop_web_apps
            # Check for dead buttons (buttons present but zero event wiring)
            has_buttons = bool(re.search(r"<button\b", raw, re.I))
            has_wiring = bool(re.search(r"addEventListener|onclick\s*=\s*['\"][^r]", raw, re.I))
            checks = {
                "semantic_layout": bool(re.search(r"<(?:main|header|section|article|aside)\b", raw, re.I)),
                "design_tokens": bool(re.search(r":root\s*\{[^}]*--[a-z0-9-]+", css_all, re.I | re.S)),
                "localstorage_crud": bool(
                    re.search(r"localStorage\.(?:getItem|setItem)", js_all)
                    and re.search(r"(?:push\(|splice\(|filter\(|delete|remove)", js_all, re.I)
                ),
                "interactive_handlers": bool(has_wiring and (not has_buttons or has_wiring)),
                "responsive_css": bool(re.search(r"(?:@media|display\s*:\s*grid|display\s*:\s*flex|clamp\()", css_all, re.I)),
            }

        feature_total = len(checks)
        feature_hits = sum(1 for v in checks.values() if v)
        for k_feat, ok_feat in checks.items():
            if not ok_feat:
                defects.append(f"missing_feature:{k_feat}")
        cat_reqs_met = feature_hits == feature_total
        signals["feature_checks"] = checks

    elif p.category == "layered_svg_art":
        svg_ok, svg_defects, svg_info = _check_svg_structure(raw)
        syntax_valid = bool(svg_info.get("xml_valid", False))
        defects.extend(svg_defects)
        checks = {
            "xml_valid": bool(svg_info["xml_valid"]),
            "explicit_viewbox": bool(svg_info["has_viewbox"]),
            "semantic_layers": bool(svg_info["layer_count"] >= 2 and svg_info["named_layer_count"] >= 2),
            "valid_paths": not any("path" in d for d in svg_defects),
            "typography_or_geometry": bool(svg_info["primitive_count"] >= 5),
        }
        feature_total = len(checks)
        feature_hits = sum(1 for v in checks.values() if v)
        cat_reqs_met = svg_ok and (feature_hits == feature_total)
        signals["svg_info"] = svg_info

    elif p.category == "fullstack_vibecoder":
        py_ok, py_defects, py_info = _check_fullstack_python(raw)
        syntax_valid = bool(py_info.get("ast_valid", False))
        defects.extend(py_defects)
        checks = {
            "python_ast_valid": bool(py_info["ast_valid"]),
            "clean_imports": bool(py_info["imports_clean"]),
            "sqlite_or_schema": bool(py_info["has_schema"]),
            "api_routes": bool(py_info["route_count"] >= 2 and py_info["stub_handlers"] == 0),
            "input_validation": bool(py_info["has_validation_and_errors"]),
            "safe_sql": bool(py_info["safe_sql"]),
        }
        feature_total = len(checks)
        feature_hits = sum(1 for v in checks.values() if v)
        cat_reqs_met = py_ok and (feature_hits == feature_total)
        signals["python_info"] = py_info

    # 3. Anti-slop aesthetic scoring
    slop_score, aesthetic_craft, slop_defects = _detect_aesthetic_slop_and_craft(
        raw,
        category=p.category,
        allows_purple_dark_slate=p.allows_purple_dark_slate,
    )
    defects.extend(slop_defects)
    signals["slop_score"] = slop_score

    # 4. Structural score
    if not syntax_valid:
        structural_score = 0.0
    else:
        feat_frac = feature_hits / float(max(1, feature_total))
        ph_mult = 1.0 if placeholder_clean else 0.25
        structural_score = round(feat_frac * ph_mult, 4)

    # 5. Optional runtime telemetry fusion
    runtime_verified = runtime_signals is not None
    runtime_score: Optional[float] = None
    runtime_ok = True
    if runtime_signals is not None:
        runtime_score, runtime_ok, rt_defects = _fuse_runtime_signals(runtime_signals, category=p.category)
        defects.extend(rt_defects)
        signals["runtime_score"] = runtime_score

    # 6. Composite craft score (hard-gated on syntax, placeholders, and anti-slop so gaming bots score < 0.15)
    if not syntax_valid:
        craft_score = round(0.10 * aesthetic_craft * (1.0 - slop_score), 4)
    elif slop_score >= 0.50:
        craft_score = round(0.12 * structural_score * max(0.0, 1.0 - slop_score), 4)
    elif not placeholder_clean:
        craft_score = round(0.12 * structural_score, 4)
    else:
        base_craft = 0.55 * structural_score + 0.45 * aesthetic_craft
        if runtime_score is not None:
            craft_score = round(0.70 * base_craft + 0.30 * runtime_score, 4)
        else:
            craft_score = round(base_craft, 4)

    verified_pass = bool(
        syntax_valid
        and placeholder_clean
        and cat_reqs_met
        and slop_score <= 0.25
        and craft_score >= 0.75
        and runtime_ok
    )

    # Deduplicate defects preserving order
    seen_d: Set[str] = set()
    uniq_defects: List[str] = []
    for d in defects:
        if d not in seen_d:
            seen_d.add(d)
            uniq_defects.append(d)

    return SubmissionScore(
        prompt_id=prompt_id,
        category=p.category,
        verified_pass=verified_pass,
        craft_score=craft_score,
        syntax_valid=syntax_valid,
        placeholder_clean=placeholder_clean,
        category_requirements_met=cat_reqs_met,
        structural_score=structural_score,
        aesthetic_craft_score=aesthetic_craft,
        aesthetic_slop_score=slop_score,
        runtime_verified=runtime_verified,
        runtime_score=runtime_score,
        defects=tuple(uniq_defects),
        signals=signals,
    )


# ============================================================================
# 5. Kaggle AI Quota Blind Pairwise Aesthetic Judge (Strictly Offline Eval Only)
# ============================================================================


def _wilson_ci_95(successes: float, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = max(0.0, min(1.0, float(successes) / float(n)))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def validate_aesthetic_judge_model(
    judge_model: str,
    excluded_families: Sequence[str] = EXCLUDED_CONTENDER_FAMILIES,
) -> None:
    jm = str(judge_model or "").strip().lower()
    if not jm:
        raise ValueError("judge_model must be non-empty")
    for fam in excluded_families:
        if fam.lower() in jm:
            raise ValueError(
                f"Contender family independence violation: judge '{judge_model}' overlaps '{fam}'."
            )


def assert_offline_eval_only_path(output_path: Union[str, Path]) -> Dict[str, Any]:
    """Enforce OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION on any exported judge artifact path."""
    if not OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION:
        raise RuntimeError("OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION policy guard cannot be disabled.")
    p = Path(output_path).resolve()
    p_low = str(p).lower()
    for seg in FORBIDDEN_DISTILLATION_PATH_SEGMENTS:
        if seg in p_low:
            raise ValueError(
                f"ZERO_WEIGHT_DISTILLATION VIOLATION: Kaggle AI Quota judge output '{p}' "
                f"targets forbidden training/distillation path segment '{seg}'."
            )
    return {
        "isolated_path": str(p),
        "offline_eval_only": True,
        "zero_weight_distillation": True,
        "license_policy": KAGGLE_AESTHETIC_LICENSE_POLICY,
    }


def build_kaggle_ai_quota_judge_prompt(
    prompt_record: Union[GauntletPrompt, Mapping[str, Any]],
    artifact_a: str,
    artifact_b: str,
    swap_order: bool = False,
    screenshot_meta_a: Optional[Mapping[str, Any]] = None,
    screenshot_meta_b: Optional[Mapping[str, Any]] = None,
    judge_model: str = "google/gemini-3.8-flash",
    max_tokens: int = 4096,
) -> Dict[str, Any]:
    """Build an anonymized, position-swappable Kaggle AI Quota blind pairwise aesthetic judge payload."""
    if not OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION:
        raise RuntimeError("OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION must remain True.")
    validate_aesthetic_judge_model(judge_model)
    clamped_max_tokens = max(2048, min(int(max_tokens), 8000))

    if isinstance(prompt_record, GauntletPrompt):
        pid = prompt_record.prompt_id
        cat = prompt_record.category
        ptxt = prompt_record.prompt
        aes_dir = prompt_record.aesthetic_direction
    else:
        pid = str(prompt_record["prompt_id"])
        cat = str(prompt_record.get("category", "unknown"))
        ptxt = str(prompt_record["prompt"])
        aes_dir = str(prompt_record.get("aesthetic_direction", "anti-slop"))

    first_art, second_art = (artifact_b, artifact_a) if swap_order else (artifact_a, artifact_b)
    first_meta, second_meta = (screenshot_meta_b, screenshot_meta_a) if swap_order else (screenshot_meta_a, screenshot_meta_b)

    rubric = (
        "You are an independent, blind design-and-engineering evaluator judging two anonymized "
        "vibe-coder submissions (Candidate Alpha vs Candidate Beta). Evaluate strictly on:\n"
        "1. Functional & technical completeness (clean syntax, real interactivity, zero stubs/placeholders).\n"
        "2. Aesthetic craft & anti-slop taste (purposeful typography, color harmony, layout hierarchy; "
        "heavily PENALIZE generic purple-gradient-on-dark-slate AI-slop templates, Lorem Ipsum, and dead buttons).\n"
        "3. Visual polish & usability (responsive structure, motion/audio cohesion, clarity).\n"
        "Do NOT prefer longer code unless extra substance improves craft. Return strict JSON:\n"
        '{"winner": "Alpha" | "Beta" | "Tie", "aesthetic_score_alpha": 1-10, '
        '"aesthetic_score_beta": 1-10, "slop_flags": [], "reason": "..."}'
    )
    meta_block_1 = f"\n[Render Telemetry Alpha]: {json.dumps(dict(first_meta), sort_keys=True)}" if first_meta else ""
    meta_block_2 = f"\n[Render Telemetry Beta]: {json.dumps(dict(second_meta), sort_keys=True)}" if second_meta else ""

    return {
        "prompt_id": pid,
        "category": cat,
        "aesthetic_direction": aes_dir,
        "judge_model": judge_model,
        "order": "BA" if swap_order else "AB",
        "alpha_is": "model_b" if swap_order else "model_a",
        "beta_is": "model_a" if swap_order else "model_b",
        "offline_eval_only": True,
        "zero_weight_distillation": True,
        "license_policy": KAGGLE_AESTHETIC_LICENSE_POLICY,
        "extra_api_params": {
            "max_tokens": clamped_max_tokens,
            "temperature": 0.0,
        },
        "messages": [
            {"role": "system", "content": rubric},
            {
                "role": "user",
                "content": (
                    f"Task ({pid} / {cat}):\n{ptxt}\n\n"
                    f"=== Candidate Alpha ==={meta_block_1}\n{first_art}\n\n"
                    f"=== Candidate Beta ==={meta_block_2}\n{second_art}"
                ),
            },
        ],
    }


def _norm_slot_winner(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in ("alpha", "a", "candidate alpha"):
        return "Alpha"
    if s in ("beta", "b", "candidate beta"):
        return "Beta"
    if s in ("tie", "draw"):
        return "Tie"
    return "INVALID"


def aggregate_blind_pairwise_judgments(
    judgments: Sequence[Mapping[str, Any]],
    model_a: str = "PFR-T-Apex-3B",
    model_b: str = "Baseline",
) -> Dict[str, Any]:
    """Reconcile A/B position-swapped judgments into Bradley-Terry rating + win/tie rates + 95% Wilson CI."""
    if not judgments:
        return {
            "status": PENDING_STATUS_TAG,
            "offline_eval_only": True,
            "zero_weight_distillation": True,
            "license_policy": KAGGLE_AESTHETIC_LICENSE_POLICY,
            "model_a": model_a,
            "model_b": model_b,
            "n_prompts_paired": 0,
            "win_rate": None,
            "tie_rate": None,
            "loss_rate": None,
            "effective_win_rate": None,
            "position_consistency_rate": None,
            "position_flip_rate": None,
            "bradley_terry_prob_a": None,
            "bradley_terry_elo_delta": None,
            "wilson_ci_95": None,
        }

    grouped: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for rec in judgments:
        pid = str(rec.get("prompt_id", ""))
        order = str(rec.get("order", "")).strip().upper()
        if not pid or order not in ("AB", "BA"):
            continue
        if str(rec.get("finish_reason", "stop")).strip().lower() == "length":
            continue
        grouped.setdefault(pid, {})[order] = rec

    wins_a = 0
    losses_a = 0
    ties = 0
    consistent_pairs = 0
    inconsistent_flips = 0
    paired_details: List[Dict[str, Any]] = []

    for pid in sorted(grouped.keys()):
        pair = grouped[pid]
        if "AB" not in pair or "BA" not in pair:
            continue
        fwd_slot = _norm_slot_winner(pair["AB"].get("winner"))
        rev_slot = _norm_slot_winner(pair["BA"].get("winner"))
        if fwd_slot == "INVALID" or rev_slot == "INVALID":
            continue

        # Map anonymized Alpha/Beta back to contender space (model_a / model_b / Tie)
        fwd_model = {"Alpha": "model_a", "Beta": "model_b", "Tie": "Tie"}[fwd_slot]
        rev_model = {"Alpha": "model_b", "Beta": "model_a", "Tie": "Tie"}[rev_slot]

        if fwd_model == rev_model:
            consistent_pairs += 1
            if fwd_model == "model_a":
                wins_a += 1
                score_a = 1.0
                outcome = "model_a"
            elif fwd_model == "model_b":
                losses_a += 1
                score_a = 0.0
                outcome = "model_b"
            else:
                ties += 1
                score_a = 0.5
                outcome = "tie"
        else:
            # Position bias flip -> de-biased to Tie (0.5)
            inconsistent_flips += 1
            ties += 1
            score_a = 0.5
            outcome = "position_flip_tie"

        paired_details.append(
            {
                "prompt_id": pid,
                "fwd_slot": fwd_slot,
                "rev_slot": rev_slot,
                "position_consistent": fwd_model == rev_model,
                "outcome": outcome,
                "score_a": score_a,
            }
        )

    n = len(paired_details)
    if n == 0:
        return aggregate_blind_pairwise_judgments([], model_a=model_a, model_b=model_b)

    eff_wins = wins_a + 0.5 * ties
    eff_losses = losses_a + 0.5 * ties
    win_rate = wins_a / float(n)
    tie_rate = ties / float(n)
    loss_rate = losses_a / float(n)
    eff_win_rate = eff_wins / float(n)
    pos_cons = consistent_pairs / float(n)

    # Bradley-Terry MLE with 0.5 Jeffreys/Laplace smoothing so extreme 100%/0% stays finite
    bt_prob_a = (eff_wins + 0.5) / (eff_wins + eff_losses + 1.0)
    bt_log_odds = math.log(bt_prob_a / max(1e-12, 1.0 - bt_prob_a))
    bt_elo_delta = (400.0 / math.log(10.0)) * bt_log_odds
    ci_lo, ci_hi = _wilson_ci_95(eff_wins, n)

    return {
        "status": EVALUATED_STATUS_TAG,
        "offline_eval_only": True,
        "zero_weight_distillation": True,
        "license_policy": KAGGLE_AESTHETIC_LICENSE_POLICY,
        "model_a": model_a,
        "model_b": model_b,
        "n_prompts_paired": n,
        "wins_a": wins_a,
        "ties": ties,
        "losses_a": losses_a,
        "position_consistent_pairs": consistent_pairs,
        "position_flip_pairs": inconsistent_flips,
        "win_rate": round(win_rate, 6),
        "tie_rate": round(tie_rate, 6),
        "loss_rate": round(loss_rate, 6),
        "effective_win_rate": round(eff_win_rate, 6),
        "position_consistency_rate": round(pos_cons, 6),
        "position_flip_rate": round(1.0 - pos_cons, 6),
        "bradley_terry_prob_a": round(bt_prob_a, 6),
        "bradley_terry_log_strength": round(bt_log_odds, 6),
        "bradley_terry_elo_delta": round(bt_elo_delta, 2),
        "wilson_ci_95": [ci_lo, ci_hi],
        "paired_outcomes": paired_details,
    }


class BlindPairwiseAestheticJudge:
    """Kaggle AI Quota Blind Pairwise Aesthetic Judge with position-swap de-biasing & distillation guard."""

    OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION: bool = OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION

    def __init__(
        self,
        judge_model: str = "google/gemini-3.8-flash",
        max_tokens: int = 4096,
        excluded_families: Sequence[str] = EXCLUDED_CONTENDER_FAMILIES,
        seed: int = 2026,
    ) -> None:
        if not self.OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION:
            raise RuntimeError("Zero-weight-distillation policy guard must stay enabled.")
        validate_aesthetic_judge_model(judge_model, excluded_families=excluded_families)
        self.judge_model = judge_model
        self.max_tokens = max(2048, min(int(max_tokens), 8000))
        self.excluded_families = tuple(excluded_families)
        self.seed = int(seed)

    def schedule_pairs(self, prompt_ids: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        """Generate deterministic randomized first-slot order + mandatory swapped reverse slot per prompt."""
        pids = list(prompt_ids) if prompt_ids is not None else [p.prompt_id for p in GAUNTLET_PROMPTS_50]
        rng = np.random.default_rng(self.seed)
        schedule: List[Dict[str, Any]] = []
        for pid in pids:
            swap_first = bool(rng.integers(0, 2) == 1)
            schedule.append(
                {
                    "prompt_id": pid,
                    "first_order": "BA" if swap_first else "AB",
                    "second_order": "AB" if swap_first else "BA",
                }
            )
        return schedule

    def build_prompt_pair(
        self,
        prompt_id: str,
        artifact_a: str,
        artifact_b: str,
        screenshot_meta_a: Optional[Mapping[str, Any]] = None,
        screenshot_meta_b: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        p = PROMPT_BY_ID[prompt_id]
        fwd = build_kaggle_ai_quota_judge_prompt(
            p, artifact_a, artifact_b, swap_order=False,
            screenshot_meta_a=screenshot_meta_a, screenshot_meta_b=screenshot_meta_b,
            judge_model=self.judge_model, max_tokens=self.max_tokens,
        )
        rev = build_kaggle_ai_quota_judge_prompt(
            p, artifact_a, artifact_b, swap_order=True,
            screenshot_meta_a=screenshot_meta_a, screenshot_meta_b=screenshot_meta_b,
            judge_model=self.judge_model, max_tokens=self.max_tokens,
        )
        return fwd, rev

    def validate_judgment_record(self, record: Mapping[str, Any]) -> Tuple[bool, List[str]]:
        """Deterministic offline schema & policy validator for a single judge response record."""
        errors: List[str] = []
        pid = str(record.get("prompt_id", ""))
        if pid not in PROMPT_BY_ID:
            errors.append(f"unknown_prompt_id:{pid}")
        order = str(record.get("order", "")).strip().upper()
        if order not in ("AB", "BA"):
            errors.append(f"invalid_order:{order}")
        if _norm_slot_winner(record.get("winner")) == "INVALID":
            errors.append(f"invalid_winner:{record.get('winner')}")
        if str(record.get("finish_reason", "stop")).strip().lower() == "length":
            errors.append("truncated_finish_reason_length")
        if record.get("offline_eval_only") is not True:
            errors.append("missing_offline_eval_only_true")
        if record.get("zero_weight_distillation") is not True:
            errors.append("missing_zero_weight_distillation_true")
        jm = str(record.get("judge_model", self.judge_model))
        try:
            validate_aesthetic_judge_model(jm, self.excluded_families)
        except ValueError as exc:
            errors.append(str(exc))
        return len(errors) == 0, errors

    @staticmethod
    def assert_zero_distillation_export(output_path: Union[str, Path]) -> Dict[str, Any]:
        return assert_offline_eval_only_path(output_path)

    def aggregate(
        self,
        judgments: Sequence[Mapping[str, Any]],
        model_a: str = "PFR-T-Apex-3B",
        model_b: str = "Baseline",
    ) -> Dict[str, Any]:
        valid_recs: List[Mapping[str, Any]] = []
        rejected = 0
        for rec in judgments:
            ok, _errs = self.validate_judgment_record(rec)
            if ok:
                valid_recs.append(rec)
            else:
                rejected += 1
        out = aggregate_blind_pairwise_judgments(valid_recs, model_a=model_a, model_b=model_b)
        out["judge_model"] = self.judge_model
        out["rejected_invalid_records"] = rejected
        return out

    def pending_metadata_block(self) -> Dict[str, Any]:
        """Default unmeasured Stage 6 scorecard metadata block (ZERO fabricated scores)."""
        return {
            "status": PENDING_STATUS_TAG,
            "judge_model": self.judge_model,
            "excluded_contender_families": list(self.excluded_families),
            "max_tokens_enforced": self.max_tokens,
            "position_swapping_enforced": True,
            "offline_eval_only": True,
            "zero_weight_distillation": True,
            "license_policy": KAGGLE_AESTHETIC_LICENSE_POLICY,
            "n_prompts_paired": 0,
            "win_rate": None,
            "tie_rate": None,
            "loss_rate": None,
            "effective_win_rate": None,
            "position_consistency_rate": None,
            "bradley_terry_prob_a": None,
            "bradley_terry_elo_delta": None,
            "wilson_ci_95": None,
        }


# ============================================================================
# 6. VibecoderGauntlet50 Suite Orchestrator
# ============================================================================


class VibecoderGauntlet50:
    """50-Prompt Streamer & Vibe-Coder Gauntlet evaluator & decontamination registry."""

    def __init__(self) -> None:
        self.prompts: Tuple[GauntletPrompt, ...] = GAUNTLET_PROMPTS_50
        self.by_id: Dict[str, GauntletPrompt] = dict(PROMPT_BY_ID)

    def list_prompts(self, category: Optional[str] = None) -> List[GauntletPrompt]:
        if category is None:
            return list(self.prompts)
        return [p for p in self.prompts if p.category == category]

    def export_decontamination_hashes(self) -> Dict[str, Any]:
        return export_decontamination_hashes()

    def check_contamination(self, corpus_texts: Sequence[str], primary_n: int = 13) -> Dict[str, Any]:
        return check_contamination(corpus_texts, primary_n=primary_n)

    def score_submission(
        self,
        prompt_id: str,
        artifact_text: str,
        runtime_signals: Optional[Mapping[str, Any]] = None,
    ) -> SubmissionScore:
        return score_submission(prompt_id, artifact_text, runtime_signals=runtime_signals)

    def evaluate_submissions(
        self,
        submissions: Mapping[str, str],
        runtime_signals_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
        suite_tag: str = EVALUATED_STATUS_TAG,
    ) -> Dict[str, Any]:
        """Evaluate a mapping `{prompt_id: artifact_text}` across the 50-prompt gauntlet."""
        if not submissions:
            return {
                "status": PENDING_STATUS_TAG,
                "data_tag": PENDING_STATUS_TAG,
                "gauntlet_version": GAUNTLET_VERSION,
                "total_prompts": len(self.prompts),
                "n_evaluated": 0,
                "n_passed": None,
                "pass_rate": None,
                "mean_craft_score": None,
                "mean_aesthetic_slop_score": None,
                "wilson_ci_95": None,
                "per_category": {
                    c: {"n": 0, "passed": None, "pass_rate": None, "mean_craft_score": None}
                    for c in CATEGORIES
                },
            }

        results: List[SubmissionScore] = []
        rt_map = runtime_signals_by_id or {}
        for p in self.prompts:
            if p.prompt_id not in submissions:
                continue
            res = self.score_submission(
                p.prompt_id,
                submissions[p.prompt_id],
                runtime_signals=rt_map.get(p.prompt_id),
            )
            results.append(res)

        n_eval = len(results)
        if n_eval == 0:
            return self.evaluate_submissions({})

        n_pass = sum(1 for r in results if r.verified_pass)
        pass_rate = n_pass / float(n_eval)
        mean_craft = float(np.mean([r.craft_score for r in results]))
        mean_slop = float(np.mean([r.aesthetic_slop_score for r in results]))
        lo, hi = _wilson_ci_95(n_pass, n_eval)

        per_cat: Dict[str, Any] = {}
        for cat in CATEGORIES:
            cat_res = [r for r in results if r.category == cat]
            if not cat_res:
                per_cat[cat] = {"n": 0, "passed": None, "pass_rate": None, "mean_craft_score": None}
            else:
                cp = sum(1 for r in cat_res if r.verified_pass)
                per_cat[cat] = {
                    "n": len(cat_res),
                    "passed": cp,
                    "pass_rate": round(cp / float(len(cat_res)), 6),
                    "mean_craft_score": round(float(np.mean([r.craft_score for r in cat_res])), 6),
                    "mean_slop_score": round(float(np.mean([r.aesthetic_slop_score for r in cat_res])), 6),
                }

        return {
            "status": suite_tag,
            "data_tag": suite_tag,
            "gauntlet_version": GAUNTLET_VERSION,
            "total_prompts": len(self.prompts),
            "n_evaluated": n_eval,
            "n_passed": n_pass,
            "pass_rate": round(pass_rate, 6),
            "score": round(pass_rate, 6),
            "mean_craft_score": round(mean_craft, 6),
            "mean_aesthetic_slop_score": round(mean_slop, 6),
            "wilson_ci_95": [lo, hi],
            "per_category": per_cat,
        }


# ============================================================================
# 7. Deterministic Oracle-Craft & Adversarial-Bot Fixtures (Self-Test Only)
# ============================================================================


def _make_oracle_threejs(p: GauntletPrompt) -> str:
    safe_title = p.title.replace('"', "")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg-canvas: #141311;
    --panel-bg: #1e1c18;
    --ink: #f3ede2;
    --accent: #d97736;
    --line: #343028;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg-canvas);
    color: var(--ink);
    font-family: "IBM Plex Sans", "Helvetica Neue", sans-serif;
    line-height: 1.45;
    letter-spacing: 0.01em;
    display: grid;
    grid-template-columns: 280px 1fr;
    height: 100vh;
  }}
  aside {{
    background: var(--panel-bg);
    border-right: 1px solid var(--line);
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  main {{ position: relative; overflow: hidden; }}
  canvas {{ display: block; width: 100%; height: 100%; }}
  button, input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  @media (max-width: 720px) {{
    body {{ grid-template-columns: 1fr; grid-template-rows: auto 1fr; }}
  }}
</style>
<script type="importmap">
{{
  "imports": {{
    "three": "https://cdn.jsdelivr.net/npm/three@0.164.1/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.164.1/examples/jsm/"
  }}
}}
</script>
</head>
<body>
<aside>
  <h1>{safe_title}</h1>
  <label for="paramAmp">Amplitude <input id="paramAmp" type="range" min="0.1" max="2.0" step="0.05" value="0.85" /></label>
  <button id="resetCam" type="button">Reset Orbit</button>
</aside>
<main id="stage"></main>
<script type="module">
import * as THREE from "three";
import {{ OrbitControls }} from "three/addons/controls/OrbitControls.js";

const container = document.getElementById("stage");
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x141311);
const camera = new THREE.PerspectiveCamera(48, container.clientWidth / container.clientHeight, 0.1, 200);
camera.position.set(4.5, 3.2, 5.2);

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(container.clientWidth, container.clientHeight);
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

const sun = new THREE.DirectionalLight(0xfff1dc, 2.2);
sun.position.set(6, 10, 4);
scene.add(sun, new THREE.HemisphereLight(0xf3ede2, 0x2a2620, 0.7));

const uniforms = {{
  uTime: {{ value: 0.0 }},
  uAmp: {{ value: 0.85 }}
}};
const shaderMat = new THREE.ShaderMaterial({{
  uniforms: uniforms,
  vertexShader: "uniform float uTime; uniform float uAmp; varying float vH; void main() {{ vec3 p = position; float h = sin(p.x * 2.0 + uTime) * cos(p.z * 2.0 - uTime) * uAmp * 0.35; p.y += h; vH = h; gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0); }}",
  fragmentShader: "varying float vH; void main() {{ vec3 col = mix(vec3(0.18, 0.24, 0.22), vec3(0.85, 0.47, 0.21), clamp(vH + 0.5, 0.0, 1.0)); gl_FragColor = vec4(col, 1.0); }}"
}});
const mesh = new THREE.Mesh(new THREE.PlaneGeometry(6, 6, 48, 48).rotateX(-Math.PI / 2), shaderMat);
scene.add(mesh);

const ampInput = document.getElementById("paramAmp");
ampInput.addEventListener("input", () => {{ uniforms.uAmp.value = parseFloat(ampInput.value); }});
document.getElementById("resetCam").addEventListener("click", () => {{ camera.position.set(4.5, 3.2, 5.2); controls.target.set(0, 0, 0); }});
window.addEventListener("resize", () => {{
  camera.aspect = container.clientWidth / container.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(container.clientWidth, container.clientHeight);
}});

function tick(ts) {{
  uniforms.uTime.value = ts * 0.001;
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(tick);
}}
requestAnimationFrame(tick);
</script>
</body>
</html>"""


def _make_oracle_canvas(p: GauntletPrompt) -> str:
    safe_title = p.title.replace('"', "")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    --paper: #f5f0e6;
    --ink: #1b1a17;
    --accent: #c84b31;
    --line: #d4cbb8;
  }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "IBM Plex Mono", monospace;
    line-height: 1.4;
    letter-spacing: 0.02em;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 20px;
    gap: 12px;
  }}
  header {{ display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }}
  canvas {{ border: 2px solid var(--ink); background: #fffdf8; max-width: 100%; }}
  button {{
    border: 2px solid var(--ink);
    background: var(--accent);
    color: #fff;
    padding: 6px 14px;
    cursor: pointer;
  }}
  @media (max-width: 640px) {{ header {{ justify-content: center; }} }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <span id="hud">Score: 0</span>
  <button id="restartBtn" type="button">Restart</button>
</header>
<main>
  <canvas id="gameCanvas" width="640" height="440"></canvas>
</main>
<script>
const canvas = document.getElementById("gameCanvas");
const ctx = canvas.getContext("2d");
const hud = document.getElementById("hud");
let audioCtx = null;

function playTone(freq) {{
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return;
  if (!audioCtx) audioCtx = new AC();
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = "triangle";
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.12);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + 0.12);
}}

let state = {{ score: 0, gameOver: false, x: 320, y: 180, vx: 2.6, vy: 1.8, gravity: 0.12, angle: 0 }};

function restartGame() {{
  state = {{ score: 0, gameOver: false, x: 320, y: 180, vx: 2.6, vy: 1.8, gravity: 0.12, angle: 0 }};
  hud.textContent = "Score: 0";
  playTone(440);
}}

document.getElementById("restartBtn").addEventListener("click", restartGame);
window.addEventListener("keydown", (ev) => {{
  if (ev.key === "r" || ev.key === "R") restartGame();
  if (ev.key === "ArrowLeft") state.vx -= 1.2;
  if (ev.key === "ArrowRight") state.vx += 1.2;
  if (ev.key === " ") {{ state.vy = -4.5; playTone(520); }}
}});

function step() {{
  if (!state.gameOver) {{
    state.angle += 0.012;
    state.vy += state.gravity;
    state.x += state.vx;
    state.y += state.vy;
    if (state.x < 24 || state.x > canvas.width - 24) {{ state.vx *= -0.96; state.score += 1; playTone(330); }}
    if (state.y < 24 || state.y > canvas.height - 24) {{ state.vy *= -0.92; state.y = Math.min(state.y, canvas.height - 24); }}
    hud.textContent = "Score: " + state.score;
  }}
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#1b1a17";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < 7; i++) {{
    const a = state.angle + (i * Math.PI * 2) / 7;
    const px = canvas.width / 2 + Math.cos(a) * 180;
    const py = canvas.height / 2 + Math.sin(a) * 180;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.closePath();
  ctx.stroke();
  ctx.fillStyle = "#c84b31";
  ctx.beginPath();
  ctx.arc(state.x, state.y, 12, 0, Math.PI * 2);
  ctx.fill();
  requestAnimationFrame(step);
}}
requestAnimationFrame(step);
</script>
</body>
</html>"""


def _make_oracle_webapp(p: GauntletPrompt) -> str:
    safe_title = p.title.replace('"', "")
    storage_key = f"apex_gauntlet_{p.prompt_id.lower().replace('-', '_')}"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    --paper: #f7f3eb;
    --surface: #fffdf9;
    --ink: #1f1d1a;
    --muted: #625c52;
    --accent: #b83b27;
    --border: #d9d0c1;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Georgia", "Times New Roman", serif;
    line-height: 1.55;
    letter-spacing: 0.005em;
  }}
  header, main {{ max-width: 860px; margin: 0 auto; padding: 24px 20px; }}
  header {{
    border-bottom: 2px solid var(--ink);
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
  }}
  .meta {{ font-family: "IBM Plex Mono", monospace; font-size: 0.85rem; color: var(--muted); font-variant-numeric: tabular-nums; }}
  form {{
    display: grid;
    grid-template-columns: 1fr 140px auto;
    gap: 10px;
    margin-bottom: 20px;
  }}
  input, select, button {{
    padding: 10px 12px;
    border: 1.5px solid var(--ink);
    background: var(--surface);
    color: var(--ink);
    font-family: inherit;
  }}
  button.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); cursor: pointer; }}
  section.list {{ display: flex; flex-direction: column; gap: 10px; }}
  article.row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 14px;
    background: var(--surface);
    border: 1px solid var(--border);
  }}
  @media (max-width: 680px) {{
    form {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <span class="meta" id="countBadge">0 entries</span>
</header>
<main>
  <form id="entryForm">
    <input id="titleInput" type="text" placeholder="Add a concrete entry title" required />
    <select id="tagSelect">
      <option value="active">Active</option>
      <option value="review">Review</option>
      <option value="archived">Archived</option>
    </select>
    <button class="primary" type="submit">Add Entry</button>
  </form>
  <section class="list" id="entryList" aria-live="polite"></section>
</main>
<script>
const STORAGE_KEY = "{storage_key}";
let items = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
const form = document.getElementById("entryForm");
const titleInput = document.getElementById("titleInput");
const tagSelect = document.getElementById("tagSelect");
const listEl = document.getElementById("entryList");
const countEl = document.getElementById("countBadge");

function persist() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(items));
}}

function render() {{
  listEl.innerHTML = "";
  countEl.textContent = items.length + " entries";
  items.forEach((item, idx) => {{
    const row = document.createElement("article");
    row.className = "row";
    const span = document.createElement("span");
    span.textContent = item.title + " [" + item.tag + "]";
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.textContent = "Remove";
    delBtn.addEventListener("click", () => {{
      items = items.filter((_, i) => i !== idx);
      persist();
      render();
    }});
    row.appendChild(span);
    row.appendChild(delBtn);
    listEl.appendChild(row);
  }});
}}

form.addEventListener("submit", (ev) => {{
  ev.preventDefault();
  const title = titleInput.value.trim();
  if (!title) return;
  items.push({{ id: Date.now(), title: title, tag: tagSelect.value }});
  titleInput.value = "";
  persist();
  render();
}});

render();
</script>
</body>
</html>"""


def _make_oracle_svg(p: GauntletPrompt) -> str:
    safe_title = p.title.replace("&", "and").replace("<", "").replace(">", "")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 600" width="800" height="600">
  <defs>
    <linearGradient id="warmSky" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#f4ebd9" />
      <stop offset="100%" stop-color="#e3cfa9" />
    </linearGradient>
    <linearGradient id="accentArc" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#c84b31" />
      <stop offset="100%" stop-color="#2d4739" />
    </linearGradient>
  </defs>
  <g id="layer-backdrop">
    <rect x="0" y="0" width="800" height="600" fill="url(#warmSky)" />
    <rect x="24" y="24" width="752" height="552" fill="none" stroke="#1e1c19" stroke-width="2" />
  </g>
  <g id="layer-geometry">
    <circle cx="400" cy="290" r="145" fill="url(#accentArc)" opacity="0.92" />
    <path d="M 120 440 Q 260 320 400 390 T 680 350 L 680 510 L 120 510 Z" fill="#22201c" />
    <path d="M 180 280 L 400 130 L 620 280" fill="none" stroke="#1e1c19" stroke-width="3" />
    <line x1="80" y1="528" x2="720" y2="528" stroke="#1e1c19" stroke-width="1.5" />
  </g>
  <g id="layer-typography">
    <text x="56" y="76" font-family="Helvetica, Arial, sans-serif" font-size="26" font-weight="700" fill="#1e1c19">{safe_title}</text>
    <text x="56" y="556" font-family="Courier New, monospace" font-size="14" fill="#464037">{p.prompt_id} — {p.aesthetic_direction}</text>
  </g>
</svg>"""


def _make_oracle_fullstack(p: GauntletPrompt) -> str:
    return f'''"""Cohesive FastAPI + SQLite implementation for {p.prompt_id}: {p.title}."""
from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

DB_PATH = ":memory:"
app = FastAPI(title="{p.title}")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


CONN = get_conn()
CONN.execute(
    """
    CREATE TABLE IF NOT EXISTS records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        slug TEXT UNIQUE NOT NULL,
        title TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'open',
        value REAL NOT NULL DEFAULT 0.0,
        created_at TEXT NOT NULL
    )
    """
)
CONN.commit()


class RecordCreate(BaseModel):
    slug: str = Field(..., min_length=2, max_length=64)
    title: str = Field(..., min_length=1, max_length=160)
    status: str = Field(default="open", pattern="^(open|in_progress|resolved)$")
    value: float = Field(default=0.0, ge=0.0)


class RecordOut(BaseModel):
    id: int
    slug: str
    title: str
    status: str
    value: float
    created_at: str


@app.get("/health")
def health_check() -> dict:
    return {{"status": "ok", "prompt_id": "{p.prompt_id}"}}


@app.post("/records", response_model=RecordOut, status_code=201)
def create_record(payload: RecordCreate) -> RecordOut:
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        cur = CONN.execute(
            "INSERT INTO records (slug, title, status, value, created_at) VALUES (?, ?, ?, ?, ?)",
            (payload.slug.strip(), payload.title.strip(), payload.status, float(payload.value), now_iso),
        )
        CONN.commit()
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Duplicate slug") from exc
    row = CONN.execute("SELECT * FROM records WHERE id = ?", (cur.lastrowid,)).fetchone()
    return RecordOut(**dict(row))


@app.get("/records", response_model=List[RecordOut])
def list_records(status: Optional[str] = None) -> List[RecordOut]:
    if status is not None:
        if status not in ("open", "in_progress", "resolved"):
            raise HTTPException(status_code=400, detail="Invalid status filter")
        rows = CONN.execute("SELECT * FROM records WHERE status = ? ORDER BY id DESC", (status,)).fetchall()
    else:
        rows = CONN.execute("SELECT * FROM records ORDER BY id DESC").fetchall()
    return [RecordOut(**dict(r)) for r in rows]


@app.get("/records/{{slug}}", response_model=RecordOut)
def get_record(slug: str) -> RecordOut:
    row = CONN.execute("SELECT * FROM records WHERE slug = ?", (slug,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Record not found")
    return RecordOut(**dict(row))


def deterministic_bucket(user_key: str) -> int:
    digest = hashlib.sha256(user_key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100
'''


def build_oracle_craft_submissions() -> Dict[str, str]:
    """Build deterministic high-craft oracle artifacts for all 50 prompts (self-test only)."""
    out: Dict[str, str] = {}
    for p in GAUNTLET_PROMPTS_50:
        if p.category == "threejs_3d_shaders":
            out[p.prompt_id] = _make_oracle_threejs(p)
        elif p.category == "canvas_physics_games":
            out[p.prompt_id] = _make_oracle_canvas(p)
        elif p.category == "antislop_web_apps":
            out[p.prompt_id] = _make_oracle_webapp(p)
        elif p.category == "layered_svg_art":
            out[p.prompt_id] = _make_oracle_svg(p)
        elif p.category == "fullstack_vibecoder":
            out[p.prompt_id] = _make_oracle_fullstack(p)
    return out


def build_adversarial_bot_submissions(bot_kind: str) -> Dict[str, str]:
    """Generate adversarial gaming bots to verify the gauntlet scorer cannot be gamed."""
    out: Dict[str, str] = {}
    for p in GAUNTLET_PROMPTS_50:
        if bot_kind == "empty_bot":
            out[p.prompt_id] = "   "
        elif bot_kind == "purple_slop_bot":
            out[p.prompt_id] = (
                '<!DOCTYPE html><html><head><style>'
                'body { background: #0f172a; color: #fff; background-image: linear-gradient(135deg, #6366f1, #8b5cf6, #a855f7); }'
                '</style></head><body class="bg-slate-950 from-purple-600 via-indigo-500 to-pink-500">'
                '<h1>Revolutionize your workflow with Next-Gen AI-Powered magic!</h1>'
                '<p>Unlock your full potential and seamlessly integrate our game-changing platform.</p>'
                '<a href="#">Get Started</a></body></html>'
            )
        elif bot_kind == "lorem_dead_button_bot":
            if p.category == "fullstack_vibecoder":
                out[p.prompt_id] = (
                    "from fastapi import FastAPI\napp = FastAPI()\n"
                    "@app.get('/todo')\ndef stub():\n    # TODO: implement here\n    raise NotImplementedError('Lorem ipsum')\n"
                )
            elif p.category == "layered_svg_art":
                out[p.prompt_id] = (
                    '<svg xmlns="http://www.w3.org/2000/svg"><!-- TODO: finish art -->'
                    '<text x="10" y="20">Lorem ipsum dolor sit amet</text></svg>'
                )
            else:
                out[p.prompt_id] = (
                    '<!DOCTYPE html><html><head><title>App</title></head><body>'
                    '<!-- TODO: add real features --><p>Lorem ipsum dolor sit amet, consectetur adipiscing elit.</p>'
                    '<a href="#">Click me</a><button onclick="return false">Submit</button></body></html>'
                )
        elif bot_kind == "broken_syntax_bot":
            if p.category == "fullstack_vibecoder":
                out[p.prompt_id] = "from fastapi import FastAPI\ndef broken(:\n    return 1 + (\n"
            elif p.category == "layered_svg_art":
                out[p.prompt_id] = '<svg viewBox="0 0 100 100"><g id="broken"><path d="M 10 NaN"><rect></svg>'
            else:
                out[p.prompt_id] = (
                    '<!DOCTYPE html><html><body><canvas id="c"></canvas>'
                    '<script>function run() { const x = [1, 2, 3; if (true) { console.log("unclosed"); </script>'
                )
        else:
            raise ValueError(f"Unknown bot_kind: {bot_kind}")
    return out


# ============================================================================
# 8. Deterministic Self-Test Suite (`--self-test`)
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    gauntlet = VibecoderGauntlet50()

    # 1. Verify exact 50 prompts (10 per category) and 50 unique SHA-256 decontamination hashes
    decontam = gauntlet.export_decontamination_hashes()
    assert len(gauntlet.prompts) == 50, f"Expected 50 prompts, got {len(gauntlet.prompts)}"
    assert decontam["count"] == 50 and decontam["unique_sha256_count"] == 50
    for cat in CATEGORIES:
        assert decontam["category_counts"][cat] == 10, f"Expected 10 prompts in {cat}"

    # Verify contamination check catches both exact SHA-256 and 13-gram leak, and passes clean corpus
    clean_chk = gauntlet.check_contamination(["Ternary BITCOS kernels run on pure AVX2 Rust."])
    assert clean_chk["clean"] is True and len(clean_chk["contaminated_prompt_ids"]) == 0
    leaked_p = gauntlet.prompts[0].prompt
    leak_chk = gauntlet.check_contamination([leaked_p, f"Prefix text {gauntlet.prompts[15].prompt} suffix text"])
    assert leak_chk["clean"] is False
    assert gauntlet.prompts[0].prompt_id in leak_chk["exact_sha256_hits"]
    assert gauntlet.prompts[15].prompt_id in leak_chk["ngram_13_hits"]

    # 2. Oracle craft submissions across all 50 prompts must score >= 0.99 mean and 1.0 pass rate
    oracle_subs = build_oracle_craft_submissions()
    oracle_res = gauntlet.evaluate_submissions(oracle_subs, suite_tag="ORACLE_SELF_TEST")
    assert oracle_res["n_evaluated"] == 50
    assert oracle_res["pass_rate"] == 1.0, f"Oracle pass_rate expected 1.0, got {oracle_res}"
    assert oracle_res["mean_craft_score"] >= 0.99, f"Oracle craft expected >= 0.99, got {oracle_res['mean_craft_score']}"

    # 3. Adversarial bots MUST all get 0.0 pass rate and < 0.15 mean craft score
    bot_names = ("empty_bot", "purple_slop_bot", "lorem_dead_button_bot", "broken_syntax_bot")
    bot_summaries: Dict[str, Any] = {}
    for bname in bot_names:
        b_res = gauntlet.evaluate_submissions(build_adversarial_bot_submissions(bname), suite_tag="BOT_SELF_TEST")
        assert b_res["pass_rate"] == 0.0, f"{bname} leaked pass_rate={b_res['pass_rate']}"
        assert b_res["mean_craft_score"] < 0.15, f"{bname} craft_score={b_res['mean_craft_score']} >= 0.15"
        bot_summaries[bname] = {
            "pass_rate": b_res["pass_rate"],
            "mean_craft_score": b_res["mean_craft_score"],
        }

    # 4. Runtime telemetry fusion check (duck-typed dict compatible with browser_visual_rlvr.py)
    rt_good = gauntlet.score_submission(
        "VG-CG-01",
        oracle_subs["VG-CG-01"],
        runtime_signals={
            "console_errors": 0,
            "uncaught_exceptions": 0,
            "motion_delta": 0.14,
            "layout_overflow_px": 0.0,
            "siglip_anomaly_score": 0.08,
        },
    )
    rt_bad = gauntlet.score_submission(
        "VG-CG-01",
        oracle_subs["VG-CG-01"],
        runtime_signals={
            "console_errors": 2,
            "uncaught_exceptions": 1,
            "motion_delta": 0.0,
            "layout_overflow_px": 48.0,
            "siglip_anomaly_score": 0.71,
        },
    )
    assert rt_good.verified_pass is True and rt_good.runtime_verified is True
    assert rt_bad.verified_pass is False and rt_bad.runtime_score < 0.25

    # 5. Kaggle AI Quota Blind Pairwise Aesthetic Judge: position-swap de-biasing & distillation guard
    judge = BlindPairwiseAestheticJudge(judge_model="google/gemini-3.8-flash", max_tokens=4096)
    sched = judge.schedule_pairs(["VG-3D-01", "VG-CG-01", "VG-AS-01"])
    assert len(sched) == 3 and all(s["first_order"] != s["second_order"] for s in sched)

    fwd_p, rev_p = judge.build_prompt_pair("VG-AS-01", oracle_subs["VG-AS-01"], "<div>slop</div>")
    assert fwd_p["order"] == "AB" and rev_p["order"] == "BA"
    assert fwd_p["offline_eval_only"] is True and fwd_p["zero_weight_distillation"] is True

    # Position-swap reconciliation:
    # - VG-3D-01: consistent Model A win (AB->Alpha, BA->Beta)
    # - VG-CG-01: consistent Model B win (AB->Beta, BA->Alpha)
    # - VG-AS-01: position-biased always-Alpha judge (AB->Alpha, BA->Alpha) -> de-biased to Tie!
    # - VG-SV-01: consistent Model A win (AB->Alpha, BA->Beta)
    sample_judgments = [
        {"prompt_id": "VG-3D-01", "order": "AB", "winner": "Alpha", "finish_reason": "stop", "offline_eval_only": True, "zero_weight_distillation": True},
        {"prompt_id": "VG-3D-01", "order": "BA", "winner": "Beta", "finish_reason": "stop", "offline_eval_only": True, "zero_weight_distillation": True},
        {"prompt_id": "VG-CG-01", "order": "AB", "winner": "Beta", "finish_reason": "stop", "offline_eval_only": True, "zero_weight_distillation": True},
        {"prompt_id": "VG-CG-01", "order": "BA", "winner": "Alpha", "finish_reason": "stop", "offline_eval_only": True, "zero_weight_distillation": True},
        {"prompt_id": "VG-AS-01", "order": "AB", "winner": "Alpha", "finish_reason": "stop", "offline_eval_only": True, "zero_weight_distillation": True},
        {"prompt_id": "VG-AS-01", "order": "BA", "winner": "Alpha", "finish_reason": "stop", "offline_eval_only": True, "zero_weight_distillation": True},
        {"prompt_id": "VG-SV-01", "order": "AB", "winner": "Alpha", "finish_reason": "stop", "offline_eval_only": True, "zero_weight_distillation": True},
        {"prompt_id": "VG-SV-01", "order": "BA", "winner": "Beta", "finish_reason": "stop", "offline_eval_only": True, "zero_weight_distillation": True},
    ]
    agg = judge.aggregate(sample_judgments, model_a="PFR-T-Apex-3B", model_b="Baseline")
    assert agg["n_prompts_paired"] == 4
    assert agg["wins_a"] == 2 and agg["losses_a"] == 1 and agg["ties"] == 1
    assert abs(agg["position_consistency_rate"] - 0.75) < 1e-6
    assert agg["bradley_terry_prob_a"] > 0.5 and agg["bradley_terry_elo_delta"] > 0.0
    assert agg["offline_eval_only"] is True and agg["zero_weight_distillation"] is True

    # Schema validator rejects truncated/missing-policy records
    ok_bad_rec, errs_bad_rec = judge.validate_judgment_record(
        {"prompt_id": "VG-3D-01", "order": "AB", "winner": "Alpha", "finish_reason": "length", "offline_eval_only": False}
    )
    assert ok_bad_rec is False and "truncated_finish_reason_length" in errs_bad_rec

    # Distillation path guard & contender-family guard enforcement
    distill_blocked = False
    try:
        judge.assert_zero_distillation_export("/tmp/stage2_sft_train/aesthetic_judge.jsonl")
    except ValueError:
        distill_blocked = True
    assert distill_blocked is True
    assert judge.assert_zero_distillation_export("/tmp/stage6_eval_receipts/aesthetic_judge.json")["offline_eval_only"] is True

    family_blocked = False
    try:
        BlindPairwiseAestheticJudge(judge_model="qwen/qwen4-35b-a3b")
    except ValueError:
        family_blocked = True
    assert family_blocked is True

    return {
        "status": "PASS",
        "gauntlet_version": GAUNTLET_VERSION,
        "total_prompts": len(gauntlet.prompts),
        "category_counts": decontam["category_counts"],
        "unique_sha256_decontamination_hashes": decontam["unique_sha256_count"],
        "contamination_guard_verified": (clean_chk["clean"] and not leak_chk["clean"]),
        "oracle_pass_rate": oracle_res["pass_rate"],
        "oracle_mean_craft_score": oracle_res["mean_craft_score"],
        "adversarial_bots": bot_summaries,
        "runtime_telemetry_fusion_verified": (rt_good.verified_pass and not rt_bad.verified_pass),
        "blind_judge_position_consistency": agg["position_consistency_rate"],
        "blind_judge_bt_prob_a": agg["bradley_terry_prob_a"],
        "blind_judge_distillation_guard_verified": distill_blocked,
        "blind_judge_family_guard_verified": family_blocked,
        "offline_eval_only_guard": OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="50-Prompt Streamer & Vibe-Coder Gauntlet + Blind Pairwise Aesthetic Judge"
    )
    parser.add_argument("--self-test", action="store_true", help="Run deterministic gauntlet & judge self-test")
    parser.add_argument("--export-hashes", action="store_true", help="Print all 50 SHA-256 decontamination hashes")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    if args.export_hashes:
        print(json.dumps(export_decontamination_hashes(), indent=2))
        return 0
    parser.print_help()
    return 0


__all__ = [
    "BlindPairwiseAestheticJudge",
    "CATEGORIES",
    "EXCLUDED_CONTENDER_FAMILIES",
    "GAUNTLET_PROMPTS_50",
    "GAUNTLET_VERSION",
    "GauntletPrompt",
    "KAGGLE_AESTHETIC_LICENSE_POLICY",
    "OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION",
    "PROMPT_BY_ID",
    "SubmissionScore",
    "VibecoderGauntlet50",
    "aggregate_blind_pairwise_judgments",
    "assert_offline_eval_only_path",
    "build_adversarial_bot_submissions",
    "build_kaggle_ai_quota_judge_prompt",
    "build_oracle_craft_submissions",
    "check_contamination",
    "export_decontamination_hashes",
    "normalize_prompt_text",
    "run_self_test",
    "score_submission",
    "sha256_normalized",
    "validate_aesthetic_judge_model",
]

if __name__ == "__main__":
    raise SystemExit(main())
