"""
sim_window.py — Real-Time Spatial SEIR Visualization

WHY REAL-TIME VISUALIZATION MATTERS:
Real-time rendering allows researchers and students to *observe* emergent
epidemic phenomena as they unfold — super-spreader events, cluster
breakouts, herd-immunity thresholds — rather than interpreting them
post-hoc from static charts. Seeing agents physically interact and
change color provides an intuitive understanding of how spatial structure
and stochastic contact drive epidemic curves.
"""
import pygame
import math
import os
import time
import json
from typing import Optional
import csv
import threading
import tkinter as tk
from tkinter import filedialog
from seir_engine import SpatialSEIR
from graph_renderer import RealTimeVisualizer  # Integrated Matplotlib graphs
from stickman_sprites import StickmanAnimator, SPRITE_W, SPRITE_H
from report_generator import SimulationReportGenerator  # Structured report engine

# ── Color palette (modern dark theme) ────────────────────────────────
BG_COLOR       = (18, 18, 30)       # Deep dark indigo background
PANEL_BG       = (24, 28, 50, 220)  # Translucent panel
PANEL_BORDER   = (50, 55, 90)       # Subtle border
TEXT_PRIMARY    = (230, 230, 240)    # Bright text
TEXT_SECONDARY  = (140, 146, 176)   # Dimmed text
TEXT_ACCENT     = (78, 205, 196)    # Teal accent (day counter, labels)

# Agent state colours — carefully chosen for dark-bg contrast & colour-blind safety
STATE_COLORS = {
    'S': (78, 205, 196),   # Teal (susceptible)
    'E': (255, 209, 102),  # Distinct Amber/Yellow for Exposed (was Orange-Red)
    'I': (255, 60, 60),    # Vivid Red (Infected)
    'R': (60, 200, 100),   # Green (Recovered)
}


class PygameVisualizer:
    # Base (reference) dimensions — all scaling is relative to these.
    # At 1× scale the window is 1500×880  (sim 1100 + dash 400).
    BASE_WIDTH    = 1500
    BASE_HEIGHT   = 880
    BASE_SIM_W    = 1100
    BASE_DASH_W   = 400
    BASE_LEGEND_H = 44        # legend bar height (below sim area)
    BASE_CTRL_H   = 44        # control bar height (above sim area)

    def __init__(self, config):
        pygame.init()

        # Start at base dimensions
        self.width  = self.BASE_WIDTH
        self.height = self.BASE_HEIGHT
        self.ui_scale = 1.0

        self.screen = pygame.display.set_mode(
            (self.width, self.height), pygame.RESIZABLE)
        pygame.display.set_caption(
            f"SEIR Spatial — {config['scenario']} — {config['disease_type']}")
        self.clock = pygame.time.Clock()

        # Engine uses FIXED base resolution so the physics coordinate
        # system stays constant regardless of window resizing.
        config['sim_width']  = self.BASE_SIM_W
        config['sim_height'] = self.BASE_HEIGHT
        self.engine = SpatialSEIR(config)

        self.config   = config
        self.running  = True
        self.paused   = False
        self.show_end_screen  = False
        self.metrics_printed  = False
        self.frame_count      = 0
        self.simulation_speed = 1
        self.buttons  = {}
        self._last_graph_day  = -1

        # Dashboard Graph State
        self.current_graph_surface = None
        self._graph_lock = threading.Lock()
        self._graph_thread = None

        # Agent selection / tooltip state
        self.selected_agent = None          # selected agent object or None
        self.selected_agent_idx = -1        # index in engine.agents

        # Hover tooltip state (follows mouse, no click needed)
        self._hovered_agent = None
        self._hovered_agent_idx = -1

        # Help overlay toggle (H key)
        self.show_help = False

        # Screenshot flash (brief white overlay)
        self._screenshot_flash = 0

        # Dashboard scroll state
        self._dash_scroll_y = 0
        self._dash_content_height = 0

        # Load control-bar button icons from assets
        self._ctrl_icons = {}
        _icon_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "assets", "control_button_icons")
        for _key, _fname in [('speedup', 'speedup.png'),
                              ('pause', 'pause-button.png'),
                              ('play', 'play-buttton.png'),
                              ('screenshot', 'screenshot.png')]:
            _path = os.path.join(_icon_dir, _fname)
            try:
                self._ctrl_icons[_key] = pygame.image.load(_path).convert_alpha()
            except Exception as _e:
                print(f"Warning: Could not load icon {_fname}: {_e}")
                self._ctrl_icons[_key] = None
        self._ctrl_icons_scaled = {}

        # ── Stickman sprite animator ──────────────────────────────────
        self.animator = StickmanAnimator()

        # Base agent scale (population-dependent, BEFORE ui_scale)
        pop = config['population_size']
        if pop < 80:
            self._base_agent_scale = 2.0
        elif pop < 200:
            self._base_agent_scale = 1.5
        elif pop < 500:
            self._base_agent_scale = 1.0
        elif pop < 1000:
            self._base_agent_scale = 0.75
        else:
            self._base_agent_scale = 0.5

        # Sprite cache & contagion ring surfaces
        self._scale_cache: dict[int, pygame.Surface] = {}
        self._ring_surfs = [pygame.Surface((80, 80), pygame.SRCALPHA) for _ in range(4)]

        # Compute initial layout (fonts, dimensions, graph renderer)
        self._recalculate_layout(first_init=True)

    # ─────────────────────────────────────────────────────────────────
    #  LAYOUT / SCALING HELPERS
    # ─────────────────────────────────────────────────────────────────
    def _recalculate_layout(self, first_init=False):
        """Recompute all layout dimensions after a resize."""
        self.ui_scale = min(self.width / self.BASE_WIDTH,
                            self.height / self.BASE_HEIGHT)

        # Dashboard & sim area widths (proportional to window width)
        self.dash_width = max(280,
                              int(self.BASE_DASH_W * (self.width / self.BASE_WIDTH)))
        self.sim_width = self.width - self.dash_width

        # Control bar sits above the simulation area
        self.ctrl_bar_height = max(30, int(self.BASE_CTRL_H * self.ui_scale))
        # Legend bar sits below the simulation area
        self.legend_height   = max(30, int(self.BASE_LEGEND_H * self.ui_scale))
        self.sim_area_height = self.height - self.legend_height - self.ctrl_bar_height
        self.sim_y_offset    = self.ctrl_bar_height

        # Mapping: engine coords (fixed) → screen coords (variable)
        self._render_sx = self.sim_width       / self.engine.width
        self._render_sy = self.sim_area_height / self.engine.height

        # Agent sprite scale = population base × window scale
        self.agent_scale = self._base_agent_scale * self.ui_scale
        self.scaled_w = max(6, int(SPRITE_W * self.agent_scale))
        self.scaled_h = max(10, int(SPRITE_H * self.agent_scale))
        self._scale_cache.clear()

        # Fonts
        self._rebuild_fonts()

        # Scale control-bar button icons to current UI scale
        _icon_sz = max(16, int(20 * self.ui_scale))
        self._ctrl_icons_scaled = {}
        for _k, _surf in self._ctrl_icons.items():
            if _surf is not None:
                self._ctrl_icons_scaled[_k] = pygame.transform.smoothscale(
                    _surf, (_icon_sz, _icon_sz))

        # Reset dashboard scroll on resize
        self._dash_scroll_y = 0

        # Graph renderer
        if first_init:
            try:
                dur = self.config.get('simulation_duration', 100)
                graph_h = max(440, int(700 * self.ui_scale))
                self.graph_viz = RealTimeVisualizer(
                    dur, self.config['scenario'],
                    width_px=self.dash_width - 20,
                    height_px=graph_h)
                self.update_graphs = True
            except Exception as e:
                print(f"Graph integration failed: {e}")
                self.update_graphs = False
        else:
            self._rebuild_graphs()

    def _rebuild_fonts(self):
        """Create fonts scaled to current ui_scale."""
        s = self.ui_scale
        self.font_sm    = pygame.font.SysFont("Segoe UI",          max(9,  int(12 * s)))
        self.font_md    = pygame.font.SysFont("Segoe UI",          max(11, int(15 * s)))
        self.font_lg    = pygame.font.SysFont("Segoe UI Semibold", max(13, int(18 * s)))
        self.font_xl    = pygame.font.SysFont("Segoe UI Semibold", max(15, int(24 * s)))
        self.font_title = pygame.font.SysFont("Segoe UI Semibold", max(18, int(30 * s)))

    def _rebuild_graphs(self):
        """Recreate the graph renderer at current dashboard dimensions."""
        if not self.update_graphs:
            return
        try:
            graph_h = max(440, int(700 * self.ui_scale))
            self.graph_viz.resize(self.dash_width - 20, graph_h)
            # Re-render current data
            surf = self.graph_viz.render_to_surface()
            with self._graph_lock:
                self.current_graph_surface = surf
        except Exception as e:
            print(f"Graph resize error: {e}")

    def _render_graphs_async(self, day, s, e, i, r, risk, rt, new_infections):
        try:
            self.graph_viz.update(
                day, s, e, i, r, risk, rt=rt, new_infections=new_infections)
            surf = self.graph_viz.render_to_surface()
            with self._graph_lock:
                self.current_graph_surface = surf
        except Exception as e:
            print(f"Graph update error: {e}")

    # ══════════════════════════════════════════════════════════════════
    #  MAIN LOOP
    # ══════════════════════════════════════════════════════════════════
    def run(self):
        """Main game loop: event handling → simulation step → render.

        The loop runs at 60 FPS. Each frame advances the simulation by
        1/60 of a day. Real-time visualization updates every frame so
        the user sees continuous agent movement and state changes.
        """
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False

                # Handle window resize / maximize / restore
                if event.type == pygame.VIDEORESIZE:
                    new_w = max(800, event.w)
                    new_h = max(600, event.h)
                    self.width  = new_w
                    self.height = new_h
                    self.screen = pygame.display.set_mode(
                        (self.width, self.height), pygame.RESIZABLE)
                    self._recalculate_layout()

                # Check Interface Clicks
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    pos = event.pos

                    if self.show_end_screen:
                        if "save_btn" in self.buttons and self.buttons["save_btn"].collidepoint(pos):
                            self._save_results()
                        elif "exit_btn" in self.buttons and self.buttons["exit_btn"].collidepoint(pos):
                            self.running = False
                        else:
                            # Tab sidebar click
                            for ti, tr in enumerate(self._report_tab_rects):
                                if tr.collidepoint(pos):
                                    if ti != self._active_report_tab:
                                        self._active_report_tab = ti
                                        self._report_scroll_y = 0
                                    break
                    else:
                        if "speed_btn" in self.buttons and self.buttons["speed_btn"].collidepoint(pos):
                            if self.simulation_speed == 1:
                                self.simulation_speed = 3
                            elif self.simulation_speed == 3:
                                self.simulation_speed = 10
                            else:
                                self.simulation_speed = 1
                        elif "pause_btn" in self.buttons and self.buttons["pause_btn"].collidepoint(pos):
                            self.paused = not self.paused
                        elif "screenshot_btn" in self.buttons and self.buttons["screenshot_btn"].collidepoint(pos):
                            self._take_screenshot()
                        else:
                            # Check if user clicked on an agent in the sim area
                            self._try_select_agent(pos)

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE and not self.show_end_screen:
                        self.paused = not self.paused
                    elif event.key == pygame.K_h:
                        self.show_help = not self.show_help
                    elif event.key == pygame.K_p and not self.show_end_screen:
                        self._take_screenshot()
                    elif event.key == pygame.K_ESCAPE:
                        if self.show_help:
                            self.show_help = False
                        elif self.selected_agent is not None:
                            self.selected_agent = None
                            self.selected_agent_idx = -1
                    elif event.key == pygame.K_1 and not self.show_end_screen:
                        self.simulation_speed = 1
                    elif event.key == pygame.K_2 and not self.show_end_screen:
                        self.simulation_speed = 3
                    elif event.key == pygame.K_3 and not self.show_end_screen:
                        self.simulation_speed = 10

                # Mouse wheel: scroll report card (end screen) or dashboard (sim)
                if event.type == pygame.MOUSEWHEEL:
                    if self.show_end_screen:
                        # Scroll the report card (clamped inside _draw_final_metrics)
                        self._report_scroll_y -= event.y * 28
                    else:
                        mx, _ = pygame.mouse.get_pos()
                        if mx >= self.sim_width:
                            self._dash_scroll_y -= event.y * 30
                            max_scr = max(0, self._dash_content_height - self.height + 20)
                            self._dash_scroll_y = max(0, min(self._dash_scroll_y, max_scr))

            if self.show_end_screen:
                self._draw_final_metrics()
                pygame.display.flip()
                self.clock.tick(10)
                continue

            # Advance simulation — scale step size instead of skipping frames
            # This ensures smooth visual movement even at high speed multipliers.
            if not self.paused:
                # Pass speed_scale to engine: movement distance is scaled down
                # proportionally, so agents move smoothly instead of teleporting.
                self.engine.update(speed_scale=self.simulation_speed)
                self.frame_count += 1

            # Termination check
            if self.engine.epidemic_over:
                self._draw_final_metrics()
                self.show_end_screen = True
                pygame.display.flip()
                continue

            # ── Render frame ──────────────────────────────────────────
            self.screen.fill(BG_COLOR)

            # Dashboard Background (Right Side)
            dash_rect = pygame.Rect(self.sim_width, 0, self.dash_width, self.height)
            pygame.draw.rect(self.screen, (20, 24, 35), dash_rect)
            pygame.draw.line(self.screen, (60, 65, 90),
                             (self.sim_width, 0), (self.sim_width, self.height))

            # ── Scenario Structures ───────────────────────────────────
            scen = self.config['scenario'].lower()
            sx, sy = self._render_sx, self._render_sy

            if "gathering" in scen:
                cx = self.sim_width // 2
                cy = self.sim_y_offset + self.sim_area_height // 2
                r1 = int(150 * min(sx, sy))
                r2 = int(80 * min(sx, sy))
                pygame.draw.circle(self.screen, (40, 44, 60), (cx, cy), r1, 1)
                pygame.draw.circle(self.screen, (30, 34, 50), (cx, cy), r2, 0)

            elif "clusters" in scen:
                mid_x = self.sim_width // 2
                mid_y = self.sim_y_offset + self.sim_area_height // 2
                line_col = (80, 85, 110)
                pygame.draw.line(self.screen, line_col,
                                 (mid_x, self.sim_y_offset), (mid_x, self.sim_y_offset + self.sim_area_height), 4)
                pygame.draw.line(self.screen, line_col,
                                 (0, mid_y), (self.sim_width, mid_y), 4)
                r_hint = int(60 * min(sx, sy))
                centers = [
                    (self.sim_width * 0.25, self.sim_y_offset + self.sim_area_height * 0.25),
                    (self.sim_width * 0.75, self.sim_y_offset + self.sim_area_height * 0.25),
                    (self.sim_width * 0.25, self.sim_y_offset + self.sim_area_height * 0.75),
                    (self.sim_width * 0.75, self.sim_y_offset + self.sim_area_height * 0.75)]
                for ccx, ccy in centers:
                    pygame.draw.circle(self.screen, (30, 35, 60),
                                       (int(ccx), int(ccy)), r_hint, 1)

                # Quadrant labels A, B, C, D — upper-right of each quadrant
                q_labels = ['A', 'B', 'C', 'D']
                q_font = pygame.font.SysFont("Segoe UI Semibold",
                                             max(20, int(36 * self.ui_scale)))
                q_positions = [
                    (mid_x - int(40 * self.ui_scale), self.sim_y_offset + int(8 * self.ui_scale)),
                    (self.sim_width - int(40 * self.ui_scale), self.sim_y_offset + int(8 * self.ui_scale)),
                    (mid_x - int(40 * self.ui_scale), mid_y + int(8 * self.ui_scale)),
                    (self.sim_width - int(40 * self.ui_scale), mid_y + int(8 * self.ui_scale)),
                ]
                for ql, (qx, qy) in zip(q_labels, q_positions):
                    q_surf = q_font.render(ql, True, (70, 75, 110))
                    self.screen.blit(q_surf, (qx, qy))

            elif "restricted" in scen:
                cols_r, rows_r = 10, 10
                rw = self.sim_width / cols_r
                rh = self.sim_area_height / rows_r
                grid_col = (100, 105, 130)
                for c in range(1, cols_r):
                    x = int(c * rw)
                    pygame.draw.line(self.screen, grid_col,
                                     (x, self.sim_y_offset), (x, self.sim_y_offset + self.sim_area_height), 1)
                for r in range(1, rows_r):
                    y = int(r * rh) + self.sim_y_offset
                    pygame.draw.line(self.screen, grid_col,
                                     (0, y), (self.sim_width, y), 1)
                pygame.draw.rect(self.screen, grid_col,
                                 (0, self.sim_y_offset, self.sim_width, self.sim_area_height), 3)

            # Control Bar (Speed / Pause buttons — above sim area)
            self._draw_control_bar()

            # Live cluster quadrant stats (Clusters scenario only)
            if "clusters" in scen:
                self._draw_cluster_live_stats()

            # ── Draw Agents ───────────────────────────────────────────
            agents = self.engine.get_agents()
            pulse_t = self.frame_count * 0.05
            sw, sh = self.scaled_w, self.scaled_h
            needs_scale = self.agent_scale != 1.0
            scale_cache = self._scale_cache

            for agent in agents:
                # Use actual float values for smooth rendering instead of rounding.
                # Pygame blit handles float coordinates natively in modern versions,
                # or we can pass it as a float tuple.
                ax = agent.x * sx
                ay = agent.y * sy + self.sim_y_offset
                color = STATE_COLORS.get(agent.state, TEXT_PRIMARY)

                # Animated contagion rings for Infected agents
                if agent.state == 'I':
                    self._draw_contagion_rings(ax, ay, pulse_t)

                # Render stickman sprite
                frame = self.animator.get_frame(agent, color)
                if needs_scale:
                    fid = id(frame)
                    scaled = scale_cache.get(fid)
                    if scaled is None:
                        scaled = pygame.transform.smoothscale(frame, (sw, sh))
                        scale_cache[fid] = scaled
                    frame = scaled
                self.screen.blit(frame, (ax - sw // 2, ay - sh // 2))

            # ── Transmission Events (Lightning/Lines) ─────────────────
            if hasattr(self.engine, 'recent_transmissions'):
                for start, end, life in self.engine.recent_transmissions:
                    alpha = int(255 * (life / 30))
                    if alpha > 0:
                        sp = (int(start[0] * sx), int(start[1] * sy) + self.sim_y_offset)
                        ep = (int(end[0] * sx), int(end[1] * sy) + self.sim_y_offset)
                        line_surf = pygame.Surface(
                            (self.sim_width, self.sim_y_offset + self.sim_area_height), pygame.SRCALPHA)
                        pygame.draw.line(line_surf,
                                         (255, 255, 100, alpha), sp, ep, 2)
                        self.screen.blit(line_surf, (0, 0))

            # ── Update Graphs (once per simulation day) ───────────────
            current_day = int(self.engine.day)
            if current_day > self._last_graph_day:
                self._last_graph_day = current_day
                if self.update_graphs:
                    if self._graph_thread is None or not self._graph_thread.is_alive():
                        try:
                            stats = self.engine.get_stats()
                            rt = stats.get('Rt', 0.0)
                            # Get daily new infections from engine history
                            day_idx = int(self.engine.day) - 1
                            new_inf = 0
                            if hasattr(self.engine, 'daily_new_infections') and \
                               0 <= day_idx < len(self.engine.daily_new_infections):
                                new_inf = self.engine.daily_new_infections[day_idx]
                            
                            self._graph_thread = threading.Thread(
                                target=self._render_graphs_async,
                                args=(self.engine.day, stats['S'], stats['E'], stats['I'], stats['R'], stats.get('Risk', 0), rt, new_inf),
                                daemon=True
                            )
                            self._graph_thread.start()
                        except Exception as e:
                            print(f"Graph async dispatch error: {e}")

            # ── Dashboard ─────────────────────────────────────────────
            stats = self.engine.get_stats()
            self._draw_dashboard(stats)

            # ── Legend Bar (below sim area, non-overlapping) ──────────
            self._draw_legend_bar()

            # ── Progress Bar (thin line at bottom of control bar) ─────
            self._draw_progress_bar()

            # ── Hover detection (every frame) ─────────────────────
            self._update_hover(sx, sy)

            # ── Selected Agent Highlight ──────────────────────────────
            if self.selected_agent is not None:
                self._draw_agent_selection(sx, sy)
                # Always show tooltip for selected agent
                self._draw_agent_tooltip(self.selected_agent,
                                         self.selected_agent_idx, sx, sy)

            # ── Hover Tooltip (only if not already showing selected) ──
            if self._hovered_agent is not None and \
               self._hovered_agent is not self.selected_agent:
                self._draw_agent_tooltip(self._hovered_agent,
                                         self._hovered_agent_idx, sx, sy)

            # ── Paused Overlay ────────────────────────────────────────
            if self.paused:
                pause_overlay = pygame.Surface(
                    (self.sim_width, self.sim_area_height), pygame.SRCALPHA)
                pause_overlay.fill((10, 10, 20, 80))
                self.screen.blit(pause_overlay, (0, self.sim_y_offset))
                ptxt = self.font_title.render("PAUSED", True, (255, 255, 255))
                self.screen.blit(ptxt, (
                    self.sim_width // 2 - ptxt.get_width() // 2,
                    self.sim_y_offset + self.sim_area_height // 2 - ptxt.get_height() // 2))

            # ── Screenshot Flash ──────────────────────────────────────
            if self._screenshot_flash > 0:
                flash_alpha = int(180 * (self._screenshot_flash / 10))
                flash_surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
                flash_surf.fill((255, 255, 255, flash_alpha))
                self.screen.blit(flash_surf, (0, 0))
                self._screenshot_flash -= 1

            # ── Help Overlay (H key) ─────────────────────────────────
            if self.show_help:
                self._draw_help_overlay()

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()

    # ══════════════════════════════════════════════════════════════════
    #  CONTROL BAR (above simulation area — centered buttons)
    # ══════════════════════════════════════════════════════════════════
    def _draw_control_bar(self):
        """Draw control bar above the simulation area with centered buttons."""
        s = self.ui_scale

        # Bar background
        bar_surf = pygame.Surface(
            (self.sim_width, self.ctrl_bar_height), pygame.SRCALPHA)
        bar_surf.fill((20, 22, 38, 230))
        self.screen.blit(bar_surf, (0, 0))

        # Bottom border
        pygame.draw.line(self.screen, PANEL_BORDER,
                         (0, self.ctrl_bar_height - 1),
                         (self.sim_width, self.ctrl_bar_height - 1))

        # Button sizing
        btn_w = int(100 * s)
        sq_btn = int(30 * s)
        btn_h = int(30 * s)
        gap = int(10 * s)

        mouse_pos = pygame.mouse.get_pos()

        num_btns = 2  # pause + screenshot
        total_w = btn_w + sq_btn * num_btns + gap * num_btns
        start_x = (self.sim_width - total_w) // 2
        btn_y = (self.ctrl_bar_height - btn_h) // 2
        cur_x = start_x

        # 1. Speed button (icon + label)
        speed_rect = pygame.Rect(cur_x, btn_y, btn_w, btn_h)
        self.buttons["speed_btn"] = speed_rect
        color = (60, 65, 90) if speed_rect.collidepoint(mouse_pos) else (40, 44, 70)
        pygame.draw.rect(self.screen, color, speed_rect, border_radius=5)
        pygame.draw.rect(self.screen, (100, 100, 120), speed_rect, 1, border_radius=5)
        _spd_icon = self._ctrl_icons_scaled.get('speedup')
        _sp_text = self.font_md.render(f"{self.simulation_speed}x", True, TEXT_PRIMARY)
        if _spd_icon:
            _iw = _spd_icon.get_width()
            _cw = _iw + 6 + _sp_text.get_width()
            _ix = speed_rect.centerx - _cw // 2
            self.screen.blit(_spd_icon, (_ix, speed_rect.centery - _spd_icon.get_height() // 2))
            self.screen.blit(_sp_text, (_ix + _iw + 6, speed_rect.centery - _sp_text.get_height() // 2))
        else:
            _fb = self.font_md.render(f"Speed: {self.simulation_speed}x", True, TEXT_PRIMARY)
            self.screen.blit(_fb, _fb.get_rect(center=speed_rect.center))
        cur_x += btn_w + gap

        # 2. Pause / Resume (PNG icon)
        pause_rect = pygame.Rect(cur_x, btn_y, sq_btn, btn_h)
        self.buttons["pause_btn"] = pause_rect
        if self.paused:
            p_bg = (50, 130, 80) if pause_rect.collidepoint(mouse_pos) else (40, 110, 70)
            _p_key = 'play'
        else:
            p_bg = (130, 90, 50) if pause_rect.collidepoint(mouse_pos) else (110, 75, 40)
            _p_key = 'pause'
        pygame.draw.rect(self.screen, p_bg, pause_rect, border_radius=5)
        pygame.draw.rect(self.screen, (100, 100, 120), pause_rect, 1, border_radius=5)
        _p_icon = self._ctrl_icons_scaled.get(_p_key)
        if _p_icon:
            self.screen.blit(_p_icon, _p_icon.get_rect(center=pause_rect.center))
        else:
            _fb = self.font_md.render("\u25b6" if self.paused else "\u23f8", True, TEXT_PRIMARY)
            self.screen.blit(_fb, _fb.get_rect(center=pause_rect.center))
        cur_x += sq_btn + gap

        # 3. Screenshot button (PNG icon)
        ss_rect = pygame.Rect(cur_x, btn_y, sq_btn, btn_h)
        self.buttons["screenshot_btn"] = ss_rect
        ss_bg = (60, 65, 90) if ss_rect.collidepoint(mouse_pos) else (40, 44, 70)
        pygame.draw.rect(self.screen, ss_bg, ss_rect, border_radius=5)
        pygame.draw.rect(self.screen, (100, 100, 120), ss_rect, 1, border_radius=5)
        _ss_icon = self._ctrl_icons_scaled.get('screenshot')
        if _ss_icon:
            self.screen.blit(_ss_icon, _ss_icon.get_rect(center=ss_rect.center))
        else:
            _fb = self.font_sm.render("[P]", True, TEXT_PRIMARY)
            self.screen.blit(_fb, _fb.get_rect(center=ss_rect.center))
        cur_x += sq_btn + gap

        # Help hint on far right
        help_txt = self.font_sm.render("H = Help", True, TEXT_SECONDARY)
        self.screen.blit(help_txt, (self.sim_width - help_txt.get_width() - int(10 * s),
                                     (self.ctrl_bar_height - help_txt.get_height()) // 2))

    def _draw_cluster_live_stats(self):
        """Draw live infection count / population for each quadrant overlay."""
        agents = self.engine.get_agents()
        quad_inf = [0, 0, 0, 0]
        quad_pop = [0, 0, 0, 0]
        for a in agents:
            q = a.home_quadrant
            if q is not None and 0 <= q < 4:
                quad_pop[q] += 1
                if a.infectious_day is not None:  # ever reached I (red) state
                    quad_inf[q] += 1

        mid_x = self.sim_width // 2
        mid_y = self.sim_y_offset + self.sim_area_height // 2
        pad = int(8 * self.ui_scale)
        positions = [
            (pad, self.sim_y_offset + pad),
            (mid_x + pad, self.sim_y_offset + pad),
            (pad, mid_y + pad),
            (mid_x + pad, mid_y + pad),
        ]

        for qi in range(4):
            inf = quad_inf[qi]
            pop = quad_pop[qi]
            pct = (inf / pop * 100) if pop > 0 else 0

            txt1 = f"{inf}/{pop}"
            txt2 = f"({pct:.0f}%)"
            surf1 = self.font_md.render(txt1, True,
                        (255, 120, 80) if inf > 0 else TEXT_PRIMARY)
            surf2 = self.font_sm.render(txt2, True,
                        (255, 120, 80) if pct > 50 else TEXT_SECONDARY)

            px, py = positions[qi]
            pill_w = max(surf1.get_width(), surf2.get_width()) + 12
            pill_h = surf1.get_height() + surf2.get_height() + 6
            pill = pygame.Surface((pill_w, pill_h), pygame.SRCALPHA)
            pill.fill((16, 18, 32, 180))
            self.screen.blit(pill, (px, py))
            self.screen.blit(surf1, (px + 6, py + 2))
            self.screen.blit(surf2, (px + 6, py + 2 + surf1.get_height()))

    # ══════════════════════════════════════════════════════════════════
    #  LEGEND BAR  (below simulation area — never blocks agents)
    # ══════════════════════════════════════════════════════════════════
    def _draw_legend_bar(self):
        """Draw SEIR colour legend in a bar below the simulation area."""
        y_top = self.sim_y_offset + self.sim_area_height

        # Semi-transparent dark background
        bar_surf = pygame.Surface(
            (self.sim_width, self.legend_height), pygame.SRCALPHA)
        bar_surf.fill((20, 22, 38, 230))
        self.screen.blit(bar_surf, (0, y_top))

        # Top border
        pygame.draw.line(self.screen, PANEL_BORDER,
                         (0, y_top), (self.sim_width, y_top))

        # Legend items — evenly spaced across bar width
        items = [
            ("Susceptible", STATE_COLORS['S']),
            ("Exposed",     STATE_COLORS['E']),
            ("Infected",    STATE_COLORS['I']),
            ("Recovered",   STATE_COLORS['R']),
        ]
        segment_w = self.sim_width / len(items)
        dot_r = max(3, int(5 * self.ui_scale))

        for idx, (label, color) in enumerate(items):
            cx = int(segment_w * idx + segment_w * 0.3)
            cy = y_top + self.legend_height // 2
            pygame.draw.circle(self.screen, color, (cx, cy), dot_r)

            txt = self.font_md.render(label, True, TEXT_PRIMARY)
            self.screen.blit(txt,
                             (cx + dot_r + 6, cy - txt.get_height() // 2))

    def _save_results(self):
        """Save simulation metrics (JSON/CSV), graph PNG, time-series CSV, and
        a structured human-readable text report (_report.txt)."""
        root = tk.Tk()
        root.withdraw()
        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON", "*.json"), ("CSV", "*.csv"), ("PDF Report", "*.pdf")])
        root.destroy()

        if not file_path:
            return

        # PDF is self-contained — delegate and exit early
        if file_path.lower().endswith('.pdf'):
            self._save_pdf(file_path)
            return

        metrics = self.engine.get_final_metrics()
        try:
            if file_path.endswith('.csv'):
                with open(file_path, 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(["Metric", "Value"])
                    for k, v in metrics.items():
                        if isinstance(v, (int, float, str)):
                            w.writerow([k, v])
            else:
                with open(file_path, 'w') as f:
                    json.dump(metrics, f, indent=4)
            print(f"Saved results to {file_path}")

            # Save graph image
            if self.update_graphs and hasattr(self, 'graph_viz'):
                base, _ = os.path.splitext(file_path)
                graph_path = base + "_graph.png"
                try:
                    self.graph_viz.fig.savefig(
                        graph_path, dpi=150,
                        facecolor=self.graph_viz.fig.get_facecolor(),
                        edgecolor='none', bbox_inches='tight')
                    print(f"Saved graph image to {graph_path}")
                except Exception as e:
                    print(f"Error saving graph image: {e}")

            # Save time series CSV (day-by-day S/E/I/R/Rt/Risk/NewInfections)
            base, _ = os.path.splitext(file_path)
            ts_path = base + "_timeseries.csv"
            try:
                if self.update_graphs and hasattr(self, 'graph_viz') and \
                   self.graph_viz.history.get('Days'):
                    hist = self.graph_viz.history
                    with open(ts_path, 'w', newline='') as f:
                        w = csv.writer(f)
                        w.writerow(["Day", "S", "E", "I", "R", "Rt",
                                    "Risk", "NewInfections"])
                        for idx in range(len(hist['Days'])):
                            w.writerow([
                                int(hist['Days'][idx]),
                                hist['S'][idx],
                                hist['E'][idx],
                                hist['I'][idx],
                                hist['R'][idx],
                                hist.get('Rt', [0])[idx] if idx < len(hist.get('Rt', [])) else 0,
                                round(hist['Risk'][idx], 4),
                                hist.get('NewInf', [0])[idx] if idx < len(hist.get('NewInf', [])) else 0,
                            ])
                    print(f"Saved time series to {ts_path}")
                else:
                    eng = self.engine
                    n_days = int(eng.day)
                    with open(ts_path, 'w', newline='') as f:
                        w = csv.writer(f)
                        w.writerow(["Day", "Rt", "NewInfections"])
                        for d in range(n_days):
                            rt_v = eng.rt_history[d] if d < len(eng.rt_history) else 0
                            ni_v = eng.daily_new_infections[d] if d < len(eng.daily_new_infections) else 0
                            w.writerow([d + 1, rt_v, ni_v])
                    print(f"Saved partial time series to {ts_path}")
            except Exception as e:
                print(f"Error saving time series: {e}")

            # ── Save structured human-readable text report ──────────────
            base, _ = os.path.splitext(file_path)
            report_path = base + "_report.txt"
            try:
                rpt = SimulationReportGenerator(metrics, self.config)
                report_text = rpt.generate_text_report()
                with open(report_path, 'w', encoding='utf-8') as f:
                    f.write(report_text)
                print(f"Saved structured report to {report_path}")
            except Exception as e:
                print(f"Error saving text report: {e}")

        except Exception as e:
            print(f"Error saving: {e}")

    # ── PDF report export ───────────────────────────────────────────────────

    def _save_pdf(self, file_path: str):
        """Export a self-contained PDF: full text report (multi-page) +
        analytics graph on the final page."""
        try:
            from matplotlib.backends.backend_pdf import PdfPages
            from matplotlib.figure import Figure

            metrics = self.engine.get_final_metrics()
            rpt = SimulationReportGenerator(metrics, self.config)
            report_text = rpt.generate_text_report()

            # Dark theme palette
            BG   = '#181C32'
            FG   = '#E6E6F0'
            ACC  = '#4ECDC4'

            # Split into lines and chunk into letter-sized pages
            all_lines    = report_text.splitlines()
            LINES_PER_PG = 112
            chunks = [all_lines[i:i + LINES_PER_PG]
                      for i in range(0, len(all_lines), LINES_PER_PG)]

            with PdfPages(file_path) as pdf:

                # ── Cover header page ──────────────────────────────────
                fig_cover = Figure(figsize=(8.5, 11), facecolor=BG)
                ax_c = fig_cover.add_axes((0.08, 0.78, 0.84, 0.18))
                ax_c.set_facecolor(BG)
                ax_c.axis('off')
                scenario = self.config.get('scenario', 'Unknown')
                disease  = self.config.get('disease_type', 'Unknown')
                import datetime as _dt
                now_str  = _dt.datetime.now().strftime('%Y-%m-%d  %H:%M:%S')
                ax_c.text(0.5, 0.90, 'ML-SEIR Simulation Report',
                          ha='center', va='top', fontsize=22,
                          color=ACC, fontweight='bold',
                          transform=ax_c.transAxes)
                ax_c.text(0.5, 0.55,
                          f'Scenario: {scenario}   │   Disease: {disease}',
                          ha='center', va='top', fontsize=12,
                          color=FG, transform=ax_c.transAxes)
                ax_c.text(0.5, 0.20, f'Generated: {now_str}',
                          ha='center', va='top', fontsize=9,
                          color='#8888AA', transform=ax_c.transAxes)

                # KPI summary table on cover
                kpi_labels = ['Total Infected', 'Attack Rate', 'Basic R₀',
                              'Peak Infectious', 'Epidemic Duration', 'Herd Immunity']
                kpi_vals   = [
                    str(metrics.get('total_infected', 0)),
                    metrics.get('attack_rate_pct', '0%'),
                    f"{metrics.get('r0_from_gen0', 0):.2f}",
                    f"{metrics.get('peak_I', 0)}  (Day {metrics.get('peak_day', 0)})",
                    f"{metrics.get('epidemic_duration', 0)} days",
                    (f"Day {metrics['herd_immunity_day']}"
                     if metrics.get('herd_immunity_day') is not None else 'Not reached'),
                ]
                ax_kpi = fig_cover.add_axes((0.08, 0.52, 0.84, 0.24))
                ax_kpi.set_facecolor('#12121E')
                ax_kpi.axis('off')
                col_w   = 1.0 / len(kpi_labels)
                for ci, (lbl, val) in enumerate(zip(kpi_labels, kpi_vals)):
                    cx = (ci + 0.5) * col_w
                    ax_kpi.text(cx, 0.80, lbl, ha='center', va='top',
                                fontsize=8, color='#8888AA',
                                transform=ax_kpi.transAxes)
                    ax_kpi.text(cx, 0.38, val, ha='center', va='top',
                                fontsize=13, color=FG, fontweight='bold',
                                transform=ax_kpi.transAxes)
                pdf.savefig(fig_cover, facecolor=BG)

                # ── Text report pages ────────────────────────────────
                for pg_idx, chunk in enumerate(chunks):
                    fig_pg = Figure(figsize=(8.5, 11), facecolor=BG)
                    ax_pg  = fig_pg.add_axes((0.05, 0.03, 0.92, 0.94))
                    ax_pg.set_facecolor(BG)
                    ax_pg.axis('off')
                    ax_pg.text(0.0, 1.0, '\n'.join(chunk),
                               transform=ax_pg.transAxes,
                               fontsize=6, fontfamily='monospace',
                               color=FG, verticalalignment='top',
                               linespacing=1.35)
                    pdf.savefig(fig_pg, facecolor=BG)

                # ── Analytics graph page ─────────────────────────────
                if self.update_graphs and hasattr(self, 'graph_viz') and \
                   self.graph_viz is not None and self.graph_viz.fig is not None:
                    pdf.savefig(self.graph_viz.fig,
                                facecolor=self.graph_viz.fig.get_facecolor(),
                                bbox_inches='tight')

            print(f"Saved PDF report to {file_path}")

        except Exception as e:
            print(f"Error saving PDF: {e}")

    # ══════════════════════════════════════════════════════════════════
    #  PROGRESS BAR (thin line at bottom of control bar)
    # ══════════════════════════════════════════════════════════════════
    def _draw_progress_bar(self):
        """Draw a thin progress bar at the very bottom edge of the control bar."""
        dur = self.config.get('simulation_duration', 100)
        if dur <= 0:
            return
        progress = min(1.0, self.engine.day / dur)
        bar_h = max(2, int(3 * self.ui_scale))
        y = self.ctrl_bar_height - bar_h

        # Track background
        pygame.draw.rect(self.screen, (30, 34, 55),
                         (0, y, self.sim_width, bar_h))
        # Filled portion — teal gradient
        fill_w = int(progress * self.sim_width)
        if fill_w > 0:
            pygame.draw.rect(self.screen, (78, 205, 196),
                             (0, y, fill_w, bar_h))

    # ══════════════════════════════════════════════════════════════════
    #  AGENT SELECTION — click to select, ring + tooltip
    # ══════════════════════════════════════════════════════════════════
    def _try_select_agent(self, pos):
        """Find the nearest agent to the click position and select it."""
        mx, my = pos
        # Only consider clicks within the simulation area
        if mx >= self.sim_width or my < self.sim_y_offset:
            return
        if my > self.sim_y_offset + self.sim_area_height:
            return

        sx, sy = self._render_sx, self._render_sy
        best_dist = float('inf')
        best_agent = None
        best_idx = -1
        threshold = max(20, int(25 * self.ui_scale))  # pixel click radius

        for idx, agent in enumerate(self.engine.agents):
            ax = int(agent.x * sx)
            ay = int(agent.y * sy) + self.sim_y_offset
            dist = math.hypot(mx - ax, my - ay)
            if dist < best_dist:
                best_dist = dist
                best_agent = agent
                best_idx = idx

        if best_dist <= threshold and best_agent is not None:
            self.selected_agent = best_agent
            self.selected_agent_idx = best_idx
        else:
            self.selected_agent = None
            self.selected_agent_idx = -1

    # ── Hover detection helper (called every frame) ──────────────
    def _update_hover(self, sx, sy):
        """Find the agent under the mouse cursor for hover tooltip."""
        mx, my = pygame.mouse.get_pos()
        if mx >= self.sim_width or my < self.sim_y_offset or \
           my > self.sim_y_offset + self.sim_area_height:
            self._hovered_agent = None
            self._hovered_agent_idx = -1
            return

        best_dist = float('inf')
        best_agent = None
        best_idx = -1
        threshold = max(16, int(20 * self.ui_scale))

        for idx, agent in enumerate(self.engine.agents):
            ax = int(agent.x * sx)
            ay = int(agent.y * sy) + self.sim_y_offset
            dist = math.hypot(mx - ax, my - ay)
            if dist < best_dist:
                best_dist = dist
                best_agent = agent
                best_idx = idx

        if best_dist <= threshold and best_agent is not None:
            self._hovered_agent = best_agent
            self._hovered_agent_idx = best_idx
        else:
            self._hovered_agent = None
            self._hovered_agent_idx = -1

    def _draw_agent_selection(self, sx, sy):
        """Draw a 3D-style flat white oval under the selected agent's feet."""
        agent = self.selected_agent
        if agent is None:
            return

        ax = int(agent.x * sx)
        ay = int(agent.y * sy) + self.sim_y_offset
        s = self.ui_scale
        sh = self.scaled_h

        # Oval sits at the agent's feet (bottom of sprite)
        oval_cx = ax
        oval_cy = ay + sh // 2 + max(1, int(2 * s))
        oval_rx = max(10, int(14 * self.agent_scale))   # horizontal radius (wide)
        oval_ry = max(4, int(5 * self.agent_scale))      # vertical radius (flat)

        # Pulsing glow — always white
        pulse = 0.5 + 0.5 * math.sin(time.time() * 4)
        color = (255, 255, 255)

        # Draw on a small SRCALPHA surface for transparency
        surf_w = (oval_rx + 4) * 2
        surf_h = (oval_ry + 4) * 2
        oval_surf = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)

        # Outer glow ellipse (softer, wider)
        glow_alpha = int(60 + 40 * pulse)
        glow_rect = pygame.Rect(0, 0, surf_w, surf_h)
        pygame.draw.ellipse(oval_surf, (*color, glow_alpha), glow_rect)

        # Inner solid ellipse outline
        ring_alpha = int(180 + 60 * pulse)
        inner_pad = max(2, int(3 * s))
        inner_rect = pygame.Rect(inner_pad, inner_pad,
                                  surf_w - inner_pad * 2,
                                  surf_h - inner_pad * 2)
        pygame.draw.ellipse(oval_surf, (*color, ring_alpha), inner_rect,
                            max(2, int(2 * s)))

        self.screen.blit(oval_surf,
                         (oval_cx - surf_w // 2, oval_cy - surf_h // 2))

    # ── Agent tooltip (used by both hover and selection) ─────────────
    _STATE_LABELS = {'S': 'Susceptible', 'E': 'Exposed',
                     'I': 'Infected', 'R': 'Recovered'}

    def _draw_agent_tooltip(self, agent, agent_idx, sx, sy):
        """Draw a tooltip card near the agent with live stats."""
        ax = int(agent.x * sx)
        ay = int(agent.y * sy) + self.sim_y_offset
        s = self.ui_scale

        # Build stat lines
        state_label = self._STATE_LABELS.get(agent.state, agent.state)
        lines = []
        is_patient_zero = (agent.generation == 0 and agent.state != 'S')
        if is_patient_zero:
            lines.append(f"Agent #{agent_idx}  [PATIENT ZERO]")
        else:
            lines.append(f"Agent #{agent_idx}")
        lines.append(f"State: {state_label}")
        # Generation
        if is_patient_zero:
            lines.append("Generation: 0 (Origin)")
        elif agent.generation is not None and agent.generation >= 0:
            lines.append(f"Generation: {agent.generation}")
        # Day labels
        if is_patient_zero:
            lines.append("Day Caught: Initial")
            if agent.infectious_day is not None:
                lines.append(f"Day Contagious: {int(agent.infectious_day)}")
            if agent.recovery_day is not None:
                lines.append(f"Day Recovered: {int(agent.recovery_day)}")
        else:
            if agent.infection_day is not None:
                lines.append(f"Day Caught: {int(agent.infection_day)}")
            if agent.infectious_day is not None:
                lines.append(f"Day Contagious: {int(agent.infectious_day)}")
            if agent.recovery_day is not None:
                lines.append(f"Day Recovered: {int(agent.recovery_day)}")
        # Spread To
        if agent.generation is not None and agent.generation >= 0 and agent.state != 'S':
            lines.append(f"Spread To: {agent.secondary_infections}")
        # Cluster
        if agent.home_quadrant is not None:
            q_labels = ['A (TL)', 'B (TR)', 'C (BL)', 'D (BR)']
            q_label = q_labels[agent.home_quadrant] if agent.home_quadrant < 4 else f"Q{agent.home_quadrant}"
            lines.append(f"Cluster: {q_label}")

        # Render tooltip
        font = self.font_sm
        line_h = font.get_linesize() + 2
        pad = int(8 * s)
        max_w = 0
        rendered = []
        for line in lines:
            # Highlight patient zero tag in gold
            if "[PATIENT ZERO]" in line:
                parts = line.split("  ")
                for j, part in enumerate(parts):
                    if "PATIENT ZERO" in part:
                        surf = font.render(part, True, (255, 209, 102))
                    else:
                        surf = font.render(part, True, TEXT_PRIMARY)
                    rendered.append(surf)
                    max_w = max(max_w, surf.get_width())
            else:
                surf = font.render(line, True, TEXT_PRIMARY)
                rendered.append(surf)
                max_w = max(max_w, surf.get_width())

        card_w = max_w + pad * 2
        card_h = len(rendered) * line_h + pad * 2
        card_x = ax + int(15 * s)
        card_y = ay - card_h // 2

        # Clamp to screen
        if card_x + card_w > self.sim_width:
            card_x = ax - card_w - int(15 * s)
        if card_y < self.sim_y_offset:
            card_y = self.sim_y_offset + 4
        if card_y + card_h > self.sim_y_offset + self.sim_area_height:
            card_y = self.sim_y_offset + self.sim_area_height - card_h - 4

        card_surf = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
        card_surf.fill((20, 24, 45, 230))
        pygame.draw.rect(card_surf, (80, 85, 120), (0, 0, card_w, card_h), 1, border_radius=6)
        self.screen.blit(card_surf, (card_x, card_y))

        for i, surf in enumerate(rendered):
            self.screen.blit(surf, (card_x + pad, card_y + pad + i * line_h))

    # ══════════════════════════════════════════════════════════════════
    #  SCREENSHOT
    # ══════════════════════════════════════════════════════════════════
    def _take_screenshot(self):
        """Save the current screen as a timestamped PNG."""
        try:
            ts = time.strftime("%Y%m%d_%H%M%S")
            folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"seir_screenshot_{ts}.png")
            pygame.image.save(self.screen, path)
            print(f"Screenshot saved: {path}")
            self._screenshot_flash = 10
        except Exception as e:
            print(f"Screenshot error: {e}")

    # ══════════════════════════════════════════════════════════════════
    #  HELP OVERLAY (keyboard shortcuts)
    # ══════════════════════════════════════════════════════════════════
    def _draw_help_overlay(self):
        """Draw a translucent overlay listing all keyboard shortcuts."""
        s = self.ui_scale
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((10, 10, 20, 190))
        self.screen.blit(overlay, (0, 0))

        shortcuts = [
            ("Space",   "Pause / Resume simulation"),
            ("H",       "Toggle this help overlay"),
            ("P",       "Take a screenshot"),
            ("1 / 2 / 3", "Set speed to 1x / 3x / 10x"),
            ("Escape",  "Deselect agent / close overlay"),
            ("Click",   "Select an agent to view stats"),
        ]

        # Card
        card_w = min(int(420 * s), self.width - 40)
        line_h = int(28 * s)
        card_h = int(60 * s) + len(shortcuts) * line_h + int(20 * s)
        card_x = (self.width - card_w) // 2
        card_y = (self.height - card_h) // 2

        card_surf = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
        card_surf.fill((24, 28, 50, 240))
        pygame.draw.rect(card_surf, PANEL_BORDER, (0, 0, card_w, card_h), 1, border_radius=10)
        self.screen.blit(card_surf, (card_x, card_y))

        # Title
        title = self.font_lg.render("Keyboard Shortcuts", True, TEXT_ACCENT)
        self.screen.blit(title, (card_x + card_w // 2 - title.get_width() // 2,
                                  card_y + int(16 * s)))

        y = card_y + int(52 * s)
        key_col_w = int(110 * s)
        for key, desc in shortcuts:
            # Key badge
            key_surf = self.font_md.render(key, True, (255, 209, 102))
            desc_surf = self.font_md.render(desc, True, TEXT_PRIMARY)
            self.screen.blit(key_surf, (card_x + int(24 * s), y))
            self.screen.blit(desc_surf, (card_x + int(24 * s) + key_col_w, y))
            y += line_h

        # Dismiss hint
        hint = self.font_sm.render("Press H or Escape to close", True, TEXT_SECONDARY)
        self.screen.blit(hint, (card_x + card_w // 2 - hint.get_width() // 2,
                                 card_y + card_h - int(24 * s)))

    # ══════════════════════════════════════════════════════════════════
    #  CONTAGION RING ANIMATION (ring-only, no solid glow)
    # ══════════════════════════════════════════════════════════════════
    def _draw_contagion_rings(self, cx, cy, pulse_t):
        """Draw animated concentric pulse rings around an infected agent."""
        scale = self.agent_scale
        for ri, (base_r, alpha_max, width) in enumerate([
            (10, 180, 3),
            (18, 150, 2),
            (26, 110, 2),
            (34, 70, 1),
        ]):
            ring_phase = 0.5 + 0.5 * math.sin(pulse_t + ri * 0.8)
            r = int(base_r * scale * (0.7 + 0.4 * ring_phase))
            alpha = int(alpha_max * (0.5 + 0.5 * ring_phase))
            if r > 2 and alpha > 5:
                d = r * 2
                rs = self._ring_surfs[ri]
                if rs.get_width() < d or rs.get_height() < d:
                    rs = pygame.Surface((d, d), pygame.SRCALPHA)
                    self._ring_surfs[ri] = rs
                else:
                    rs.fill((0, 0, 0, 0), (0, 0, d, d))
                pygame.draw.circle(rs, (255, 120, 40, alpha),
                                   (r, r), r, width)
                self.screen.blit(rs, (cx - r, cy - r), (0, 0, d, d))

    # ══════════════════════════════════════════════════════════════════
    #  DASHBOARD PANEL (Right Side — fully scaled)
    # ══════════════════════════════════════════════════════════════════
    def _draw_dashboard(self, stats):
        """Render the analytics dashboard on the right side (scrollable)."""
        s = self.ui_scale
        pad = int(20 * s)
        x_base = self.sim_width + pad
        dcw = self.dash_width - pad * 2       # usable content width

        # Set clip to dashboard region to enable scrolling
        dash_clip = pygame.Rect(self.sim_width, 0, self.dash_width, self.height)
        old_clip = self.screen.get_clip()
        self.screen.set_clip(dash_clip)

        y = pad - self._dash_scroll_y

        # 1. Main Header
        title = self.font_xl.render("Live Analytics", True, TEXT_ACCENT)
        self.screen.blit(title, (x_base, y))
        y += int(30 * s)

        scen_txt = self.font_sm.render(
            f"{self.config['scenario']} Scenario", True, TEXT_SECONDARY)
        self.screen.blit(scen_txt, (x_base, y))
        y += int(30 * s)

        pygame.draw.line(self.screen, PANEL_BORDER,
                         (x_base, y), (x_base + dcw, y))
        y += int(20 * s)

        # 2. Key Metrics
        day_lbl = self.font_md.render("Day", True, TEXT_SECONDARY)
        day_val = self.font_lg.render(f"{int(self.engine.day)}", True, TEXT_PRIMARY)
        self.screen.blit(day_lbl, (x_base, y))
        self.screen.blit(day_val, (x_base + int(60 * s), y - 2))
        y += int(40 * s)

        # Transmission Risk Bar
        risk = self.engine.current_risk
        lbl = self.font_md.render("Transmission Risk", True, TEXT_SECONDARY)
        self.screen.blit(lbl, (x_base, y))

        _risk_stops = [
            (0.00, (78, 205, 196)),
            (0.25, (120, 210, 140)),
            (0.40, (255, 209, 102)),
            (0.60, (255, 160, 60)),
            (0.80, (255, 90, 60)),
            (1.00, (220, 30, 30)),
        ]
        r_clamped = max(0.0, min(1.0, risk))
        risk_col = _risk_stops[-1][1]
        for i in range(len(_risk_stops) - 1):
            t0, c0 = _risk_stops[i]
            t1, c1 = _risk_stops[i + 1]
            if r_clamped <= t1:
                frac = (r_clamped - t0) / (t1 - t0) if t1 > t0 else 0.0
                risk_col = (
                    int(c0[0] + (c1[0] - c0[0]) * frac),
                    int(c0[1] + (c1[1] - c0[1]) * frac),
                    int(c0[2] + (c1[2] - c0[2]) * frac))
                break

        if risk < 0.15:    zone_lbl = "Low"
        elif risk < 0.35:  zone_lbl = "Moderate"
        elif risk < 0.55:  zone_lbl = "Elevated"
        elif risk < 0.75:  zone_lbl = "High"
        else:              zone_lbl = "Critical"

        val = self.font_lg.render(f"{risk:.1%}", True, risk_col)
        self.screen.blit(val, (x_base + dcw - val.get_width(), y - 2))
        y += int(25 * s)

        bar_w = dcw
        bar_h = max(6, int(8 * s))
        pygame.draw.rect(self.screen, (40, 44, 70),
                         (x_base, y, bar_w, bar_h), border_radius=4)
        fill_w = int(min(1.0, risk) * bar_w)
        if fill_w > 0:
            pygame.draw.rect(self.screen, risk_col,
                             (x_base, y, fill_w, bar_h), border_radius=4)

        zone_surf = self.font_sm.render(zone_lbl, True, risk_col)
        self.screen.blit(zone_surf,
                         (x_base + bar_w - zone_surf.get_width(), y + bar_h + 2))
        y += bar_h + int(20 * s)

        # Rt
        rt_val = stats.get('Rt', 0.0)
        if rt_val > 1.5:
            rt_col, rt_arrow = (255, 60, 60), "▲"
        elif rt_val > 1.0:
            rt_col, rt_arrow = (255, 209, 102), "▲"
        elif rt_val > 0:
            rt_col, rt_arrow = (78, 205, 196), "▼"
        else:
            rt_col, rt_arrow = TEXT_SECONDARY, ""

        lbl = self.font_md.render("Spread Rate (Rt)", True, TEXT_SECONDARY)
        self.screen.blit(lbl, (x_base, y))
        val = self.font_lg.render(f"{rt_arrow} {rt_val:.2f}", True, rt_col)
        val_rect = val.get_rect(topright=(x_base + dcw, y - 2))
        self.screen.blit(val, val_rect)
        y += int(28 * s)

        # New Exposures Today
        new_today = stats.get('New Today', 0)
        lbl = self.font_md.render("New Exposures Today", True, TEXT_SECONDARY)
        self.screen.blit(lbl, (x_base, y))
        nt_col = (255, 120, 80) if new_today > 0 else TEXT_PRIMARY
        val = self.font_lg.render(str(new_today), True, nt_col)
        val_rect = val.get_rect(topright=(x_base + dcw, y - 2))
        self.screen.blit(val, val_rect)
        y += int(28 * s)

        # Population immunity
        if stats.get('Herd Immunity'):
            hi_surf = self.font_sm.render(
                "Population Immunity Reached (Herd Immunity)", True,
                (78, 205, 196))
            self.screen.blit(hi_surf, (x_base, y))
            y += int(20 * s)

        y += int(4 * s)

        # 3. Compartment Counts Table
        dot_r = max(3, int(4 * s))
        for label, key in [("Susceptible", 'S'), ("Exposed", 'E'),
                           ("Infected", 'I'), ("Recovered", 'R')]:
            col = STATE_COLORS[key]
            pygame.draw.circle(self.screen, col,
                               (x_base + dot_r + 2, y + int(10 * s)), dot_r)

            lbl = self.font_md.render(label, True, TEXT_SECONDARY)
            self.screen.blit(lbl, (x_base + int(20 * s), y))

            val = self.font_lg.render(str(stats[key]), True, TEXT_PRIMARY)
            val_rect = val.get_rect(topright=(x_base + dcw, y))
            self.screen.blit(val, val_rect)
            y += int(30 * s)

        y += int(10 * s)
        pygame.draw.line(self.screen, PANEL_BORDER,
                         (x_base, y), (x_base + dcw, y))
        y += int(20 * s)

        # 4. Aggregate Stats
        lbl = self.font_md.render("Total Infections", True, TEXT_SECONDARY)
        val = self.font_lg.render(
            str(stats.get('Total Infected', 0)), True, (255, 120, 80))
        self.screen.blit(lbl, (x_base, y))
        self.screen.blit(val, val.get_rect(topright=(x_base + dcw, y)))
        y += int(30 * s)

        peak_val = stats.get('Peak I', 0)
        peak_day = stats.get('Peak Day', 0)
        lbl = self.font_md.render("Peak Infected", True, TEXT_SECONDARY)
        val = self.font_lg.render(
            f"{peak_val} (Day {peak_day})", True, (255, 60, 60))
        self.screen.blit(lbl, (x_base, y))
        self.screen.blit(val, val.get_rect(topright=(x_base + dcw, y)))
        y += int(40 * s)

        # 5. Real-Time Graphs
        with self._graph_lock:
            graph_surf = self.current_graph_surface
        if graph_surf:
            self.screen.blit(graph_surf,
                             (x_base - int(10 * s), y))
            y += graph_surf.get_height() + pad

        # Track total content height for scroll calculations
        self._dash_content_height = (y + self._dash_scroll_y) + pad

        # Restore clip so other rendering is not affected
        self.screen.set_clip(old_clip)

        # Scroll indicator (thin track on right edge of dashboard)
        if self._dash_content_height > self.height:
            track_x = self.width - max(4, int(5 * s))
            track_w = max(3, int(4 * s))
            visible_ratio = min(1.0, self.height / self._dash_content_height)
            thumb_h = max(int(30 * s), int(self.height * visible_ratio))
            max_scroll = self._dash_content_height - self.height
            scroll_ratio = self._dash_scroll_y / max_scroll if max_scroll > 0 else 0
            thumb_y = int(scroll_ratio * (self.height - thumb_h))
            pygame.draw.rect(self.screen, (30, 34, 55),
                             (track_x, 0, track_w, self.height))
            pygame.draw.rect(self.screen, (78, 205, 196),
                             (track_x, thumb_y, track_w, thumb_h),
                             border_radius=2)


    # ══════════════════════════════════════════════════════════════════
    #  FINAL METRICS OVERLAY  — Clean Modern Report Card
    # ══════════════════════════════════════════════════════════════════

    _report_scroll_y   : int   = 0
    _report_metrics    : dict  = None   # type: ignore[assignment]
    _report_generator          = None
    _report_ui_data    : dict  = None   # type: ignore[assignment]
    _report_graph_surf         = None
    _active_report_tab : int   = 0
    _report_tab_rects  : list  = []

    # ── Report chart cache (built once, keyed by subplot index) ──────
    _report_charts: dict = {}

    def _build_report_charts(self) -> dict:
        """Generate fresh dark-themed Matplotlib charts for the report.
        Returns dict mapping subplot_index → pygame.Surface."""
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        import matplotlib.backends.backend_agg as agg_mod
        import matplotlib.ticker as mticker
        from matplotlib.ticker import MaxNLocator, AutoMinorLocator

        if not (self.update_graphs and hasattr(self, 'graph_viz')):
            return {}

        hist = self.graph_viz.history
        days = hist.get('Days', [])
        if not days:
            return {}

        s   = self.ui_scale
        dpi = 110
        # Chart dimensions: wide and moderately tall for balanced proportions
        SIDEBAR_W = max(168, int(200 * s))
        CONT_W    = max(500, self.width - SIDEBAR_W - int(36 * s))
        ch_w      = CONT_W
        ch_h      = max(210, int(240 * s))  # fixed height avoids stretching

        # ── Dark palette ──
        CHART_BG  = '#0D0F1E'
        PLOT_BG   = '#111426'
        GRID_COL  = '#232848'
        SPINE_COL = '#3A4270'
        TICK_COL  = '#B5BBCE'   # axis tick labels — brighter, more neutral white
        TITLE_COL = '#E2E6F8'
        LABEL_COL = '#B5BBCE'   # axis/y-axis labels — brighter, more neutral white
        LEG_BG    = '#1A1E38'

        palette = {
            'S': '#4EC9C0', 'E': '#FFC947',
            'I': '#FF5C5C', 'R': '#58D68D',
            'Rt': '#FF9055', 'Risk': '#FFC947',
            'NewInf': '#FF5C5C',
        }

        def _make_ax(fig_w, fig_h):
            fig = Figure(figsize=(fig_w / dpi, fig_h / dpi), dpi=dpi)
            fig.patch.set_facecolor(CHART_BG)
            ax = fig.add_subplot(111)
            ax.set_facecolor(PLOT_BG)
            # Grid: major + minor for precision
            ax.grid(True, which='major', color=GRID_COL, linewidth=0.8,
                    alpha=1.0, zorder=0)
            ax.grid(True, which='minor', color=GRID_COL, linewidth=0.3,
                    alpha=0.5, linestyle=':', zorder=0)
            ax.minorticks_on()
            for sp in ax.spines.values():
                sp.set_color(SPINE_COL)
                sp.set_linewidth(0.8)
            ax.tick_params(which='major', colors=TICK_COL, labelsize=8.5,
                           length=4, width=0.8)
            ax.tick_params(which='minor', colors=TICK_COL, labelsize=0,
                           length=2, width=0.5)
            ax.xaxis.label.set_color(LABEL_COL)
            ax.yaxis.label.set_color(LABEL_COL)
            ax.set_xlabel("Day", fontsize=9, color=LABEL_COL)
            # Dense day-axis ticks
            ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            return fig, ax

        def _finalise(fig, ax, title_str):
            ax.set_title(title_str, color=TITLE_COL, fontsize=10.5,
                         fontweight='bold', pad=7)
            fig.tight_layout(pad=2.2)
            canvas = agg_mod.FigureCanvasAgg(fig)
            canvas.draw()
            raw  = canvas.buffer_rgba()
            size = canvas.get_width_height()
            import matplotlib.pyplot as _plt
            _plt.close(fig)
            return pygame.image.frombuffer(raw, size, "RGBA")

        charts = {}

        # ── Chart 0: Active Infection Load ───────────────────────
        fig, ax = _make_ax(ch_w, ch_h)
        i_vals = hist.get('I', [])
        ax.plot(days, i_vals, color=palette['I'], linewidth=2.0,
                label='Infectious', zorder=3)
        ax.fill_between(days, i_vals, alpha=0.18, color=palette['I'], zorder=2)
        ax.set_ylim(bottom=0,
                    top=max(1, max(i_vals) * 1.12) if i_vals else 1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_ylabel("Number of People", fontsize=9, color=LABEL_COL, labelpad=4)
        charts[0] = _finalise(fig, ax, "Active Infection Load")

        # ── Chart 1: Compartment Dynamics ────────────────────────
        fig, ax = _make_ax(ch_w, ch_h)
        for key, col, lbl in [('S', palette['S'], 'Susceptible'),
                               ('E', palette['E'], 'Exposed'),
                               ('I', palette['I'], 'Infectious'),
                               ('R', palette['R'], 'Recovered')]:
            ax.plot(days, hist.get(key, []), color=col, linewidth=1.8,
                    label=lbl, zorder=3)
        leg = ax.legend(fontsize=8.5, loc='upper right', framealpha=0.85,
                        facecolor=LEG_BG, edgecolor=SPINE_COL,
                        labelcolor=TICK_COL)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_ylabel("Number of People", fontsize=9, color=LABEL_COL, labelpad=4)
        charts[1] = _finalise(fig, ax, "Compartment Dynamics (S / E / I / R)")

        # ── Chart 2: Effective R(t) ───────────────────────────────
        fig, ax = _make_ax(ch_w, ch_h)
        rt_vals = hist.get('Rt', [])
        ax.plot(days, rt_vals, color=palette['Rt'], linewidth=2.0, zorder=3)
        ax.fill_between(days, rt_vals, alpha=0.13, color=palette['Rt'], zorder=2)
        ax.axhline(y=1.0, color='#FF5C5C', linestyle='--', linewidth=1.4,
                   alpha=0.8, label='Threshold  R = 1', zorder=4)
        top_rt = max(4.0, max(rt_vals) * 1.12) if rt_vals else 4.0
        ax.set_ylim(bottom=0, top=top_rt)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        leg = ax.legend(fontsize=8.5, framealpha=0.85,
                        facecolor=LEG_BG, edgecolor=SPINE_COL,
                        labelcolor=TICK_COL)
        ax.set_ylabel("Reproduction Number", fontsize=9, color=LABEL_COL, labelpad=4)
        charts[2] = _finalise(fig, ax, "Effective Reproduction Number  R(t)")

        # ── Chart 3: Daily New Infections ────────────────────────
        fig, ax = _make_ax(ch_w, ch_h)
        ni_vals = hist.get('NewInf', [])
        ax.plot(days, ni_vals, color=palette['NewInf'], linewidth=2.0, zorder=3)
        ax.fill_between(days, ni_vals, alpha=0.18, color=palette['NewInf'], zorder=2)
        ax.set_ylim(bottom=0,
                    top=max(1, max(ni_vals) * 1.12) if ni_vals else 1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_ylabel("New Cases per Day", fontsize=9, color=LABEL_COL, labelpad=4)
        charts[3] = _finalise(fig, ax, "Daily New Infections  (Epidemic Curve)")

        # ── Chart 4: ML Transmission Risk ────────────────────────
        fig, ax = _make_ax(ch_w, ch_h)
        risk_vals = hist.get('Risk', [])
        ax.plot(days, risk_vals, color=palette['Risk'], linewidth=2.0, zorder=3)
        ax.fill_between(days, risk_vals, alpha=0.14, color=palette['Risk'], zorder=2)
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.set_ylabel("Transmission Risk", fontsize=9, color=LABEL_COL, labelpad=4)
        charts[4] = _finalise(fig, ax, "ML-Predicted Transmission Risk")

        return charts

    def _draw_final_metrics(self):
        """Full-window tabbed simulation report — dark mode.
        Layout: tall header → KPI row → (sidebar | chart-top + metrics/interp side-by-side)
        → conclusion strip."""

        # ── One-time setup ──────────────────────────────────────────
        if not self.metrics_printed:
            self.metrics_printed   = True
            self._report_metrics   = self.engine.get_final_metrics()
            self._report_generator = SimulationReportGenerator(
                self._report_metrics, self.config)
            self._report_generator.print_console_report()
            self._report_ui_data   = self._report_generator.get_ui_sections()
            self._report_charts    = self._build_report_charts()

        metrics = self._report_metrics
        if metrics is None or self._report_ui_data is None:
            return

        ui   = self._report_ui_data
        kpis = ui["kpis"]
        secs = ui["sections"]
        conc = ui["conclusion"]

        if self._active_report_tab >= len(secs):
            self._active_report_tab = 0

        s      = self.ui_scale
        W      = self.width
        H      = self.height
        mx, my = pygame.mouse.get_pos()

        # ── Dark-mode palette ─────────────────────────────────────
        C_BG        = (10,  13,  25)    # page bg
        C_HDR       = (14,  17,  34)    # header panel
        C_HDR2      = (18,  22,  44)    # header lower section
        C_SIDEBAR   = (13,  16,  32)    # sidebar bg
        C_SIDE_ACT  = (22,  28,  55)    # active tab
        C_SIDE_HOV  = (18,  22,  44)    # hover tab
        C_CONTENT   = (10,  13,  25)    # content bg
        C_CARD      = (16,  20,  40)    # card bg
        C_ROW_A     = (18,  23,  44)    # table row even
        C_ROW_B     = (14,  18,  36)    # table row odd
        C_ROW_HOV   = (28,  36,  68)    # hovered row
        C_TBL_HDR   = (20,  26,  54)    # table header row
        C_CONCL_BG  = (13,  16,  32)    # conclusion strip
        C_BORDER    = (38,  46,  86)    # borders
        C_SEP       = (28,  34,  64)    # separators
        C_TEAL      = (78,  205, 196)   # primary accent
        C_TEAL_DIM  = (50,  140, 134)   # dimmed teal
        C_TEXT      = (224, 228, 248)   # primary text (bright)
        C_DIM       = (175, 180, 198)   # secondary text — brighter, more neutral white
        C_MID       = (205, 210, 222)   # medium text — brighter, more neutral white
        C_GREEN     = (72,  210, 130)
        C_YELLOW    = (255, 200, 70)
        C_RED       = (255,  88,  88)
        C_GREY      = (108, 118, 158)

        def badge_col(lvl):
            return {"green": C_GREEN, "yellow": C_YELLOW, "red": C_RED,
                    "grey": C_GREY, "blue": C_TEAL}.get(lvl, C_GREY)

        def badge_bg(lvl):
            return {"green": (18, 58, 35), "yellow": (58, 44, 8),
                    "red":   (58, 16, 16), "grey":   (28, 32, 58),
                    "blue":  (12, 54, 58)}.get(lvl, (28, 32, 58))

        # ── Fonts (larger for readability) ───────────────────────
        import re as _re
        fBig   = pygame.font.SysFont("Segoe UI Semibold", max(22, int(28 * s)))  # main title
        fSub   = pygame.font.SysFont("Segoe UI Semibold", max(15, int(19 * s)))  # scenario/disease/pop
        fTitle = pygame.font.SysFont("Segoe UI Semibold", max(15, int(19 * s)))  # section titles
        fKpiV  = pygame.font.SysFont("Segoe UI Semibold", max(20, int(25 * s)))  # KPI values
        fKpiL  = pygame.font.SysFont("Segoe UI Semibold", max(12, int(14 * s)))  # KPI metric name label
        fKpiD  = pygame.font.SysFont("Segoe UI", max(11, int(12 * s)))           # KPI description
        fInterp= pygame.font.SysFont("Segoe UI", max(14, int(17 * s)))           # interpretation
        fInterpB=pygame.font.SysFont("Segoe UI Semibold", max(14, int(17 * s))) # interpretation bold/nums
        fLabel = pygame.font.SysFont("Segoe UI", max(13, int(15 * s)))           # metric labels
        fValue = pygame.font.SysFont("Segoe UI Semibold", max(13, int(15 * s)))  # metric values (bold)
        fPill  = pygame.font.SysFont("Segoe UI Semibold", max(10, int(12 * s)))  # pill text
        fTab   = pygame.font.SysFont("Segoe UI", max(13, int(15 * s)))           # tab labels
        fConc  = pygame.font.SysFont("Segoe UI", max(14, int(16 * s)))           # conclusion body
        fConcB = pygame.font.SysFont("Segoe UI Semibold", max(14, int(16 * s)))  # conclusion numbers bold
        fConcH = pygame.font.SysFont("Segoe UI Semibold", max(15, int(17 * s)))  # conclusion header
        # Definitions & Formulas section — dedicated, larger fonts for readability
        fDefSH = pygame.font.SysFont("Segoe UI Semibold", max(13, int(15 * s)))  # sub-header: KEY TERMS / FORMULAS USED
        fDefT  = pygame.font.SysFont("Segoe UI Semibold", max(15, int(17 * s)))  # term / formula name
        fDefD  = pygame.font.SysFont("Segoe UI",          max(13, int(15 * s)))  # definition / formula body text

        # KPI descriptions — brief epidemiological meaning of each metric
        _KPI_DESCS = {
            "Total Infected":   "Cumulative individuals infected over the entire epidemic.",
            "Attack Rate":      "Proportion of the population that became infected.",
            "Basic R\u2080":    "Avg. secondary cases per seed in a fully susceptible population.",
            "Peak Infectious":  "Maximum number simultaneously infectious at any single day.",
            "Epidemic Duration":"Total simulation days from outbreak start to end.",
            "Herd Immunity":    "Day Rt fell below 1.0 — sustained transmission ceased.",
        }

        def blit_rich(surf, fn, fb, text, x, y, c_base, c_num, max_w=99999):
            """Render a text string with numeric/% tokens in c_num, rest in c_base.
            Clips tokens that would overflow max_w rather than silently dropping them."""
            tokens = _re.split(r'(\b\d[\d,\.]*(?:[%]|\s?days?|\s?gens?)?)', text)
            cx = x
            for tok in tokens:
                if not tok:
                    continue
                is_num = bool(_re.match(r'^\d[\d,\.]*', tok))
                sf = fb.render(tok, True, c_num if is_num else c_base)
                remaining = x + max_w - cx
                if remaining <= 2:
                    break
                if sf.get_width() > remaining:
                    sf = pygame.transform.scale(sf, (remaining, sf.get_height()))
                surf.blit(sf, (cx, y))
                cx += sf.get_width()

        def draw_pill(surf, x, y, w, h, text, fg, bg, radius=5):
            ps = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(ps, (*bg, 255), (0, 0, w, h), border_radius=radius)
            pygame.draw.rect(ps, (*fg, 160), (0, 0, w, h), 1, border_radius=radius)
            lbl = fPill.render(text, True, fg)
            ps.blit(lbl, ((w - lbl.get_width()) // 2, (h - lbl.get_height()) // 2))
            surf.blit(ps, (x, y))

        def wrap_text(font, text, max_w):
            words = text.split()
            lines, cur = [], []
            for w_ in words:
                test = " ".join(cur + [w_])
                if font.size(test)[0] > max_w:
                    if cur:
                        lines.append(" ".join(cur))
                    cur = [w_]
                else:
                    cur.append(w_)
            if cur:
                lines.append(" ".join(cur))
            return lines or [""]

        # ────────────────────────────────────────────────────────────
        #  PAGE BACKGROUND
        # ────────────────────────────────────────────────────────────
        self.screen.fill(C_BG)

        # ────────────────────────────────────────────────────────────
        #  HEADER — two-tier: title row + scenario/disease/pop row
        # ────────────────────────────────────────────────────────────
        TITLE_ROW_H = max(42, int(50 * s))
        META_ROW_H  = max(38, int(46 * s))
        HDR_H       = TITLE_ROW_H + META_ROW_H

        # Top title strip
        pygame.draw.rect(self.screen, C_HDR, (0, 0, W, TITLE_ROW_H))
        # Teal left accent bar
        pygame.draw.rect(self.screen, C_TEAL,
                         (0, 0, max(5, int(6 * s)), HDR_H))

        # "Simulation Report" — centered, largest font
        title_surf = fBig.render("ML-SEIR  Simulation Report", True, C_TEXT)
        self.screen.blit(title_surf,
                         ((W - title_surf.get_width()) // 2,
                          (TITLE_ROW_H - title_surf.get_height()) // 2))

        # Action buttons in top-right corner of title strip
        BTN_W   = max(104, int(118 * s))
        BTN_H   = max(26, int(30 * s))
        BTN_GAP = int(8 * s)
        exit_r  = pygame.Rect(W - BTN_W - int(12*s),
                              (TITLE_ROW_H - BTN_H) // 2, BTN_W, BTN_H)
        save_r  = pygame.Rect(exit_r.left - BTN_W - BTN_GAP,
                              (TITLE_ROW_H - BTN_H) // 2, BTN_W, BTN_H)
        self.buttons["save_btn"] = save_r
        self.buttons["exit_btn"] = exit_r

        sc = (24, 185, 176) if save_r.collidepoint(mx, my) else C_TEAL_DIM
        pygame.draw.rect(self.screen, sc, save_r, border_radius=6)
        st = fKpiL.render("Save Report", True, (255, 255, 255))
        self.screen.blit(st, st.get_rect(center=save_r.center))

        ec = (220, 55, 55) if exit_r.collidepoint(mx, my) else (160, 25, 25)
        pygame.draw.rect(self.screen, ec, exit_r, border_radius=6)
        et = fKpiL.render("Exit", True, (255, 255, 255))
        self.screen.blit(et, et.get_rect(center=exit_r.center))

        # Bottom meta strip — scenario · disease · population, centered, bold
        pygame.draw.rect(self.screen, C_HDR2, (0, TITLE_ROW_H, W, META_ROW_H))
        pygame.draw.line(self.screen, C_BORDER,
                         (0, TITLE_ROW_H), (W, TITLE_ROW_H))
        pygame.draw.line(self.screen, C_BORDER,
                         (0, HDR_H - 1), (W, HDR_H - 1))

        scenario_str = str(self.config.get('scenario', 'Unknown Scenario'))
        disease_str  = str(self.config.get('disease_type', 'Unknown Disease'))
        pop_str      = f"Population: {self.config.get('population_size', '?')}"

        sep_surf = fSub.render("  |  ", True, C_TEAL_DIM)
        sc_surf  = fSub.render(scenario_str, True, C_TEAL)
        di_surf  = fSub.render(disease_str,  True, C_YELLOW if True else C_TEXT)
        po_surf  = fSub.render(pop_str,      True, C_MID)

        fYellow  = (255, 200, 70)
        di_surf  = fSub.render(disease_str, True, fYellow)

        total_meta_w = (sc_surf.get_width() + sep_surf.get_width() * 2 +
                        di_surf.get_width() + po_surf.get_width())
        mx0 = (W - total_meta_w) // 2
        my0 = TITLE_ROW_H + (META_ROW_H - sc_surf.get_height()) // 2

        self.screen.blit(sc_surf,  (mx0, my0))
        mx0 += sc_surf.get_width()
        self.screen.blit(sep_surf, (mx0, my0))
        mx0 += sep_surf.get_width()
        self.screen.blit(di_surf,  (mx0, my0))
        mx0 += di_surf.get_width()
        self.screen.blit(sep_surf, (mx0, my0))
        mx0 += sep_surf.get_width()
        self.screen.blit(po_surf,  (mx0, my0))

        # ────────────────────────────────────────────────────────────
        #  KPI HERO ROW  — no icons, value + label + description
        # ────────────────────────────────────────────────────────────
        KPI_H   = max(108, int(124 * s))   # taller to fit description
        KPI_Y   = HDR_H
        KPI_PAD = int(7 * s)
        n_kpis  = len(kpis)
        card_w  = (W - KPI_PAD * (n_kpis + 1)) // n_kpis

        pygame.draw.rect(self.screen, C_BG, (0, KPI_Y, W, KPI_H))

        for ci, kpi in enumerate(kpis):
            kx  = KPI_PAD + ci * (card_w + KPI_PAD)
            ky  = KPI_Y + KPI_PAD
            kh  = KPI_H - KPI_PAD * 2
            bc  = badge_col(kpi["badge_level"])
            bbg = badge_bg(kpi["badge_level"])

            pygame.draw.rect(self.screen, C_CARD, (kx, ky, card_w, kh), border_radius=8)
            pygame.draw.rect(self.screen, C_BORDER, (kx, ky, card_w, kh), 1, border_radius=8)
            # Colored left stripe (no icon, just a thin accent bar)
            stripe_w = max(4, int(5 * s))
            pygame.draw.rect(self.screen, bc,
                             (kx, ky, stripe_w, kh), border_radius=3)

            if pygame.Rect(kx, ky, card_w, kh).collidepoint(mx, my):
                hs = pygame.Surface((card_w, kh), pygame.SRCALPHA)
                hs.fill((*bc, 18))
                self.screen.blit(hs, (kx, ky))

            text_x   = kx + stripe_w + int(10 * s)
            clip_w   = card_w - stripe_w - int(18 * s)
            cur_y    = ky + int(8 * s)

            # Value (large bold) — clipped to card width
            val_lbl = fKpiV.render(kpi["value_str"], True, C_TEXT)
            if val_lbl.get_width() > clip_w:
                val_lbl = pygame.transform.scale(val_lbl, (clip_w, val_lbl.get_height()))
            self.screen.blit(val_lbl, (text_x, cur_y))
            cur_y += val_lbl.get_height() + int(3 * s)

            # Metric name label (semibold, dimmed)
            lab_lbl = fKpiL.render(kpi["label"], True, bc)
            if lab_lbl.get_width() > clip_w:
                lab_lbl = pygame.transform.scale(lab_lbl, (clip_w, lab_lbl.get_height()))
            self.screen.blit(lab_lbl, (text_x, cur_y))
            cur_y += lab_lbl.get_height() + int(5 * s)

            # Description text — wrap to card width, rendered in C_DIM
            desc_raw  = _KPI_DESCS.get(kpi["label"], "")
            desc_words = desc_raw.split()
            desc_lines: list[str] = []
            cur_line: list[str] = []
            for dw in desc_words:
                test_line = " ".join(cur_line + [dw])
                if fKpiD.size(test_line)[0] <= clip_w:
                    cur_line.append(dw)
                else:
                    if cur_line:
                        desc_lines.append(" ".join(cur_line))
                    cur_line = [dw]
            if cur_line:
                desc_lines.append(" ".join(cur_line))
            desc_line_h = fKpiD.get_height() + int(2 * s)
            # Only draw lines that fit inside the card
            for dl in desc_lines:
                if cur_y + desc_line_h > ky + kh - int(4*s):
                    break
                dl_surf = fKpiD.render(dl, True, C_DIM)
                self.screen.blit(dl_surf, (text_x, cur_y))
                cur_y += desc_line_h

        # ────────────────────────────────────────────────────────────
        #  LAYOUT AREAS
        # ────────────────────────────────────────────────────────────
        BODY_Y    = KPI_Y + KPI_H
        SIDEBAR_W = max(210, int(248 * s))  # wider to fit full tab titles
        CONCL_H   = max(110, int(130 * s))  # taller conclusion strip
        BODY_H    = H - BODY_Y - CONCL_H
        CONT_X    = SIDEBAR_W
        CONT_W    = W - SIDEBAR_W

        # ────────────────────────────────────────────────────────────
        #  LEFT SIDEBAR TABS
        # ────────────────────────────────────────────────────────────
        pygame.draw.rect(self.screen, C_SIDEBAR, (0, BODY_Y, SIDEBAR_W, BODY_H))
        pygame.draw.line(self.screen, C_BORDER,
                         (SIDEBAR_W, BODY_Y), (SIDEBAR_W, BODY_Y + BODY_H))

        TAB_H     = max(44, int(50 * s))
        tab_rects: list[pygame.Rect] = []

        for ti, sec in enumerate(secs):
            ty = BODY_Y + ti * TAB_H
            tr = pygame.Rect(0, ty, SIDEBAR_W, TAB_H)
            tab_rects.append(tr)

            is_active = (ti == self._active_report_tab)
            is_hover  = tr.collidepoint(mx, my) and not is_active

            row_col = (C_SIDE_ACT if is_active
                       else C_SIDE_HOV if is_hover
                       else C_SIDEBAR)
            pygame.draw.rect(self.screen, row_col, tr)

            # Active / hover left accent
            acc_w = max(4, int(5 * s))
            if is_active:
                pygame.draw.rect(self.screen, C_TEAL,
                                 (0, ty + 5, acc_w, TAB_H - 10), border_radius=2)
            elif is_hover:
                ov = pygame.Surface((acc_w, TAB_H - 10), pygame.SRCALPHA)
                ov.fill((*C_TEAL, 100))
                self.screen.blit(ov, (0, ty + 5))

            pygame.draw.line(self.screen, C_SEP,
                             (acc_w + int(6*s), ty + TAB_H - 1),
                             (SIDEBAR_W - int(8*s), ty + TAB_H - 1))

            # Icon bubble
            icon_r  = max(11, int(13 * s))
            icon_cx = acc_w + int(14*s) + icon_r
            icon_cy = ty + TAB_H // 2

            pygame.draw.circle(self.screen, badge_bg(sec["badge_level"]),
                               (icon_cx, icon_cy), icon_r)
            pygame.draw.circle(self.screen, badge_col(sec["badge_level"]),
                               (icon_cx, icon_cy), icon_r, 1)
            ilbl = pygame.font.SysFont("Segoe UI Semibold", max(8, int(9*s))).render(
                sec["icon_label"], True, badge_col(sec["badge_level"]))
            self.screen.blit(ilbl, (icon_cx - ilbl.get_width()//2,
                                    icon_cy - ilbl.get_height()//2))

            # Tab title — render full title; only truncate if genuinely too wide
            title_col = C_TEXT if is_active else C_DIM
            tx   = icon_cx + icon_r + int(8*s)
            tmax = SIDEBAR_W - tx - int(8*s)
            tstr = sec["title"]
            while fTab.size(tstr)[0] > tmax and len(tstr) > 5:
                tstr = tstr[:-1]
            if len(tstr) < len(sec["title"]):
                tstr = tstr.rstrip() + "…"
            tlbl = fTab.render(tstr, True, title_col)
            self.screen.blit(tlbl, (tx, icon_cy - tlbl.get_height()//2))

        self._report_tab_rects = tab_rects

        # ────────────────────────────────────────────────────────────
        #  CONTENT AREA — off-screen surface, scrollable
        #  Layout per tab:
        #    1. Section title bar   (full width)
        #    2. Chart panel         (full width, if chart exists)
        #    3. Compartment bar     (if compartments tab)
        #    4. Side-by-side:  LEFT = Metrics table | RIGHT = Interpretation
        # ────────────────────────────────────────────────────────────
        pygame.draw.rect(self.screen, C_CONTENT, (CONT_X, BODY_Y, CONT_W, BODY_H))

        sec      = secs[self._active_report_tab]
        bc       = badge_col(sec["badge_level"])
        bbg      = badge_bg(sec["badge_level"])
        IPAD     = max(12, int(14 * s))
        CARD_RAD = 8

        # Off-screen buffer (tall enough for all content)
        csuf = pygame.Surface((CONT_W, 10000), pygame.SRCALPHA)
        csuf.fill((0, 0, 0, 0))
        cy_c = int(8 * s)

        # ── 1. Section title bar ─────────────────────────────────
        ST_H = max(38, int(44 * s))
        pygame.draw.rect(csuf, C_CARD, (0, cy_c, CONT_W, ST_H))
        pygame.draw.rect(csuf, bc, (0, cy_c, max(5, int(6*s)), ST_H))
        pygame.draw.line(csuf, C_SEP, (0, cy_c + ST_H - 1), (CONT_W, cy_c + ST_H - 1))

        st_lbl = fTitle.render(sec["title"], True, C_TEXT)
        csuf.blit(st_lbl, (max(5, int(6*s)) + int(12*s),
                           cy_c + (ST_H - st_lbl.get_height()) // 2))

        bshort = sec.get("badge_short", "")
        if bshort:
            pw_b = fPill.size(bshort)[0] + int(14*s)
            ph_b = fPill.get_height() + int(6*s)
            draw_pill(csuf, CONT_W - pw_b - int(14*s),
                      cy_c + (ST_H - ph_b)//2, pw_b, ph_b, bshort, bc, bbg)
        cy_c += ST_H + int(8 * s)

        # ── 2. Chart panel (full content width) ──────────────────
        subplot_idx = sec.get("chart_subplot")
        chart_surf  = (self._report_charts.get(subplot_idx)
                       if subplot_idx is not None else None)

        if chart_surf is not None:
            orig_w, orig_h = chart_surf.get_size()
            disp_w = CONT_W - IPAD * 2
            # Maintain aspect ratio, max height = 260px scaled
            max_ch = max(180, int(260 * s))
            disp_h = int(orig_h * disp_w / orig_w) if orig_w else max_ch
            disp_h = min(disp_h, max_ch)  # cap height for balance

            scaled = pygame.transform.smoothscale(chart_surf, (disp_w, disp_h))
            # Card frame
            frm_pad = int(4 * s)
            pygame.draw.rect(csuf, C_CARD,
                             (IPAD - frm_pad, cy_c - frm_pad,
                              disp_w + frm_pad*2, disp_h + frm_pad*2),
                             border_radius=CARD_RAD)
            pygame.draw.rect(csuf, C_BORDER,
                             (IPAD - frm_pad, cy_c - frm_pad,
                              disp_w + frm_pad*2, disp_h + frm_pad*2),
                             1, border_radius=CARD_RAD)
            csuf.blit(scaled, (IPAD, cy_c))
            cy_c += disp_h + frm_pad * 2 + int(10 * s)

        # ── 3. Compartment stacked bar (compartments tab only) ────
        if sec["id"] == "compartments":
            fS2 = metrics.get('final_S', 0)
            fE2 = metrics.get('final_E', 0)
            fI2 = metrics.get('final_I', 0)
            fR2 = metrics.get('final_R', 0)
            tp2 = max(1, fS2 + fE2 + fI2 + fR2)
            SB_H = max(22, int(26 * s))
            SB_W = CONT_W - IPAD * 2
            # Bar
            pygame.draw.rect(csuf, C_SEP, (IPAD, cy_c, SB_W, SB_H), border_radius=6)
            bx_s = IPAD
            for _, cnt_, col_ in [("S", fS2, STATE_COLORS['S']),
                                   ("E", fE2, STATE_COLORS['E']),
                                   ("I", fI2, STATE_COLORS['I']),
                                   ("R", fR2, STATE_COLORS['R'])]:
                sw_ = int((cnt_ / tp2) * SB_W)
                if sw_ > 0:
                    pygame.draw.rect(csuf, col_, (bx_s, cy_c, sw_, SB_H))
                    bx_s += sw_
            pygame.draw.rect(csuf, C_BORDER, (IPAD, cy_c, SB_W, SB_H), 1, border_radius=6)
            cy_c += SB_H + int(6 * s)
            # Legend inline
            lx_ = IPAD
            for lbl_, cnt_, col_ in [("S", fS2, STATE_COLORS['S']),
                                     ("E", fE2, STATE_COLORS['E']),
                                     ("I", fI2, STATE_COLORS['I']),
                                     ("R", fR2, STATE_COLORS['R'])]:
                dr = max(5, int(6*s))
                pygame.draw.circle(csuf, col_, (lx_ + dr, cy_c + dr), dr)
                lg = fLabel.render(f"{lbl_}: {cnt_} ({cnt_/tp2*100:.1f}%)",
                                   True, C_TEXT)
                csuf.blit(lg, (lx_ + dr*2 + 4, cy_c + dr - lg.get_height()//2))
                lx_ += lg.get_width() + dr*2 + int(14*s)
            cy_c += int(28 * s) + int(8 * s)

        # ── 4. Side-by-side: Metrics (left) | Interpretation (right) ──
        GAP       = int(10 * s)
        HALF_W    = (CONT_W - IPAD * 2 - GAP) // 2
        LEFT_X    = IPAD
        RIGHT_X   = IPAD + HALF_W + GAP
        side_top  = cy_c

        # ── RIGHT: Interpretation card ────────────────────────────
        interp1 = sec.get("interpretation", "")
        interp2 = sec.get("second_interp", "") or ""
        # Use the bold (semibold) font for wrapping — it is slightly wider than the
        # regular font, so wrapping to its width guarantees no line ever overflows
        # when blit_rich renders numbers in the semibold face.
        wrap_w  = HALF_W - int(34*s)   # extra buffer prevents right-edge squeezing

        i1_lines = wrap_text(fInterpB, interp1, wrap_w) if interp1 else []
        i2_lines = wrap_text(fInterpB, interp2, wrap_w) if interp2 else []
        IL_H     = fInterp.get_height() + int(2 * s)

        # Section header label
        ihdr_lbl = fConcH.render("Interpretation", True, bc)
        interp_inner_h = (ihdr_lbl.get_height() + int(8*s)
                          + len(i1_lines) * IL_H
                          + (int(8*s) + len(i2_lines) * IL_H if i2_lines else 0))
        interp_card_h  = interp_inner_h + int(20*s)   # top+bottom padding

        # Card
        pygame.draw.rect(csuf, C_CARD,
                         (RIGHT_X, side_top, HALF_W, interp_card_h),
                         border_radius=CARD_RAD)
        pygame.draw.rect(csuf, C_BORDER,
                         (RIGHT_X, side_top, HALF_W, interp_card_h),
                         1, border_radius=CARD_RAD)
        # Left accent stripe
        pygame.draw.rect(csuf, bc,
                         (RIGHT_X, side_top, max(4, int(5*s)), interp_card_h),
                         border_radius=3)

        interp_txt_x = RIGHT_X + max(4, int(5*s)) + int(10*s)
        iy = side_top + int(10*s)
        csuf.blit(ihdr_lbl, (interp_txt_x, iy))
        iy += ihdr_lbl.get_height() + int(8*s)

        # Rich-render each line: numbers/percentages highlighted in C_YELLOW
        for ln in i1_lines:
            blit_rich(csuf, fInterp, fInterpB, ln,
                      interp_txt_x, iy, C_TEXT, C_YELLOW, max_w=wrap_w)
            iy += IL_H

        if i2_lines:
            iy += int(3*s)
            for ln in i2_lines:
                blit_rich(csuf, fInterp, fInterpB, ln,
                          interp_txt_x, iy, C_MID, C_TEAL, max_w=wrap_w)
                iy += IL_H

        # ── LEFT: Metrics table ───────────────────────────────────
        # Table header row
        TBL_H = max(28, int(32 * s))
        pygame.draw.rect(csuf, C_TBL_HDR,
                         (LEFT_X, side_top, HALF_W, TBL_H), border_radius=6)
        pygame.draw.rect(csuf, C_BORDER,
                         (LEFT_X, side_top, HALF_W, TBL_H), 1, border_radius=6)

        # Column positions — fixed right edges so header aligns with cell content
        PILL_COL_W = max(50, int(56 * s))           # badge pill column width
        VAL_COL_W  = max(90, int(105 * s))           # value column width
        RIGHT_EDGE = LEFT_X + HALF_W - int(6*s)      # rightmost drawable pixel
        PIL_COL_X  = RIGHT_EDGE - PILL_COL_W         # pill column left edge
        VAL_COL_X  = PIL_COL_X - VAL_COL_W - int(4*s)  # value column left edge
        LBL_COL_X  = LEFT_X + int(8*s)               # label column left edge

        hm = fConcH.render("Metric", True, C_TEAL)
        hv = fConcH.render("Value",  True, C_TEAL)
        hl = fConcH.render("Lvl",    True, C_TEAL)
        hdr_cy = side_top + (TBL_H - hm.get_height()) // 2
        csuf.blit(hm, (LBL_COL_X, hdr_cy))
        # Right-align "Value" header to match right-aligned cell values
        csuf.blit(hv, (VAL_COL_X + VAL_COL_W - hv.get_width(), hdr_cy))
        csuf.blit(hl, (PIL_COL_X, hdr_cy))

        ROW_H    = max(30, int(34 * s))
        tbl_y    = side_top + TBL_H
        hover_in = (CONT_X <= mx < CONT_X + CONT_W and BODY_Y <= my < BODY_Y + BODY_H)
        hover_ly = my - BODY_Y + self._report_scroll_y

        for ri, row in enumerate(sec["metrics"]):
            rh    = ROW_H
            r_bg  = C_ROW_A if ri % 2 == 0 else C_ROW_B
            if hover_in and tbl_y - 2 <= hover_ly < tbl_y + rh:
                r_bg = C_ROW_HOV
            pygame.draw.rect(csuf, r_bg, (LEFT_X, tbl_y, HALF_W, rh))

            # Metric label — clip via subsurface (no distortion)
            lbl_max = VAL_COL_X - LBL_COL_X - int(6*s)
            lbl_s   = fLabel.render(row["label"], True, C_DIM)
            if lbl_s.get_width() > lbl_max:
                lbl_s = lbl_s.subsurface((0, 0, lbl_max, lbl_s.get_height()))
            csuf.blit(lbl_s, (LBL_COL_X, tbl_y + (ROW_H - lbl_s.get_height())//2))

            # Value — bold, right-aligned; clip via subsurface if too wide
            val_s   = fValue.render(row["value_str"], True, C_TEXT)
            v_avail = VAL_COL_W - int(4*s)
            vx_     = VAL_COL_X + VAL_COL_W - val_s.get_width() - int(4*s)
            if val_s.get_width() > v_avail:
                val_s = val_s.subsurface((0, 0, v_avail, val_s.get_height()))
                vx_   = VAL_COL_X
            csuf.blit(val_s, (vx_, tbl_y + (ROW_H - val_s.get_height())//2))

            # Level pill — always shown for every row (grey "N/A" when no classification)
            BMAP  = {"green": "LOW", "yellow": "MOD", "red": "HIGH",
                     "grey": "N/A", "blue": "INFO"}
            blvl_ = row.get("badge_level") or "grey"
            bw_   = BMAP.get(blvl_, "N/A")
            bfc_  = badge_col(blvl_)
            bbg_  = badge_bg(blvl_)
            bpw_  = min(fPill.size(bw_)[0] + int(10*s), PILL_COL_W - int(4*s))
            bph_  = fPill.get_height() + int(4*s)
            draw_pill(csuf, PIL_COL_X, tbl_y + (ROW_H - bph_)//2,
                      bpw_, bph_, bw_, bfc_, bbg_)

            tbl_y += ROW_H

            pygame.draw.line(csuf, C_SEP,
                             (LEFT_X, tbl_y), (LEFT_X + HALF_W, tbl_y))

        # Outer border for metrics block
        metrics_block_h = tbl_y - side_top
        pygame.draw.rect(csuf, C_BORDER,
                         (LEFT_X, side_top, HALF_W, metrics_block_h), 1,
                         border_radius=3)

        # Advance cy_c past whichever side is taller
        cy_c = max(side_top + interp_card_h, tbl_y) + int(12 * s)

        # ── 5. Model Definitions & Formulas ──────────────────────────────────
        # Tab-specific glossary: human-readable terms + the exact formulas used
        _SEC_DEFS: dict = {
            "summary": {
                "terms": [
                    ("Index Case (Seed)",
                     "The first infected person(s) manually placed into the simulation to start the outbreak. "
                     "In real outbreaks, the index case is the first identified patient. All subsequent spread "
                     "originates from these seeds."),
                    ("Secondary Case",
                     "Any new infection that happened because an already-infected person spread it to a healthy "
                     "person — as opposed to the original seeds. The total secondary case count tells us how "
                     "much the disease propagated on its own beyond the initial seeds."),
                    ("Attack Rate",
                     "The percentage of the entire population that became infected at any point. An attack rate "
                     "of 70% means 7 out of every 10 people were infected. High attack rates indicate the "
                     "disease spread widely and was difficult to contain."),
                    ("Never Infected",
                     "People who remained Susceptible from start to finish — they were never close enough to "
                     "an infectious person, or contact did not result in transmission. A large never-infected "
                     "group indicates the disease was contained or spread slowly."),
                ],
                "formulas": [
                    ("Attack Rate",
                     "Total Infected ÷ N × 100%   (N = total population)"),
                    ("Secondary Cases",
                     "Total Infected − initial_infected   (subtract seed cases)"),
                    ("Never Infected",
                     "N − Total Infected   (final Susceptible count at simulation end)"),
                ],
            },
            "reproduction": {
                "terms": [
                    ("R₀  —  Basic Reproduction Number",
                     "The average number of new infections one person generates when placed into a "
                     "completely healthy, unprotected population. R₀ is fixed by the disease biology "
                     "and the parameters you set. R₀ = 3 means each initial case starts chains of 3 "
                     "new infections."),
                    ("Rₜ  —  Effective Reproduction Number",
                     "The real-time, live spread rate — recalculated every simulation day. Unlike R₀, "
                     "Rₜ falls as more people recover and become immune, because fewer healthy targets "
                     "remain. It is the single most important number for tracking whether an epidemic "
                     "is growing or shrinking."),
                    ("R = 1  —  Critical Threshold",
                     "The boundary between growth and decline. Above 1: each person infects more than "
                     "one other and cases multiply. Below 1: infections die off faster than they are "
                     "created. Exactly 1 is a plateau — the same case count each day."),
                    ("Herd Immunity Day",
                     "The day Rₜ first dropped and stayed below 1.0 because enough people had recovered "
                     "and become immune to block most transmission chains. After this point the epidemic "
                     "cannot sustain itself, even without any change in behavior."),
                ],
                "formulas": [
                    ("R₀",
                     "Σ secondary_infections(seed_agent) ÷ number_of_seeds"),
                    ("Rₜ  (approximation)",
                     "R₀ × ( S(t) ÷ N )     S(t) = susceptible on day t,  N = total population"),
                    ("Herd Immunity Threshold",
                     "h = 1 − (1 ÷ R₀)     e.g. R₀ = 4  →  75% immune needed to halt spread"),
                ],
            },
            "transmission": {
                "terms": [
                    ("Generation Time",
                     "How long it takes from when one person is infected to when they infect the next "
                     "person. Short generation times (2–3 days) mean the epidemic accelerates fast "
                     "because new infections are produced rapidly. Longer times slow the overall "
                     "epidemic velocity even if R₀ is high."),
                    ("Serial Interval",
                     "The time between when the source patient shows symptoms and when the person they "
                     "infected shows symptoms. Close to generation time but measured from symptom onset "
                     "rather than infection. Public health teams use this to time contact tracing "
                     "interventions."),
                    ("Incubation Period  (E → I)",
                     "The silent phase after a person is infected but before they become contagious. "
                     "During this window the person is in the Exposed (E) state — infected but not "
                     "yet spreading. Long incubation periods make outbreaks harder to detect early "
                     "because people don\'t know they are carrying the disease."),
                    ("Transmission Chain Depth",
                     "The length of the longest unbroken person-to-person spread chain. A depth of 1 "
                     "means the seed infected someone directly. A depth of 10 means the disease passed "
                     "through 10 successive people. Deep chains indicate sustained community "
                     "transmission long after the seeds were removed."),
                ],
                "formulas": [
                    ("Generation Time",
                     "mean( day_infected(child) − day_infected(parent) )   all parent–child pairs"),
                    ("Serial Interval",
                     "mean( day_entered_I(case) − day_entered_I(source) )   onset = entering I state"),
                    ("Incubation Period",
                     "mean( day_entered_I − day_entered_E )   per agent, actual observed duration"),
                ],
            },
            "superspreader": {
                "terms": [
                    ("Super-Spreader",
                     "An individual who infects far more people than the typical infected person. "
                     "Super-spreader events can drive a large fraction of an entire outbreak on their "
                     "own, especially in crowded settings. They are more likely when R₀ is high and "
                     "individual contact rates vary widely."),
                    ("Secondary Attack Rate  (SAR)",
                     "The probability that a single close contact between a healthy (S) person and an "
                     "infectious (I) person results in a new infection. SAR = 0.10 means 10 out of "
                     "every 100 close contacts lead to transmission. It is a direct measure of how "
                     "easily the disease passes between two people."),
                    ("Top-20% Contribution",
                     "The share of all new infections produced by the most infectious 20% of people. "
                     "If this figure is 80%, the outbreak follows an \"80/20 rule\" — a hallmark of "
                     "super-spreader-driven epidemics. Targeted isolation of high-contact individuals "
                     "can dramatically cut transmission in such cases."),
                    ("Mean Secondary Cases",
                     "On average, how many people each infectious agent infected during their "
                     "contagious period. Different from R₀ because it is measured from all agents, "
                     "not just generation-0 seeds."),
                ],
                "formulas": [
                    ("Secondary Attack Rate",
                     "(S→E events) ÷ (total S–I contacts)     lower = harder to transmit per contact"),
                    ("Top-20% Contribution",
                     "sort by infections_caused; top-20% total ÷ all infections × 100%"),
                    ("Mean Secondary Cases",
                     "Total Secondary Infections ÷ count of agents who were ever Infectious"),
                ],
            },
            "timing": {
                "terms": [
                    ("Epidemic Peak",
                     "The single day when the most people were simultaneously sick and contagious. "
                     "This is the maximum strain point on healthcare capacity — hospital beds, "
                     "ventilators, and staff are all most stretched on this day. Flattening the "
                     "curve means pushing this day later and lowering its height."),
                    ("Peak Incidence",
                     "The day on which the highest number of new infections was recorded. Peak "
                     "incidence occurs slightly before the epidemic peak, because newly infected "
                     "people take some time to become contagious. Rising incidence is the first "
                     "warning sign of an accelerating outbreak."),
                    ("Doubling Time",
                     "How many days it took for the total cumulative infection count to double "
                     "during the fastest growth phase. A 3-day doubling time is alarming — cases "
                     "will be 8× higher in just 9 days. Longer doubling times give authorities "
                     "more time to mount a response."),
                    ("Active Duration",
                     "The number of continuous days during which at least one person was infectious. "
                     "This is the real epidemic window. Short active durations mean the disease "
                     "burned out quickly. Longer ones mean prolonged community spread."),
                ],
                "formulas": [
                    ("Doubling Time",
                     "ln(2) ÷ r     where r = daily exponential growth rate during fastest growth"),
                    ("Daily Growth Rate",
                     "ln( cases(t+1) ÷ cases(t) )     rolling average during growth phase"),
                    ("Avg Daily Infections",
                     "Total Infected ÷ Active Duration     infections spread evenly per active day"),
                ],
            },
            "ml_risk": {
                "terms": [
                    ("Transmission Risk Score",
                     "A number from 0 to 1 the AI model outputs each simulation frame, representing "
                     "the estimated chance that a contact between a healthy and infectious person results "
                     "in a new infection. A score of 0.25 means a 25% chance of transmission per contact. "
                     "This updates continuously as epidemic conditions change."),
                    ("Model Input Features",
                     "The four values fed into the AI at each step: (1) fraction of the population "
                     "currently infectious, (2) fraction still healthy, (3) the base transmission "
                     "severity you configured, and (4) how many simulation days have elapsed. The "
                     "model was trained on SEIR dynamics to predict transmission probability from "
                     "these signals."),
                    ("Non-linear Adaptation",
                     "Unlike a fixed infection probability, the ML model learns complex patterns — "
                     "for example, risk rises sharply as the epidemic peaks, but may fall later even "
                     "if many people are still infectious, because most contacts now involve immune "
                     "individuals rather than healthy targets."),
                    ("Risk Range",
                     "The difference between the maximum and minimum risk scores observed across the "
                     "entire simulation. A large range indicates the epidemic passed through very "
                     "different phases of intensity. A small range suggests conditions were relatively "
                     "stable throughout."),
                ],
                "formulas": [
                    ("Risk Score",
                     "seir_ml_model.predict([ I/N, S/N, severity, day ])     model = seir_ml_model.joblib"),
                    ("Infection per Contact",
                     "Bernoulli trial: infect if rand() < Risk_Score × severity     per S-I contact"),
                    ("Daily Avg Risk",
                     "mean( risk_score )     one score per simulation frame, averaged over each day"),
                ],
            },
            "activity": {
                "terms": [
                    ("Contact Event",
                     "Each simulation frame, every infectious agent\'s distance to every healthy agent "
                     "is measured. If the distance is below the transmission radius, that counts as a "
                     "contact event — one opportunity for the AI model to decide whether transmission "
                     "occurs. More contacts = more opportunities for spread."),
                    ("Agent Mobility",
                     "How many pixels an agent moves per simulation frame. Higher mobility means agents "
                     "cover more ground, encounter more people, and generate more contact events. "
                     "Mobility is reduced in Restricted scenarios and elevated near the gathering hub "
                     "in Central Gathering scenarios."),
                    ("Scenario Effect",
                     "The chosen scenario fundamentally reshapes the spatial contact structure. Restricted "
                     "(lockdown) dramatically cuts daily contacts. Central Gathering creates dense bursts "
                     "at a hub. Localized Clusters produces local outbreaks with rare cross-community "
                     "spread via traveler agents."),
                    ("S–I Contact",
                     "A contact between a Susceptible (S) person and an Infectious (I) person. Only "
                     "S–I contacts can produce a new infection — contacts between two Susceptible "
                     "people or two Recovered people are epidemiologically irrelevant."),
                ],
                "formulas": [
                    ("Contact Condition",
                     "‖ pos(S_i) − pos(I_j) ‖ < R_transmission     Euclidean distance in pixels"),
                    ("Daily Contact Count",
                     "count of (S_i, I_j) pairs satisfying contact condition, summed across all frames in a day"),
                    ("Average Mobility",
                     "mean( ‖pos(t+1) − pos(t)‖ )     per agent, averaged across all agents and days"),
                ],
            },
            "compartments": {
                "terms": [
                    ("S  —  Susceptible",
                     "Everyone starts here. A Susceptible person has no immunity and is fully "
                     "vulnerable. The S count falls every time a healthy person has a transmitting "
                     "contact with an Infectious person. Once S reaches 0, no new infections can occur."),
                    ("E  —  Exposed",
                     "A person who has been infected but whose viral load is not yet high enough to be "
                     "contagious. They feel healthy but are incubating the pathogen. The time spent in "
                     "E equals the incubation period you configured. After this time, they move to "
                     "Infectious (I). They cannot spread the disease during this phase."),
                    ("I  —  Infectious",
                     "Actively sick and contagious. Each day, an Infectious person may spread to any "
                     "Susceptible person they contact. The duration in I equals the infectious duration "
                     "you configured. This is the phase that drives the epidemic — reducing it (via "
                     "isolation or treatment) is the most effective intervention."),
                    ("R  —  Recovered",
                     "Fully recovered and now immune. They cannot be infected again in this simulation. "
                     "Each person who moves from I to R removes a potential source of spread. As R "
                     "grows, herd immunity builds and Rₜ falls. The simulation assumes permanent "
                     "recovery immunity (no second infections)."),
                ],
                "formulas": [
                    ("S → E  (new infection)",
                     "if rand() < Risk_Score × severity  during a contact → S becomes E"),
                    ("E → I  (becomes contagious)",
                     "after incubation_period days in E state  (parameter you configured)"),
                    ("I → R  (recovery)",
                     "after infectious_duration days in I state  (parameter you configured)"),
                    ("Immune Fraction",
                     "R(t) ÷ N × 100%     rises through the epidemic, reaches maximum at end"),
                ],
            },
        }

        sec_id   = sec.get("id", "")
        defs_dat = _SEC_DEFS.get(sec_id)
        if defs_dat:
            DEF_IPAD    = int(14 * s)
            DEF_COL_GAP = int(12 * s)
            DEF_CARD_X  = IPAD
            DEF_CARD_W  = CONT_W - IPAD * 2
            DEF_COL_W   = (DEF_CARD_W - DEF_IPAD * 2 - DEF_COL_GAP) // 2
            DEF_LH_T    = fDefT.get_height() + int(4 * s)   # term name line height
            DEF_LH_D    = fDefD.get_height() + int(2 * s)   # definition body line height

            def _col_h(entries):
                h = fDefSH.get_height() + int(10 * s)  # sub-header
                for _n, _t in entries:
                    h += DEF_LH_T + len(wrap_text(fDefD, _t, DEF_COL_W - int(8*s))) * DEF_LH_D + int(14 * s)
                return h

            DEF_HDR_H  = max(32, int(36 * s))
            col_h      = max(_col_h(defs_dat["terms"]), _col_h(defs_dat["formulas"]))
            DEF_CARD_H = DEF_HDR_H + col_h + DEF_IPAD
            DEF_TOP    = cy_c

            # Card
            pygame.draw.rect(csuf, C_CARD,
                             (DEF_CARD_X, DEF_TOP, DEF_CARD_W, DEF_CARD_H),
                             border_radius=CARD_RAD)
            pygame.draw.rect(csuf, C_BORDER,
                             (DEF_CARD_X, DEF_TOP, DEF_CARD_W, DEF_CARD_H),
                             1, border_radius=CARD_RAD)
            # Header bar
            pygame.draw.rect(csuf, C_TBL_HDR,
                             (DEF_CARD_X, DEF_TOP, DEF_CARD_W, DEF_HDR_H),
                             border_radius=CARD_RAD)
            pygame.draw.rect(csuf, bc,
                             (DEF_CARD_X, DEF_TOP, max(5, int(6*s)), DEF_HDR_H),
                             border_radius=3)
            htxt = fConcH.render("Model Definitions & Formulas", True, C_TEXT)
            csuf.blit(htxt, (DEF_CARD_X + max(5, int(6*s)) + int(10*s),
                             DEF_TOP + (DEF_HDR_H - htxt.get_height()) // 2))

            col1_x = DEF_CARD_X + DEF_IPAD
            col2_x = col1_x + DEF_COL_W + DEF_COL_GAP

            # Vertical column divider
            div_x = col1_x + DEF_COL_W + DEF_COL_GAP // 2
            pygame.draw.line(csuf, C_SEP,
                             (div_x, DEF_TOP + DEF_HDR_H + int(6*s)),
                             (div_x, DEF_TOP + DEF_CARD_H - int(6*s)))

            # ── LEFT: Key Terms ──────────────────────────────────────────
            ty = DEF_TOP + DEF_HDR_H + int(10*s)
            ktlbl = fDefSH.render("KEY TERMS", True, C_TEAL)
            csuf.blit(ktlbl, (col1_x, ty))
            ty += ktlbl.get_height() + int(10*s)

            for term, defn in defs_dat["terms"]:
                tlbl = fDefT.render(term, True, C_TEAL)
                if tlbl.get_width() > DEF_COL_W:
                    tlbl = tlbl.subsurface((0, 0, DEF_COL_W, tlbl.get_height()))
                csuf.blit(tlbl, (col1_x, ty))
                ty += DEF_LH_T
                # faint separator between term name and body text
                pygame.draw.line(csuf, C_SEP,
                                 (col1_x, ty - int(2 * s)),
                                 (col1_x + DEF_COL_W, ty - int(2 * s)))
                for dl in wrap_text(fDefD, defn, DEF_COL_W - int(8*s)):
                    dlbl = fDefD.render(dl, True, C_TEXT)
                    csuf.blit(dlbl, (col1_x + int(4*s), ty))
                    ty += DEF_LH_D
                ty += int(14 * s)

            # ── RIGHT: Formulas Used ─────────────────────────────────────
            fy = DEF_TOP + DEF_HDR_H + int(10*s)
            fmlbl = fDefSH.render("FORMULAS USED", True, C_TEAL)
            csuf.blit(fmlbl, (col2_x, fy))
            fy += fmlbl.get_height() + int(10*s)

            for fname, fexpr in defs_dat["formulas"]:
                fnlbl = fDefT.render(fname, True, C_MID)
                if fnlbl.get_width() > DEF_COL_W:
                    fnlbl = fnlbl.subsurface((0, 0, DEF_COL_W, fnlbl.get_height()))
                csuf.blit(fnlbl, (col2_x, fy))
                fy += DEF_LH_T
                # faint separator between formula name and expression
                pygame.draw.line(csuf, C_SEP,
                                 (col2_x, fy - int(2 * s)),
                                 (col2_x + DEF_COL_W, fy - int(2 * s)))
                for el in wrap_text(fDefD, fexpr, DEF_COL_W - int(8*s)):
                    elbl = fDefD.render(el, True, C_YELLOW)
                    csuf.blit(elbl, (col2_x + int(4*s), fy))
                    fy += DEF_LH_D
                fy += int(14 * s)

            cy_c = DEF_TOP + DEF_CARD_H + int(12 * s)

        TOTAL_CONTENT_H = cy_c + int(16 * s)

        # ── Scroll clamping + viewport blit ──────────────────────
        max_scroll = max(0, TOTAL_CONTENT_H - BODY_H)
        self._report_scroll_y = max(0, min(self._report_scroll_y, max_scroll))
        vp = pygame.Rect(0, self._report_scroll_y, CONT_W, BODY_H)
        self.screen.blit(csuf, (CONT_X, BODY_Y), vp)

        # ── Teal scrollbar ────────────────────────────────────────
        if max_scroll > 0:
            SBW   = max(5, int(6 * s))
            SBX   = W - SBW - 2
            SBH   = BODY_H
            thumb = max(int(30*s), int(SBH * BODY_H / TOTAL_CONTENT_H))
            tt    = int((self._report_scroll_y / max_scroll) * (SBH - thumb))
            pygame.draw.rect(self.screen, C_BORDER, (SBX, BODY_Y, SBW, SBH), border_radius=3)
            pygame.draw.rect(self.screen, C_TEAL,   (SBX, BODY_Y + tt, SBW, thumb), border_radius=3)

        # ────────────────────────────────────────────────────────────
        #  CONCLUSION STRIP
        # ────────────────────────────────────────────────────────────
        CONC_Y = H - CONCL_H
        pygame.draw.rect(self.screen, C_CONCL_BG, (0, CONC_Y, W, CONCL_H))
        pygame.draw.line(self.screen, C_BORDER, (0, CONC_Y), (W, CONC_Y))
        pygame.draw.rect(self.screen, C_TEAL,
                         (0, CONC_Y, max(5, int(6*s)), CONCL_H))

        conc_x = max(5, int(6*s)) + int(14*s)
        conclbl = fConcH.render("Overall Conclusion", True, C_TEAL)
        self.screen.blit(conclbl, (conc_x, CONC_Y + int(10*s)))

        # Use bold font for wrapping so numbers (rendered in fConcB) never overflow
        CONC_WRAP_W = W - conc_x - int(24*s)
        conc_lines  = wrap_text(fConcB, conc, CONC_WRAP_W)
        conc_ty     = CONC_Y + conclbl.get_height() + int(12*s)
        line_step   = fConc.get_height() + int(4 * s)
        avail_h     = CONCL_H - conclbl.get_height() - int(22*s)
        max_lines   = max(1, avail_h // line_step)
        for li, ln in enumerate(conc_lines[:max_lines]):
            blit_rich(self.screen, fConc, fConcB, ln,
                      conc_x, conc_ty + li * line_step, C_TEXT, C_YELLOW, CONC_WRAP_W)

    def _handle_report_scroll(self, event):
        """Called from the main event loop for MOUSEWHEEL on end screen."""
        if event.type == pygame.MOUSEWHEEL and self.show_end_screen:
            self._report_scroll_y -= event.y * 30
            # Clamp is applied inside _draw_final_metrics on next frame
