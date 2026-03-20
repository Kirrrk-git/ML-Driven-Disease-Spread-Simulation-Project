"""
stickman_sprites.py — Articulated Stickman Sprite Generator

Fully-articulated stickmen with two-segment limbs:
  Arms  : upper-arm → forearm  (shoulder → elbow → hand)
  Legs  : thigh → shin + foot  (hip → knee → ankle → toe)

Three animation states with emphasis on lower-limb detail:
  - WALKING : realistic stride with knee-bend, foot-plant, arm counter-swing
  - IDLE    : weight-shifting, subtle knee flex, gentle arm sway
  - STOPPED : relaxed natural stance with slight leg separation

All sprites drawn procedurally — no image files needed.
Frames cached per colour for performance.
"""

import pygame
import math
import random

# ── Sprite geometry ──────────────────────────────────────────────────
SPRITE_W = 20
SPRITE_H = 32

# Frame counts per animation
WALK_FRAMES = 10
IDLE_FRAMES = 8
STOP_FRAMES = 1

# ── Skeleton proportions ─────────────────────────────────────────────
HEAD_R      = 3
NECK_LEN    = 1
TORSO_LEN   = 8
UPPER_ARM   = 4
FOREARM     = 3
THIGH_LEN   = 5
SHIN_LEN    = 5
FOOT_LEN    = 3       # horizontal foot segment


# ── Low-level helpers ────────────────────────────────────────────────
def _surface():
    s = pygame.Surface((SPRITE_W, SPRITE_H), pygame.SRCALPHA)
    s.fill((0, 0, 0, 0))
    return s


def _endpoint(ox, oy, angle, length):
    """Return (x, y) from origin at *angle* (0 = straight down)."""
    return (ox + length * math.sin(angle),
            oy + length * math.cos(angle))


def _draw_limb(surf, color, ox, oy, angle, length, width=2):
    """Draw one bone segment and return its endpoint."""
    ex, ey = _endpoint(ox, oy, angle, length)
    pygame.draw.line(surf, color, (int(ox), int(oy)), (int(ex), int(ey)), width)
    return ex, ey


def _draw_stickman(surf, color, *,
                   head_dy=0.0, body_lean=0.0,
                   # Left leg: thigh angle, knee bend, ankle/foot angle
                   l_thigh=0.0, l_knee=0.0, l_foot=0.0,
                   # Right leg
                   r_thigh=0.0, r_knee=0.0, r_foot=0.0,
                   # Left arm: shoulder angle, elbow bend
                   l_shoulder=0.0, l_elbow=0.0,
                   # Right arm
                   r_shoulder=0.0, r_elbow=0.0):
    """
    Render a fully-articulated stickman onto *surf*.

    All angles in radians. 0 = straight down for legs/arms.
    Positive thigh/shoulder = swung forward; knee/elbow = bend inward.
    """
    cx = SPRITE_W / 2.0 + float(body_lean)

    # ── Head ──────────────────────────────────────────────────────
    head_y = HEAD_R + 2 + float(head_dy)
    pygame.draw.circle(surf, color, (round(cx), round(head_y)), HEAD_R)

    # ── Neck → Torso ──────────────────────────────────────────────
    neck_y = head_y + HEAD_R
    torso_top = neck_y + NECK_LEN
    torso_bot = torso_top + TORSO_LEN
    pygame.draw.line(surf, color,
                     (round(cx), round(neck_y)), (round(cx), round(torso_bot)), 2)

    hip_y = torso_bot
    shoulder_y = torso_top + 1

    # ── Left Arm (upper-arm → forearm) — width 2 to match body ────
    la_ox = cx - 1
    la_ux, la_uy = _draw_limb(surf, color, la_ox, shoulder_y,
                               l_shoulder - 0.25, UPPER_ARM, 2)
    _draw_limb(surf, color, la_ux, la_uy,
               l_shoulder - 0.25 + l_elbow, FOREARM, 2)

    # ── Right Arm ─────────────────────────────────────────────────
    ra_ox = cx + 1
    ra_ux, ra_uy = _draw_limb(surf, color, ra_ox, shoulder_y,
                               r_shoulder + 0.25, UPPER_ARM, 2)
    _draw_limb(surf, color, ra_ux, ra_uy,
               r_shoulder + 0.25 + r_elbow, FOREARM, 2)

    # ── Left Leg (thigh → shin → foot) ── THICKER for emphasis ───
    ll_ox = cx - 1
    # Thigh
    ll_kx, ll_ky = _draw_limb(surf, color, ll_ox, hip_y,
                               l_thigh, THIGH_LEN, 2)
    # Shin (bends relative to thigh)
    ll_ax, ll_ay = _draw_limb(surf, color, ll_kx, ll_ky,
                               l_thigh + l_knee, SHIN_LEN, 2)
    # Foot — short horizontal segment from ankle
    foot_angle = math.pi / 2.0 + l_foot  # mostly horizontal
    _draw_limb(surf, color, ll_ax, ll_ay, foot_angle, FOOT_LEN, 2)

    # ── Right Leg ─────────────────────────────────────────────────
    rl_ox = cx + 1
    rl_kx, rl_ky = _draw_limb(surf, color, rl_ox, hip_y,
                               r_thigh, THIGH_LEN, 2)
    rl_ax, rl_ay = _draw_limb(surf, color, rl_kx, rl_ky,
                               r_thigh + r_knee, SHIN_LEN, 2)
    foot_angle_r = math.pi / 2.0 + r_foot
    _draw_limb(surf, color, rl_ax, rl_ay, foot_angle_r, FOOT_LEN, 2)


# ══════════════════════════════════════════════════════════════════════
#  FRAME GENERATORS  (still used for showcase / static previews)
# ══════════════════════════════════════════════════════════════════════

def _walk_pose(t):
    """Return a dict of joint angles for walk phase *t* (radians)."""
    l_thigh = math.sin(t) * 0.50
    return dict(
        head_dy=abs(math.sin(t)) * 0.8,
        l_thigh=l_thigh, r_thigh=-l_thigh,
        l_knee=max(0, math.sin(t - math.pi * 0.5)) * 0.55,
        r_knee=max(0, math.sin(t + math.pi * 0.5)) * 0.55,
        l_foot=math.sin(t + 0.3) * 0.20,
        r_foot=math.sin(t + 0.3 + math.pi) * 0.20,
        l_shoulder=-math.sin(t) * 0.40,
        r_shoulder=math.sin(t) * 0.40,
        l_elbow=max(0, -math.sin(t)) * 0.30,
        r_elbow=max(0, math.sin(t)) * 0.30,
        body_lean=0,
    )

_STOP_POSE = dict(
    head_dy=0, body_lean=0,
    l_thigh=0.10, r_thigh=-0.10,
    l_knee=0.04, r_knee=0.04,
    l_foot=0.0, r_foot=0.0,
    l_shoulder=0.05, r_shoulder=-0.05,
    l_elbow=0.10, r_elbow=0.10,
)

def _idle_pose(t):
    """Return a dict of joint angles for idle phase *t*."""
    return dict(
        head_dy=math.sin(t) * 0.5,
        body_lean=math.sin(t) * 0.8,
        l_thigh=math.sin(t) * 0.06,
        r_thigh=-math.sin(t) * 0.06,
        l_knee=max(0, -math.sin(t)) * 0.15,
        r_knee=max(0, math.sin(t)) * 0.15,
        l_foot=0.0, r_foot=0.0,
        l_shoulder=math.sin(t) * 0.10,
        r_shoulder=-math.sin(t) * 0.10,
        l_elbow=0.08, r_elbow=0.08,
    )

def _lerp_pose(a: dict, b: dict, t: float) -> dict:
    """Linearly interpolate between two pose dictionaries.

    All values are blended as floats — no integer truncation.
    Rounding happens only at render time in _draw_stickman.
    """
    out = {}
    for k in a:
        va = float(a[k])
        vb = float(b[k])
        out[k] = va + (vb - va) * t
    return out


def _gen_walk(color):
    frames = []
    for i in range(WALK_FRAMES):
        s = _surface()
        t = (i / WALK_FRAMES) * 2.0 * math.pi
        _draw_stickman(s, color, **_walk_pose(t))
        frames.append(s)
    return frames

def _gen_idle(color):
    frames = []
    for i in range(IDLE_FRAMES):
        s = _surface()
        t = (i / IDLE_FRAMES) * 2.0 * math.pi
        _draw_stickman(s, color, **_idle_pose(t))
        frames.append(s)
    return frames

def _gen_stop(color):
    s = _surface()
    _draw_stickman(s, color, **_STOP_POSE)
    return [s]


# ══════════════════════════════════════════════════════════════════════
#  ANIMATOR CLASS
# ══════════════════════════════════════════════════════════════════════

class StickmanAnimator:
    """Manages per-agent animation with **real-time pose interpolation**.

    Amplitude is driven proportionally by the agent's actual speed,
    smoothed with exponential decay.  This means walk strides grow
    as the agent accelerates and shrink as it decelerates — all
    continuously, with zero discrete switches or pose jumps.

    **Performance**: Poses are quantized to ~3-degree phase steps and
    10 amplitude levels, then cached.  Agents that share the same
    quantized state + color + facing reuse the identical surface —
    reducing per-frame draw calls from O(N) to O(unique_poses).

    Usage
    -----
        animator = StickmanAnimator()
        frame = animator.get_frame(agent, color)
        screen.blit(frame, (agent.x - SPRITE_W // 2,
                            agent.y - SPRITE_H // 2))
    """
    _SMOOTH_UP   = 0.12   # amplitude smoothing when increasing
    _SMOOTH_DOWN = 0.07   # amplitude smoothing when decreasing
    _PHASE_SPEED = 0.15   # base radians per frame (walk cycle speed)
    _FULL_SPEED  = 1.0    # agent speed that maps to amplitude 1.0

    # Quantization for frame caching (finer = smoother, more cache entries)
    _PHASE_QUANT = 180     # number of discrete phase steps per 2π cycle
    _AMP_QUANT   = 30      # number of discrete amplitude levels

    def __init__(self):
        self._agents: dict[int, dict] = {}
        # Cache: (color_tuple, q_phase, q_amp, facing, is_idle) → Surface
        self._frame_cache: dict[tuple, pygame.Surface] = {}

    def _ensure(self, aid):
        if aid not in self._agents:
            self._agents[aid] = {
                'phase': 0.0,        # continuous cycle phase (radians)
                'amplitude': 0.0,    # 0 = rest, 1 = full walk
                'facing': 1,         # 1 = right, -1 = left
            }
        return self._agents[aid]

    def get_frame(self, agent, color):
        aid = id(agent)
        rec = self._ensure(aid)

        vx = getattr(agent, 'vx', 0.0)
        vy = getattr(agent, 'vy', 0.0)
        speed = math.hypot(vx, vy)
        is_frozen = getattr(agent, 'frozen', False)

        # ── Target amplitude: proportional to speed ──────────────
        if is_frozen:
            target_amp = 0.15          # gentle idle sway
        else:
            target_amp = min(1.0, speed / self._FULL_SPEED)

        # ── Asymmetric exponential smoothing ─────────────────────
        amp = rec['amplitude']
        if target_amp > amp:
            amp += (target_amp - amp) * self._SMOOTH_UP
        else:
            amp += (target_amp - amp) * self._SMOOTH_DOWN
        if amp < 0.008:
            amp = 0.0
        rec['amplitude'] = amp

        # ── Phase advances proportional to amplitude ─────────────
        if is_frozen:
            rec['phase'] += 0.06
        else:
            rec['phase'] += self._PHASE_SPEED * max(0.05, amp)

        # ── Facing direction ─────────────────────────────────────
        if abs(vx) > 0.15:
            rec['facing'] = 1 if vx >= 0 else -1

        # ── Quantize for cache lookup ────────────────────────────
        phase = rec['phase'] % (2.0 * math.pi)
        q_phase = int(phase / (2.0 * math.pi) * self._PHASE_QUANT) % self._PHASE_QUANT
        q_amp = int(amp * self._AMP_QUANT + 0.5)
        if q_amp > self._AMP_QUANT:
            q_amp = self._AMP_QUANT
        use_idle = is_frozen and amp <= 0.2

        cache_key = (tuple(color), q_phase, q_amp, rec['facing'], use_idle)

        cached = self._frame_cache.get(cache_key)
        if cached is not None:
            return cached

        # ── Generate blended pose (cache miss) ───────────────────
        # Reconstruct continuous phase from quantized value
        cont_phase = (q_phase / self._PHASE_QUANT) * 2.0 * math.pi
        cont_amp = q_amp / self._AMP_QUANT

        if use_idle:
            pose = _idle_pose(cont_phase)
        else:
            walk = _walk_pose(cont_phase)
            pose = _lerp_pose(_STOP_POSE, walk, cont_amp)

        # ── Render ───────────────────────────────────────────────
        s = _surface()
        _draw_stickman(s, tuple(color), **pose)

        if rec['facing'] < 0:
            s = pygame.transform.flip(s, True, False)

        self._frame_cache[cache_key] = s
        return s


# ══════════════════════════════════════════════════════════════════════
#  STANDALONE PREVIEW  —  python stickman_sprites.py
# ══════════════════════════════════════════════════════════════════════
# Visual test harness: top section shows Walk / Idle / Stop × 4 SEIR
# colours, bottom section has free-roaming agents that walk in arcs,
# straight lines, pause/stop, then walk again.

if __name__ == "__main__":
    import sys
    import random as _rnd

    # ── Preview colours (same palette as main visualizer) ─────────
    _BG      = (18, 18, 30)
    _GRID    = (60, 65, 90)
    _TEXT    = (220, 220, 230)
    _STATES  = {
        'S': (78, 205, 196),
        'E': (255, 209, 102),
        'I': (255, 60, 60),
        'R': (60, 200, 100),
    }

    # ── Showcase agent (fixed animation mode) ─────────────────────
    class _ShowcaseAgent:
        def __init__(self, x, y, state='S', mode='idle'):
            self.x = x
            self.y = y
            self.vx = 0.0
            self.vy = 0.0
            self.state = state
            self.frozen = (mode == 'idle')
            self.traveling = (mode == 'walk')
            self._mode = mode
            self._origin = (x, y)
            self._angle = _rnd.uniform(0, 2 * math.pi)

        def tick(self):
            if self._mode == 'walk':
                self._angle += 0.03
                nx = self._origin[0] + math.cos(self._angle) * 20
                ny = self._origin[1] + math.sin(self._angle) * 8
                self.vx = nx - self.x
                self.vy = ny - self.y
                self.x = nx
                self.y = ny
            elif self._mode == 'idle':
                self._angle += 0.015
                self.x = self._origin[0] + math.sin(self._angle) * 2
                self.y = self._origin[1] + math.cos(self._angle) * 1
                self.vx = 0.0
            else:
                self.vx = 0.0
                self.vy = 0.0

    # ── Roaming agent (walk/stop with arcs & linear moves) ────────
    class _RoamingAgent:
        SPEED = 1.2
        VEL_SMOOTH = 0.10

        def __init__(self, x, y, state, bounds):
            self.x = x
            self.y = y
            self.vx = 0.0
            self.vy = 0.0
            self.state = state
            self.frozen = False
            self.traveling = False
            self._bounds = bounds
            self._phase = 'stopped'
            self._stop_timer = _rnd.randint(30, 120)
            self._tvx = 0.0
            self._tvy = 0.0
            self._target: tuple[float, float] | None = None
            self._arc_mode = False
            self._arc_center = (0.0, 0.0)
            self._arc_angle = 0.0
            self._arc_radius = 0.0
            self._arc_speed = 0.0
            self._arc_remaining = 0

        def _random_point(self):
            x0, y0, x1, y1 = self._bounds
            pad = 20
            return (_rnd.uniform(x0 + pad, x1 - pad),
                    _rnd.uniform(y0 + pad, y1 - pad))

        def _start_walk(self):
            self._phase = 'walking'
            if _rnd.random() < 0.4:
                self._arc_mode = True
                self._arc_radius = _rnd.uniform(20, 50)
                self._arc_angle = _rnd.uniform(0, 2 * math.pi)
                self._arc_speed = (_rnd.uniform(0.015, 0.035)
                                   * _rnd.choice([-1, 1]))
                self._arc_center = (
                    self.x - math.cos(self._arc_angle) * self._arc_radius,
                    self.y - math.sin(self._arc_angle) * self._arc_radius,
                )
                self._arc_remaining = _rnd.randint(60, 240)
            else:
                self._arc_mode = False
                self._target = self._random_point()

        def _stop(self):
            self._phase = 'stopped'
            self._stop_timer = _rnd.randint(40, 180)

        def tick(self):
            x0, y0, x1, y1 = self._bounds
            if self._phase == 'stopped':
                self._tvx = 0.0
                self._tvy = 0.0
                self._stop_timer -= 1
                if self._stop_timer <= 0:
                    self._start_walk()
            elif self._arc_mode:
                self._arc_angle += self._arc_speed
                nx = (self._arc_center[0]
                      + math.cos(self._arc_angle) * self._arc_radius)
                ny = (self._arc_center[1]
                      + math.sin(self._arc_angle) * self._arc_radius)
                self._tvx = nx - self.x
                self._tvy = ny - self.y
                self._arc_remaining -= 1
                if self._arc_remaining <= 0:
                    self._stop()
            else:
                if self._target is None:
                    self._stop()
                else:
                    tx, ty = self._target
                    dx = tx - self.x
                    dy = ty - self.y
                    dist = math.hypot(dx, dy)
                    if dist < 3:
                        self._stop()
                    else:
                        self._tvx = dx / dist * self.SPEED
                        self._tvy = dy / dist * self.SPEED

            self.vx += (self._tvx - self.vx) * self.VEL_SMOOTH
            self.vy += (self._tvy - self.vy) * self.VEL_SMOOTH
            if abs(self.vx) < 0.005:
                self.vx = 0.0
            if abs(self.vy) < 0.005:
                self.vy = 0.0
            self.x += self.vx
            self.y += self.vy
            self.x = max(x0 + 5, min(x1 - 5, self.x))
            self.y = max(y0 + 5, min(y1 - 5, self.y))
            self.traveling = math.hypot(self.vx, self.vy) > 0.15

    # ── Preview main loop ─────────────────────────────────────────
    def _run_preview():
        pygame.init()
        WIDTH, HEIGHT = 960, 700
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Stickman Sprite Preview")
        clock = pygame.time.Clock()
        font = pygame.font.SysFont("Consolas", 13)
        title_font = pygame.font.SysFont("Consolas", 16, bold=True)
        animator = StickmanAnimator()

        # Section 1 — Showcase (top 200 px)
        showcase_y = 30
        showcase_agents = []
        showcase_labels = []
        states = ['S', 'E', 'I', 'R']
        modes = ['walk', 'idle', 'stop']
        col_w = WIDTH // len(states)
        for si, state in enumerate(states):
            cx = si * col_w + col_w // 2
            for mi, mode in enumerate(modes):
                ay = showcase_y + 50 + mi * 55
                showcase_agents.append(
                    _ShowcaseAgent(cx, ay, state=state, mode=mode))
                showcase_labels.append((cx + 16, ay - 6, mode.upper()))

        # Section 2 — Free-Roaming Agents (bottom area)
        roam_top = 240
        roam_left = 30
        roam_w = WIDTH - 60
        roam_h = HEIGHT - roam_top - 35
        roam_bounds = (roam_left, roam_top,
                       roam_left + roam_w, roam_top + roam_h)
        roam_agents = []
        for _ in range(20):
            rx = _rnd.uniform(roam_left + 30, roam_left + roam_w - 30)
            ry = _rnd.uniform(roam_top + 30, roam_top + roam_h - 30)
            st = _rnd.choice(list(_STATES.keys()))
            ag = _RoamingAgent(rx, ry, st, roam_bounds)
            if _rnd.random() < 0.6:
                ag._start_walk()
            roam_agents.append(ag)

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif (event.type == pygame.KEYDOWN
                      and event.key == pygame.K_q):
                    running = False

            screen.fill(_BG)

            # Section 1: Showcase header
            t1 = title_font.render(
                "Animation States (Walk / Idle / Stop)", True, _TEXT)
            screen.blit(t1, (WIDTH // 2 - t1.get_width() // 2, 8))
            for si, state in enumerate(states):
                cx = si * col_w + col_w // 2
                color = _STATES[state]
                names = ['Susceptible', 'Exposed', 'Infected', 'Recovered']
                hdr = font.render(f"{state} — {names[si]}", True, color)
                screen.blit(hdr, (cx - hdr.get_width() // 2, showcase_y))
            for agent in showcase_agents:
                agent.tick()
                color = _STATES[agent.state]
                frame = animator.get_frame(agent, color)
                screen.blit(frame, (int(agent.x) - SPRITE_W // 2,
                                    int(agent.y) - SPRITE_H // 2))
            for lx, ly, txt in showcase_labels:
                lbl = font.render(txt, True, (140, 145, 170))
                screen.blit(lbl, (lx, ly))

            # Divider
            pygame.draw.line(screen, _GRID, (20, roam_top - 14),
                             (WIDTH - 20, roam_top - 14), 1)
            t2 = title_font.render(
                "Free Roam — walk (circle & linear) → stop → walk",
                True, _TEXT)
            screen.blit(t2, (WIDTH // 2 - t2.get_width() // 2,
                             roam_top - 32))

            # Section 2: Roaming area
            pygame.draw.rect(screen, _GRID,
                             (roam_left, roam_top, roam_w, roam_h), 1)
            pulse_t = pygame.time.get_ticks() * 0.003

            for agent in roam_agents:
                agent.tick()
                color = _STATES[agent.state]
                # Contagion rings for infected
                if agent.state == 'I':
                    ax, ay = int(agent.x), int(agent.y)
                    for ri, (base_r, alpha_max, width) in enumerate([
                        (8, 140, 2), (14, 110, 1),
                        (20, 75, 1), (26, 45, 1),
                    ]):
                        rp = 0.5 + 0.5 * math.sin(pulse_t + ri * 0.8)
                        r = int(base_r * (0.7 + 0.4 * rp))
                        a = int(alpha_max * (0.5 + 0.5 * rp))
                        if r > 2 and a > 5:
                            rs = pygame.Surface((r * 2, r * 2),
                                                pygame.SRCALPHA)
                            pygame.draw.circle(
                                rs, (220, 50, 50, a), (r, r), r, width)
                            screen.blit(rs, (ax - r, ay - r))
                frame = animator.get_frame(agent, color)
                screen.blit(frame, (int(agent.x) - SPRITE_W // 2,
                                    int(agent.y) - SPRITE_H // 2))

            # Footer
            foot = font.render("Press Q to quit", True, (80, 85, 110))
            screen.blit(foot, (WIDTH // 2 - foot.get_width() // 2,
                               HEIGHT - 22))

            pygame.display.flip()
            clock.tick(60)

        pygame.quit()
        sys.exit()

    _run_preview()
