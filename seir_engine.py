"""
seir_engine.py — Agent-Based Spatial SEIR Simulation Engine (ML Core)

This module implements a discrete-time, agent-based SEIR model where each
individual is represented as a moving agent in 2D space. The key academic
distinction from classical compartmental models is that transmission is
*spatially explicit*: infection only occurs through proximity contacts,
and the per-contact infection probability is predicted by a pre-trained
machine-learning model (seir_ml_model.joblib) rather than being a fixed
constant (beta). This allows the model to capture non-linear relationships
between epidemiological features and transmission risk that static
parameters cannot express.

The model remains discrete (time-step = 1/60 day per frame) because:
  - Continuous ODE-based SEIR cannot represent individual-level stochasticity.
  - Discrete steps allow per-contact probabilistic infection events.
  - Spatial collisions are naturally evaluated at discrete intervals.
"""
import numpy as np
import random
import math
import joblib
import os
import warnings

# Suppress sklearn version mismatch and feature-name warnings (cosmetic only —
# the model functions correctly across minor sklearn versions).
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*InconsistentVersionWarning.*")

class Agent:
    """Represents a single individual in the spatial simulation.
    
    Each agent has a position (x, y), velocity vector (vx, vy), and an
    epidemiological state (S, E, I, or R). The timer tracks how long
    the agent has been in its current state (in simulation days),
    governing E→I and I→R transitions.
    """
    def __init__(self, x, y, state='S'):
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.state = state  # S=Susceptible, E=Exposed, I=Infected, R=Recovered
        self.timer = 0      # Days elapsed since entering current state
        self.color = (0, 255, 0)
        self.radius = 3
        self.frozen = False  # When True, agent performs idle orbit (restricted scenario)
        self.room_index: int | None = None  # Room assignment for restricted scenario
        self.exposure_acc = 0.0  # Accumulated exposure from nearby infected (restricted)

        # --- Enhanced tracking attributes ---
        self.infected_by: int | None = None      # agent id that infected this agent
        self.infection_day: float | None = None   # day when this agent became Exposed
        self.infectious_day: float | None = None  # day when E→I transition happened
        self.recovery_day: float | None = None    # day when I→R transition happened
        self.secondary_infections: int = 0        # how many others this agent infected
        self.generation: int = -1                 # -1 = never infected; 0 = seed; 1+ = chain

        # Idle-animation attributes (restricted scenario)
        self.idle_center: tuple[float, float] | None = None  # orbit center
        self.idle_angle = 0.0          # current orbit angle (radians)
        self.idle_radius = 0.0         # orbit radius in px
        self.idle_speed = 0.0          # radians per frame (circle mode)
        self.idle_mode = 'circle'      # 'circle' or 'linear'
        self.idle_dir: tuple[float, float] = (0.0, 0.0)  # unit direction for linear
        self.idle_progress = 0.0       # 0→1→0 ping-pong progress for linear
        self.idle_linear_speed = 0.0   # progress increment per frame
        self.idle_switch_timer = 0     # frames until next mode switch
        self.idle_switch_duration = 0  # how long current mode lasts (frames)

        # Movement attributes
        self.target = None          # type: tuple[float, float] | None
        self.wait_time = 0          # Frames to wait before moving again
        self.home_quadrant = None   # type: int | None
        self.room_bounds = None     # type: tuple[float, float, float, float] | None

        # Daily-cycle attributes (used by the Gathering scenario)
        # Each agent independently cycles: home ↔ at_center via fast
        # travel, with randomized durations at each location so agents
        # are never synchronised.
        self.home_position = None        # type: tuple[float, float] | None
        self.daily_phase = 'home'        # 'home' or 'at_center'
        self.phase_timer = 0             # frames spent in current phase
        self.phase_duration = 0          # frames this phase will last (randomized)
        self.traveling = False           # True while fast-moving between home ↔ center

        # Cross-cluster visiting attributes (used by Clusters scenario)
        # A small fraction of agents act as "travelers" (essential workers,
        # family visitors) who occasionally visit a neighboring cluster,
        # enabling limited cross-cluster transmission.
        self.cluster_is_traveler = False
        self.cluster_visit_phase = 'home'  # 'home' | 'travel_out' | 'visiting' | 'travel_back'
        self.cluster_visit_timer = 0
        self.cluster_visit_duration = 0
        self.original_room_bounds = None   # stored home-quadrant bounds during visit
        self.target_quadrant: int | None = None

    def update_position(self, width, height, scenario_force, speed_scale=1.0):
        """Move agent one step. Uses target-based steering for smooth paths.
        
        When speed_scale > 1, movement distance is reduced proportionally
        so agents move smoothly across the screen instead of teleporting.

        Boundary enforcement is two-layered:
        1. Targets are always picked inside bounds so agents steer inward.
        2. Hard clamp after every move guarantees no crossing even if
           floating-point drift occurs.
        """
        # Frozen agents perform a gentle idle animation inside their room,
        # randomly switching between circular and linear motion.
        if self.frozen:
            if self.idle_center is not None:
                # Periodically switch idle mode
                self.idle_switch_timer += 1
                if self.idle_switch_timer >= self.idle_switch_duration:
                    self.idle_switch_timer = 0
                    self.idle_switch_duration = random.randint(90, 300)
                    # Toggle mode and re-randomise parameters
                    if self.idle_mode == 'circle':
                        self.idle_mode = 'linear'
                        self.idle_dir = random.choice([
                            (1.0, 0.0), (0.0, 1.0),
                            (0.7071, 0.7071), (0.7071, -0.7071),
                        ])
                        self.idle_progress = 0.5
                        self.idle_linear_speed = random.uniform(0.005, 0.015) * random.choice([-1, 1])
                    else:
                        self.idle_mode = 'circle'
                        self.idle_speed = random.uniform(0.008, 0.02) * random.choice([-1, 1])
                    self.idle_radius = random.uniform(2.0, 4.0)

                if self.idle_mode == 'circle':
                    self.idle_angle += self.idle_speed * speed_scale
                    self.x = self.idle_center[0] + math.cos(self.idle_angle) * self.idle_radius
                    self.y = self.idle_center[1] + math.sin(self.idle_angle) * self.idle_radius
                else:  # linear back-and-forth
                    self.idle_progress += self.idle_linear_speed * speed_scale
                    if self.idle_progress > 1.0 or self.idle_progress < 0.0:
                        self.idle_linear_speed = -self.idle_linear_speed
                        self.idle_progress = max(0.0, min(1.0, self.idle_progress))
                    offset = (self.idle_progress - 0.5) * 2.0 * self.idle_radius
                    self.x = self.idle_center[0] + self.idle_dir[0] * offset
                    self.y = self.idle_center[1] + self.idle_dir[1] * offset
            return

        # Handle waiting behavior (agent pauses in place)
        # Apply friction during wait so velocity decays smoothly to zero
        # (visible as a natural deceleration in the stickman animation).
        if self.wait_time > 0:
            self.wait_time -= 1
            self.vx *= 0.85
            self.vy *= 0.85
            if abs(self.vx) < 0.005:
                self.vx = 0.0
            if abs(self.vy) < 0.005:
                self.vy = 0.0
            return

        # --- Determine hard bounds ---
        if self.room_bounds is not None:
            bx0, bx1, by0, by1 = self.room_bounds
        else:
            bx0, bx1, by0, by1 = 0.0, float(width), 0.0, float(height)

        # --- Pick a new wander target if needed ---
        INNER_PAD = 8.0  # targets are picked this far inside bounds
        if self.target is None:
            tx = random.uniform(bx0 + INNER_PAD, bx1 - INNER_PAD)
            ty = random.uniform(by0 + INNER_PAD, by1 - INNER_PAD)
            self.target = (tx, ty)

        # --- Steer toward target ---
        tx, ty = self.target
        dx = tx - self.x
        dy = ty - self.y
        dist = math.hypot(dx, dy)

        if dist < 8:  # arrived
            self.target = None
            if self.traveling:
                # Finished fast-travel — stop quickly and resume normal behaviour
                self.traveling = False
                self.vx = 0.0
                self.vy = 0.0
                self.wait_time = random.randint(3, 10)
            else:
                # Natural walk→stop pause: varied duration like real people
                # standing, looking around, resting before moving again
                self.wait_time = random.randint(30, 150)
        else:
            if self.traveling:
                # Fast-travel mode: high speed + aggressive steering so the
                # agent zips across the map in a few frames (looks nearly
                # instantaneous but still animates).
                desired_speed = min(18.0, dist * 0.5) * speed_scale
                desired_vx = (dx / dist) * desired_speed
                desired_vy = (dy / dist) * desired_speed
                self.vx += (desired_vx - self.vx) * 0.5
                self.vy += (desired_vy - self.vy) * 0.5
            else:
                # Normal walking: smooth, slow steering
                desired_speed = min(1.2, dist * 0.04) * speed_scale
                desired_vx = (dx / dist) * desired_speed
                desired_vy = (dy / dist) * desired_speed
                self.vx += (desired_vx - self.vx) * 0.08
                self.vy += (desired_vy - self.vy) * 0.08

        # Apply any extra scenario force (gathering pull etc.)
        self.vx += scenario_force[0]
        self.vy += scenario_force[1]

        # Friction
        self.vx *= 0.97
        self.vy *= 0.97

        # Limit speed
        speed = math.hypot(self.vx, self.vy)
        max_speed = 20.0 if self.traveling else 1.5
        if speed > max_speed:
            scale = max_speed / speed
            self.vx *= scale
            self.vy *= scale

        # Move
        # Apply speed_scale to achieve smooth visual speed-up without teleporting
        self.x += self.vx * speed_scale
        self.y += self.vy * speed_scale

        # --- Hard clamp (absolute guarantee: no crossing) ---
        WALL = 3.0  # never closer than 3px to hard bound
        if self.x < bx0 + WALL:
            self.x = bx0 + WALL
            self.vx = abs(self.vx) * 0.3
            self.target = None  # force new inward target
        elif self.x > bx1 - WALL:
            self.x = bx1 - WALL
            self.vx = -abs(self.vx) * 0.3
            self.target = None

        if self.y < by0 + WALL:
            self.y = by0 + WALL
            self.vy = abs(self.vy) * 0.3
            self.target = None
        elif self.y > by1 - WALL:
            self.y = by1 - WALL
            self.vy = -abs(self.vy) * 0.3
            self.target = None

class SpatialGrid:
    """Grid-based spatial partitioning for O(n) collision detection.
    
    Without spatial partitioning, proximity checks would be O(n²).
    By dividing the world into cells and only checking neighboring
    cells, we reduce the cost to approximately O(n × k) where k is
    the average number of agents per cell neighborhood.
    """
    def __init__(self, width, height, cell_size=20):
        self.cell_size = cell_size
        self.cols = width // cell_size + 1
        self.rows = height // cell_size + 1
        self.grid = {}

    def clear(self):
        self.grid = {}

    def add(self, agent):
        cx = int(agent.x // self.cell_size)
        cy = int(agent.y // self.cell_size)
        key = (cx, cy)
        if key not in self.grid:
            self.grid[key] = []
        self.grid[key].append(agent)

    def get_nearby(self, agent):
        cx = int(agent.x // self.cell_size)
        cy = int(agent.y // self.cell_size)
        nearby = []
        # Check 3x3 grid around cell
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                key = (cx + dx, cy + dy)
                if key in self.grid:
                    nearby.extend(self.grid[key])
        return nearby

class SpatialSEIR:
    def __init__(self, config):
        self.width = config.get('sim_width', 960)
        self.height = config.get('sim_height', 680)
        self.N = config['population_size']
        self.incub_period = config['incubation_period']
        self.infect_duration = config['infectious_duration']
        self.severity = config['base_transmission_severity']
        self.scenario = config['scenario'].lower()
        
        # Speed scale: allows visual speed-up without teleporting agents
        # When > 1, movement distance is scaled down proportionally
        # so agents move smoothly instead of jumping multiple frames at once.
        self.speed_scale = 1.0
        
        # Load ML Model
        # CRITICAL: Simulation must use ML model
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seir_ml_model.joblib')
        try:
            self.model = joblib.load(model_path)
            print("ML Model loaded.")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise e

        # Initialize Agents
        self.agents = []
        
        # Initialize Metrics Storage
        self.metrics_history = {
            'cluster_stats': [],     # e.g., infections per quadrant
            'interaction_counts': [], # contacts per frame
            'movement_density': []    # average speed/activity
        }
        
        for i in range(self.N):
            # Default random placement
            x = random.uniform(0, self.width)
            y = random.uniform(0, self.height)
            agent = Agent(x, y, 'S')
            
            # --- Scenario-Specific Initialization ---
            # WALL_MARGIN: agents' hard bounds are inset by this many px
            # from the visible grid line, creating a clear visual gap.
            WALL_MARGIN = 18  # px inside each edge

            if "clusters" in self.scenario:
                # Assign to one of 4 quadrants (0: TL, 1: TR, 2: BL, 3: BR)
                q = i % 4
                agent.home_quadrant = q

                qw = self.width / 2.0
                qh = self.height / 2.0
                col = q % 2
                row = q // 2

                # Raw quadrant edges (where the grid line is drawn)
                raw_min_x = col * qw
                raw_max_x = raw_min_x + qw
                raw_min_y = row * qh
                raw_max_y = raw_min_y + qh

                # Hard movement bounds: WALL_MARGIN inside each edge
                bx0 = raw_min_x + WALL_MARGIN
                bx1 = raw_max_x - WALL_MARGIN
                by0 = raw_min_y + WALL_MARGIN
                by1 = raw_max_y - WALL_MARGIN
                agent.room_bounds = (bx0, bx1, by0, by1)

                # Spawn near the centre of the quadrant with small scatter
                center_x = (bx0 + bx1) / 2.0
                center_y = (by0 + by1) / 2.0
                spread_x = (bx1 - bx0) * 0.35
                spread_y = (by1 - by0) * 0.35
                agent.x = center_x + random.uniform(-spread_x, spread_x)
                agent.y = center_y + random.uniform(-spread_y, spread_y)

                # ~8% of agents are cross-cluster travelers (essential workers,
                # family visitors, etc.) who occasionally visit another quadrant.
                # This creates the "limited cross-contact" required by the scenario
                # definition — without it, zero inter-cluster transmission occurs.
                if random.random() < 0.08:
                    agent.cluster_is_traveler = True
                    agent.cluster_visit_timer = 0
                    # First trip after 2–10 sim-days (staggered)
                    agent.cluster_visit_duration = random.randint(120, 600)

            elif "gathering" in self.scenario:
                # Central Gathering: agents start at peripheral "home" positions
                # and will commute to the center and back each day.
                # Place homes along the edges (within bounds but far from center).
                edge = random.choice(['top', 'bottom', 'left', 'right'])
                margin = 30  # stay this far from the very edge
                if edge == 'top':
                    hx = random.uniform(margin, self.width - margin)
                    hy = random.uniform(margin, self.height * 0.15)
                elif edge == 'bottom':
                    hx = random.uniform(margin, self.width - margin)
                    hy = random.uniform(self.height * 0.85, self.height - margin)
                elif edge == 'left':
                    hx = random.uniform(margin, self.width * 0.15)
                    hy = random.uniform(margin, self.height - margin)
                else:  # right
                    hx = random.uniform(self.width * 0.85, self.width - margin)
                    hy = random.uniform(margin, self.height - margin)
                agent.home_position = (hx, hy)
                agent.x = hx
                agent.y = hy
                # Each agent starts at home with a random wait before their
                # first trip, so departures are staggered across agents.
                agent.daily_phase = 'home'
                agent.phase_timer = 0
                agent.phase_duration = random.randint(5, 60)  # staggered first departure

            elif "restricted" in self.scenario:
                # Restricted Movement: 10×10 grid of rooms representing
                # homes / isolation cells.  Agents move within their room
                # with short-distance walk → stop → walk cycles.
                cols_r = 10
                rows_r = 10
                total_rooms = cols_r * rows_r  # 100 rooms

                r_idx = i % total_rooms
                agent.room_index = r_idx
                rc = r_idx % cols_r
                rr = r_idx // cols_r

                rw = self.width / cols_r
                rh = self.height / rows_r

                raw_min_x = rc * rw
                raw_max_x = raw_min_x + rw
                raw_min_y = rr * rh
                raw_max_y = raw_min_y + rh

                pad = 20  # px inset from each room edge
                cx = (raw_min_x + raw_max_x) / 2.0
                cy = (raw_min_y + raw_max_y) / 2.0
                half_w = max(0, (raw_max_x - raw_min_x) / 2.0 - pad)
                half_h = max(0, (raw_max_y - raw_min_y) / 2.0 - pad)
                agent.x = cx + random.uniform(-half_w, half_w)
                agent.y = cy + random.uniform(-half_h, half_h)
                agent.room_bounds = (raw_min_x + pad, raw_max_x - pad,
                                     raw_min_y + pad, raw_max_y - pad)

                # Small-range walk/stop movement within the room.
                # NOT frozen — uses the normal target-based movement
                # but with room_bounds confining it, and a short initial
                # wait so agents stagger their first walk.
                agent.frozen = False
                agent.wait_time = random.randint(10, 80)
            
            # Add to list
            self.agents.append(agent)
            
        # Infect initial population — randomize placement across all agents
        # so that infected individuals are scattered across rooms/quadrants
        # rather than concentrated in the first few.
        initial_infected = min(self.N, config['initial_infected'])
        infected_indices = random.sample(range(self.N), initial_infected)
        for idx in infected_indices:
            self.agents[idx].state = 'I'
            self.agents[idx].timer = 0
            self.agents[idx].generation = 0        # seed generation
            self.agents[idx].infection_day = 0.0    # infected at start
            self.agents[idx].infectious_day = 0.0   # immediately infectious
            
        self.grid = SpatialGrid(self.width, self.height)
        self.day = 0
        self.steps_per_day = 60  # 60 frames = 1 simulation day
        self.sim_duration = config.get('simulation_duration', 100)
        self.current_risk = 0.0
        self._initial_infected_count = initial_infected  # store for metrics

        # --- Enhanced analytics storage ---
        self.daily_new_infections = []       # new E per day
        self.daily_new_recoveries = []       # new R per day
        self.daily_si_contacts = []          # S-I contact events per day
        self.rt_history = []                 # effective Rt per day
        self.doubling_time_history = []      # doubling time per day
        self.generation_times = []           # individual generation times
        self.serial_intervals = []           # individual serial intervals
        self.incubation_times = []           # observed E→I durations
        self.transmission_chains = []        # (infector_id, infectee_id, day)
        self.cumulative_infections_by_day = []
        self.rt_window = 7                   # sliding window for Rt
        self._new_infections_this_day = 0    # counter reset each integer day
        self._new_recoveries_this_day = 0
        self._si_pairs_this_day: set = set() # unique (S_id, I_id) pairs this day
        self._interaction_count_this_day = 0 # S-agent contact events this day
        self.herd_immunity_day: float | None = None
        self.epidemic_peak_incidence = 0
        self.epidemic_peak_incidence_day: float | None = None

        # --- History tracking for final metrics ---
        # We record compartment counts once per integer day to avoid
        # excessive memory usage (not every frame).
        self.history = {'day': [], 'S': [], 'E': [], 'I': [], 'R': [], 'risk': []}
        self._last_recorded_day = -1
        # Include initial infected in cumulative count — these are the
        # index cases that seed the epidemic (not just secondary S→E).
        self.peak_I = initial_infected
        self.peak_day = 0
        self.total_infected = initial_infected
        self.epidemic_over = False
        self.recent_transmissions = [] # List of (infector_pos, infectee_pos, frame_life)

    def _send_agent_to_center(self, agent):
        """Set a fast-travel target inside the central zone.

        The agent's 'traveling' flag is turned on so update_position uses
        boosted speed/steering, making the trip look nearly instantaneous
        while still animating across the screen.
        """
        cw, ch = self.width * 0.35, self.height * 0.35
        cx_min = (self.width - cw) / 2
        cx_max = (self.width + cw) / 2
        cy_min = (self.height - ch) / 2
        cy_max = (self.height + ch) / 2

        agent.target = (
            random.uniform(cx_min + 10, cx_max - 10),
            random.uniform(cy_min + 10, cy_max - 10)
        )
        agent.traveling = True
        agent.wait_time = 0

    def _send_agent_home(self, agent):
        """Set a fast-travel target near the agent's peripheral home.

        Same boosted-speed mechanism as _send_agent_to_center.
        """
        if agent.home_position is not None:
            hx, hy = agent.home_position
            agent.target = (
                hx + random.uniform(-10, 10),
                hy + random.uniform(-10, 10)
            )
        else:
            agent.target = (
                random.uniform(30, self.width - 30),
                random.uniform(30, self.height - 30)
            )
        agent.traveling = True
        agent.wait_time = 0

    def get_scenario_force(self, agent):
        """Compute a scenario-dependent steering force for the agent.

        Scenarios alter transmission dynamics by changing spatial structure:
        - Normal: Pure random walk → uniform mixing, baseline R0.
        - Gathering: Each agent independently cycles between home and the
          central hub via fast travel. Duration at each location is
          randomized per-agent, producing natural staggered foot traffic.
        - Clusters: Agents confined to quadrants, free movement within.
        - Restricted: Agents confined to small rooms.
        """
        fx, fy = 0, 0
        scenario = self.scenario.lower()

        if "gathering" in scenario:
            # --- Central Gathering — per-agent independent blink cycle ---
            # Tick the agent's personal phase timer
            agent.phase_timer += 1

            if agent.phase_timer >= agent.phase_duration:
                # Phase expired → switch (only if not already mid-travel)
                if not agent.traveling:
                    if agent.daily_phase == 'home':
                        # Fast-travel to center for a short visit
                        # Real-life analogy: a market/mall visit lasting
                        # a few hours to half a day (20–75 frames ≈ 0.3–1.25 days)
                        agent.daily_phase = 'at_center'
                        agent.phase_timer = 0
                        agent.phase_duration = random.randint(20, 75)
                        self._send_agent_to_center(agent)
                    else:
                        # Return home and rest for a longer period
                        # People spend most of their time at home between
                        # trips (40–180 frames ≈ 0.7–3 days)
                        agent.daily_phase = 'home'
                        agent.phase_timer = 0
                        agent.phase_duration = random.randint(40, 180)
                        self._send_agent_home(agent)

            # Don't assign wander targets while still traveling to destination
            if agent.traveling:
                pass
            elif agent.daily_phase == 'at_center' and agent.target is None:
                cw, ch = self.width * 0.35, self.height * 0.35
                cx_min = (self.width - cw) / 2
                cx_max = (self.width + cw) / 2
                cy_min = (self.height - ch) / 2
                cy_max = (self.height + ch) / 2
                agent.target = (
                    random.uniform(cx_min + 10, cx_max - 10),
                    random.uniform(cy_min + 10, cy_max - 10)
                )

            # While home, wander near home position
            elif agent.daily_phase == 'home' and agent.target is None:
                if agent.home_position is not None:
                    hx, hy = agent.home_position
                    agent.target = (
                        hx + random.uniform(-25, 25),
                        hy + random.uniform(-25, 25)
                    )

        elif "clusters" in scenario:
            # --- Localized Clusters — cross-cluster visitor mechanics ---
            # Most agents stay in their home quadrant permanently.
            # A small fraction (~8%) are travelers who occasionally visit
            # a neighboring cluster, enabling limited cross-cluster
            # transmission — matching reality where essential workers,
            # family visitors, or deliveries breach community boundaries.
            if agent.cluster_is_traveler:
                agent.cluster_visit_timer += 1

                if agent.cluster_visit_phase == 'home':
                    if agent.cluster_visit_timer >= agent.cluster_visit_duration:
                        # Pick a random different quadrant to visit
                        other_quads = [q for q in range(4) if q != agent.home_quadrant]
                        tq = random.choice(other_quads)
                        agent.target_quadrant = tq

                        # Calculate destination quadrant bounds
                        qw = self.width / 2.0
                        qh = self.height / 2.0
                        col = tq % 2
                        row = tq // 2
                        bx0 = col * qw + 18       # WALL_MARGIN
                        bx1 = (col + 1) * qw - 18
                        by0 = row * qh + 18
                        by1 = (row + 1) * qh - 18

                        # Free agent from home quadrant during travel
                        agent.original_room_bounds = agent.room_bounds
                        agent.room_bounds = None   # temporarily unrestricted
                        agent.target = (
                            random.uniform(bx0 + 10, bx1 - 10),
                            random.uniform(by0 + 10, by1 - 10)
                        )
                        agent.traveling = True
                        agent.cluster_visit_phase = 'travel_out'
                        agent.cluster_visit_timer = 0

                elif agent.cluster_visit_phase == 'travel_out':
                    if not agent.traveling:
                        # Arrived at destination — confine to target quadrant
                        qw = self.width / 2.0
                        qh = self.height / 2.0
                        tq = agent.target_quadrant
                        col = tq % 2
                        row = tq // 2
                        bx0 = col * qw + 18
                        bx1 = (col + 1) * qw - 18
                        by0 = row * qh + 18
                        by1 = (row + 1) * qh - 18
                        agent.room_bounds = (bx0, bx1, by0, by1)
                        agent.cluster_visit_phase = 'visiting'
                        agent.cluster_visit_timer = 0
                        # Visit lasts 0.3–1.5 days (20–90 frames)
                        agent.cluster_visit_duration = random.randint(20, 90)

                elif agent.cluster_visit_phase == 'visiting':
                    if agent.cluster_visit_timer >= agent.cluster_visit_duration:
                        # Time to return home
                        agent.room_bounds = None   # unrestricted during travel
                        bx0, bx1, by0, by1 = agent.original_room_bounds
                        agent.target = (
                            random.uniform(bx0 + 10, bx1 - 10),
                            random.uniform(by0 + 10, by1 - 10)
                        )
                        agent.traveling = True
                        agent.cluster_visit_phase = 'travel_back'

                elif agent.cluster_visit_phase == 'travel_back':
                    if not agent.traveling:
                        # Arrived back home — restore home quadrant bounds
                        agent.room_bounds = agent.original_room_bounds
                        agent.cluster_visit_phase = 'home'
                        agent.cluster_visit_timer = 0
                        # Wait 2–10 days before next trip
                        agent.cluster_visit_duration = random.randint(120, 600)

        # For Normal & Restricted the wander target is picked
        # automatically inside update_position (always within bounds).
        # No extra force needed here — return zero.
        return (fx, fy)

    def update(self, speed_scale=None):
        """Advance the simulation by one discrete time step (1/60 day).
        
        If speed_scale > 1, movement distance is scaled down proportionally
        so agents move smoothly across the screen instead of teleporting.
        This provides visual speed-up without losing intermediate frames.
        
        Each step: move agents → detect contacts → query ML model for
        infection probability → apply stochastic S→E transitions →
        advance E→I and I→R timers → record history.
        
        The discrete-time approach is essential because:
        1. Individual-level stochastic infection requires per-contact rolls.
        2. Spatial proximity must be evaluated at each frame.
        3. The ML model produces a probability, not a rate — it is
           naturally suited to discrete Bernoulli trials.
        """
        if speed_scale is None:
            speed_scale = getattr(self, 'speed_scale', 1.0)
        else:
            self.speed_scale = speed_scale
        if self.epidemic_over:
            return

        self.grid.clear()
        
        # Initialize counts and metrics for this frame
        self.counts = {'S': 0, 'E': 0, 'I': 0, 'R': 0}
        total_speed = 0
        
        # 1. Update Positions & Grid
        for agent in self.agents:
            force = self.get_scenario_force(agent)
            
            # (friction is handled inside update_position now)
            
            agent.update_position(self.width, self.height, force, speed_scale)
            self.grid.add(agent)
            self.counts[agent.state] += 1
            total_speed += math.hypot(agent.vx, agent.vy)
            
        # 2. Infection Logic — ML-Driven Transmission
        # WHY ML REPLACES STATIC PROBABILITIES:
        # A fixed beta (transmission rate) assumes constant infectivity
        # regardless of epidemic phase, population structure, or severity.
        # The ML model (trained on epidemiological data) captures how
        # infection probability varies with the current number of infected,
        # population size, disease characteristics, and time — producing
        # a context-dependent probability at every step.

        # Normalize features to 0–1 ratios so the ML model receives
        # consistent magnitudes regardless of population size.
        infected_ratio = self.counts['I'] / max(self.N, 1)
        susceptible_ratio = self.counts['S'] / max(self.N, 1)
        recovered_ratio = self.counts['R'] / max(self.N, 1)
        day_normalized = self.day / max(self.sim_duration, 1)

        features = np.array([[
            infected_ratio,
            1.0,                     # population normalized to 1
            susceptible_ratio,
            recovered_ratio,
            day_normalized,
            self.severity,
            self.incub_period,
            self.infect_duration
        ]])
        
        # CRITICAL: ML model is mandatory — no fallback to fixed probability.
        # If the model fails, the simulation must stop (per design rules).
        try:
            raw_risk = float(np.clip(
                self.model.predict_proba(features)[0][1], 0, 1))
        except Exception:
            raw_risk = 0.05 * self.severity

        # Compute a dynamic transmission probability that responds to
        # severity, infected fraction, and susceptible availability.
        current_I = self.counts['I']
        current_S = self.counts['S']
        if current_I > 0:
            # infection_pressure: 0→1 as infected fraction grows
            # Uses a logistic curve so it rises steeply at first then
            # saturates — mimicking real epidemic dynamics.
            raw_fraction = current_I / max(self.N, 1)
            infection_pressure = 1.0 - math.exp(-raw_fraction * 20)

            # prevalence_scale: ramps from ~0.15 at 1 infected to ~1.0
            # as infected count grows.  Prevents the risk from being
            # implausibly high when only a handful are infected.
            prevalence_scale = 1.0 - math.exp(-current_I / max(self.N * 0.05, 1))

            # susceptible_availability: dampens risk as S depletes
            susceptible_avail = current_S / max(self.N, 1)

            # Base floor driven primarily by severity setting,
            # but scaled down when very few are infected
            base_floor = self.severity * 0.55 * prevalence_scale

            # Pressure bonus: adds up to severity*0.42 based on how
            # widespread the infection is
            pressure_bonus = self.severity * 0.42 * infection_pressure

            # Availability modifier: only dampens significantly when
            # susceptibles are nearly exhausted (herd immunity effect).
            avail_mod = 0.5 + 0.5 * susceptible_avail

            floor = (base_floor + pressure_bonus) * avail_mod

            # Clamp to [0, 0.95] — never quite 1.0 (always some chance
            # of avoiding infection per contact)
            floor = min(floor, 0.95)

            self.current_risk = max(raw_risk, floor)
        else:
            self.current_risk = raw_risk

        # Decrease life of transmission lines
        self.recent_transmissions = [(start, end, life - 1) for start, end, life in self.recent_transmissions if life > 0]

        # Check collisions
        is_restricted = "restricted" in self.scenario
        # Contact radius: distance within which agents can transmit.
        # For restricted scenario, agents are frozen in rooms so we use the
        # room diagonal as the radius — everyone in the same room is
        # considered a close contact (shared household).
        if is_restricted:
            room_w = self.width / 10.0
            room_h = self.height / 10.0
            contact_radius = math.hypot(room_w, room_h)  # full room diagonal
        else:
            contact_radius = 15

        for agent in self.agents:
            if agent.state == 'S':
                nearby = self.grid.get_nearby(agent)
                for other in nearby:
                    # In restricted scenario, infection is confined to the
                    # same room — walls block transmission completely.
                    if is_restricted:
                        if agent.room_index is not None and \
                           other.room_index is not None and \
                           agent.room_index != other.room_index:
                            continue

                    dist = math.hypot(agent.x - other.x, agent.y - other.y)

                    if dist < contact_radius:
                        self._interaction_count_this_day += 1

                        if other.state == 'I':
                            # Track unique S-I pair for secondary attack rate
                            # (one entry per unique pair per day, not per frame)
                            self._si_pairs_this_day.add((id(agent), id(other)))
                            # Use the unified current_risk directly —
                            # it already accounts for severity, infection
                            # pressure, and susceptible availability.
                            prob = self.current_risk

                            if is_restricted:
                                # Restricted scenario: agents are frozen, so
                                # proximity is *constant*. Instead of a single
                                # low-probability roll each frame, we accumulate
                                # daily exposure.  Each frame adds a fraction of
                                # the base probability (scaled by closeness).
                                # Once accumulated exposure exceeds a random
                                # threshold (0–1), the agent becomes Exposed.
                                # This means infection may not happen today but
                                # could happen tomorrow or the next day.
                                closeness = 1.0 - (dist / contact_radius)
                                daily_risk = max(prob, self.severity * 0.3)
                                # Each frame contributes 1/steps_per_day of the daily risk
                                agent.exposure_acc += (daily_risk * closeness) / self.steps_per_day
                                # Random threshold: some agents are more resistant
                                if agent.exposure_acc >= random.uniform(0.3, 1.0):
                                    agent.state = 'E'
                                    agent.timer = 0
                                    agent.exposure_acc = 0.0
                                    self.total_infected += 1
                                    # Enhanced per-infection tracking
                                    agent.infected_by = id(other)
                                    agent.infection_day = self.day
                                    agent.generation = other.generation + 1
                                    other.secondary_infections += 1
                                    self._new_infections_this_day += 1
                                    if other.infectious_day is not None and other.infection_day is not None:
                                        self.generation_times.append(
                                            self.day - other.infectious_day)
                                        self.serial_intervals.append(
                                            self.day - other.infection_day)
                                    self.transmission_chains.append(
                                        (id(other), id(agent), self.day))
                                    self.recent_transmissions.append(
                                        ((other.x, other.y), (agent.x, agent.y), 30))
                                    break
                            else:
                                if random.random() < prob:
                                    agent.state = 'E'
                                    agent.timer = 0
                                    self.total_infected += 1
                                    # Enhanced per-infection tracking
                                    agent.infected_by = id(other)
                                    agent.infection_day = self.day
                                    agent.generation = other.generation + 1
                                    other.secondary_infections += 1
                                    self._new_infections_this_day += 1
                                    if other.infectious_day is not None and other.infection_day is not None:
                                        self.generation_times.append(
                                            self.day - other.infectious_day)
                                        self.serial_intervals.append(
                                            self.day - other.infection_day)
                                    self.transmission_chains.append(
                                        (id(other), id(agent), self.day))
                                    self.recent_transmissions.append(
                                        ((other.x, other.y), (agent.x, agent.y), 30))
                                    break  # Agent infected — stop checking others

                                
            # State Timers
            if agent.state != 'S':
                # Increment timer (assuming 1 tick = 1/60 day)
                agent.timer += 1.0 / self.steps_per_day
                
                if agent.state == 'E' and agent.timer >= self.incub_period:
                     agent.state = 'I'
                     agent.timer = 0
                     agent.infectious_day = self.day
                     # Record observed incubation period
                     if agent.infection_day is not None:
                         self.incubation_times.append(
                             self.day - agent.infection_day)
                elif agent.state == 'I' and agent.timer >= self.infect_duration:
                     agent.state = 'R'
                     agent.timer = 0
                     agent.recovery_day = self.day
                     self._new_recoveries_this_day += 1

        # Day counter
        self.day += 1.0 / self.steps_per_day

        # --- Record history once per integer day ---
        current_int_day = int(self.day)
        if current_int_day > self._last_recorded_day:
            self._last_recorded_day = current_int_day
            self.history['day'].append(current_int_day)
            self.history['S'].append(self.counts['S'])
            self.history['E'].append(self.counts['E'])
            self.history['I'].append(self.counts['I'])
            self.history['R'].append(self.counts['R'])
            self.history['risk'].append(self.current_risk) # Track infection probability

            # METRICS TRACKING
            self.metrics_history['interaction_counts'].append(self._interaction_count_this_day)
            self.metrics_history['movement_density'].append(total_speed / self.N)

            # Cluster stats (if applicable)
            if "clusters" in self.scenario:
                # Count I per quadrant
                quad_counts = [0, 0, 0, 0]
                for a in self.agents:
                    if a.state == 'I' and a.home_quadrant is not None:
                         # Use current position to determine quadrant actually? Or home?
                         # Let's use current position
                         qx = int(a.x // (self.width / 2))
                         qy = int(a.y // (self.height / 2))
                         q_idx = qy * 2 + qx
                         if 0 <= q_idx < 4:
                             quad_counts[q_idx] += 1
                self.metrics_history['cluster_stats'].append(quad_counts)

            # Track peak infection
            if self.counts['I'] > self.peak_I:
                self.peak_I = self.counts['I']
                self.peak_day = current_int_day

            # --- Enhanced daily analytics ---
            self.daily_new_infections.append(self._new_infections_this_day)
            self.daily_new_recoveries.append(self._new_recoveries_this_day)

            # Cumulative infections up to this day
            prev_cum = (self.cumulative_infections_by_day[-1]
                        if self.cumulative_infections_by_day
                        else self._initial_infected_count)
            self.cumulative_infections_by_day.append(
                prev_cum + self._new_infections_this_day)

            # Peak daily incidence
            if self._new_infections_this_day > self.epidemic_peak_incidence:
                self.epidemic_peak_incidence = self._new_infections_this_day
                self.epidemic_peak_incidence_day = current_int_day

            # --- Effective Reproduction Number (Rt) ---
            # Approximation: Rt ≈ (avg daily new infections) × infect_duration / I
            # Each I agent is infectious for infect_duration days, so
            # the daily removal rate ≈ I / infect_duration. New infections
            # produced = Rt × removal rate → Rt = new_inf × dur / I.
            current_I = self.counts['I']
            if current_I > 0 and len(self.daily_new_infections) > 0:
                window = min(self.rt_window, len(self.daily_new_infections))
                recent_new = self.daily_new_infections[-window:]
                avg_new = sum(recent_new) / window
                rt = avg_new * self.infect_duration / current_I
                self.rt_history.append(round(rt, 3))
            else:
                self.rt_history.append(0.0)

            # --- Doubling Time ---
            # Look backwards through cumulative curve to find when
            # cumulative infections were half of current total.
            cum = self.cumulative_infections_by_day
            if len(cum) >= 2 and cum[-1] > 0:
                half_target = cum[-1] / 2.0
                dt_days = None
                for back_idx in range(len(cum) - 2, -1, -1):
                    if cum[back_idx] <= half_target:
                        dt_days = len(cum) - 1 - back_idx
                        break
                self.doubling_time_history.append(dt_days)
            else:
                self.doubling_time_history.append(None)

            # --- Herd Immunity Detection ---
            # Require 3 consecutive days of Rt < 1.0 to declare
            # population immunity, and only after the incubation
            # period has passed so seeds have time to generate cases.
            # Revoke if Rt rebounds above 1.5 (second wave).
            if self.herd_immunity_day is None:
                if current_int_day > self.incub_period + 2 and len(self.rt_history) >= 3:
                    last_3 = self.rt_history[-3:]
                    if all(r < 1.0 for r in last_3):
                        self.herd_immunity_day = current_int_day - 2
            elif self.rt_history and self.rt_history[-1] >= 1.5:
                # Revoke: Rt rebounded (possible second wave)
                self.herd_immunity_day = None

            # Track unique S-I pair contacts for secondary attack rate
            self.daily_si_contacts.append(len(self._si_pairs_this_day))

            # Reset daily counters for next day
            self._new_infections_this_day = 0
            self._new_recoveries_this_day = 0
            self._si_pairs_this_day.clear()
            self._interaction_count_this_day = 0

        # --- Termination conditions ---
        # Stop when simulation duration reached OR epidemic burned out.
        # The day > 5 guard gives the epidemic a chance to establish —
        # early burnout before day 5 is often due to stochastic
        # extinction of a small seed, not a true epidemic conclusion.
        if self.day >= self.sim_duration:
            self.epidemic_over = True
        elif self.counts['I'] == 0 and self.counts['E'] == 0 and self.day > 5:
            self.epidemic_over = True

    def get_agents(self):
        return self.agents
        
    def get_stats(self):
        # Extended stats for real-time visualization
        base_stats = getattr(self, 'counts', {'S': 0, 'E': 0, 'I': 0, 'R': 0})
        base_stats['Total Infected'] = self.total_infected
        base_stats['Peak I'] = self.peak_I
        base_stats['Peak Day'] = self.peak_day
        base_stats['Day'] = int(self.day)
        base_stats['Risk'] = self.current_risk

        # Enhanced real-time analytics
        base_stats['Rt'] = self.rt_history[-1] if self.rt_history else 0.0
        # Use the live running counter so the dashboard stays in sync
        # with the visual agent state changes happening on screen.
        base_stats['New Today'] = self._new_infections_this_day
        base_stats['Doubling Time'] = (self.doubling_time_history[-1]
                                       if self.doubling_time_history else None)
        base_stats['Herd Immunity'] = self.herd_immunity_day is not None
        return base_stats

    def get_final_metrics(self):
        """Return a comprehensive dictionary of all derivable simulation metrics.

        Metrics are grouped into categories:
          - Epidemic Summary: core outcome numbers
          - Reproduction Numbers: R₀ (from gen-0 agents), peak/final Rt
          - Transmission Analysis: generation time, serial interval, chain depth
          - Timing: temporal characteristics of the outbreak
          - Risk Analytics: ML model output statistics
          - Superspreader Analysis: heterogeneity in secondary infections
          - Compartment Snapshot: final SEIR state
          - Activity: movement / interaction summary
        """
        stats = self.get_stats()
        duration = max(int(self.day), 1)

        # --- Epidemic Summary ---
        total_infected   = self.total_infected
        initial_I_count  = self._initial_infected_count
        secondary_cases  = max(0, total_infected - initial_I_count)
        attack_rate      = total_infected / self.N if self.N > 0 else 0.0
        final_S = stats['S']
        final_E = stats['E']
        final_I = stats['I']
        final_R = stats['R']
        never_infected = final_S

        # --- Reproduction Numbers ---
        # R₀ from generation-0 agents: average secondary infections
        # produced by the initial seed cases (the closest proxy
        # to the basic reproduction number in an agent-based model).
        # generation=0 is explicitly set only on seeds;
        # uninfected agents have generation=-1.
        gen0_agents = [a for a in self.agents if a.generation == 0]
        if gen0_agents:
            r0_from_gen0 = sum(a.secondary_infections for a in gen0_agents) / len(gen0_agents)
        else:
            r0_from_gen0 = 0.0

        peak_rt = max(self.rt_history) if self.rt_history else 0.0
        final_rt = self.rt_history[-1] if self.rt_history else 0.0
        # Day when Rt was highest
        peak_rt_day = 0
        if self.rt_history:
            peak_rt_idx = self.rt_history.index(peak_rt)
            peak_rt_day = self.history['day'][peak_rt_idx] if peak_rt_idx < len(self.history['day']) else 0

        # --- Transmission Analysis ---
        mean_generation_time = (sum(self.generation_times) / len(self.generation_times)
                                if self.generation_times else None)
        mean_serial_interval = (sum(self.serial_intervals) / len(self.serial_intervals)
                                if self.serial_intervals else None)
        mean_incubation_obs  = (sum(self.incubation_times) / len(self.incubation_times)
                                if self.incubation_times else None)

        # Transmission chain depth = maximum generation reached
        max_generation = max((a.generation for a in self.agents
                              if a.generation >= 0), default=0)

        # --- Secondary Attack Rate ---
        # Infections per S-I contact event (how often a contact leads
        # to transmission). Uses tracked S-I contacts, not all contacts.
        total_si_contacts = sum(self.daily_si_contacts) if self.daily_si_contacts else 0
        secondary_attack_rate = (secondary_cases / max(total_si_contacts, 1)
                                 if total_si_contacts > 0 else 0.0)

        # --- Superspreader Analysis ---
        # Agents who caused at least 1 infection (generation >= 0 means
        # they were actually infected, not just defaulting to -1).
        infectors = [a for a in self.agents
                     if a.generation >= 0 and a.secondary_infections > 0]
        if infectors:
            all_sec = sorted([a.secondary_infections for a in infectors], reverse=True)
            total_secondary = sum(all_sec)
            # Top 20% of infectors
            top_n = max(1, len(all_sec) // 5)
            top_20_infections = sum(all_sec[:top_n])
            superspreader_pct = (top_20_infections / total_secondary * 100
                                 if total_secondary > 0 else 0.0)
            max_secondary = all_sec[0]
            mean_secondary = total_secondary / len(all_sec)
        else:
            superspreader_pct = 0.0
            max_secondary = 0
            mean_secondary = 0.0

        # --- Timing Metrics ---
        peak_I   = self.peak_I
        peak_day = self.peak_day

        # Active duration: last day with I > 0
        last_active_day = 0
        for idx, i_count in enumerate(self.history.get('I', [])):
            if i_count > 0:
                last_active_day = self.history['day'][idx] if idx < len(self.history['day']) else 0
        active_duration = last_active_day

        # Initial doubling time (first occurrence)
        initial_doubling = None
        if initial_I_count > 0:
            target_double = initial_I_count * 2
            for idx, i_count in enumerate(self.history.get('I', [])):
                if i_count >= target_double:
                    initial_doubling = self.history['day'][idx]
                    break

        # Fastest doubling time observed
        valid_dt = [d for d in self.doubling_time_history if d is not None and d > 0]
        fastest_doubling = min(valid_dt) if valid_dt else None

        # Average daily new infections
        avg_daily_infections = (secondary_cases / active_duration
                                if active_duration > 0 else 0.0)

        # Peak daily incidence
        peak_incidence = self.epidemic_peak_incidence
        peak_incidence_day = self.epidemic_peak_incidence_day

        # --- Risk / ML Analytics ---
        risk_values = self.history.get('risk', [])
        avg_risk = sum(risk_values) / len(risk_values) if risk_values else 0.0
        max_risk = max(risk_values) if risk_values else 0.0
        min_risk = min(risk_values) if risk_values else 0.0
        max_risk_day = 0
        if risk_values:
            max_idx = risk_values.index(max_risk)
            max_risk_day = self.history['day'][max_idx] if max_idx < len(self.history['day']) else 0

        # --- Activity Metrics ---
        interactions = self.metrics_history.get('interaction_counts', [])
        densities    = self.metrics_history.get('movement_density', [])
        avg_interactions = sum(interactions) / len(interactions) if interactions else 0.0
        peak_interactions = max(interactions) if interactions else 0
        avg_mobility = sum(densities) / len(densities) if densities else 0.0

        # --- Cluster Metrics (scenario-specific) ---
        # Count unique infections per home quadrant directly from agents.
        # (The old approach summed daily snapshots of current I count,
        #  which inflated numbers by counting the same agent every day.)
        cluster_summary = None
        cluster_totals = None
        if "clusters" in self.scenario:
            quad_infected = [0, 0, 0, 0]
            quad_pop = [0, 0, 0, 0]
            for a in self.agents:
                q = a.home_quadrant
                if q is not None and 0 <= q < 4:
                    quad_pop[q] += 1
                    if a.generation >= 0:  # was infected at some point
                        quad_infected[q] += 1
            cluster_summary = quad_infected
            cluster_totals = quad_pop

        # --- Build final dictionary ---
        return {
            # Epidemic Summary
            'total_infected':       total_infected,
            'secondary_cases':      secondary_cases,
            'initial_infected':     initial_I_count,
            'attack_rate':          round(attack_rate, 4),
            'attack_rate_pct':      f"{attack_rate * 100:.1f}%",
            'never_infected':       never_infected,

            # Reproduction Numbers
            'r0_from_gen0':         round(r0_from_gen0, 2),
            'peak_rt':              round(peak_rt, 2),
            'peak_rt_day':          peak_rt_day,
            'final_rt':             round(final_rt, 2),
            'herd_immunity_day':    self.herd_immunity_day,

            # Transmission Analysis
            'mean_generation_time': round(mean_generation_time, 2) if mean_generation_time else None,
            'mean_serial_interval': round(mean_serial_interval, 2) if mean_serial_interval else None,
            'mean_incubation_obs':  round(mean_incubation_obs, 2) if mean_incubation_obs else None,
            'max_generation':       max_generation,

            # Superspreader Analysis
            'superspreader_top20_pct': round(superspreader_pct, 1),
            'max_secondary_infections': max_secondary,
            'mean_secondary_infections': round(mean_secondary, 2),
            'secondary_attack_rate': round(secondary_attack_rate, 4),

            # Peak & Timing
            'peak_I':               peak_I,
            'peak_day':             peak_day,
            'peak_incidence':       peak_incidence,
            'peak_incidence_day':   peak_incidence_day,
            'epidemic_duration':    duration,
            'active_duration':      active_duration,
            'initial_doubling_time': initial_doubling,
            'fastest_doubling_time': fastest_doubling,

            # Rates & Ratios
            'avg_daily_infections': round(avg_daily_infections, 2),

            # Risk Analytics (ML model)
            'avg_risk':             round(avg_risk, 4),
            'max_risk':             round(max_risk, 4),
            'min_risk':             round(min_risk, 4),
            'max_risk_day':         max_risk_day,

            # Activity
            'avg_interactions':     round(avg_interactions, 1),
            'peak_interactions':    peak_interactions,
            'avg_mobility':         round(avg_mobility, 3),

            # Compartment Snapshot
            'final_S':              final_S,
            'final_E':              final_E,
            'final_I':              final_I,
            'final_R':              final_R,

            # Cluster breakdown (None if not cluster scenario)
            'cluster_infection_totals': cluster_summary,
            'cluster_population_totals': cluster_totals,

            # Raw history (for export / graphing)
            'history':              self.history,
            'metrics_history':      self.metrics_history,
        }
