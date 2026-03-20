import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for integration
import matplotlib.pyplot as plt
import matplotlib.backends.backend_agg as agg
import matplotlib.ticker as mticker
import pygame
import numpy as np

class RealTimeVisualizer:
    """
    Handles real-time visualization of the SEIR simulation using Matplotlib.
    Renders graphs to Pygame surfaces for direct GUI integration.
    Now includes 5 subplots: Infection Load, Compartment Dynamics,
    Effective R(t), Daily New Infections (Epi Curve), and Risk Trend.
    """
    def __init__(self, simulation_duration, scenario_name, width_px=400, height_px=600):
        self.duration = simulation_duration
        self.scenario_name = scenario_name
        
        # Determine DPI and inches to match pixel dimensions
        dpi = 100
        w_in = width_px / dpi
        h_in = height_px / dpi
        
        # Setup Figure using OO interface (no pyplot.figure calls that open windows)
        from matplotlib.figure import Figure
        self.fig = Figure(figsize=(w_in, h_in), dpi=dpi)
        self.fig.patch.set_facecolor('#181C32') # Dark background match
        
        # Layout: 5 Subplots (Stacked)
        self.ax1 = self.fig.add_subplot(511)
        self.ax2 = self.fig.add_subplot(512)
        self.ax3 = self.fig.add_subplot(513)
        self.ax4 = self.fig.add_subplot(514)
        self.ax5 = self.fig.add_subplot(515)
        
        # Styling helpers (saved as attrs so update() can reuse them)
        text_color = '#E6E6F0'
        grid_color = '#303550'
        minor_grid_color = '#252840'
        self._text_color = text_color
        self._grid_color = grid_color
        
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4, self.ax5]:
            ax.set_facecolor('#12121E')
            ax.tick_params(colors=text_color, labelsize=6, which='both')
            
            ax.xaxis.label.set_color(text_color)
            ax.yaxis.label.set_color(text_color)
            ax.title.set_color(text_color)

            # Major grid: subtle but visible
            ax.grid(True, which='major', color=grid_color, alpha=0.6, linewidth=0.6)
            # Minor grid: finer subdivisions for precision reading
            ax.grid(True, which='minor', color=minor_grid_color, alpha=0.3, linewidth=0.3)
            ax.minorticks_on()

            ax.spines['bottom'].set_color(grid_color)
            ax.spines['top'].set_color(grid_color)
            ax.spines['left'].set_color(grid_color)
            ax.spines['right'].set_color(grid_color)

            # X-axis: integer day ticks with minor subdivisions
            ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=8))
            ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))

            # Y-axis: finer granularity
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5, integer=True))
            ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))

        self.fig.suptitle("Analytic Streams", color=text_color, fontsize=10, y=0.99)
        
        # Axis 1: Active Infection Load
        self.ax1.set_title("Active Infection Load", fontsize=8, pad=4)
        self.ax1.set_xlim(0, simulation_duration)
        
        # Axis 2: Compartment Dynamics
        self.ax2.set_title("Compartment Dynamics", fontsize=8, pad=4)
        self.ax2.set_xlim(0, simulation_duration)
        
        # Axis 3: Effective Reproduction Number R(t)
        self.ax3.set_title("Effective R(t)", fontsize=8, pad=4)
        self.ax3.set_xlim(0, simulation_duration)
        self.ax3.set_ylim(0, 4.0)
        self.ax3.yaxis.set_major_locator(mticker.MultipleLocator(1.0))
        self.ax3.yaxis.set_minor_locator(mticker.MultipleLocator(0.25))

        # Axis 4: Daily New Infections (Epi Curve)
        self.ax4.set_title("Daily New Infections", fontsize=8, pad=4)
        self.ax4.set_xlim(0, simulation_duration)

        # Axis 5: Infection Probability (Risk)
        self.ax5.set_title("Infection Probability Trend", fontsize=8, pad=4)
        self.ax5.set_xlim(0, simulation_duration)
        self.ax5.set_ylim(0, 1.0)
        # Risk axis: fixed ticks for precision (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        self.ax5.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
        self.ax5.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
        self.ax5.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
        
        # Initialize Line Objects
        self.lines = {}
        self.lines['I_curve'], = self.ax1.plot([], [], color='#FF3C3C', label='Active (I)', linewidth=1.2)
        
        self.lines['S'], = self.ax2.plot([], [], color='#4ECDC4', label='Susceptible', linewidth=1.0)
        self.lines['E'], = self.ax2.plot([], [], color='#FFD166', label='Exposed', linewidth=1.0)
        self.lines['I'], = self.ax2.plot([], [], color='#FF3C3C', label='Infected', linewidth=1.0)
        self.lines['R'], = self.ax2.plot([], [], color='#3CC864', label='Recovered', linewidth=1.0)

        # R(t) line + threshold line at 1.0
        self.lines['Rt'], = self.ax3.plot([], [], color='#FF8C42', label='R(t)', linewidth=1.2)
        self.ax3.axhline(y=1.0, color='#FF3C3C', linestyle='--', linewidth=0.8, alpha=0.6)

        # Epi curve as bar chart — we'll use a line for real-time efficiency
        self.lines['NewInf'], = self.ax4.plot([], [], color='#FF6B6B',
                                               label='New Infections', linewidth=1.2)
        # Also add a fill_between reference (empty initially)
        self._epi_fill = None

        self.lines['Risk'], = self.ax5.plot([], [], color='#FFD166', label='Risk (Prob)', linewidth=1.2)

        # Legend styling (Compact) — initial placement upper-right;
        # dynamically repositioned in update() once peak timing is known
        legend = self.ax2.legend(loc='upper right', fontsize=5, facecolor='#181C32', edgecolor=grid_color)
        for text in legend.get_texts():
            text.set_color(text_color)
        self._legend_loc = 'upper right'
            
        self.fig.tight_layout()
        self.fig.subplots_adjust(hspace=0.60, top=0.94, bottom=0.05, left=0.14, right=0.95)
        
        self.history = {'Days': [], 'S': [], 'E': [], 'I': [], 'R': [],
                        'Risk': [], 'Rt': [], 'NewInf': []}
        
    def render_to_surface(self):
        """Render current figure to a Pygame Surface."""
        canvas = agg.FigureCanvasAgg(self.fig)
        canvas.draw()
        
        # Use buffer_rgba() for modern Matplotlib (3.8+)
        # content is RGBA
        raw_data = canvas.buffer_rgba()
        size = canvas.get_width_height()
        
        # Create Pygame surface from buffer
        return pygame.image.frombuffer(raw_data, size, "RGBA")


    def update(self, day, s, e, i, r, risk, rt=0.0, new_infections=0):
        """
        Update the plots with new data points.
        """
        if not hasattr(self, 'history'):
            self.history = {'Days': [], 'S': [], 'E': [], 'I': [], 'R': [],
                            'Risk': [], 'Rt': [], 'NewInf': []}
            
        self.history['Days'].append(day)
        self.history['S'].append(s)
        self.history['E'].append(e)
        self.history['I'].append(i)
        self.history['R'].append(r)
        self.history['Risk'].append(risk)
        self.history['Rt'].append(rt)
        self.history['NewInf'].append(new_infections)
        
        days = self.history['Days']
        
        # Update Epidemic Curve
        self.lines['I_curve'].set_data(days, self.history['I'])
        
        # Update SEIR Curves
        self.lines['S'].set_data(days, self.history['S'])
        self.lines['E'].set_data(days, self.history['E'])
        self.lines['I'].set_data(days, self.history['I'])
        self.lines['R'].set_data(days, self.history['R'])

        # Update R(t)
        self.lines['Rt'].set_data(days, self.history['Rt'])

        # Update Epi Curve (daily new infections)
        self.lines['NewInf'].set_data(days, self.history['NewInf'])
        # Fill under the epi curve
        if self._epi_fill is not None:
            self._epi_fill.remove()
        self._epi_fill = self.ax4.fill_between(
            days, self.history['NewInf'], alpha=0.3, color='#FF6B6B')
        
        # Update Risk Curve
        self.lines['Risk'].set_data(days, self.history['Risk'])
        
        # ── Explicit y-axis scaling from live data ────────────────────
        # ax1: Active Infection Load
        i_max = max(self.history['I']) if self.history['I'] else 1
        self.ax1.set_ylim(0, max(1, i_max * 1.15))

        # ax2: Compartment Dynamics — scale to highest compartment value
        all_comp = (self.history['S'] + self.history['E'] +
                    self.history['I'] + self.history['R'])
        comp_max = max(all_comp) if all_comp else 1
        self.ax2.set_ylim(0, max(1, comp_max * 1.05))

        # ax3: R(t) — always show at least 0–4, expand if rt exceeds that
        rt_max = max(self.history['Rt']) if self.history['Rt'] else 1.0
        self.ax3.set_ylim(0, max(4.0, rt_max * 1.2))

        # ax4: Daily New Infections (Epi Curve)
        ni_max = max(self.history['NewInf']) if self.history['NewInf'] else 1
        self.ax4.set_ylim(0, max(1, ni_max * 1.15))

        # ax5: ML Risk — fixed 0–1 probability scale
        self.ax5.set_ylim(0, 1.05)

        # ── Dynamic legend repositioning for ax2 (Compartment Dynamics) ──
        # When the I-curve peak is in the LEFT half of the plot, put the
        # legend upper-right (clear of the peak); otherwise upper-left.
        if self.history['I']:
            peak_idx = self.history['I'].index(max(self.history['I']))
            peak_day = self.history['Days'][peak_idx]
            new_loc  = 'upper right' if peak_day < self.duration * 0.5 else 'upper left'
            if new_loc != self._legend_loc:
                self._legend_loc = new_loc
                leg = self.ax2.get_legend()
                if leg is not None:
                    leg.remove()
                legend = self.ax2.legend(
                    loc=new_loc, fontsize=5,
                    facecolor='#181C32', edgecolor=self._grid_color)
                for txt in legend.get_texts():
                    txt.set_color(self._text_color)

    def resize(self, width_px, height_px):
        """Recreate figure at new pixel dimensions, preserving plotted data."""
        # Save existing data
        history = dict(self.history) if hasattr(self, 'history') else None

        # Close old figure
        plt.close(self.fig)

        # Re-initialise at new dimensions (calls __init__)
        self.__init__(self.duration, self.scenario_name,
                      width_px=width_px, height_px=height_px)

        # Restore and replot saved data
        if history and history.get('Days'):
            self.history = history
            days = history['Days']
            self.lines['I_curve'].set_data(days, history['I'])
            self.lines['S'].set_data(days, history['S'])
            self.lines['E'].set_data(days, history['E'])
            self.lines['I'].set_data(days, history['I'])
            self.lines['R'].set_data(days, history['R'])
            self.lines['Rt'].set_data(days, history.get('Rt', []))
            self.lines['NewInf'].set_data(days, history.get('NewInf', []))
            if history.get('NewInf'):
                self._epi_fill = self.ax4.fill_between(
                    days, history['NewInf'], alpha=0.3, color='#FF6B6B')
            self.lines['Risk'].set_data(days, history['Risk'])
            i_max   = max(history['I'])    if history.get('I')      else 1
            comp_max= max(history['S'] + history['E'] + history['I'] + history['R']) if history.get('S') else 1
            ni_max  = max(history['NewInf']) if history.get('NewInf') else 1
            rt_max  = max(history.get('Rt', [1.0])) if history.get('Rt') else 1.0
            self.ax1.set_ylim(0, max(1, i_max * 1.15))
            self.ax2.set_ylim(0, max(1, comp_max * 1.05))
            self.ax3.set_ylim(0, max(4.0, rt_max * 1.2))
            self.ax4.set_ylim(0, max(1, ni_max * 1.15))
            self.ax5.set_ylim(0, 1.05)

    def close(self):
        plt.close(self.fig)

