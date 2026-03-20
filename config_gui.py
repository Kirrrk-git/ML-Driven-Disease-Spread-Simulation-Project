"""
config_gui.py — CustomTkinter Configuration GUI for SEIR Spatial Simulation

Uses customtkinter for a modern, rounded, dark-mode aesthetic.
Provides a graphical form for setting all simulation parameters and
selecting an interaction scenario before launching the Pygame visualizer.
"""
import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
import threading
import sys
import os
import json

# Ensure local modules are found
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ── Appearance Settings ────────────────────────────────────────────────
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")  # Themes: "blue" (default), "green", "dark-blue"

class SEIRConfigGUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        # ── Register Tk key validators for numeric fields ──────────────
        import re as _re
        # Integers: digits only (no minus — all integer fields are positive)
        self._vcmd_int   = (self.register(
            lambda P: P == '' or P.isdigit()), '%P')
        # Floats: positive decimals only
        self._vcmd_float = (self.register(
            lambda P: P in ('', '.') or
                      bool(_re.match(r'^\d*\.?\d*$', P))), '%P')
        # Strings: letters, digits, spaces, hyphens, parens, underscores, dots
        self._vcmd_str   = (self.register(
            lambda P: bool(_re.match(r'^[A-Za-z0-9 \-_()\.]*$', P))), '%P')

        self.title("SEIR Spatial Simulation — ML-Driven")
        self.geometry("520x780")
        self.resizable(False, False)

        # Main Layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # ── Header ─────────────────────────────────────────────────────
        self.header_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.header_frame.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))
        
        ctk.CTkLabel(self.header_frame, text="SEIR Simulation",
                     font=("Roboto Medium", 24)).pack(anchor="w")
        ctk.CTkLabel(self.header_frame, text="ML-driven spatial disease simulation",
                     font=("Roboto", 13), text_color="gray70").pack(anchor="w")

        # ── Scrollable Content Area ────────────────────────────────────
        self.scroll_frame = ctk.CTkScrollableFrame(self, corner_radius=10)
        self.scroll_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=10)
        self.scroll_frame.grid_columnconfigure(0, weight=1)

        # ── Preset selector ─────────────────────────────────────────────
        self._presets = self._load_presets()
        if self._presets:
            self._create_section_label("Quick Presets", row=0)
            preset_names = ["\u2014 select a preset \u2014"] + list(self._presets.keys())
            self._preset_combo = ctk.CTkComboBox(
                self.scroll_frame,
                values=preset_names,
                command=self._on_preset_selected,
                width=300,
                font=("Roboto", 13),
                button_color="#1F6AA5",
                button_hover_color="#144870",
                state="readonly")
            self._preset_combo.set("\u2014 select a preset \u2014")
            self._preset_combo.grid(row=1, column=0, sticky="w", padx=10, pady=(0, 8))

        # ── Parameters Card ────────────────────────────────────────────
        self._create_section_label("Simulation Parameters", row=2)
        
        self.inputs = {}
        # field_type = 'int' | 'float' | 'str'  controls character-level filtering
        fields = [
            ("Population Size",             "population_size",            "200",         "int"),
            ("Initial Infected",            "initial_infected",           "5",           "int"),
            ("Incubation Period (days)",    "incubation_period",          "5.0",         "float"),
            ("Infectious Duration (days)",  "infectious_duration",        "7.0",         "float"),
            ("Simulation Duration (days)",  "simulation_duration",        "100",         "int"),
            ("Transmission Severity (0–1)", "base_transmission_severity", "0.5",         "float"),
            ("Disease Type",               "disease_type",               "Generic Flu",  "str"),
        ]

        for i, (label, key, default, ftype) in enumerate(fields):
            self._add_input_field(i + 3, label, key, default, ftype)

        # ── Scenario Card ──────────────────────────────────────────────
        self._create_section_label("Interaction Scenario", row=len(fields) + 3)
        
        self.scenario_var = ctk.StringVar(value="Normal")
        scenarios = [
            ("Normal Random Mixing",   "Normal"),
            ("Central Gathering",      "Gathering"),
            ("Restricted Movement",    "Restricted"),
            ("Localized Clusters",     "Clusters"),
        ]

        self._scenario_descriptions = {
            "Normal":     "Agents move freely and interact uniformly across the entire space. "
                          "Models a well-mixed population with no spatial constraints.",
            "Gathering":  "A central hub (market, venue) attracts agents periodically, "
                          "creating bursts of high-contact intensity that can trigger super-spreader events.",
            "Restricted": "Agents are confined to grid cells with limited cross-cell contact, "
                          "simulating lockdown or social-distancing measures that reduce mobility.",
            "Clusters":   "Population is split into 4 quadrants with occasional cross-cluster travelers. "
                          "Models distinct communities connected by essential workers or visitors.",
        }
        
        for i, (text, val) in enumerate(scenarios):
            rb = ctk.CTkRadioButton(self.scroll_frame, text=text,
                                    variable=self.scenario_var, value=val,
                                    font=("Roboto", 13),
                                    command=self._update_scenario_desc)
            rb.grid(row=len(fields) + 4 + i, column=0, sticky="w", padx=10, pady=5)

        # Scenario description label (updates on selection)
        desc_row = len(fields) + 4 + len(scenarios)
        self.scenario_desc_lbl = ctk.CTkLabel(
            self.scroll_frame, text=self._scenario_descriptions["Normal"],
            font=("Roboto", 11), text_color="gray60",
            wraplength=420, justify="left")
        self.scenario_desc_lbl.grid(row=desc_row, column=0, sticky="w", padx=14, pady=(4, 10))

        # ── Action Area ────────────────────────────────────────────────
        self.action_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.action_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=20)

        self.start_btn = ctk.CTkButton(self.action_frame, text="Start Simulation ▶",
                                       font=("Roboto Medium", 14),
                                       height=45,
                                       command=self.on_start)
        self.start_btn.pack(fill="x")

        self.status_lbl = ctk.CTkLabel(self.action_frame, text="Ready",
                                       text_color="gray60", font=("Roboto", 12))
        self.status_lbl.pack(pady=(10, 0))

    def _create_section_label(self, text, row):
        lbl = ctk.CTkLabel(self.scroll_frame, text=text,
                           font=("Roboto Medium", 14), text_color=("#3B8ED0", "#1F6AA5"))
        lbl.grid(row=row, column=0, sticky="w", padx=5, pady=(20, 10))

    def _add_input_field(self, row, label_text, key, default, field_type='str'):
        frame = ctk.CTkFrame(self.scroll_frame, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", padx=5, pady=4)
        frame.grid_columnconfigure(1, weight=1)

        lbl = ctk.CTkLabel(frame, text=label_text, font=("Roboto", 13))
        lbl.grid(row=0, column=0, sticky="w")

        entry = ctk.CTkEntry(frame, width=120)
        entry.insert(0, default)
        entry.grid(row=0, column=1, sticky="e")
        self.inputs[key] = entry

        # Attach character-level validation so non-numeric keys are rejected live
        if field_type == 'int':
            vcmd = self._vcmd_int
            try:
                entry._entry.configure(validate='key', validatecommand=vcmd)
            except AttributeError:
                pass
        elif field_type == 'float':
            vcmd = self._vcmd_float
            try:
                entry._entry.configure(validate='key', validatecommand=vcmd)
            except AttributeError:
                pass
        elif field_type == 'str':
            try:
                entry._entry.configure(validate='key', validatecommand=self._vcmd_str)
            except AttributeError:
                pass

    def _update_scenario_desc(self):
        """Update the scenario description label when a radio button is clicked."""
        val = self.scenario_var.get()
        desc = self._scenario_descriptions.get(val, "")
        self.scenario_desc_lbl.configure(text=desc)

    def _load_presets(self) -> dict:
        """Load named presets from presets.json next to this file."""
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets.json")
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            return {}

    def _on_preset_selected(self, choice: str):
        """Fill all user-input form fields from the selected preset.
        Interaction Scenario is intentionally left for the user to choose."""
        if not choice or choice.startswith("\u2014") or choice not in self._presets:
            return
        preset = self._presets[choice]
        for key, value in preset.items():
            if key in self.inputs:
                entry = self.inputs[key]
                entry.delete(0, "end")
                entry.insert(0, str(value))

    def on_start(self):
        """Comprehensive validation then launch simulation in a thread."""
        errors: list[str] = []

        # ── helpers: parse and range-check each field ─────────────────
        def _int(key, label, lo=None, hi=None):
            raw = self.inputs[key].get().strip()
            if not raw:
                errors.append(f"• '{label}' cannot be empty.")
                return None
            try:
                v = int(raw)
            except ValueError:
                errors.append(f"• '{label}' must be a whole number with no letters or symbols.")
                return None
            if lo is not None and v < lo:
                errors.append(f"• '{label}' must be at least {lo} (you entered {v}).")
                return None
            if hi is not None and v > hi:
                errors.append(f"• '{label}' must be at most {hi:,} (you entered {v:,}).")
                return None
            return v

        def _float(key, label, lo=None, hi=None):
            raw = self.inputs[key].get().strip()
            if not raw:
                errors.append(f"• '{label}' cannot be empty.")
                return None
            try:
                v = float(raw)
            except ValueError:
                errors.append(f"• '{label}' must be a number (e.g. 0.5 or 7.0).")
                return None
            if lo is not None and v < lo:
                errors.append(f"• '{label}' must be at least {lo} (you entered {v}).")
                return None
            if hi is not None and v > hi:
                errors.append(f"• '{label}' must be at most {hi} (you entered {v}).")
                return None
            return v

        pop  = _int  ('population_size',            'Population Size',         lo=2,   hi=5000)
        init = _int  ('initial_infected',            'Initial Infected',        lo=1)
        inc  = _float('incubation_period',           'Incubation Period',       lo=0.5, hi=60.0)
        inf  = _float('infectious_duration',         'Infectious Duration',     lo=0.5, hi=60.0)
        dur  = _int  ('simulation_duration',         'Simulation Duration',     lo=5,   hi=3650)
        sev  = _float('base_transmission_severity',  'Transmission Severity',   lo=0.0, hi=1.0)
        dis  = self.inputs['disease_type'].get().strip()

        if not dis:
            errors.append("• 'Disease Type' cannot be empty.")
        elif len(dis) > 60:
            errors.append("• 'Disease Type' is too long (max 60 characters).")

        # cross-field: initial infected must be fewer than population
        if pop is not None and init is not None:
            if init >= pop:
                errors.append(
                    f"• 'Initial Infected' ({init}) must be less than "
                    f"'Population Size' ({pop}). At least one person must start healthy."
                )

        if errors:
            messagebox.showerror(
                "Invalid Input — Please Fix the Following",
                "\n\n".join(errors)
            )
            self.status_lbl.configure(text="Please correct the errors above.",
                                       text_color="red")
            return

        config = {
            'population_size':            pop,
            'initial_infected':           init,
            'incubation_period':          inc,
            'infectious_duration':        inf,
            'simulation_duration':        dur,
            'base_transmission_severity': sev,
            'disease_type':               dis,
            'scenario':                   self.scenario_var.get(),
        }

        self.status_lbl.configure(text="⏳ Launching simulation...", text_color="#3B8ED0")
        self.start_btn.configure(state="disabled")
        self.update()

        print(f"Launching config: {config}")

        from sim_launcher import run_spatial_simulation

        def _run():
            try:
                run_spatial_simulation(config)
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Simulation Error", str(e)))
            finally:
                self.after(0, lambda: self.start_btn.configure(state="normal"))
                self.after(0, lambda: self.status_lbl.configure(
                    text="Ready", text_color="gray60"))

        threading.Thread(target=_run, daemon=True).start()

def run_gui():
    app = SEIRConfigGUI()
    app.mainloop()

if __name__ == "__main__":
    run_gui()
