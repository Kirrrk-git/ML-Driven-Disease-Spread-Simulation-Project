"""
main.py — Application Entry Point
Launches the Tkinter GUI for the ML-driven SEIR spatial simulation.
The GUI collects user parameters and scenario, then starts the Pygame visualizer.
"""
from config_gui import run_gui

if __name__ == "__main__":
    run_gui()
