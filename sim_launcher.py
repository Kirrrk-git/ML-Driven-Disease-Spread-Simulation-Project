from sim_window import PygameVisualizer
import sys
import traceback

def run_spatial_simulation(config):
    """
    Entry point for the spatial simulation.
    Instantiates the visualizer and starts the game loop.
    """
    try:
        print("Initializing Pygame Visualizer...")
        vis = PygameVisualizer(config)
        print("Starting Simulation Loop...")
        vis.run()
    except Exception as e:
        print(f"Simulation Crashed: {e}")
        traceback.print_exc()
