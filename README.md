# ML-Driven SEIR Disease Spread Simulation

An interactive, agent-based disease spread simulator powered by a pre-trained machine learning model. Agents (stickmen) move through a 2D space, and the ML model drives infection probability at every simulation step in real time — visualized through a live Pygame window and embedded Matplotlib graphs.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Step-by-Step Setup](#2-step-by-step-setup)
3. [Installing Required Libraries](#3-installing-required-libraries)
4. [Project Files — What You Need](#4-project-files--what-you-need)
5. [Running the Program](#5-running-the-program)
6. [Using the Application](#6-using-the-application)
7. [Simulation Controls](#7-simulation-controls)
8. [Output and Saving Results](#8-output-and-saving-results)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Prerequisites

Before anything else, make sure you have the following installed on your machine.

### Python 3.10 or higher

This project requires **Python 3.10, 3.11, or 3.12**. Python 3.13+ is not recommended as some libraries may not yet be fully compatible.

**To check if Python is already installed:**

Open a terminal (Command Prompt, PowerShell, or Git Bash) and run:

```
python --version
```

If you see `Python 3.x.x`, you are good. If you get an error or see a version below 3.10, you need to install or upgrade Python.

**To install Python:**

1. Go to [https://www.python.org/downloads/](https://www.python.org/downloads/)
2. Click **Download Python 3.x.x** (the latest stable 3.10–3.12 release)
3. Run the installer
4. **IMPORTANT:** On the first screen of the installer, check the box that says **"Add Python to PATH"** before clicking Install Now
5. Complete the installation

### Git Bash (Optional — Windows only)

Git Bash is not required to run this project, but it provides a Unix-style terminal that many developers prefer on Windows.

- Download from [https://git-scm.com/downloads](https://git-scm.com/downloads)
- Run the installer with default settings
- After installation, you can open Git Bash from the Start Menu

You can also use **Command Prompt**, **PowerShell**, or **Windows Terminal** — all work equally well for this project.

### pip (Python Package Installer)

`pip` is bundled with Python 3.10+. Verify it is available:

```
pip --version
```

If it is missing, run:

```
python -m ensurepip --upgrade
```

---

## 2. Step-by-Step Setup

It is strongly recommended to use a **virtual environment** to keep this project's dependencies isolated from your system Python installation.

### Step 1 — Open a Terminal

- **Windows:** Open Command Prompt, PowerShell, or Git Bash
- **macOS/Linux:** Open Terminal

### Step 2 — Navigate to the Project Folder

```
cd path/to/SimulationProject
```

Replace `path/to/SimulationProject` with the actual path, for example:

```
cd C:\Users\YourName\Downloads\SimulationProject
```

### Step 3 — Create a Virtual Environment

```
python -m venv .venv
```

This creates a hidden `.venv` folder inside the project directory.

### Step 4 — Activate the Virtual Environment

**Windows (Command Prompt):**
```
.venv\Scripts\activate
```

**Windows (PowerShell):**
```
.venv\Scripts\Activate.ps1
```

> If PowerShell blocks this with an execution policy error, run:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
> then try activating again.

**Windows (Git Bash):**
```
source .venv/Scripts/activate
```

**macOS / Linux:**
```
source .venv/bin/activate
```

Once activated, your terminal prompt will show `(.venv)` at the beginning.

### Step 5 — Confirm Activation

```
python --version
pip --version
```

Both should report paths inside your `.venv` folder.

---

## 3. Installing Required Libraries

With the virtual environment active, install all required packages using the following command:

```
pip install pygame customtkinter matplotlib numpy joblib scikit-learn
```

### What Each Library Does

| Library | Purpose |
|---|---|
| `pygame` | Renders the real-time simulation window with moving agents |
| `customtkinter` | Powers the modern dark-mode configuration GUI |
| `matplotlib` | Draws the live SEIR graphs embedded in the simulation |
| `numpy` | Handles numerical arrays for simulation calculations |
| `joblib` | Loads the pre-trained ML model (`seir_ml_model.joblib`) |
| `scikit-learn` | Required at runtime because the ML model was trained with it |

> **Note:** `tkinter` is part of Python's standard library and does **not** need to be installed separately. It is included in standard Python installers for Windows and macOS. If you are on Linux and `tkinter` is missing, install it with: `sudo apt-get install python3-tk`

### Verifying the Installation

After `pip install` completes, verify the key packages are present:

```
pip show pygame customtkinter matplotlib numpy joblib scikit-learn
```

Each package should show its name and version without errors.

---

## 4. Project Files — What You Need

Make sure all of the following files are present in your project folder. **The simulation cannot start if any are missing.**

```
SimulationProject/
├── main.py                  ← Entry point — run this file
├── config_gui.py            ← Configuration GUI (CustomTkinter)
├── sim_launcher.py          ← Bridge between GUI and Pygame
├── sim_window.py            ← Main Pygame visualization window
├── seir_engine.py           ← Agent-based SEIR simulation engine
├── graph_renderer.py        ← Matplotlib graph renderer
├── stickman_sprites.py      ← Procedural stickman animation system
├── report_generator.py      ← Final metrics report generator
├── seir_ml_model.joblib     ← Pre-trained ML model (REQUIRED)
└── presets.json             ← Built-in disease scenario presets
```

> **Critical:** `seir_ml_model.joblib` must be present in the root of the project folder. The simulation **will not run** without it. This file contains the pre-trained machine learning model that controls infection probability.

---

## 5. Running the Program

1. Open a terminal and navigate to the project folder
2. Activate the virtual environment (see Step 4 of Setup above)
3. Run the entry point:

```
python main.py
```

The **Configuration GUI** will open — a dark-themed window where you set all simulation parameters before starting.

---

## 6. Using the Application

### The Configuration GUI

When you run `python main.py`, a dark-mode configuration window appears. Fill in the parameters before launching the simulation.

#### Parameters Explained

| Parameter | Description | Recommended Range |
|---|---|---|
| **Population Size** | Total number of agents in the simulation | 50 – 500 |
| **Initial Infected** | How many agents start already infectious at day 0 | 1 – 20 |
| **Incubation Period** | Days an agent spends Exposed before becoming Infectious | 1.0 – 14.0 |
| **Infectious Duration** | Days an agent remains Infectious before Recovering | 3.0 – 21.0 |
| **Simulation Duration** | Maximum number of simulation days to run | 30 – 365 |
| **Base Transmission Severity** | A 0.0–1.0 severity modifier fed to the ML model | 0.1 – 1.0 |
| **Disease Type** | Label for display and reporting purposes | Select from dropdown |

#### Quick-Start Presets

Click any preset button to auto-fill all fields with a realistic disease profile:

| Preset | Disease Profile |
|---|---|
| **Flu-like** | Fast spread, short duration (Influenza) |
| **COVID-like** | Moderate spread, longer incubation (COVID-19) |
| **Ebola-like** | Slow spread, high severity, long infectious period |
| **Measles-like** | Very high transmissibility |

#### Interaction Scenarios

Select one scenario using the radio buttons. The scenario changes how agents move and interact, which alters the contact patterns fed to the ML model:

| Scenario | Description |
|---|---|
| **Normal Random Mixing** | Agents move freely — uniform contact across the population |
| **Central Gathering Location** | A central hub (e.g., market) draws agents in, increasing contact intensity |
| **Localized Clusters** | Population split into quadrants with limited cross-group contact |
| **Restricted Movement** | Agents confined to rooms — simulates a lockdown or shelter-in-place |

#### Launching the Simulation

Click **Start Simulation** once all parameters are set. The Pygame visualization window will open and the simulation begins immediately.

---

## 7. Simulation Controls

Once the simulation window is open:

| Control | Action |
|---|---|
| **Speed button (top-right)** | Cycles through 1×, 3×, and 10× simulation speed |
| **Close window / `X` button** | Stops the simulation |

#### Reading the Simulation Window

- **Left/centre panel:** The simulation space with moving stickman agents
  - 🔵 **Blue** — Susceptible (healthy, not yet infected)
  - 🟡 **Yellow** — Exposed (infected but not yet contagious)
  - 🔴 **Red** — Infectious (actively spreading the disease)
  - 🟢 **Green** — Recovered (immune)
  - Red pulsing rings around Infectious agents indicate active contagion radius
- **Right panel (Dashboard):**
  - Current simulation day
  - Live S / E / I / R counts
  - ML-predicted transmission risk bar
  - Embedded Matplotlib graphs (infection curve, SEIR dynamics, risk trend)

#### End-of-Simulation Screen

When the simulation ends (either the epidemic burns out or the maximum duration is reached), a detailed **Final Report Card** overlays the screen showing:

- Total infected and attack rate
- Peak infection count and day
- Epidemic duration
- Estimated R₀
- Final S, E, I, R compartment counts
- Severity badges (🟢 / 🟡 / 🔴) for each metric

---

## 8. Output and Saving Results

On the end screen, two buttons are available:

| Button | What It Does |
|---|---|
| **Save Results** | Opens a file dialog — save the full report as `.txt`, metrics as `.json` or `.csv`, and the graph as `.png` |
| **Exit** | Closes the simulation window |

Saved files land wherever you choose in the file dialog.

---

## 9. Troubleshooting

### `ModuleNotFoundError: No module named 'pygame'` (or any other library)

The virtual environment may not be activated, or the packages were not installed into it.

1. Confirm the virtual environment is active (you should see `(.venv)` in your prompt)
2. Run the install command again: `pip install pygame customtkinter matplotlib numpy joblib scikit-learn`

---

### `FileNotFoundError` — ML model not found

The file `seir_ml_model.joblib` is missing from the project folder. Place it in the root `SimulationProject/` directory alongside `main.py`. The simulation cannot run without it.

---

### The GUI window opens but is blank or crashes immediately

This is usually a `customtkinter` version issue. Try upgrading it:

```
pip install --upgrade customtkinter
```

---

### `No module named 'tkinter'` on Linux

Install tkinter for your Python version:

```
sudo apt-get install python3-tk        # Debian / Ubuntu
sudo dnf install python3-tkinter       # Fedora
```

---

### Pygame window is very slow or laggy

Reduce the population size in the configuration GUI. Large populations (400+) are computationally intensive, especially at 10× speed. A population of 100–200 agents runs smoothly on most machines.

---

### PowerShell blocks virtual environment activation

Run the following once in PowerShell (as your regular user, not Administrator):

```
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate the environment again.

---

### `UserWarning: InconsistentVersionWarning` in the terminal

This warning is suppressed automatically and is harmless. It means the version of `scikit-learn` on your machine differs slightly from the one used to train the model. The model functions correctly regardless.

---

## Quick-Start Summary

```bash
# 1. Navigate to the project folder
cd path/to/SimulationProject

# 2. Create virtual environment
python -m venv .venv

# 3. Activate it
#    Windows CMD:        .venv\Scripts\activate
#    Windows PowerShell: .venv\Scripts\Activate.ps1
#    Git Bash / macOS:   source .venv/Scripts/activate

# 4. Install dependencies
pip install pygame customtkinter matplotlib numpy joblib scikit-learn

# 5. Run the simulation
python main.py
```
