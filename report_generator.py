"""
report_generator.py — Structured Human-Interpretable Simulation Report Generator

This module transforms the raw numeric output of the ML-driven SEIR simulation into
a clearly organized, richly annotated document.  Every metric is accompanied by:
  - A plain-language explanation of what it measures,
  - A severity-coded badge (🟢 / 🟡 / 🔴) indicating whether the value is
    epidemiologically favourable or concerning,
  - A contextual interpretation sentence grounding the number in real-world meaning.

The same content is rendered both to the terminal (with Unicode box-drawing and
emoji) and to a plain .txt file (with ASCII fallback for compatibility).
"""

from __future__ import annotations
from typing import Any
import datetime


# ── helpers ───────────────────────────────────────────────────────────────────

def _badge(level: str) -> str:
    """Return an emoji badge for a given severity level."""
    return {"green": "🟢", "yellow": "🟡", "red": "🔴", "blue": "🔵", "grey": "⚪"}.get(level, "⚪")


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _or_na(v: Any, fmt: str = "{}") -> str:
    if v is None:
        return "N/A"
    return fmt.format(v)


def _bar(value: float, max_val: float = 1.0, width: int = 20, fill: str = "█", empty: str = "░") -> str:
    """Return an ASCII progress bar string."""
    ratio = min(1.0, max(0.0, value / max_val)) if max_val > 0 else 0.0
    filled = round(ratio * width)
    return fill * filled + empty * (width - filled)


# ── interpretation helpers ─────────────────────────────────────────────────────

def _interpret_attack_rate(rate: float, population: int) -> tuple[str, str]:
    """Return (badge_level, interpretation_text) for the attack rate."""
    pct = rate * 100
    if pct <= 5:
        level = "green"
        text = (
            f"Only {pct:.1f}% of the population was infected — the disease was "
            "effectively contained. Most individuals were never exposed."
        )
    elif pct <= 20:
        level = "yellow"
        text = (
            f"{pct:.1f}% of the population was infected. This is a moderate outbreak — "
            "significant spread occurred but a large portion of the population was spared."
        )
    elif pct <= 50:
        level = "red"
        text = (
            f"{pct:.1f}% of the population was infected — a serious epidemic. More than "
            "half the population remained unaffected, but the burden was substantial."
        )
    elif pct >= 98.0:
        level = "red"
        text = (
            f"{pct:.1f}% of the population was infected — transmission reached complete "
            f"saturation. {'The entire population was infected; no individuals remained uninfected.' if pct >= 99.9 else f'Virtually no individuals escaped exposure — only the final {100-pct:.1f}% remained uninfected at simulation end.'}"
        )
    else:
        level = "red"
        text = (
            f"{pct:.1f}% of the population was infected — a severe epidemic. Only "
            f"{100 - pct:.1f}% of individuals were never exposed."
        )
    return level, text


def _interpret_r0(r0: float) -> tuple[str, str]:
    """Interpret the basic reproduction number."""
    if r0 < 1.0:
        level = "green"
        text = (
            f"R₀ = {r0:.2f}: On average, each infected person passed the disease to fewer than "
            "1 other person. The disease could not sustain itself and would fade out naturally."
        )
    elif r0 < 2.0:
        level = "yellow"
        text = (
            f"R₀ = {r0:.2f}: Each infected person passed the disease to roughly 1–2 others. "
            "The disease spread slowly — similar to seasonal flu in a partially immune population."
        )
    elif r0 < 4.0:
        level = "red"
        text = (
            f"R₀ = {r0:.2f}: Each infected person passed the disease to about {r0:.1f} others. "
            "This is a moderately high level of spread, similar to COVID-19 in its early phases."
        )
    else:
        level = "red"
        text = (
            f"R₀ = {r0:.2f}: Extremely contagious — each person infected roughly {r0:.1f} others at "
            "the start. This is comparable to measles or chickenpox and will expose a very large "
            "share of the population."
        )
    return level, text


def _interpret_rt(peak_rt: float, final_rt: float, herd_day) -> tuple[str, str]:
    """Interpret reproduction numbers in context.
    Rt (effective reproduction number) measures how many people each infected person
    is currently spreading the disease to. When Rt > 1 the outbreak grows; when Rt < 1 it shrinks."""
    if final_rt < 1.0 and herd_day is not None:
        level = "green"
        text = (
            f"Rt (the live spread rate) peaked at {peak_rt:.2f} then fell below 1.0 on "
            f"Day {herd_day} — meaning each sick person was infecting fewer than 1 new person. "
            "Once below 1.0, the outbreak could no longer grow and began to die out."
        )
    elif final_rt < 1.0:
        level = "yellow"
        text = (
            f"By the end of the simulation, the spread rate (Rt) had dropped to {final_rt:.2f}, "
            f"down from a peak of {peak_rt:.2f} earlier in the outbreak. "
            "The epidemic was slowing, but no clear immunity threshold was reached."
        )
    elif final_rt >= 1.0 and peak_rt >= 2.0:
        level = "red"
        text = (
            f"The spread rate (Rt) peaked at {peak_rt:.2f} and was still at {final_rt:.2f} when "
            "the simulation ended — meaning the outbreak was still actively growing. "
            "More infections would be expected if the simulation had continued."
        )
    else:
        level = "yellow"
        text = (
            f"The spread rate (Rt) moved between {final_rt:.2f} and {peak_rt:.2f}. The disease "
            "was spreading but never explosively — a slow-burning pattern with moderate growth."
        )
    return level, text


def _interpret_generation_time(mgt, msi, mio) -> str:
    parts = []
    if mgt is not None:
        parts.append(
            f"On average, it took {mgt:.1f} days for one infected person to pass the disease "
            "to the next person (called the generation time)."
        )
    if msi is not None:
        parts.append(
            f"The gap between when one person showed symptoms and when the person they infected "
            f"showed symptoms averaged {msi:.1f} days (the serial interval)."
        )
    if mio is not None:
        parts.append(
            f"The time from first exposure to becoming contagious averaged {mio:.1f} days "
            "(the incubation period)."
        )
    if not parts:
        return "Not enough transmission data to calculate timing — the outbreak may have been too small."
    return " ".join(parts)


def _interpret_chain_depth(depth: int) -> str:
    if depth <= 1:
        return (
            f"The disease spread only {depth} step(s) from the originally infected individuals. "
            "Spread was very limited — most new infections came directly from the seed cases."
        )
    elif depth <= 5:
        return (
            f"The disease spread through {depth} steps (generations) before stopping. "
            "For example, a depth of 3 means: seed infected person A, who infected person B, "
            "who infected person C. This is typical of a limited, manageable outbreak."
        )
    else:
        return (
            f"The disease spread through {depth} generations of infection — meaning it kept "
            "passing from person to person in long chains. This indicates widespread, "
            "sustained transmission throughout the community."
        )


def _interpret_superspreader(top20_pct: float, max_sec: int, mean_sec: float) -> tuple[str, str]:
    if top20_pct >= 70:
        level = "red"
        text = (
            f"A small group drove most of the spread: the top 20% of infected individuals "
            f"were responsible for {top20_pct:.0f}% of all new infections. One person alone "
            f"infected up to {max_sec} others (a super-spreader event), while the average "
            f"was only {mean_sec:.1f} — confirming that a few people drove the majority of spread."
        )
    elif top20_pct >= 50:
        level = "yellow"
        text = (
            f"Some people spread the disease much more than others: the top 20% of infected "
            f"individuals caused {top20_pct:.0f}% of all new infections, with one person "
            f"infecting as many as {max_sec} others. Transmission was uneven but not extreme."
        )
    elif top20_pct > 0:
        level = "green"
        text = (
            f"Spread was fairly even across individuals: the top 20% of infected people "
            f"caused {top20_pct:.0f}% of new infections — close to what would be expected "
            "if everyone spread the disease equally. No dominant super-spreaders were present."
        )
    else:
        level = "grey"
        text = "Not enough infection data to analyze spreading patterns — the outbreak may have been too small."
    return level, text


def _interpret_doubling_time(initial_dt, fastest_dt) -> str:
    if initial_dt is None and fastest_dt is None:
        return "Doubling time could not be calculated — the outbreak may have been too small."
    parts = []
    if initial_dt is not None:
        parts.append(
            f"The number of infected people first doubled (from the initial seed cases) "
            f"after {initial_dt} days."
        )
    if fastest_dt is not None:
        parts.append(
            f"At its fastest point, the number of cases doubled every {fastest_dt} day(s)."
        )
        if fastest_dt <= 3:
            parts.append("This is extremely fast growth — the outbreak was expanding very rapidly.")
        elif fastest_dt <= 7:
            parts.append("Doubling in under a week means the outbreak was under significant pressure to grow.")
        else:
            parts.append("A slower doubling time means the outbreak was growing, but at a manageable pace.")
    return " ".join(parts)


def _interpret_risk(avg: float, max_r: float, max_day: int) -> tuple[str, str]:
    if avg <= 0.15:
        level = "green"
        text = (
            f"The AI model calculated a low average chance of transmission per contact ({avg:.2%}). "
            "Most close encounters between a healthy person and an infected person did not result "
            "in a new infection."
        )
    elif avg <= 0.40:
        level = "yellow"
        text = (
            f"The AI model estimated a moderate average transmission chance per contact ({avg:.2%}). "
            f"Risk was highest on Day {max_day} at {max_r:.2%}, when the epidemic was at its peak pressure."
        )
    else:
        level = "red"
        text = (
            f"The AI model estimated a high chance of transmission per contact ({avg:.2%}), "
            f"peaking at {max_r:.2%} on Day {max_day}. This reflects a highly infectious "
            "disease spreading in a densely connected population."
        )
    return level, text


def _interpret_activity(avg_contacts: float, peak_contacts: int, avg_mobility: float, scenario: str) -> str:
    scen = scenario.lower()
    if "restricted" in scen:
        context = "consistent with a lockdown scenario where movement is highly constrained"
    elif "gathering" in scen:
        context = "reflecting elevated contact intensity from central gathering hub activity"
    elif "clusters" in scen:
        context = "reflecting within-cluster mixing with rare cross-cluster bridging"
    else:
        context = "consistent with random mixing across the full population"
    return (
        f"On average, {avg_contacts:.0f} proximity contact events occurred per day, "
        f"peaking at {peak_contacts} — {context}. Average agent mobility was {avg_mobility:.3f}."
    )


def _generate_conclusion(metrics: dict, config: dict) -> str:
    """Generate a 2-3 sentence plain-language conclusion from the metrics."""
    attack_rate = metrics.get('attack_rate', 0)
    attack_pct = attack_rate * 100
    total_inf = metrics.get('total_infected', 0)
    peak_day = metrics.get('peak_day', 0)
    peak_I = metrics.get('peak_I', 0)
    final_rt = metrics.get('final_rt', 0)
    duration = metrics.get('active_duration', metrics.get('epidemic_duration', 0))
    herd_day = metrics.get('herd_immunity_day')
    population = metrics.get('final_S', 0) + total_inf

    if attack_pct <= 5:
        severity_phrase = "was effectively contained"
    elif attack_pct <= 25:
        severity_phrase = "produced a moderate outbreak"
    elif attack_pct <= 60:
        severity_phrase = "caused a significant epidemic"
    elif attack_pct >= 98.0:
        severity_phrase = "reached complete transmission saturation, infecting the entire population"
    else:
        severity_phrase = "swept through the vast majority of the population"

    sentence1 = (
        f"The simulated epidemic {severity_phrase}, ultimately infecting {total_inf} of "
        f"{population} individuals ({attack_pct:.1f}%) over {duration} active days."
    )

    if peak_I > 0:
        sentence2 = (
            f"Simultaneous infections peaked at {peak_I} on Day {peak_day}, "
            f"representing the highest healthcare burden point."
        )
    else:
        sentence2 = ""

    if herd_day is not None:
        sentence3 = (
            f"Population immunity threshold was crossed on Day {herd_day}, "
            "after which the epidemic self-extinguished."
        )
    elif final_rt < 1.0:
        sentence3 = (
            "By simulation end, Rt had fallen below 1.0, indicating the epidemic was "
            "decelerating and would eventually self-resolve."
        )
    else:
        sentence3 = (
            f"The epidemic was still active at simulation end (Rt = {final_rt:.2f}), "
            "suggesting further spread would occur given more time."
        )

    return " ".join(filter(None, [sentence1, sentence2, sentence3]))


# ── Main class ─────────────────────────────────────────────────────────────────

class SimulationReportGenerator:
    """
    Generates richly structured, human-interpretable simulation reports.

    Usage:
        gen = SimulationReportGenerator(metrics, config)
        gen.print_console_report()
        report_text = gen.generate_text_report()
    """

    def __init__(self, metrics: dict, config: dict):
        self.m = metrics
        self.cfg = config
        self._built = False
        self._sections: list[tuple[str, str]] = []  # (section_title, content)
        self._conclusion = ""
        self._build()

    # ── Build all sections ──────────────────────────────────────────────────

    def _build(self):
        m = self.m
        cfg = self.cfg
        population = m.get('final_S', 0) + m.get('total_infected', 0)
        scenario = cfg.get('scenario', 'Unknown')
        disease = cfg.get('disease_type', 'Unknown')
        severity = cfg.get('base_transmission_severity', 0)

        sections = []

        # ── 1. Simulation Setup ──────────────────────────────────────────
        setup_lines = [
            f"  {'Scenario':<30} {scenario}",
            f"  {'Disease Type':<30} {disease}",
            f"  {'Population Size':<30} {population}",
            f"  {'Initial Infected (Seeds)':<30} {m.get('initial_infected', '?')}",
            f"  {'Base Transmission Severity':<30} {severity:.2f}",
            f"  {'Incubation Period':<30} {cfg.get('incubation_period', '?')} days",
            f"  {'Infectious Duration':<30} {cfg.get('infectious_duration', '?')} days",
            f"  {'Simulation Duration':<30} {cfg.get('simulation_duration', '?')} days",
        ]
        interp = (
            "  💡 These are the parameters used to configure this simulation run. "
            "They define the disease biology, population structure, and scenario "
            "being modelled. All metrics below are interpreted within this context."
        )
        sections.append(("SIMULATION SETUP", "\n".join(setup_lines) + "\n\n" + interp))

        # ── 2. Epidemic Summary ──────────────────────────────────────────
        attack_rate = m.get('attack_rate', 0)
        total_inf = m.get('total_infected', 0)
        secondary = m.get('secondary_cases', 0)
        never = m.get('never_infected', 0)
        a_level, a_text = _interpret_attack_rate(attack_rate, population)
        bar_str = _bar(attack_rate, 1.0, 30)
        summary_lines = [
            f"  {'Total Infected (cumulative)':<35} {total_inf:>6}",
            f"  {'Initial Seeds (index cases)':<35} {m.get('initial_infected', 0):>6}",
            f"  {'Secondary Cases (spread from infected)':<35} {secondary:>6}",
            f"  {'Never Infected (remained healthy)':<35} {never:>6}",
            f"  {'Attack Rate':<35} {_pct(attack_rate):>6}  {_badge(a_level)}",
            f"  {'  '}{bar_str}  [{_pct(attack_rate)}]",
        ]
        summary_lines.append(f"\n  💡 {a_text}")
        sections.append(("EPIDEMIC SUMMARY", "\n".join(summary_lines)))

        # ── 3. Reproduction Numbers ──────────────────────────────────────
        r0 = m.get('r0_from_gen0', 0)
        peak_rt = m.get('peak_rt', 0)
        peak_rt_day = m.get('peak_rt_day', 0)
        final_rt = m.get('final_rt', 0)
        herd_day = m.get('herd_immunity_day')
        r0_level, r0_text = _interpret_r0(r0)
        rt_level, rt_text = _interpret_rt(peak_rt, final_rt, herd_day)

        hi_str = f"Day {herd_day}" if herd_day is not None else "Not reached"
        hi_badge = _badge("green") if herd_day is not None else _badge("grey")
        rt_bar = _bar(min(peak_rt / 5.0, 1.0), 1.0, 30)
        repro_lines = [
            f"  {'Basic R₀ (avg spread from seed cases)':<35} {r0:>6.2f}  {_badge(r0_level)}",
            f"  {'  '}{_bar(min(r0 / 5.0, 1.0), 1.0, 30)}  [max ~5]",
            f"  {'Peak Effective Rt':<35} {peak_rt:>6.2f}  (Day {peak_rt_day})",
            f"  {'  '}{rt_bar}  [max ~5]",
            f"  {'Final Effective Rt':<35} {final_rt:>6.2f}  {_badge(rt_level)}",
            f"  {'Herd Immunity (Rt fell below 1)':<35} {hi_str:>14}  {hi_badge}",
        ]
        repro_lines.append(f"\n  💡 R₀: {r0_text}")
        repro_lines.append(f"\n     Rt: {rt_text}")
        sections.append(("REPRODUCTION NUMBERS", "\n".join(repro_lines)))

        # ── 4. Transmission Analysis ─────────────────────────────────────
        mgt = m.get('mean_generation_time')
        msi = m.get('mean_serial_interval')
        mio = m.get('mean_incubation_obs')
        depth = m.get('max_generation', 0)
        trans_lines = [
            f"  {'Mean Generation Time':<35} {_or_na(mgt, '{:.2f} days')}",
            f"  {'Mean Serial Interval':<35} {_or_na(msi, '{:.2f} days')}",
            f"  {'Observed Incubation Period (E→I time)':<35} {_or_na(mio, '{:.2f} days')}",
            f"  {'Transmission Chain Depth':<35} {depth} generations",
        ]
        trans_lines.append(f"\n  💡 {_interpret_generation_time(mgt, msi, mio)}")
        trans_lines.append(f"\n     {_interpret_chain_depth(depth)}")
        sections.append(("TRANSMISSION ANALYSIS", "\n".join(trans_lines)))

        # ── 5. Superspreader Analysis ────────────────────────────────────
        top20 = m.get('superspreader_top20_pct', 0)
        max_sec = m.get('max_secondary_infections', 0)
        mean_sec = m.get('mean_secondary_infections', 0)
        sar = m.get('secondary_attack_rate', 0)
        ss_level, ss_text = _interpret_superspreader(top20, max_sec, mean_sec)
        top20_bar = _bar(top20 / 100.0, 1.0, 30)
        ss_lines = [
            f"  {'Top 20% of spreaders caused':<35} {top20:.1f}%  {_badge(ss_level)}",
            f"  {'  '}{top20_bar}  [{top20:.0f}%]",
            f"  {'Max infections caused by one person':<35} {max_sec:>6}",
            f"  {'Mean secondary infections':<35} {mean_sec:>6.2f}",
            f"  {'Secondary Attack Rate (SAR)':<35} {sar:.4f}  "
            f"({'1 in ' + str(round(1/sar)) if sar > 0 else 'N/A'} contacts led to transmission)",
        ]
        ss_lines.append(f"\n  💡 {ss_text}")
        if sar > 0:
            ss_lines.append(
                f"\n     SAR = {sar:.4f} means each close contact between a healthy and an "
                f"infectious person had a {sar*100:.2f}% chance of causing transmission."
            )
        sections.append(("SUPERSPREADER ANALYSIS", "\n".join(ss_lines)))

        # ── 6. Peak & Timing ─────────────────────────────────────────────
        peak_I = m.get('peak_I', 0)
        peak_day = m.get('peak_day', 0)
        peak_inc = m.get('peak_incidence', 0)
        peak_inc_day = m.get('peak_incidence_day')
        epi_dur = m.get('epidemic_duration', 0)
        active_dur = m.get('active_duration', 0)
        idt = m.get('initial_doubling_time')
        fdt = m.get('fastest_doubling_time')
        avg_daily = m.get('avg_daily_infections', 0)
        timing_lines = [
            f"  {'Most people sick at the same time':<35} {peak_I:>6}  (Day {peak_day})",
            f"  {'Highest single-day new infections':<35} {peak_inc:>6}  "
            f"(Day {_or_na(peak_inc_day, '{}')})",
            f"  {'Avg Daily New Infections':<35} {avg_daily:>6.2f}",
            f"  {'Epidemic Total Duration':<35} {epi_dur:>6} days",
            f"  {'Active Duration (days with spread)':<35} {active_dur:>6} days",
            f"  {'Initial Doubling Time':<35} {_or_na(idt, '{} days')}",
            f"  {'Fastest Doubling Time':<35} {_or_na(fdt, '{} days')}",
        ]
        timing_lines.append(f"\n  💡 {_interpret_doubling_time(idt, fdt)}")
        timing_lines.append(
            f"\n     The simultaneous infection peak of {peak_I} individuals on Day {peak_day} "
            f"represents the highest point of healthcare system strain — the moment when the "
            f"most people were simultaneously sick and contagious. After this peak, the epidemic curve declined."
        )
        sections.append(("PEAK & TIMING", "\n".join(timing_lines)))

        # ── 7. ML Transmission Risk Analytics ───────────────────────────
        avg_r = m.get('avg_risk', 0)
        max_r = m.get('max_risk', 0)
        min_r = m.get('min_risk', 0)
        max_r_day = m.get('max_risk_day', 0)
        r_level, r_text = _interpret_risk(avg_r, max_r, max_r_day)
        avg_bar = _bar(avg_r, 1.0, 30)
        max_bar = _bar(max_r, 1.0, 30)
        risk_lines = [
            f"  {'Average ML-Predicted Risk':<35} {avg_r:.4f}  ({avg_r:.1%})  {_badge(r_level)}",
            f"  {'  '}{avg_bar}  [avg]",
            f"  {'Maximum Risk (peak episode)':<35} {max_r:.4f}  ({max_r:.1%})  (Day {max_r_day})",
            f"  {'  '}{max_bar}  [max]",
            f"  {'Minimum Risk (low point)':<35} {min_r:.4f}  ({min_r:.1%})",
        ]
        risk_lines.append(f"\n  💡 {r_text}")
        risk_lines.append(
            "\n     The transmission risk score is calculated by a machine learning model that "
            "updates continuously based on how many people are currently infected, how many "
            "are still healthy, and the disease severity. Think of it as a live danger meter "
            "— it rises when the disease is spreading rapidly and falls as fewer healthy "
            "people remain to infect."
        )
        sections.append(("ML TRANSMISSION RISK ANALYTICS", "\n".join(risk_lines)))

        # ── 8. Agent Activity ────────────────────────────────────────────
        avg_contacts = m.get('avg_interactions', 0)
        peak_contacts = m.get('peak_interactions', 0)
        avg_mob = m.get('avg_mobility', 0)
        act_lines = [
            f"  {'Avg Contact Events / Day':<35} {avg_contacts:>8.1f}",
            f"  {'Peak Contact Events (single day)':<35} {peak_contacts:>8}",
            f"  {'Avg Agent Mobility (px/frame)':<35} {avg_mob:>8.3f}",
        ]
        act_lines.append(f"\n  💡 {_interpret_activity(avg_contacts, peak_contacts, avg_mob, scenario)}")
        act_lines.append(
            "\n     A contact occurs whenever a healthy person moves close enough to an "
            "infected person that transmission is possible. More contacts per day means more "
            "opportunities for the disease to spread. Mobility measures how actively people "
            "move around the space — more movement generally leads to more contacts."
        )
        sections.append(("AGENT ACTIVITY", "\n".join(act_lines)))

        # ── 9. Cluster Breakdown (conditional) ──────────────────────────
        cluster_inf = m.get('cluster_infection_totals')
        cluster_pop = m.get('cluster_population_totals')
        if cluster_inf and cluster_pop:
            quad_labels = ["Cluster A (Top-Left)", "Cluster B (Top-Right)",
                           "Cluster C (Bot-Left)", "Cluster D (Bot-Right)"]
            cl_lines = []
            for i, (inf, pop) in enumerate(zip(cluster_inf, cluster_pop)):
                label = quad_labels[i] if i < len(quad_labels) else f"Cluster {i}"
                pct_v = (inf / pop) if pop > 0 else 0
                bar = _bar(pct_v, 1.0, 20)
                cl_lines.append(
                    f"  {label:<28} {inf:>4}/{pop:<4}  {pct_v*100:>5.1f}%  {bar}"
                )
            max_pct = max((inf/pop if pop > 0 else 0) for inf, pop in zip(cluster_inf, cluster_pop))
            max_q = next(
                quad_labels[i] for i, (inf, pop) in enumerate(zip(cluster_inf, cluster_pop))
                if pop > 0 and (inf/pop) == max_pct
            )
            cl_lines.append(
                f"\n  💡 Each cluster (quadrant) hosted ~{population//4} individuals with limited "
                "cross-cluster contact. "
                f"The hardest-hit cluster was {max_q} ({max_pct*100:.0f}% attack rate). "
                "Differences in attack rate between clusters reflect the stochastic luck of "
                "where seed cases landed and whether travelers bridged cluster boundaries."
            )
            sections.append(("CLUSTER BREAKDOWN (Localized Clusters Scenario)", "\n".join(cl_lines)))

        # ── 10. Final Compartment Snapshot ──────────────────────────────
        fS = m.get('final_S', 0)
        fE = m.get('final_E', 0)
        fI = m.get('final_I', 0)
        fR = m.get('final_R', 0)
        total_pop = fS + fE + fI + fR
        bars = []
        for label, count, sym in [("S (Susceptible)", fS, "░"), ("R (Recovered)", fR, "█"),
                                   ("I (Infected)", fI, "▓"), ("E (Exposed)", fE, "▒")]:
            ratio = count / total_pop if total_pop > 0 else 0
            bar = _bar(ratio, 1.0, 20, sym, " ")
            bars.append(f"  {label:<18} {count:>6}  ({ratio*100:>5.1f}%)  {bar}")
        comp_lines = bars
        comp_lines.append(
            f"\n  💡 At simulation end: {fS} individuals remained susceptible and uninfected. "
            f"{fR} recovered (immune). {fI} were still infectious. {fE} were exposed but not yet "
            "infectious. These final-state counts determine the remaining epidemic potential if the "
            "simulation were to continue."
        )
        sections.append(("FINAL COMPARTMENT SNAPSHOT", "\n".join(comp_lines)))

        self._sections = sections
        self._conclusion = _generate_conclusion(m, cfg)
        self._built = True

    # ── Structured UI data API ─────────────────────────────────────────────

    def get_ui_sections(self) -> dict:
        """Return structured data for the full-window UI report renderer.

        Returns a dict:
          'kpis'       — list of 6 KPI card dicts for the hero row
          'sections'   — ordered list of section dicts (each with metrics,
                         interpretations, badge levels, chart pointer)
          'conclusion' — plain-language conclusion string
        """
        m   = self.m
        cfg = self.cfg
        population = m.get('final_S', 0) + m.get('total_infected', 0)

        # ── KPI cards ────────────────────────────────────────────────────
        attack_rate = m.get('attack_rate', 0)
        r0          = m.get('r0_from_gen0', 0)
        herd_day    = m.get('herd_immunity_day')
        a_level, _  = _interpret_attack_rate(attack_rate, population)
        r0_level, _ = _interpret_r0(r0)

        kpis = [
            {
                "label":       "Total Infected",
                "value_str":   str(m.get('total_infected', 0)),
                "sub_str":     f"of {population} individuals",
                "badge_level": a_level,
            },
            {
                "label":       "Attack Rate",
                "value_str":   m.get('attack_rate_pct', '0%'),
                "sub_str":     "share of population infected",
                "badge_level": a_level,
            },
            {
                "label":       "Basic R\u2080",
                "value_str":   f"{r0:.2f}",
                "sub_str":     "secondary cases per seed",
                "badge_level": r0_level,
            },
            {
                "label":       "Peak Infectious",
                "value_str":   str(m.get('peak_I', 0)),
                "sub_str":     f"simultaneous  \u00b7  Day {m.get('peak_day', 0)}",
                "badge_level": "red" if m.get('peak_I', 0) > population * 0.2 else "yellow",
            },
            {
                "label":       "Epidemic Duration",
                "value_str":   f"{m.get('epidemic_duration', 0)} days",
                "sub_str":     f"active: {m.get('active_duration', 0)} days",
                "badge_level": "grey",
            },
            {
                "label":       "Herd Immunity",
                "value_str":   f"Day {herd_day}" if herd_day is not None else "Not reached",
                "sub_str":     "Rt sustained below 1.0" if herd_day is not None else "Rt never fell below 1",
                "badge_level": "green" if herd_day is not None else "grey",
            },
        ]

        # ── Sections ─────────────────────────────────────────────────────
        sections: list[dict] = []

        # §1 — Epidemic Summary
        a_level, a_text = _interpret_attack_rate(attack_rate, population)
        sections.append({
            "id":           "summary",
            "title":        "Epidemic Summary",
            "icon_label":   "EPI",
            "badge_level":  a_level,
            "badge_short":  {"green": "CONTAINED", "yellow": "MODERATE", "red": "SEVERE"}.get(a_level, "N/A"),
            "interpretation": a_text,
            "second_interp": (
                f"A total of {m.get('secondary_cases', 0)} secondary transmissions spread from "
                f"the {m.get('initial_infected', 0)} seeded index cases, propagating through "
                f"{m.get('max_generation', 0)} generations of infection before the epidemic ended."
            ),
            "metrics": [
                {"label": "Total Infected (cumulative)",           "value_str": str(m.get('total_infected', 0)),     "badge_level": None,    "bar_ratio": None},
                {"label": "Index Cases (seed infections)",          "value_str": str(m.get('initial_infected', 0)),   "badge_level": None,    "bar_ratio": None},
                {"label": "Secondary Cases (S\u2192E events)",        "value_str": str(m.get('secondary_cases', 0)),    "badge_level": None,    "bar_ratio": None},
                {"label": "Never Infected (remained Susceptible)", "value_str": str(m.get('never_infected', 0)),     "badge_level": None,    "bar_ratio": None},
                {"label": "Attack Rate (fraction of population infected)",
                 "value_str": m.get('attack_rate_pct', '0%'),      "badge_level": a_level, "bar_ratio": attack_rate},
            ],
            "chart_subplot": 1,
        })

        # §2 — Reproduction Numbers
        peak_rt  = m.get('peak_rt', 0)
        final_rt = m.get('final_rt', 0)
        r0_level, r0_text = _interpret_r0(r0)
        rt_level, rt_text = _interpret_rt(peak_rt, final_rt, herd_day)
        hi_str = f"Day {herd_day}" if herd_day is not None else "Not reached"
        sections.append({
            "id":           "reproduction",
            "title":        "Reproduction Numbers",
            "icon_label":   "R\u2080",
            "badge_level":  r0_level,
            "badge_short":  {"green": "LOW", "yellow": "MODERATE", "red": "HIGH"}.get(r0_level, "N/A"),
            "interpretation": r0_text,
            "second_interp":  rt_text,
            "metrics": [
                {"label": "R\u2080  (average secondary cases from seed agents)",
                 "value_str": f"{r0:.2f}",                    "badge_level": r0_level,
                 "bar_ratio": min(r0 / 5.0, 1.0)},
                {"label": "Peak Effective Rt  (highest spread intensity)",
                 "value_str": f"{peak_rt:.2f}  (Day {m.get('peak_rt_day', 0)})",
                 "badge_level": "red" if peak_rt >= 2 else "yellow",
                 "bar_ratio": min(peak_rt / 5.0, 1.0)},
                {"label": "Final Effective Rt  (spread rate at simulation end)",
                 "value_str": f"{final_rt:.2f}",
                 "badge_level": "green" if final_rt < 1 else "red",
                 "bar_ratio": min(final_rt / 5.0, 1.0)},
                {"label": "Population Immunity Threshold  (when Rt fell below 1)",
                 "value_str": hi_str,
                 "badge_level": "green" if herd_day is not None else "grey",
                 "bar_ratio": None},
            ],
            "chart_subplot": 2,
        })

        # §3 — Transmission Analysis
        mgt   = m.get('mean_generation_time')
        msi   = m.get('mean_serial_interval')
        mio   = m.get('mean_incubation_obs')
        depth = m.get('max_generation', 0)
        gt_text = _interpret_generation_time(mgt, msi, mio)
        cd_text = _interpret_chain_depth(depth)
        sections.append({
            "id":           "transmission",
            "title":        "Transmission Analysis",
            "icon_label":   "TRX",
            "badge_level":  "red" if depth > 5 else ("yellow" if depth > 1 else "green"),
            "badge_short":  "DEEP" if depth > 5 else ("MID" if depth > 1 else "SHALLOW"),
            "interpretation": gt_text,
            "second_interp":  cd_text,
            "metrics": [
                {"label": "Mean Generation Time  (avg time for an infection to pass to the next person)",
                 "value_str": f"{mgt:.2f} days" if mgt is not None else "N/A",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Mean Serial Interval  (time between when each person shows symptoms)",
                 "value_str": f"{msi:.2f} days" if msi is not None else "N/A",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Observed Incubation Period  (E\u2192I transition time)",
                 "value_str": f"{mio:.2f} days" if mio is not None else "N/A",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Transmission Chain Depth  (how many steps the disease spread from the first cases)",
                 "value_str": f"{depth} generations",
                 "badge_level": "red" if depth > 5 else "yellow",
                 "bar_ratio": min(depth / 20.0, 1.0)},
            ],
            "chart_subplot": 0,
        })

        # §4 — Superspreader Analysis
        top20    = m.get('superspreader_top20_pct', 0)
        max_sec  = m.get('max_secondary_infections', 0)
        mean_sec = m.get('mean_secondary_infections', 0)
        sar      = m.get('secondary_attack_rate', 0)
        ss_level, ss_text = _interpret_superspreader(top20, max_sec, mean_sec)
        sar_phrase = (f"1 in {round(1/sar)} contacts led to transmission"
                      if sar > 0 else "N/A")
        sections.append({
            "id":           "superspreader",
            "title":        "Superspreader Analysis",
            "icon_label":   "SS",
            "badge_level":  ss_level,
            "badge_short":  {"green": "UNIFORM", "yellow": "MIXED", "red": "SKEWED",
                             "grey": "N/A"}.get(ss_level, "N/A"),
            "interpretation": ss_text,
            "second_interp": (
                f"The Secondary Attack Rate (SAR) was {sar:.4f}, meaning {sar*100:.2f}% of all "
                f"Susceptible\u2013Infected contact events resulted in transmission. In practical "
                f"terms: {sar_phrase}."
            ) if sar > 0 else "",
            "metrics": [
                {"label": "Top 20% of spreaders caused  (share of all new infections)",
                 "value_str": f"{top20:.1f}%",
                 "badge_level": ss_level, "bar_ratio": top20 / 100.0},
                {"label": "Maximum infections caused by a single person",
                 "value_str": str(max_sec),
                 "badge_level": "red" if max_sec > 10 else "yellow", "bar_ratio": None},
                {"label": "Mean secondary infections per infected agent",
                 "value_str": f"{mean_sec:.2f}",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Secondary Attack Rate  (per contact transmission chance)",
                 "value_str": f"{sar:.4f}  ({sar*100:.2f}%)",
                 "badge_level": None, "bar_ratio": sar},
            ],
            "chart_subplot": None,
        })

        # §5 — Peak & Timing
        peak_I      = m.get('peak_I', 0)
        peak_day    = m.get('peak_day', 0)
        peak_inc    = m.get('peak_incidence', 0)
        peak_inc_day = m.get('peak_incidence_day')
        epi_dur     = m.get('epidemic_duration', 0)
        active_dur  = m.get('active_duration', 0)
        idt         = m.get('initial_doubling_time')
        fdt         = m.get('fastest_doubling_time')
        avg_daily   = m.get('avg_daily_infections', 0)
        dt_text     = _interpret_doubling_time(idt, fdt)
        pi_str      = (f"{peak_inc}  (Day {peak_inc_day})"
                       if peak_inc_day is not None else str(peak_inc))
        sections.append({
            "id":           "timing",
            "title":        "Peak & Timing",
            "icon_label":   "PEAK",
            "badge_level":  "red" if (fdt is not None and fdt <= 3) else "yellow",
            "badge_short":  "FAST" if (fdt is not None and fdt <= 3) else "NORMAL",
            "interpretation": dt_text,
            "second_interp": (
                f"The simultaneous infection peak of {peak_I} individuals on Day {peak_day} "
                "represents the highest point of healthcare system strain \u2014 the moment "
                "when the most people were simultaneously contagious and capable of spreading "
                "disease. After this peak, the epidemic curve declined."
            ),
            "metrics": [
                {"label": "Peak Simultaneous Infected  (most people sick at the exact same time)",
                 "value_str": f"{peak_I}  (Day {peak_day})",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Peak Daily New Cases  (day with the highest number of new infections)",
                 "value_str": pi_str,
                 "badge_level": None, "bar_ratio": None},
                {"label": "Average Daily New Infections",
                 "value_str": f"{avg_daily:.2f} per day",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Epidemic Total Duration  (simulation runtime)",
                 "value_str": f"{epi_dur} days",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Active Duration  (days while anyone was Infectious)",
                 "value_str": f"{active_dur} days",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Initial Doubling Time  (from seed to 2\u00d7 infected)",
                 "value_str": f"{idt} days" if idt is not None else "N/A",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Fastest Doubling Time  (peak exponential growth rate)",
                 "value_str": f"{fdt} days" if fdt is not None else "N/A",
                 "badge_level": "red" if (fdt is not None and fdt <= 3) else "yellow",
                 "bar_ratio": None},
            ],
            "chart_subplot": 3,
        })

        # §6 — ML Transmission Risk Analytics
        avg_r    = m.get('avg_risk', 0)
        max_r    = m.get('max_risk', 0)
        min_r    = m.get('min_risk', 0)
        max_r_day = m.get('max_risk_day', 0)
        r_level, r_text = _interpret_risk(avg_r, max_r, max_r_day)
        sections.append({
            "id":           "ml_risk",
            "title":        "ML Risk Analytics",
            "icon_label":   "ML",
            "badge_level":  r_level,
            "badge_short":  {"green": "LOW", "yellow": "MODERATE", "red": "HIGH"}.get(r_level, "N/A"),
            "interpretation": r_text,
            "second_interp": (
                "The transmission risk score is calculated by a machine learning model that "
                "updates continuously based on how many people are currently infected, how many "
                "are still healthy, and the disease severity. Think of it as a live danger meter "
                "\u2014 it rises when the disease is spreading rapidly and falls as fewer healthy "
                "people remain to infect."
            ),
            "metrics": [
                {"label": "Average ML-Predicted Risk  (mean across entire epidemic)",
                 "value_str": f"{avg_r:.4f}  ({avg_r:.1%})",
                 "badge_level": r_level, "bar_ratio": avg_r},
                {"label": f"Maximum Risk  (peak transmission pressure, Day {max_r_day})",
                 "value_str": f"{max_r:.4f}  ({max_r:.1%})",
                 "badge_level": "red" if max_r > 0.4 else "yellow", "bar_ratio": max_r},
                {"label": "Minimum Risk  (lowest transmission pressure point)",
                 "value_str": f"{min_r:.4f}  ({min_r:.1%})",
                 "badge_level": "green", "bar_ratio": min_r},
                {"label": "Risk Range  (variation across the epidemic)",
                 "value_str": f"{max_r - min_r:.4f}",
                 "badge_level": None, "bar_ratio": None},
            ],
            "chart_subplot": 4,
        })

        # §7 — Agent Activity
        avg_contacts  = m.get('avg_interactions', 0)
        peak_contacts = m.get('peak_interactions', 0)
        avg_mob       = m.get('avg_mobility', 0)
        scenario      = cfg.get('scenario', '')
        act_text      = _interpret_activity(avg_contacts, peak_contacts, avg_mob, scenario)
        sections.append({
            "id":           "activity",
            "title":        "Agent Activity",
            "icon_label":   "ACT",
            "badge_level":  "grey",
            "badge_short":  "INFO",
            "interpretation": act_text,
            "second_interp": (
                "A contact occurs whenever a healthy person moves close enough to an infected "
                "person that transmission is possible. More contacts per day means more "
                "opportunities for the disease to spread. Mobility measures how actively people "
                "move around the space \u2014 more movement generally leads to more contacts."
            ),
            "metrics": [
                {"label": "Average Contact Events per Day  (S\u2013I proximity events)",
                 "value_str": f"{avg_contacts:.1f}",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Peak Contact Events  (most contacts recorded in a single day)",
                 "value_str": str(peak_contacts),
                 "badge_level": None, "bar_ratio": None},
                {"label": "Average Agent Mobility  (pixels of movement per frame)",
                 "value_str": f"{avg_mob:.3f}",
                 "badge_level": None, "bar_ratio": None},
                {"label": "Scenario",
                 "value_str": scenario,
                 "badge_level": None, "bar_ratio": None},
            ],
            "chart_subplot": None,
        })

        # §8 — Cluster Breakdown (conditional — only for Localized Clusters scenario)
        cluster_inf = m.get('cluster_infection_totals')
        cluster_pop = m.get('cluster_population_totals')
        if cluster_inf and cluster_pop:
            q_labels = ["Cluster A (Top-Left)", "Cluster B (Top-Right)",
                        "Cluster C (Bot-Left)", "Cluster D (Bot-Right)"]
            max_pct = max((i / p if p > 0 else 0)
                          for i, p in zip(cluster_inf, cluster_pop))
            worst_q = ""
            cl_metrics: list[dict] = []
            for qi, (inf, pop_q) in enumerate(zip(cluster_inf, cluster_pop)):
                lbl   = q_labels[qi] if qi < len(q_labels) else f"Cluster {qi}"
                pct_v = inf / pop_q if pop_q > 0 else 0
                lvl   = ("red"    if pct_v == max_pct and pct_v > 0.3
                          else "yellow" if pct_v > 0.15 else "green")
                if pct_v == max_pct and pct_v > 0:
                    worst_q = lbl
                cl_metrics.append({
                    "label":       lbl,
                    "value_str":   f"{inf} infected / {pop_q} agents  ({pct_v*100:.0f}%)",
                    "badge_level": lvl,
                    "bar_ratio":   pct_v,
                })
            sections.append({
                "id":           "clusters",
                "title":        "Cluster Breakdown",
                "icon_label":   "CLU",
                "badge_level":  "yellow",
                "badge_short":  "SPATIAL",
                "interpretation": (
                    f"Each of the four quadrant clusters hosted roughly {population//4} individuals "
                    "with limited cross-cluster contact via traveler agents (~8% of population). "
                    "Differences in attack rate between clusters reveal stochastic seeding effects "
                    "\u2014 where the initial infected cases happened to land determines which "
                    "clusters were hit first and hardest."
                ),
                "second_interp": (
                    f"The hardest-hit cluster was {worst_q} ({max_pct*100:.0f}% attack rate). "
                    "A cluster that never received an early traveler import may have experienced "
                    "near-zero infection even while neighboring clusters were severely affected."
                ) if worst_q else "",
                "metrics": cl_metrics,
                "chart_subplot": None,
            })

        # §9 — Final Compartment Snapshot
        fS = m.get('final_S', 0)
        fE = m.get('final_E', 0)
        fI = m.get('final_I', 0)
        fR = m.get('final_R', 0)
        total_pop = max(1, fS + fE + fI + fR)
        sections.append({
            "id":           "compartments",
            "title":        "Final Compartments",
            "icon_label":   "SEIR",
            "badge_level":  "green" if fI == 0 and fE == 0 else "yellow",
            "badge_short":  "ENDED" if fI == 0 and fE == 0 else "ACTIVE",
            "interpretation": (
                f"At simulation end, {fS} individuals remained Susceptible \u2014 they were never "
                f"exposed and remain vulnerable to reinfection. {fR} Recovered individuals built "
                f"immunity after surviving infection. {fI} were still Infectious when the "
                f"simulation stopped, and {fE} had been Exposed but had not yet become contagious."
            ),
            "second_interp": (
                f"The Recovered fraction ({fR/total_pop*100:.1f}%) represents how much natural "
                f"immunity the population has built. The remaining Susceptible share "
                f"({fS/total_pop*100:.1f}%) would sustain further spread if new cases were "
                "introduced \u2014 this is the epidemic's remaining potential energy."
            ),
            "metrics": [
                {"label": "S \u2014 Susceptible  (uninfected, still at risk)",
                 "value_str": f"{fS}  ({fS/total_pop*100:.1f}%)",
                 "badge_level": None,                              "bar_ratio": fS / total_pop},
                {"label": "E \u2014 Exposed  (infected but not yet contagious)",
                 "value_str": f"{fE}  ({fE/total_pop*100:.1f}%)",
                 "badge_level": "yellow" if fE > 0 else None,     "bar_ratio": fE / total_pop},
                {"label": "I \u2014 Infectious  (actively spreading disease)",
                 "value_str": f"{fI}  ({fI/total_pop*100:.1f}%)",
                 "badge_level": "red"    if fI > 0 else None,     "bar_ratio": fI / total_pop},
                {"label": "R \u2014 Recovered  (immune, no longer at risk)",
                 "value_str": f"{fR}  ({fR/total_pop*100:.1f}%)",
                 "badge_level": "green",                           "bar_ratio": fR / total_pop},
            ],
            "chart_subplot": None,   # custom stacked-bar rendered by UI
        })

        return {
            "kpis":       kpis,
            "sections":   sections,
            "conclusion": self._conclusion,
        }

    # ── Console rendering ───────────────────────────────────────────────────

    def print_console_report(self):
        """Print the structured report to stdout with Unicode formatting."""
        now = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        scenario = self.cfg.get('scenario', 'Unknown')
        disease = self.cfg.get('disease_type', 'Unknown')

        W = 70
        BORDER = "═" * W
        THIN = "─" * W

        def _header(title: str) -> str:
            pad = W - len(title) - 4
            left = pad // 2
            right = pad - left
            return f"╔{'═'*left}  {title}  {'═'*right}╗"

        print(f"\n{BORDER}")
        print(f"  🦠  ML-SEIR SIMULATION COMPLETE")
        print(f"  Scenario: {scenario}   |   Disease: {disease}")
        print(f"  Generated: {now}")
        print(BORDER)

        for sec_title, sec_content in self._sections:
            print(f"\n  ┌─  {sec_title}  {'─'*(W - len(sec_title) - 6)}┐")
            print(sec_content)
            print(f"  └{'─'*(W-2)}┘")

        print(f"\n{BORDER}")
        print("  📋  CONCLUSION & INTERPRETATION")
        print(THIN)
        # Word-wrap the conclusion at ~66 chars
        words = self._conclusion.split()
        line, lines = [], []
        for w in words:
            if sum(len(x)+1 for x in line) + len(w) > 64:
                lines.append("  " + " ".join(line))
                line = [w]
            else:
                line.append(w)
        if line:
            lines.append("  " + " ".join(line))
        print("\n".join(lines))
        print(f"\n{BORDER}\n")

    def generate_text_report(self) -> str:
        """Return the full report as a plain-text string (for file saving)."""
        now = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        scenario = self.cfg.get('scenario', 'Unknown')
        disease = self.cfg.get('disease_type', 'Unknown')
        W = 70

        def clean(text: str) -> str:
            """Strip emoji for plain-text file compatibility."""
            replacements = {
                "🟢": "[OK]   ", "🟡": "[WARN] ", "🔴": "[HIGH] ",
                "🔵": "[INFO] ", "⚪": "[N/A]  ",
                "🦠": "[SIM]", "📋": "[REPORT]", "💡": "[NOTE]",
                "╔": "+", "╗": "+", "╝": "+", "╚": "+",
                "║": "|", "═": "=", "─": "-",
                "┌": "+", "┐": "+", "└": "+", "┘": "+",
                "▲": "^", "▼": "v", "█": "#", "░": ".", "▒": "~", "▓": "@",
            }
            for k, v in replacements.items():
                text = text.replace(k, v)
            return text

        lines = []
        lines.append("=" * W)
        lines.append("  ML-SEIR SIMULATION COMPLETE")
        lines.append(f"  Scenario: {scenario}   |   Disease: {disease}")
        lines.append(f"  Generated: {now}")
        lines.append("=" * W)

        for sec_title, sec_content in self._sections:
            lines.append(f"\n  +-- {sec_title} " + "-" * max(0, W - len(sec_title) - 8) + "+")
            lines.append(clean(sec_content))
            lines.append("  " + "-" * (W - 2))

        lines.append("\n" + "=" * W)
        lines.append("  [REPORT] CONCLUSION & INTERPRETATION")
        lines.append("-" * W)
        words = self._conclusion.split()
        line, wrapped = [], []
        for w in words:
            if sum(len(x)+1 for x in line) + len(w) > 64:
                wrapped.append("  " + " ".join(line))
                line = [w]
            else:
                line.append(w)
        if line:
            wrapped.append("  " + " ".join(line))
        lines.extend(wrapped)
        lines.append("\n" + "=" * W)

        return clean("\n".join(lines))
