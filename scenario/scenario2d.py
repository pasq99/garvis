import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter
from itertools import product

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from scenario.conf import scn
except ImportError:
    scn = {
        "area_size": 100,
        "speed_min": 740,
        "speed_max": 930,
        "t_max_sim": 1200,
        "sampling_interval": 5,
        "separation_min": 2.5,
    }

AREA_SIZE = scn["area_size"]
SPEED_MIN = scn["speed_min"]
SPEED_MAX = scn["speed_max"]
DT = scn["sampling_interval"]
T_MAX_SIM = scn["t_max_sim"]
SEPARAZIONE_ORIZZONTALE_MIN = scn["separation_min"]
KMH_TO_NM_SEC = 0.539957 / 3600
ANGLE_BINS = ((2, 15), (15, 45), (45, 75), (75, 105), (105, 150), (150, 180))
SPEED_RATIO_BINS = ((0.75, 0.90), (0.95, 1.05), (1.10, 1.40))
TIME_FRACTION_BINS = ((0.20, 0.40), (0.40, 0.60), (0.60, 0.80))
SEVERITY_BINS = {
    "Collision": ((0.0, 0.02), (0.02, 0.06), (0.06, 0.099)),
    "LoS": ((0.10, 0.80), (0.80, 1.70), (1.70, SEPARAZIONE_ORIZZONTALE_MIN - 1e-3)),
    "Safe": ((SEPARAZIONE_ORIZZONTALE_MIN, 4.0), (4.0, 6.0), (6.0, 10.0)),
}


def genera_traiettoria_nominale_2d(x0, y0, prua_deg, velocita_kmh, t_max):
    """Restituisce punti ``(x, y, tempo_sec)``."""
    theta = math.radians(prua_deg)
    speed = velocita_kmh * KMH_TO_NM_SEC
    path = []
    for step in range(math.ceil(t_max / DT) + 1):
        time_value = min(step * DT, t_max)
        path.append((
            x0 + speed * math.cos(theta) * time_value,
            y0 + speed * math.sin(theta) * time_value,
            time_value,
        ))
        if time_value == t_max:
            break
    return path


def calcola_cpa(x0, y0, v0_nm_s, prua0, x1, y1, v1_nm_s, prua1):
    """Calcola il closest point of approach di due moti rettilinei nel piano."""
    vx0 = v0_nm_s * math.cos(math.radians(prua0))
    vy0 = v0_nm_s * math.sin(math.radians(prua0))
    vx1 = v1_nm_s * math.cos(math.radians(prua1))
    vy1 = v1_nm_s * math.sin(math.radians(prua1))
    dvx, dvy = vx0 - vx1, vy0 - vy1
    dx, dy = x0 - x1, y0 - y1
    relative_speed_squared = dvx**2 + dvy**2
    if relative_speed_squared < 1e-6:
        return 0.0, math.hypot(dx, dy)
    time_cpa = max(0.0, -(dx * dvx + dy * dvy) / relative_speed_squared)
    return time_cpa, math.hypot(dx + dvx * time_cpa, dy + dvy * time_cpa)


def calcola_uscita_bordo(x0, y0, vx, vy, area_size):
    """Restituisce punto e istante di uscita dal box ``[0, area_size]²``."""
    candidates = []
    if vx > 0:
        candidates.append((area_size - x0) / vx)
    elif vx < 0:
        candidates.append(-x0 / vx)
    if vy > 0:
        candidates.append((area_size - y0) / vy)
    elif vy < 0:
        candidates.append(-y0 / vy)
    time_exit = min(value for value in candidates if value > 0)
    return (
        min(max(x0 + vx * time_exit, 0.0), area_size),
        min(max(y0 + vy * time_exit, 0.0), area_size),
        time_exit,
    )


def calcola_scenari_coerenti(exp_id, spec=None, rng=None, max_attempts=2000):
    """Genera un incontro piano con CPA, severità e geometria controllati."""
    rng = rng or random
    spec = spec or {
        "type": rng.choice(tuple(SEVERITY_BINS)),
        "angle": rng.randrange(len(ANGLE_BINS)),
        "speed": rng.randrange(len(SPEED_RATIO_BINS)),
        "severity": rng.randrange(3),
    }
    for _ in range(max_attempts):
        scenario_type = spec["type"]
        x_inc = rng.uniform(0.20 * AREA_SIZE, 0.80 * AREA_SIZE)
        y_inc = rng.uniform(0.20 * AREA_SIZE, 0.80 * AREA_SIZE)
        heading0 = rng.uniform(0.0, 360.0)
        heading1 = (heading0 + rng.uniform(*ANGLE_BINS[spec["angle"]]) * rng.choice((-1, 1))) % 360.0
        distance = rng.uniform(*SEVERITY_BINS[scenario_type][spec["severity"]])
        side = rng.choice((-1.0, 1.0))
        ux0, uy0 = math.cos(math.radians(heading0)), math.sin(math.radians(heading0))
        ux1, uy1 = math.cos(math.radians(heading1)), math.sin(math.radians(heading1))

        speed_ratio = rng.uniform(*SPEED_RATIO_BINS[spec["speed"]])
        for _ in range(20):
            dvx, dvy = speed_ratio * ux0 - ux1, speed_ratio * uy0 - uy1
            relative_speed = math.hypot(dvx, dvy)
            if relative_speed < 1e-9:
                break
            nx, ny = side * -dvy / relative_speed, side * dvx / relative_speed
            x0_cpa, y0_cpa = x_inc + nx * distance / 2.0, y_inc + ny * distance / 2.0
            x1_cpa, y1_cpa = x_inc - nx * distance / 2.0, y_inc - ny * distance / 2.0
            if not all(0.0 < value < AREA_SIZE for value in (x0_cpa, y0_cpa, x1_cpa, y1_cpa)):
                break
            length0 = calcola_uscita_bordo(x0_cpa, y0_cpa, -ux0, -uy0, AREA_SIZE)[2]
            length1 = calcola_uscita_bordo(x1_cpa, y1_cpa, -ux1, -uy1, AREA_SIZE)[2]
            next_ratio = length0 / length1
            if abs(next_ratio - speed_ratio) < 1e-10:
                speed_ratio = next_ratio
                break
            speed_ratio = next_ratio
        else:
            continue
        if not all(0.0 < value < AREA_SIZE for value in (x0_cpa, y0_cpa, x1_cpa, y1_cpa)):
            continue
        speed_low, speed_high = SPEED_RATIO_BINS[spec["speed"]]
        if not speed_low <= speed_ratio <= speed_high:
            continue
        lower = max(SPEED_MIN, SPEED_MIN / speed_ratio)
        upper = min(SPEED_MAX, SPEED_MAX / speed_ratio)
        if upper <= lower:
            continue
        speed1 = rng.uniform(lower, upper)
        speed0 = speed_ratio * speed1
        speed0_nm_s, speed1_nm_s = speed0 * KMH_TO_NM_SEC, speed1 * KMH_TO_NM_SEC
        vx0, vy0 = speed0_nm_s * ux0, speed0_nm_s * uy0
        vx1, vy1 = speed1_nm_s * ux1, speed1_nm_s * uy1
        desired_time_cpa = length1 / speed1_nm_s
        x0_ing, y0_ing = x0_cpa - ux0 * length0, y0_cpa - uy0 * length0
        x1_ing, y1_ing = x1_cpa - ux1 * length1, y1_cpa - uy1 * length1
        x0_out, y0_out, time0_out = calcola_uscita_bordo(x0_ing, y0_ing, vx0, vy0, AREA_SIZE)
        x1_out, y1_out, time1_out = calcola_uscita_bordo(x1_ing, y1_ing, vx1, vy1, AREA_SIZE)
        time_fraction = desired_time_cpa / min(time0_out, time1_out, T_MAX_SIM)
        if desired_time_cpa < 60.0 or not any(
            lower <= time_fraction <= upper for lower, upper in TIME_FRACTION_BINS
        ):
            continue
        time_cpa, distance_cpa = calcola_cpa(
            x0_ing, y0_ing, speed0_nm_s, heading0, x1_ing, y1_ing, speed1_nm_s, heading1,
        )
        actual_type = (
            "Collision" if distance_cpa < 0.1
            else "LoS" if distance_cpa < SEPARAZIONE_ORIZZONTALE_MIN
            else "Safe"
        )
        if actual_type != scenario_type or abs(time_cpa - desired_time_cpa) > 1e-5:
            continue
        return (
            [exp_id, 0, x0_ing, y0_ing, heading0, speed0, x0_out, y0_out, heading0,
             time0_out, actual_type, time_cpa, distance_cpa],
            [exp_id, 1, x1_ing, y1_ing, heading1, speed1, x1_out, y1_out, heading1,
             time1_out, actual_type, time_cpa, distance_cpa],
        )
    raise RuntimeError(f"Impossibile generare lo scenario {exp_id} nello strato {spec}")


def genera_scenari(n_esperimenti, output_file="data/traiettorie_aerei.csv",
                   seed=42, scenario_types=("Collision", "LoS")):
    if n_esperimenti <= 0:
        raise ValueError("n_esperimenti deve essere positivo")
    if not scenario_types or any(value not in SEVERITY_BINS for value in scenario_types):
        raise ValueError("scenario_types deve contenere Collision, LoS e/o Safe")
    rng = random.Random(seed)
    priority = [
        (index, index % len(SPEED_RATIO_BINS), (index // 2) % 3)
        for index in range(len(ANGLE_BINS))
    ]
    combinations = priority + [
        item for item in product(range(len(ANGLE_BINS)), range(len(SPEED_RATIO_BINS)), range(3))
        if item not in priority
    ]
    strata = [
        (scenario_type, angle, speed, severity)
        for angle, speed, severity in combinations
        for scenario_type in scenario_types
    ]
    specs = [strata[index % len(strata)] for index in range(n_esperimenti)]
    rng.shuffle(specs)
    dimensions = {
        "type": [item[0] for item in specs],
        "angle": [item[1] for item in specs],
        "speed": [item[2] for item in specs],
        "severity": [item[3] for item in specs],
    }
    rows = []
    for exp_id in range(n_esperimenti):
        spec = {name: values[exp_id] for name, values in dimensions.items()}
        rows.extend(calcola_scenari_coerenti(exp_id, spec, rng))

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "ID_Esperimento", "ID_Aereo", "Ingresso_x", "Ingresso_y",
            "Prua_Iniziale_deg", "Velocita_kmh", "Uscita_Nominale_x",
            "Uscita_Nominale_y", "Prua_Finale_deg", "TempoUscita_sec",
            "Tipo_Scenario", "CPA_Time_sec", "Min_Dist_Horiz_nm",
        ])
        writer.writerows(rows)
    manifest = {
        "seed": seed,
        "scenario_count": n_esperimenti,
        "scenario_types": list(scenario_types),
        "counts": {name: dict(Counter(values)) for name, values in dimensions.items()},
        "scenarios": [
            {"experiment_id": index, **{name: values[index] for name, values in dimensions.items()}}
            for index in range(n_esperimenti)
        ],
    }
    manifest_path = f"{os.path.splitext(output_file)[0]}_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Generati {n_esperimenti} scenari 2D+tempo in: {output_file}")
    print(f"Manifest: {manifest_path}")


def leggi_scenari_csv(input_file):
    scenari = {}
    with open(input_file, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            exp_id = int(row["ID_Esperimento"])
            scenari.setdefault(exp_id, []).append({
                "id_aereo": int(row["ID_Aereo"]),
                "p0": (float(row["Ingresso_x"]), float(row["Ingresso_y"])),
                "prua0": float(row["Prua_Iniziale_deg"]),
                "v0": float(row["Velocita_kmh"]),
                "p_target": (float(row["Uscita_Nominale_x"]), float(row["Uscita_Nominale_y"])),
                "prua_f": float(row["Prua_Finale_deg"]),
                "exit_time_sec": float(row["TempoUscita_sec"]),
                "tipo": row["Tipo_Scenario"],
                "t_cpa": float(row["CPA_Time_sec"]),
                "dist_h": float(row["Min_Dist_Horiz_nm"]),
            })
    return scenari


def visualizza_scenari(input_file):
    import matplotlib.pyplot as plt

    colori = ("blue", "orange")
    for exp_id, aerei in leggi_scenari_csv(input_file).items():
        fig, ax = plt.subplots(figsize=(9, 8))
        tipo_scen, time_cpa = aerei[0]["tipo"], aerei[0]["t_cpa"]
        for aereo in aerei:
            path = genera_traiettoria_nominale_2d(
                *aereo["p0"], aereo["prua0"], aereo["v0"], aereo["exit_time_sec"],
            )
            color = colori[aereo["id_aereo"]]
            ax.plot([point[0] for point in path], [point[1] for point in path], color=color,
                    label=f"AC{aereo['id_aereo']} ({int(aereo['v0'])} km/h)", linewidth=2)
            ax.scatter(*aereo["p0"], color=color, s=60)
            point_cpa = min(path, key=lambda point: abs(point[2] - time_cpa))
            ax.scatter(point_cpa[0], point_cpa[1], color="red", s=40)
        color = "red" if tipo_scen == "Collision" else "darkorange" if tipo_scen == "LoS" else "green"
        ax.set(xlim=(0, AREA_SIZE), ylim=(0, AREA_SIZE), xlabel="Spazio X (NM)", ylabel="Spazio Y (NM)")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            f"Scenario {exp_id} - [{tipo_scen.upper()}]\n"
            f"CPA al sec {int(time_cpa)} | Distanza minima: {aerei[0]['dist_h']:.2f} NM",
            color=color, fontweight="bold",
        )
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generatore di scenari ATM 2D + tempo")
    subparsers = parser.add_subparsers(dest="command", required=True)
    gen_parser = subparsers.add_parser("generate")
    gen_parser.add_argument("--num", type=int, default=scn.get("n_experiments", 1200))
    gen_parser.add_argument("--output", default=scn.get("input_scenarios_file", "data/traiettorie_aerei.csv"))
    gen_parser.add_argument("--seed", type=int, default=42)
    gen_parser.add_argument("--types", nargs="+", choices=tuple(SEVERITY_BINS), default=["Collision", "LoS"])
    vis_parser = subparsers.add_parser("visualize")
    vis_parser.add_argument("--input", default="data/traiettorie_aerei.csv")
    args = parser.parse_args()
    if args.command == "generate":
        genera_scenari(args.num, args.output, args.seed, tuple(args.types))
    else:
        try:
            visualizza_scenari(args.input)
        except FileNotFoundError:
            print(f"Errore: il file {args.input} non esiste. Esegui prima 'generate'.")
