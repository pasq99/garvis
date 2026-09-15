from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import os
from pathlib import Path
from typing import Sequence

from ga.prune_pareto_front import prune_file


def _source(value: str) -> tuple[str, int, str]:
    try:
        seeder, raw_generation = value.rsplit(":", 1)
        generation = int(raw_generation)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--source deve essere seeder:generazione") from exc
    if not seeder or "/" in seeder or "\\" in seeder or generation < 0:
        raise argparse.ArgumentTypeError("--source non valido")
    return seeder, generation, f"{seeder}_g{generation}"


def prepare(
    runs: Path, output: Path, sources: Sequence[tuple[str, int, str]], expected_count: int,
) -> None:
    if expected_count <= 0:
        raise ValueError("--expected-count deve essere positivo")
    if not runs.is_dir():
        raise FileNotFoundError(runs)

    with open(os.devnull, "w") as quiet:
        for seeder, generation, label in sources:
            files = sorted(runs.glob(f"*/{seeder}/*_pareto_front_{generation}.json"))
            if len(files) != expected_count:
                raise ValueError(
                    f"{label}: attesi {expected_count} fronti, trovati {len(files)}"
                )
            completed = 0
            for source in files:
                run_key = source.parents[1].name
                with redirect_stdout(quiet):
                    result = prune_file(str(source), str(output / label / run_key))
                completed += result is not None
            print(f"{label}: {completed}/{len(files)} fronti potati")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, help="Directory .../runs del test appaiato")
    parser.add_argument("--output", required=True, help="Directory nuova per i fronti potati")
    parser.add_argument(
        "--source", action="append", type=_source, required=True,
        help="Seeder e snapshot, ad esempio baseline:250 oppure map_sac:200",
    )
    parser.add_argument("--expected-count", type=int, default=750)
    args = parser.parse_args(argv)
    try:
        prepare(Path(args.runs), Path(args.output), args.source, args.expected_count)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
