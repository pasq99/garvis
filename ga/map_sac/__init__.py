"""Warm-start C0 per la popolazione iniziale del GA.

Il pacchetto e' intenzionalmente indipendente dal recommender. Espone solo le
funzioni necessarie ad addestrare C0 e usarlo in ``run_nsga2``.
"""

__all__ = [
    "OBSERVATION_DIM",
    "STATEFUL_OBSERVATION_DIM",
    "candidate_from_evaluation",
    "decode_action",
    "evaluate_genome",
    "evaluate_generated_candidates",
    "generate_candidates",
    "generate_population_candidates",
    "genome_is_valid",
    "is_stateful_model",
    "load_model",
    "normalise_preference",
    "select_candidates",
]


def __getattr__(name: str):
    if name in __all__:
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
