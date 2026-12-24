"""Version 1 of effective condition and run identities, separate from execution keys."""

from ..core.hashing import computation_key, content_hash


def operation_key(kind, parameters):
    from ..training.identity import operation_key as shared
    return shared(kind, parameters)


def partition_fingerprint(view):
    from ..training.identity import partition_fingerprint as shared
    return shared(view)


def training_inputs(condition, fingerprints, model_seed, shuffle_seed):
    from ..training.identity import training_inputs as shared
    return shared(condition, fingerprints, model_seed, shuffle_seed)


def bound_condition(settings, registration, data_spec):
    model = settings["model"]
    return dict(
        data=registration,
        model=dict(architecture=model["architecture"], scheme=model["scheme"]),
        representation=dict(adapter=model["adapter"], data_spec=data_spec,
                            output_spec=model["output"], preprocessing=settings["preprocessing"]),
        training=settings["training"],
        evaluation=settings["evaluation"],
        versions=dict(condition=1, representation=1, training=1, evaluation=1),
    )


def condition_hash(condition):
    # Only the actual registration participates, never user-supplied expectations.
    binding = {k: v for k, v in condition["data"].items() if k not in ("created_at", "reused")}
    return content_hash("experiment-condition", dict(condition, data=binding), version=1)


def run_hash(condition_hash: str, model_seed: int, shuffle_seed: int) -> str:
    """Scientific identity excludes path, derivation method and attempt number."""
    return content_hash("experiment-run", dict(
        condition_hash=condition_hash, model_seed=str(model_seed), shuffle_seed=str(shuffle_seed),
    ), version=1)


def evaluation_key(parameters, model_hash):
    """Finalize the planned evaluation against actual trained weights and metadata."""
    return computation_key("experiment-evaluation", dict(
        model_hash=model_hash, parameters=parameters,
    ), version=1)


def evaluation_hash(document):
    return content_hash("experiment-evaluation", {
        k: v for k, v in document.items() if k != "seconds"
    }, version=1)
