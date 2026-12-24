"""One comparison, within one published split, with paired seeds and a fixed tie rule."""

from collections import defaultdict
from math import fsum
from operator import attrgetter

from ...core.hashing import canonical_bytes, content_hash
from ...splitting.grouping import _Components
from ..documents import ensure
from ..evaluations import service as evl
from .execution import environment


def guard(splits, target, *, previous=None):
    """Check one decision locally, or just test-to-test connectivity for a pair of decisions."""
    if previous is not None:
        old, selected = previous
        splits = {(side, name): split for side, source in enumerate((splits, old))
                  for name, split in source.items()}
        target, selected = (0, target), (1, selected)
    other = []
    keys = {"sample_hash", "problem_hash", "pair_id"}
    for split in splits.values():
        keys.update(split.spec.effective_keys)
    fields = [(name, attrgetter(*name.split("+"))) for name in sorted(keys)]
    components = _Components(sum(len(s) for s in splits.values()))
    first, training, holdout = {}, [], []
    i = 0
    for name, split in splits.items():
        for part in ("train", "val", "test"):
            view = getattr(split, part)
            for sid, row in zip(view.sample_ids, view.iter_metadata(), strict=True):
                ensure(row.sample_id == sid, "Incomplete protection metadata")
                if part != "test":
                    training.append(i)
                elif name == target:
                    holdout.append(i)
                elif previous is not None and name == selected:
                    other.append(i)
                for key, getter in fields:
                    value = getter(row)
                    if key == "pair_id" and value is None:
                        continue
                    values = value if isinstance(value, tuple) else (value,)
                    ensure(all(v is not None and str(v) for v in values), "Missing protection key")
                    token = (key, tuple(map(str, values)))
                    components.union(i, first.setdefault(token, i))
                i += 1
    ensure(holdout and training and i == len(components.parent), "Missing split evidence")
    protected = {components.find(pos) for pos in holdout}
    if previous is not None:
        ensure(other, "Missing historical test evidence")
        if any(components.find(pos) in protected for pos in other):
            raise PermissionError("Test group already disclosed by a different decision")
        return
    if any(components.find(pos) in protected for pos in training):
        raise PermissionError("Test intersects a training or selection group")
    return sorted(content_hash("protected-group", [name, list(value)])
                  for (name, value), index in first.items() if components.find(index) in protected)


def ranking(rows, pairs):
    scores = []
    ensure(rows and pairs, "No validation candidates")
    for condition, data in sorted(rows.items()):
        ensure(set(data) == set(pairs), "Incomplete or unpaired validation")
        repeats = [data[pair] for pair in pairs]
        scores.append(dict(condition_hash=condition, repeats=repeats,
                           mean=fsum(item["mae_smp"] for item in repeats)/len(pairs)))
    return sorted(scores, key=lambda row: (row["mean"], row["condition_hash"]))


def comparison(p, state, split_id, test):
    exp = state.experiment
    config = exp.configuration
    refs = {k: item["split"] for k, item in config["sources"].items() if "split" in item}
    if split_id is None:
        if len(refs) != 1:
            raise ValueError("Select exactly one split_id for the comparison")
        split_id = next(iter(refs.values()))["object_id"]
    split_id = str(split_id)
    splits = {v["object_id"]: p.splits.load(v["object_id"]) for v in refs.values()}
    if split_id not in splits:
        raise ValueError("Unknown split for this execution")
    ops = {o.node_id: o for o in exp.plan.operations}
    nodes = {n.node_id: n for n in state.nodes}
    inputs = state.outputs
    rows, seen = defaultdict(dict), {}
    procedure = None
    target = None
    for b in exp.plan.bindings:
        ref = refs[b.load_id]
        op = ops[b.evaluate_id]
        settings = op.parameters["evaluation"]
        if ref["object_id"] != split_id or settings["partition"] != "val":
            continue
        target = ref
        protocol = {k: op.parameters[k] for k in ("evaluation", "procedure", "metrics", "version")}
        if procedure is None:
            procedure = protocol
        ensure(canonical_bytes(procedure) == canonical_bytes(protocol), "Different validation procedures")
        ensure(b.evaluate_id in inputs and b.train_id in inputs, "Incomplete validation")
        pair = (str(b.run.model_seed), str(b.run.shuffle_seed))
        value = (inputs[b.train_id], inputs[b.evaluate_id])
        key = b.run.condition_hash, pair
        if key in seen:
            ensure(seen[key] == value, "Contradictory duplicate observation")
            continue
        seen[key] = value
        result, (_, info, _) = evl.checked(p, value[1])
        doc = result.report.to_dict()
        spec = result.specification
        ensure(info.reference == value[0] and spec["split"] == ref
               and info.provenance["scheme"] == config["sources"][b.inspect_id]["scheme"]
               and canonical_bytes(info.provenance["inputs"]) == canonical_bytes(ops[b.train_id].parameters)
               and canonical_bytes(spec["parameters"]) == canonical_bytes(op.parameters)
               and nodes[b.train_id].result_hash == info.model_hash
               and nodes[b.evaluate_id].result_hash == result.result_hash
               and doc["versions"] == environment(), "Wrong validation evidence")
        rows[key[0]][pair] = dict(seeds=list(pair), model=value[0].to_dict(), model_hash=info.model_hash,
                                  evaluation=value[1].to_dict(), result_hash=result.result_hash,
                                  mae_smp=doc["summary"]["mae_smp"])
    from .validation import restore_repetitions
    pairs = restore_repetitions(config["repetitions"], len(exp.plan.bindings)).pairs
    scores = ranking(rows, [tuple(map(str, pair)) for pair in pairs])
    tokens = guard(splits, split_id)
    spec = exp.specification
    return dict(format_version=1, experiment=exp.reference.to_dict(), plan_hash=exp.plan_hash,
                execution_id=state.execution_id, split=target, protected_sources=refs,
                selection=spec["selection"], comparison=spec["comparison"],
                candidates=scores, selected=scores[0]["condition_hash"], weight=[1, len(pairs)],
                validation=procedure, test=test, guard_hash=content_hash("test-guard", tokens)), tokens
