"""Rebuild EXP through public design admission. Never trust a deserialized plan."""

from ...core.hashing import canonical_bytes
from ...core.identifiers import ObjectType as T
from ...experiments import Repetitions, build_plan, compile_design, validate_conditions
from ...registry.repositories import models
from ..documents import ensure
from ..models.loading import checked as checked_model
from ..references import PublicationRef, capture_reference, verify_reference
from ..schemes import SchemeDescriptor, describe_scheme


def text(value, *, optional=False):
    if optional and value is None:
        return None
    if type(value) is not str or not value.strip() or "\0" in value:
        raise ValueError("Expected nonempty text without NUL")
    return value


def specification(question, hypothesis, factors, study, parent):
    if type(factors) not in (list, tuple):
        raise TypeError("Expected an ordered list of factors")
    return dict(format_version=1, question=text(question), hypothesis=text(hypothesis, optional=True),
                factors=[text(f) for f in factors], study=text(study, optional=True), parent=parent,
                comparison=dict(scope="same_split_publication", unit="unique_seed_pair", weights="equal",
                                required="all_pairs", duplicates="one_observation"),
                selection=dict(metric="val.mae_smp", aggregate="mean", direction="min",
                               tie_break="condition_hash_ascending", test_authorized=False))


def restore_repetitions(value, count):
    if set(value) == {"count", "parent_seed"}:
        # Bound derivation by the number of actual bindings in the stored plan.
        ensure(type(value["count"]) is int and 0 < value["count"] <= count, "Repetition count")
        result = Repetitions(count=value["count"], parent_seed=int(value["parent_seed"]))
    else:
        ensure(set(value) == {"pairs"} and type(value["pairs"]) is list and
               0 < len(value["pairs"]) <= count, "Repetition pairs")
        result = Repetitions(pairs=[(int(a), int(b)) for a, b in value["pairs"]])
    ensure(canonical_bytes(result.to_dict()) == canonical_bytes(value), "Noncanonical repetitions")
    return result


def _reference(project, value, kind):
    if type(value) is PublicationRef:
        return verify_reference(project, value, expected_type=kind)
    return capture_reference(project, value, expected_type=kind)


def _ready(project, plan, requested):
    if type(requested) is not dict:
        raise TypeError("ready must map plan node IDs to exact MDL or EVL IDs or references")
    nodes = {op.node_id: op for op in plan.operations}
    explicit, ready, model_refs = {}, {}, {}
    for name, value in requested.items():
        if type(name) is not str or name not in nodes or nodes[name].kind not in ("TrainModel", "EvaluateModel"):
            raise ValueError(f"Unknown training or evaluation node: {name}")
        op = nodes[name]
        if op.kind == "TrainModel":
            ref = _reference(project, value, T.MODEL)
            ensure(model_refs.setdefault(name, ref) == ref, "Contradictory ready MDL")
        else:
            if op.requires_test_approval:
                raise ValueError("Cannot pin test results without permission")
            from ..evaluations.service import checked
            evaluation, evidence = checked(project, value)
            ref = evaluation.reference
            spec = evaluation.specification
            ensure(canonical_bytes(spec["parameters"]) == canonical_bytes(op.parameters), "Wrong EVL procedure")
            mdl = PublicationRef.from_dict(spec["model"])
            ensure(model_refs.setdefault(op.dependencies[1], mdl) == mdl, "EVL belongs to another MDL")
            ready[name] = ref, evidence
        explicit[name] = ref.to_dict()

    for name, ref in model_refs.items():
        op = nodes[name]
        _, info, source = checked_model(project, ref, with_source=True)
        origin = info.provenance
        ensure(info.computation_key == op.computation_key
               and canonical_bytes(origin["inputs"]) == canonical_bytes(op.parameters), "Different training")
        ready[name] = ref, (info, source)
    return explicit, ready, model_refs


def resolve(project, store, spec, raw, repetitions, ready, *, stored=None):
    compiled = compile_design(**raw)
    report = validate_conditions(compiled, project=project)
    plan = build_plan(report, project=project, repetitions=repetitions)
    if stored is not None:
        ensure(canonical_bytes(plan.to_dict()) == canonical_bytes(stored["plan"]), "Recompiled plan differs")
    explicit, pinned, model_refs = _ready(project, plan, ready)
    parent = None if spec["parent"] is None else _reference(
        project, PublicationRef.from_dict(spec["parent"]), T.EXPERIMENT)
    sources, schemes, known = {}, {}, {}
    actual = {}
    if stored is not None:
        actual = stored["configuration"]["sources"]

    def existing(name, role):
        return PublicationRef.from_dict(actual[name][role]) if stored is not None else None

    for b in plan.bindings:
        condition = b.condition.to_dict()["condition"]
        reg = condition["data"]
        if b.load_id not in sources:
            ref = _reference(project, existing(b.load_id, "split") or reg["split_id"], T.SPLIT)
            ds_ref = _reference(project, existing(b.load_id, "dataset") or reg["dataset_id"], T.DATASET)
            with store.session() as (db, _, info):
                stamp = models.source_stamp(db, info.project_id, ref)
            split = project.splits.load(ref.object_id)
            source = split.train._source
            registration = split.registration.to_dict()
            registration.pop("reused")
            ensure(canonical_bytes(registration) == canonical_bytes(reg)
                   and ds_ref.object_id == reg["dataset_id"] and ds_ref.manifest_sha256 == source.dataset._binding[-1]
                   and ref.manifest_sha256 == reg["manifest_sha256"], "Source changed")
            sources[b.load_id] = ref, ds_ref, source, stamp
            known[b.load_id] = dict(split=ref.to_dict(), dataset=ds_ref.to_dict())
        if b.train_id in model_refs:
            origin = pinned[b.train_id][1][0].provenance
            ensure(origin["split"] == known[b.load_id]["split"], "Ready training from a different SPL")
    # All requested training and evaluation inputs must pass before publishing any missing SCH.
    for b in plan.bindings:
        if b.inspect_id not in schemes:
            model = b.condition.to_dict()["condition"]["model"]
            doc = SchemeDescriptor.from_dict(dict(format_version=1, **model))
            if stored is None:
                sch = project.schemes.publish(*doc.restore()).reference
            else:
                loaded = project.schemes.load(existing(b.inspect_id, "scheme"))
                ensure(describe_scheme(loaded.architecture, loaded.scheme) == doc, "Changed SCH")
                sch = loaded.reference
            schemes[b.inspect_id] = sch, doc
            known[b.inspect_id] = dict(scheme=sch.to_dict())
        if b.train_id in model_refs:
            ensure(pinned[b.train_id][1][0].provenance["scheme"] == known[b.inspect_id]["scheme"],
                   "Different SCH for ready training")
    config = dict(format_version=1, **compiled.to_dict(), repetitions=repetitions.to_dict(),
                  sources=known, ready=explicit, pinned={k: v[0].to_dict() for k, v in pinned.items()})
    context = dict(parent=parent, sources=sources, schemes=schemes, ready=pinned, models=model_refs)
    docs = dict(specification=spec, configuration=config, plan=plan.to_dict())
    if stored is not None:
        ensure(canonical_bytes(docs) == canonical_bytes(stored), "Changed experiment specification or bindings")
    return docs, (spec, config, plan, context)


def rebuild(project, store, docs):
    s, c = docs["specification"], docs["configuration"]
    spec = specification(s["question"], s["hypothesis"], s["factors"], s["study"], s["parent"])
    repeats = restore_repetitions(c["repetitions"], len(docs["plan"]["bindings"]))
    ready = {k: PublicationRef.from_dict(v) for k, v in c["ready"].items()}
    _, context = resolve(project, store, spec, dict(condition=c["condition"], design=c["design"]),
                         repeats, ready, stored=docs)
    return context
