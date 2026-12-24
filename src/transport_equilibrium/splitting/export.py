"""Explicit portable work exports. Never write into a registered package."""

from dataclasses import dataclass
from io import BytesIO

from ..core.hashing import canonical_bytes
from ..storage import PublicationConflict
from ..storage.filesystem import address, ensure_directory
from .audit_records import SplitAudit
from .identity import wire
from .preview import SplitPreview
from .snapshot import MAX_BYTES, check, decode_preview, document
from .specification import PARTS


@dataclass(frozen=True, slots=True)
class SplitAttempt:
    relative_path: str
    preview: SplitPreview
    audit: SplitAudit
    rendered: bool


def _path(key):
    return "work/splitting/" + address(key, component=True)


def render_audit(audit):
    """Return a PNG in memory. All numerical labels come from one audit."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    canvas = FigureCanvasAgg(fig)
    left, right, bottom, matrix = fig.subplots(2, 2).flat
    fig.suptitle(f"{audit.dataset_id}   /   {audit.status}   /   {audit.spec.strategy}", fontsize=16)
    parts = audit.measurements.get("partitions")
    if not parts:
        for ax in (left, right, bottom, matrix):
            ax.set_axis_off()
        left.text(.02, .94, "\n".join(f"{key}  {n}" for key, n in audit.issue_counts.items()),
                  va="top", fontsize=12)
    else:
        for ax, title, field, scale in ((left, "Размер разделов, SMP", "count", 1),
                                        (right, "Доля разделов, %", "share", 100)):
            for kind, offset, color in (("target", -.18, "#90b2c8"), ("actual", .18, "#126757")):
                values = [float(parts[p][kind+"_"+field])*scale for p in PARTS]
                bars = ax.bar([i+offset for i in range(3)], values, .35, color=color,
                              label="Цель" if kind == "target" else "Факт")
                ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
            ax.set_xticks(range(3), PARTS)
            ax.set_title(title)
            ax.margins(y=.25)
            ax.legend()
        base = [0]*3
        regimes = [audit.distributions[p]["regime"] for p in PARTS]
        for name in sorted(set().union(*regimes)):
            values = [d.get(name, 0) for d in regimes]
            bars = bottom.bar(PARTS, values, bottom=base, label=name)
            bottom.bar_label(bars, labels=[str(n) if n else "" for n in values], label_type="center")
            base = [x+y for x,y in zip(base,values)]
        bottom.set_title("Распределение по режимам, SMP")
        bottom.legend(loc="upper left", bbox_to_anchor=(1,1))
        data = audit.intersections["problem_hash"]["matrix"]
        matrix.imshow(data, cmap="Blues", vmin=0)
        high = max(map(max, data))
        for i, row in enumerate(data):
            for j, n in enumerate(row):
                matrix.text(j, i, str(n), ha="center", va="center", color="white" if n > high/2 else "black")
        matrix.set_xticks(range(3), PARTS)
        matrix.set_yticks(range(3), PARTS)
        matrix.set_title("Пересечения по problem_hash")
    stream = BytesIO()
    canvas.print_png(stream)
    return stream.getvalue()


def _documents(v, audit):
    return {"specification.json": canonical_bytes(wire(v.spec)),
            "candidate.json": canonical_bytes(v.to_dict()), "audit.json": canonical_bytes(audit.to_dict())}


def export_attempt(project, preview, *, audit, attempt_key, render=True):
    path = _path(attempt_key)
    if type(render) is not bool or type(audit) is not SplitAudit:
        raise TypeError("Expected boolean render and SplitAudit")
    actual = project.splits.audit(preview)
    check(actual == audit and audit.project_id == preview.project_id, "export binding")
    files = _documents(preview, actual)
    check(all(len(x) <= MAX_BYTES for x in files.values()), "export length")
    if render:
        files["audit.png"] = render_audit(actual)
    ensure_directory(project.context.paths, "data", "work/splitting")
    folder = project.storage.resolve("data", path)
    try:
        folder.mkdir()
    except FileExistsError as exc:
        raise PublicationConflict(f"Attempt directory already exists: {path}") from exc
    for name, payload in files.items():
        with project.storage.resolve("data", f"{path}/{name}").open("xb") as out:
            out.write(payload)
    return SplitAttempt(path, preview, actual, render)


def load_attempt(project, *, attempt_key):
    path = _path(attempt_key)
    folder = project.storage.resolve("data", path)
    names = {p.name for p in folder.iterdir()}
    required = {"specification.json", "candidate.json", "audit.json"}
    check(names == required or names == required | {"audit.png"}, "attempt file set")
    files = {}
    for name in names:
        file = project.storage.resolve("data", f"{path}/{name}")
        check(file.is_file() and file.stat().st_size <= MAX_BYTES, "attempt length")
        if name != "audit.png":
            files[name] = file.read_bytes()
    v = decode_preview(document(files["candidate.json"]))
    audit = project.splits.audit(v)
    check(audit.project_id == v.project_id and files == _documents(v, audit), "attempt changed")
    return SplitAttempt(path, v, audit, "audit.png" in names)
