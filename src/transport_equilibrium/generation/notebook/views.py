"""Автономные HTML и SVG. Все подписи из данных экранируются."""

from collections import Counter
from html import escape
from math import hypot

import numpy as np

from ..series.recipe import inputs

INK = "#142d41"
OCEAN = "#086c78"
HOT = "#b44423"
MUTED = "#506678"
FONT = "font-family:Segoe UI,Arial,sans-serif"


def text(value):
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.5g}"
    return escape(str(value))


def table(headers, rows, limit=16):
    rows = list(rows)

    def line(cells, header=False):
        tag = "th" if header else "td"
        bg = "#e4eff2" if header else "white"
        return (
            "<tr>"
            + "".join(
                f'<{tag} style="padding:7px 10px;text-align:left;white-space:nowrap;background:{bg};'
                f'color:{INK};border-bottom:1px solid #dfe9ed">{text(c)}</{tag}>'
                for c in cells
            )
            + "</tr>"
        )

    note = f"<p>Показаны первые {limit} из {len(rows)} строк.</p>" if len(rows) > limit else ""
    return (
        '<div style="overflow:auto"><table style="width:100%;font-size:13px;border-collapse:collapse">'
        + line(headers, True)
        + "".join(line(r) for r in rows[:limit])
        + "</table></div>"
        + note
    )


def card(title, body):
    return (
        f'<section style="margin:10px 0;background:white;color:{INK};{FONT};font-size:14px;'
        'border:1px solid #d5e0e5;border-radius:10px;padding:14px;overflow:auto">'
        f'<div style="font-weight:650;font-size:17px;margin-bottom:10px;color:{OCEAN}">{text(title)}</div>'
        + body
        + "</section>"
    )


def show(*parts):
    from IPython.display import HTML, display

    display(HTML("".join(parts)))


def _svg(title, content, width, height):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{text(title)}" '
        f'viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;display:block;margin:auto;{FONT}">'
        + content
        + "</svg>"
    )


def _label(x, y, value, size=12, color=INK):
    return (
        f'<text x="{x}" y="{y}" text-anchor="middle" fill="{color}" '
        f'font-size="{size}">{text(value)}</text>'
    )


def _tone(fraction):
    a = np.array([237, 246, 247])
    b = np.array([3, 91, 104])
    return "#" + "".join(f"{round(c):02x}" for c in a + (b - a) * fraction)


def graph_report_view(report):
    """Show scalar values only. Keep full precision in the report."""
    basic = report.basic
    m = basic.metrics
    rows = [
        ("Базовый", "Узлы", m.num_nodes),
        ("", "Физические дороги", m.num_undirected_pairs),
        ("", "Направленные дуги", m.num_directed_edges),
        ("", "Плотность", m.density),
        ("", "Мосты", basic.bridge_count),
        ("", "Точки сочленения", basic.articulation_count),
    ]
    if report.distances is not None:
        rows.extend([
            ("Расстояния", "Среднее расстояние, шаги", report.distances.mean),
            ("", "Диаметр, шаги", report.distances.diameter),
        ])
    if report.centrality is not None:
        rows.extend([
            ("Центральность", "Максимум посредничества узлов", report.centrality.nodes.maximum),
            ("", "Максимум посредничества дорог", report.centrality.edges.maximum),
        ])
    if report.clustering is not None:
        c = report.clustering
        rows.extend([
            ("Кластеризация", "Средний локальный коэффициент", c.clustering.mean),
            ("", "Треугольники", c.triangles.count),
            ("", "Четырёхциклы", c.four_cycles.count),
        ])
    if report.communities is not None:
        areas = report.communities
        source = "Из рецепта (planted)" if areas.kind == "planted" else "Пользовательское (custom)"
        rows.extend([
            ("Районы", "Источник разбиения", source),
            ("", "Группы", areas.summary.group_count),
            ("", "Межрайонные дороги", areas.summary.inter_edges),
            ("", "Межрайонные мосты", areas.summary.inter_bridge_count),
            ("", "Модулярность", areas.modularity),
        ])
    elif report.communities_reason == "no_partition":
        rows.append(("Районы", "Разбиение не задано", "В рецепте нет районов"))
    return card("Сводка графа", table(("Раздел", "Показатель", "Значение"), rows, limit=len(rows)))


def graph_view(graph, profile=None, flow=None):
    m = graph.metrics
    bridges = set(tuple(sorted(pair)) for pair in m.bridges)
    directed = profile is not None
    load = flow is not None
    title = "Потоки и загрузка" if load else "Параметры дорог" if directed else "Топология и мосты"
    body = table(
        ("Узлы", "Связи", "Дуги", "Плотность", "Мосты", "Диаметр", "Планарность", "Пересечения"),
        [
            (
                m.num_nodes,
                m.num_undirected_pairs,
                m.num_directed_edges,
                m.density,
                len(bridges),
                m.diameter,
                "да" if m.planar_underlying_graph else "нет",
                m.geometric_crossings,
            )
        ],
    )
    if directed:
        values = flow / profile.capacity if load else profile.capacity
        peak = max(float(max(values)), 1e-12)
    if m.num_nodes <= 80 and m.num_directed_edges <= 400:
        scale = min(640 / (np.ptp(graph.x) or 1), 300 / (np.ptp(graph.y) or 1))
        x = 350 + (graph.x - (graph.x.min() + graph.x.max()) / 2) * scale
        y = 175 - (graph.y - (graph.y.min() + graph.y.max()) / 2) * scale
        radius = 12 if len(x) <= 24 else 8
        pieces = []
        for i, (u, v) in enumerate(zip(graph.tail, graph.head)):
            if not directed and u > v:
                continue
            dx, dy = x[v] - x[u], y[v] - y[u]
            length = hypot(dx, dy)
            if not length:
                continue
            a, b = dx / length, dy / length
            off = 5 if directed else 0
            x0, y0 = x[u] + a * radius - b * off, y[u] + b * radius + a * off
            x1, y1 = x[v] - a * radius - b * off, y[v] - b * radius + a * off
            if directed:
                ratio = values[i] / peak
                color = HOT if load and values[i] > 1 else OCEAN if ratio > 0.05 else "#b1c6ce"
                width = 1 + 4 * ratio
                tip = f"{u} → {v} · {values[i]:.5g}" + (" × c" if load else " авт/ч")
            else:
                bridge = (u, v) in bridges
                color, width = (HOT, 4) if bridge else ("#6995a4", 2)
                tip = f"{u} — {v}"
            pieces.append(
                f'<g><title>{text(tip)}</title><line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" '
                f'stroke="{color}" stroke-width="{width}"/>'
            )
            if directed:
                pieces.append(
                    f'<polygon fill="{color}" points="{x1},{y1} {x1-9*a-4*b},{y1-9*b+4*a} '
                    f'{x1-9*a+4*b},{y1-9*b-4*a}"/>'
                )
            pieces.append("</g>")
        for i, px, py in zip(graph.node_id, x, y):
            pieces.append(f'<circle cx="{px}" cy="{py}" r="{radius}" fill="{INK}"/>')
            pieces.append(_label(px, py + 4, i, 12 if radius > 8 else 9, "white"))
        body += _svg(title, "".join(pieces), 700, 350)
    else:
        body += "<p>Для крупного графа приведены сводные показатели.</p>"
    if not directed:
        body += "<p>Оранжевым выделены мосты. Одна линия показывает пару встречных дуг.</p>"
    else:
        desc = "отношению потока к ёмкости. Оранжевые дуги перегружены" if load else "ёмкости дороги"
        body += f"<p>Толщина стрелки соответствует {desc}. Наведите указатель для просмотра значения.</p>"
        columns = [
            ("t₀, мин", profile.free_time),
            ("Ёмкость, авт/ч", profile.capacity),
            ("α", profile.alpha),
            ("β", profile.beta),
        ]
        if load:
            columns.extend([("Поток, авт/ч", flow), ("Поток / ёмкость", values)])
            body += f"<p>Доля дуг с потоком выше ёмкости: {np.mean(values>1):.1%}</p>"
        body += table(
            ("Параметр", "Минимум", "Медиана", "Максимум"),
            [(k, np.min(v), np.median(v), np.max(v)) for k, v in columns],
        )
        order = np.argsort(-values if load else values, kind="stable")[:8]
        body += table(
            ("Дуга", "Откуда", "Куда", *(k for k, _ in columns)),
            [(i, graph.tail[i], graph.head[i], *(v[i] for _, v in columns)) for i in order],
        )
    return card(title, body)


def od_view(demand, title="Матрица спроса"):
    matrix = demand.matrix
    m = demand.metrics
    body = table(
        ("Q, авт/ч", "Активные пары", "Доля", "Концентрация", "Асимметрия", "Среднее расстояние"),
        [(m.total, m.active_pairs, m.active_fraction, m.concentration, m.asymmetry, m.mean_distance)],
    )
    n = min(len(matrix), 24)
    peak = matrix.max()
    step = 408 / n
    pieces = []
    for i in range(n):
        pos = 30 + (i + 0.5) * step
        pieces.extend([_label(pos, 20, i), _label(14, pos + 4, i)])
        for j in range(n):
            v = matrix[i, j]
            f = v / peak if peak else 0
            px, py = 30 + j * step, 30 + i * step
            pieces.append(
                f'<rect x="{px}" y="{py}" width="{step-1}" height="{step-1}" fill="{_tone(f)}">'
                f"<title>{i} → {j} · {v:.6g} авт/ч</title></rect>"
            )
            if v and n <= 12:
                pieces.append(
                    _label(px + step / 2, py + step / 2 + 4, f"{v:.3g}", 10, "white" if f > 0.55 else INK)
                )
    for k in range(6):
        px = 62 + k * 68
        pieces.append(f'<rect x="{px-28}" y="456" width="56" height="9" fill="{_tone(k/5)}"/>')
        pieces.append(_label(px, 482, f"{peak*k/5:.3g}"))
    body += "<p>Строка — отправление, столбец — прибытие. Шкала в автомобилях за час.</p>"
    if n < len(matrix):
        body += f"<p>Фрагмент первых {n} узлов из {len(matrix)}. Шкала для всей матрицы.</p>"
    return card(title, body + _svg(title, "".join(pieces), 470, 492))


def plan_view(recipe, plan, available):
    rows = []
    for i, group in enumerate(recipe.graphs):
        ids, roads = inputs(recipe, group)
        actual = [g for g in plan["groups"] if g["group"] == i]
        count = sum(1 for g in plan["groups"] for net in g["nets"] if net["group"] == i)
        quota = (
            group.count
            * (len(ids) + len(roads))
            * sum(d.count * (1 + (d.evening_q is not None)) for d in recipe.demands)
        )
        jobs = sum(len(g["demands"]) for g in plan["groups"] for net in g["nets"] if net["group"] == i)
        name = group.spec if isinstance(group.spec, str) else group.spec.family
        rows.append((name, group.count, len(actual), count, quota, jobs, quota - jobs))
    body = table(("Группа", "Кандидаты G", "Новые G в плане", "NET", "Квота JOB", "В плане", "Недобор"), rows)
    size = plan["estimated_bytes"]
    body += f'<p>Задач: <b>{plan["jobs"]}</b> из {recipe.requested}. Дубликаты: {plan["duplicates"]}. '
    body += f"Оценка массивов: {size:,} байт. Свободно: {available/2**30:.2f} ГиБ.</p>"
    body += "<p>Для метаданных, временных файлов и повторов понадобится дополнительное место.</p>"
    if size > available:
        body += "<b>Для массивов недостаточно места. Уменьшите план.</b>"
    body += f"<p>Seed {recipe.seed} · допуск {recipe.settings.relative_gap:g} · лимит {recipe.settings.max_iterations} · попыток до {recipe.max_attempts}</p>"
    return card("План серии", body)


def audit_view(audit, recipe=None, plan=None):
    summary = table(
        ("RUN", "Квота", "План", "Публикации", "Уникальные хеши", "Недобор", "Попытки", "Повторы"),
        [
            (
                audit.run_id,
                audit.requested,
                audit.planned,
                audit.published,
                audit.unique_hashes,
                audit.deficit,
                len(audit.attempts),
                audit.retries,
            )
        ],
    )
    summary += table(("Состояние", "Задачи"), audit.statuses.items())
    summary += f"<p>Дубликаты при планировании: {audit.duplicates}. ID и показатели приведены ниже.</p>"
    if audit.failures:
        summary += table(("Причина отказа", "Задачи"), audit.failures.items())
    result = card("Итог запуска", summary)
    counts = Counter()
    for j in audit.jobs:
        key = (j["family"], j["scenario"], j["pattern"], round(j["q"], 8))
        counts[key, j["status"]] += 1
    quotas = Counter()
    if recipe is not None and plan is not None:
        families = {g["group"]: g["family"] for g in plan["groups"]}
        scenarios = {n["source"]: n["scenario"] for g in plan["groups"] for n in g["nets"]}
        for i, group in enumerate(recipe.graphs):
            ids, roads = inputs(recipe, group)
            family = families.get(i, getattr(group.spec, "family", group.spec))
            for road in (*ids, *roads):
                scenario = scenarios.get(road, road) if isinstance(road, str) else road.scenario
                for d in recipe.demands:
                    for q in (d.spec.q, d.evening_q):
                        if q is not None:
                            quotas[family, scenario, d.spec.pattern, round(q, 8)] += group.count * d.count
    for key, _ in counts:
        quotas.setdefault(key, 0)
    factors = []
    for key, quota in quotas.items():
        done = counts[key, "published"]
        factors.append((*key, quota, done, counts[key, "failed"], max(0, quota - done)))
    result += card(
        "Покрытие факторов",
        table(("Граф", "BPR", "OD", "Q, авт/ч", "Квота", "SMP", "Отказы", "Недобор"), factors),
    )
    result += card(
        "Идентификаторы и качество",
        table(
            (
                "JOB",
                "G",
                "BPR",
                "NET",
                "DEM",
                "PAIR",
                "BLK",
                "Строка",
                "SMP",
                "Статус",
                "Шаги",
                "Разрыв",
                "max x/c",
                "Задержка, мин",
            ),
            [
                [
                    j.get(k)
                    for k in (
                        "job_id",
                        "graph_id",
                        "bpr_id",
                        "network_id",
                        "demand_id",
                        "pair_id",
                        "block_id",
                        "row_index",
                        "sample_id",
                        "status",
                        "iterations",
                        "relative_gap",
                        "max_load",
                        "mean_delay",
                    )
                ]
                for j in audit.jobs
            ],
        ),
    )
    rows = []
    for attempt in audit.attempts:
        d = (attempt["diagnostics"] or {}).get("result", {})
        cfg = attempt["settings"]
        rows.append(
            (
                attempt["job_id"],
                attempt["attempt"],
                attempt["state"],
                cfg["max_iterations"],
                cfg["relative_gap"],
                d.get("reason"),
                d.get("iterations"),
                d.get("relative_gap"),
                d.get("source_residual"),
                d.get("elapsed_seconds"),
            )
        )
    return result + card(
        "История попыток",
        table(
            ("JOB", "№", "Статус", "Лимит", "Допуск", "Остановка", "Шаги", "Разрыв", "Невязка", "Секунды"),
            rows,
        ),
    )


def sample_view(session, audit, sample_id=None):
    if sample_id is None and not audit.sample_ids:
        return card(
            "Пока нет опубликованных образцов",
            "Продолжите RUN до заполнения блока или завершения очереди. При отказах проверьте историю попыток.",
        )
    sid = audit.sample_ids[0] if sample_id is None else sample_id
    if str(sid) not in map(str, audit.sample_ids):
        raise ValueError("SMP не принадлежит выбранному RUN")
    sample = session.load_sample(sid)
    net = session.network(sample.network_id)
    from ..demand import demand_from_matrix

    demand = demand_from_matrix(net.graph, sample.demand)
    info = table(
        ("RUN", "SMP", "G", "NET", "BPR", "DEM", "BLK", "Строка"),
        [
            (
                sample.run_id,
                sid,
                net.graph_id,
                net.network_id,
                net.bpr_id,
                sample.demand_id,
                sample.block_id,
                sample.row_index,
            )
        ],
    )
    info += f"<p>Хеш образца · <code>{text(sample.sample_hash)}</code></p>"
    return (
        card("Проверенная строка HDF5", info)
        + od_view(demand)
        + graph_view(net.graph, net.profile, sample.equilibrium_flow)
    )
