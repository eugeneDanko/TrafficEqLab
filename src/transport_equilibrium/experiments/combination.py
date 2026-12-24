"""Lazy Case/Group algebra. Only the current level is opened during traversal."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .records import Case, DesignError, Key, Path, _json


@dataclass(frozen=True, slots=True)
class Axis:
    field: str
    labels: tuple[str, ...]
    parents: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Group:
    entries: Mapping[str, "Node"]


@dataclass(frozen=True, slots=True)
class Join:
    combination: str
    operation: str
    left: "Node"
    right: "Node"


@dataclass(frozen=True, slots=True)
class Leaf:
    assignments: tuple[tuple[str, str], ...] = ()


type Node = Axis | Group | Join | Leaf


@dataclass(frozen=True, slots=True)
class Product:
    """A nonempty Cartesian key space, keeping the boundaries between pairs."""

    left: "Keys"
    right: "Keys"

    def __iter__(self):
        for a in self.left:
            for b in self.right:
                yield a, b

    def __contains__(self, key):
        return isinstance(key, tuple) and key[0] in self.left and key[1] in self.right


type Keys = tuple[str, ...] | Product


class _ZipKeysError(DesignError):
    """Keep immutable key spaces until the caller requests the exact differences."""

    def __init__(self, name, path, left: Keys, right: Keys):
        self._left = left
        self._right = right
        super().__init__("validate", "zip_keys", combination=name, group_path=path)

    @staticmethod
    def _difference(keys, other):
        excluded = set(other) if isinstance(other, tuple) else other
        return (k for k in keys if k not in excluded)

    @property
    def left_only(self):
        return tuple(self._difference(self._left, self._right))

    @property
    def right_only(self):
        return tuple(self._difference(self._right, self._left))

    def to_dict(self):
        # Build JSON arrays directly, without retaining a second copy as tuples.
        return dict(super().to_dict(),
                    left_only=[_json(k) for k in self._difference(self._left, self._right)],
                    right_only=[_json(k) for k in self._difference(self._right, self._left)])


@dataclass(frozen=True, slots=True)
class Level:
    keys: Keys
    child: Callable[[Key], Node]


def _merge(name, left, right, path):
    choices = dict(left.assignments)
    for field, label in right.assignments:
        if field in choices and choices[field] != label:
            raise DesignError("validate", "choice_conflict", combination=name, field=field,
                              left=choices[field], right=label, group_path=path)
        choices[field] = label
    return Leaf(tuple(choices.items()))


def _open(node: Node, path: Path) -> Level | Leaf:
    if isinstance(node, Leaf):
        return node
    if isinstance(node, Axis):
        return Level(node.labels, lambda k: Leaf((*node.parents, (node.field, k))))
    if isinstance(node, Group):
        return Level(tuple(node.entries), node.entries.__getitem__)

    a = _open(node.left, path)
    b = _open(node.right, path)
    name, op = node.combination, node.operation
    if isinstance(a, Leaf) and isinstance(b, Leaf):
        return _merge(name, a, b, path)
    if isinstance(a, Leaf):
        return Level(b.keys, lambda k: Join(name, op, a, b.child(k)))
    if isinstance(b, Leaf):
        return Level(a.keys, lambda k: Join(name, op, a.child(k), b))
    if op == "grid":
        return Level(Product(a.keys, b.keys),
                     lambda pair: Join(name, op, a.child(pair[0]), b.child(pair[1])))

    # All simple key sets are sorted, unique and nonempty. Product equality
    # therefore proves equality of the complete sets without listing pairs.
    if a.keys != b.keys:
        # Keep the original detailed message for short lists of simple labels.
        if (isinstance(a.keys, Product) or isinstance(b.keys, Product)
                or len(a.keys) + len(b.keys) > 32):
            raise _ZipKeysError(name, path, a.keys, b.keys)
        raise DesignError("validate", "zip_keys", combination=name, group_path=path,
                          left_only=tuple(k for k in a.keys if k not in b.keys),
                          right_only=tuple(k for k in b.keys if k not in a.keys))
    return Level(a.keys, lambda k: Join(name, op, a.child(k), b.child(k)))


def walk(node: Node, path: Path = ()):
    current = _open(node, path)
    if isinstance(current, Leaf):
        yield Case(dict(current.assignments), path)
    else:
        for key in current.keys:
            yield from walk(current.child(key), (*path, key))


def count(root: Node) -> int:
    """Prove disjoint grids by induction. Stream joins that need actual labels."""
    supports = {}
    counts = {}

    def fields(node):
        if id(node) not in supports:
            if isinstance(node, Axis):
                value = frozenset([node.field, *(p for p, _ in node.parents)])
            elif isinstance(node, Group):
                value = frozenset().union(*(fields(child) for child in node.entries.values()))
            elif isinstance(node, Join):
                value = fields(node.left) | fields(node.right)
            else:
                value = frozenset(p for p, _ in node.assignments)
            supports[id(node)] = value
        return supports[id(node)]

    def checked(node, path):
        if id(node) in counts:
            return counts[id(node)]
        if isinstance(node, Axis):
            size = len(node.labels)
        elif isinstance(node, Leaf):
            size = 1
        elif isinstance(node, Group):
            size = sum(checked(child, (*path, key)) for key, child in node.entries.items())
        elif node.operation == "grid" and fields(node.left).isdisjoint(fields(node.right)):
            left = checked(node.left, path)
            right = checked(node.right, path)
            size = left * right
        else:
            size = sum(1 for _ in walk(node, path))
        counts[id(node)] = size
        return size

    try:
        return checked(root, ())
    except DesignError:
        # Factoring a grid strips the other coordinates. Replay only on failure
        # to report the first failing path in the user's original DFS order.
        return sum(1 for _ in walk(root))
