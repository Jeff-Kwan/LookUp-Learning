"""Fixed-routing expansions of a Boolean program into populations of LUTs."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from random import Random

from .bitvectors import _require_int, _validate_signal, batch_mask, pack
from .dag_credit import ObservationMask
from .loss import _observed_bits
from .program import Cell, Program, select_outputs


@dataclass(frozen=True)
class ReplicaArchitecture:
    """Student template, output populations, and fixed routing for a capacity experiment."""

    template: Program
    trainable: tuple[int, ...]
    populations: tuple[tuple[int, ...], ...]
    role_signals: tuple[tuple[int, ...], ...]
    family: str
    aggregation: str
    replicas: int
    routing_seed: int
    aggregation_depth: int
    _base_sources: tuple[tuple[int, int, int], ...]
    _base_outputs: tuple[int, ...]

    @property
    def fixed_count(self) -> int:
        """Number of fixed majority LUTs appended to the trainable body."""
        return len(self.template.cells) - len(self.trainable)

    @property
    def active_trainable(self) -> tuple[int, ...]:
        """Trainable cell signals with a structural path to a logical output."""
        active = set(self.template.outputs)
        for offset in range(len(self.template.cells) - 1, -1, -1):
            if self.template.n_inputs + offset in active:
                active.update(self.template.cells[offset].sources)
        return tuple(signal for signal in self.trainable if signal in active)

    @property
    def body_component_sizes(self) -> tuple[int, ...]:
        """Sizes of weak LUT components before aggregation, ignoring shared inputs."""
        n_inputs = self.template.n_inputs
        neighbors = {signal: set() for signal in self.trainable}
        for signal in self.trainable:
            for source in self.template.cells[signal - n_inputs].sources:
                if source >= n_inputs:
                    neighbors[signal].add(source)
                    neighbors[source].add(signal)
        sizes = []
        while neighbors:
            signal = next(iter(neighbors))
            pending = [signal]
            size = 0
            while pending:
                adjacent = neighbors.pop(pending.pop(), None)
                if adjacent is not None:
                    size += 1
                    pending.extend(adjacent)
            sizes.append(size)
        return tuple(sorted(sizes, reverse=True))

    def initialize(self, seed: int) -> Program:
        """Draw independent student tables while preserving fixed aggregation cells."""
        rng = Random(seed)
        tables = (rng.randrange(256) for _ in self.trainable)
        return self._with_body(tables)

    def embed(self, base: Program) -> Program:
        """Install an external teacher as a correctness witness for this routing."""
        if (
            base.n_inputs != self.template.n_inputs
            or tuple(cell.sources for cell in base.cells) != self._base_sources
            or base.outputs != self._base_outputs
        ):
            raise ValueError("embedding must use the original base topology")
        tables = (cell.table for cell in base.cells for _ in range(self.replicas))
        return self._with_body(tables)

    def _with_body(self, tables: Iterable[int]) -> Program:
        body = tuple(
            Cell(table, cell.sources)
            for table, cell in zip(tables, self.template.cells[:len(self.trainable)], strict=True)
        )
        return replace(self.template, cells=body + self.template.cells[len(self.trainable):])

    def predict(
        self,
        trace: Sequence[int],
        batch_size: int,
        *,
        counts: Sequence[Sequence[int]] | None = None,
    ) -> tuple[int, ...]:
        """Decode logical bits from a trace, optionally reusing its population counts."""
        mask = batch_mask(batch_size)
        if self.aggregation == "tree" or self.replicas == 1:
            predictions = select_outputs(self.template, trace)
            for signal in predictions:
                _validate_signal(signal, mask, "logical output")
            return predictions
        votes = _counts(self, trace, batch_size, counts)
        threshold = self.replicas // 2 + 1
        return tuple(pack(value >= threshold for value in group) for group in votes)

    def supervision(
        self,
        trace: Sequence[int],
        targets: Sequence[int],
        batch_size: int,
        observation_mask: ObservationMask = None,
        *,
        counts: Sequence[Sequence[int]] | None = None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Adapt logical labels to the unchanged consensus output interface.

        Returned labels and masks follow the order of template.outputs. Flat
        majority observes a member only where the other votes split evenly.
        Population supervision observes each member on every labeled row.
        """
        mask = batch_mask(batch_size)
        labels = tuple(targets)
        if len(labels) != len(self.populations):
            raise ValueError("targets must contain one packed signal per logical output")
        for label in labels:
            _validate_signal(label, mask, "target")
        if observation_mask is None or isinstance(observation_mask, int):
            observed = (_observed_bits(observation_mask, mask),) * len(labels)
        else:
            observed = tuple(observation_mask)
            if len(observed) != len(labels):
                raise ValueError("observation masks must contain one mask per logical output")
            for output_mask in observed:
                _validate_signal(output_mask, mask, "observation mask")

        if self.aggregation == "tree" or self.replicas == 1:
            return labels, observed
        repeated_labels = tuple(label for label in labels for _ in range(self.replicas))
        if self.aggregation == "population":
            return repeated_labels, tuple(m for m in observed for _ in range(self.replicas))

        midpoint = self.replicas // 2
        masks = []
        for signals, votes, supervised in zip(
            self.populations, _counts(self, trace, batch_size, counts), observed, strict=True
        ):
            # Other votes tie when total ones = midpoint + the current member bit.
            low = pack(value == midpoint for value in votes) & supervised
            high = pack(value == midpoint + 1 for value in votes) & supervised
            masks.extend((low & (mask ^ trace[index])) | (high & trace[index]) for index in signals)
        return repeated_labels, tuple(masks)


def expand_program(
    base: Program,
    replicas: int,
    family: str = "independent",
    aggregation: str = "tree",
    *,
    routing_seed: int = 0,
) -> ReplicaArchitecture:
    """Create a student architecture that can embed the base program.

    Every repeated source within a consumer is mapped through the same
    permutation. Permuted routes are sampled once and stay fixed. The
    returned student template contains no teacher truth tables.
    """
    _require_int(replicas, "replicas")
    _require_int(routing_seed, "routing seed")
    if replicas < 1 or replicas % 2 == 0:
        raise ValueError("replica count must be a positive odd integer")
    if not base.outputs:
        raise ValueError("expansion requires at least one logical output")
    if family not in ("independent", "interconnected"):
        raise ValueError("family must be independent or interconnected")
    if aggregation not in ("tree", "flat", "population"):
        raise ValueError("aggregation must be tree, flat, or population")
    depth = 0
    if aggregation == "tree":
        width = replicas
        while width > 1 and width % 3 == 0:
            width //= 3
            depth += 1
        if width != 1:
            raise ValueError("tree aggregation requires a power of three replicas")

    n_inputs = base.n_inputs
    rng = Random(routing_seed)
    positions = range(replicas)
    role_signals = tuple(
        tuple(n_inputs + offset * replicas + replica for replica in positions)
        for offset in range(len(base.cells))
    )
    body = []
    for cell in base.cells:
        routes = {}
        for source in dict.fromkeys(cell.sources):
            if source < n_inputs:
                routes[source] = (source,) * replicas
            else:
                signals = role_signals[source - n_inputs]
                routes[source] = signals if family == "independent" else tuple(rng.sample(signals, replicas))
        for replica in positions:
            body.append(Cell(0, tuple(routes[source][replica] for source in cell.sources)))

    trainable = tuple(range(n_inputs, n_inputs + len(body)))
    populations = tuple(
        (signal,) * replicas if signal < n_inputs else role_signals[signal - n_inputs]
        for signal in base.outputs
    )
    if aggregation == "tree":
        logical = []
        for population in populations:
            level = population
            while len(level) > 1:
                following = []
                for index in range(0, len(level), 3):
                    following.append(n_inputs + len(body))
                    body.append(Cell(0xE8, level[index:index + 3]))
                level = tuple(following)
            logical.append(level[0])
        outputs = tuple(logical)
    else:
        outputs = tuple(signal for population in populations for signal in population)
    return ReplicaArchitecture(
        template=Program(n_inputs, tuple(body), outputs),
        trainable=trainable,
        populations=populations,
        role_signals=role_signals,
        family=family,
        aggregation=aggregation,
        replicas=replicas,
        routing_seed=routing_seed,
        aggregation_depth=depth,
        _base_sources=tuple(cell.sources for cell in base.cells),
        _base_outputs=base.outputs,
    )


def population_counts(
    architecture: ReplicaArchitecture, trace: Sequence[int], batch_size: int,
) -> tuple[tuple[int, ...], ...]:
    """Count the one votes per logical output and example."""
    mask = batch_mask(batch_size)
    if len(trace) != architecture.template.n_inputs + len(architecture.template.cells):
        raise ValueError("trace must contain all external and cell signals")
    counts = []
    for population in architecture.populations:
        totals = [0] * batch_size
        for signal in population:
            votes = trace[signal]
            _validate_signal(votes, mask, "population member")
            while votes:
                bit = votes & -votes
                totals[bit.bit_length() - 1] += 1
                votes ^= bit
        counts.append(tuple(totals))
    return tuple(counts)


def _counts(
    architecture: ReplicaArchitecture,
    trace: Sequence[int],
    batch_size: int,
    counts: Sequence[Sequence[int]] | None,
) -> Sequence[Sequence[int]]:
    if counts is None:
        return population_counts(architecture, trace, batch_size)
    if len(trace) != architecture.template.n_inputs + len(architecture.template.cells):
        raise ValueError("trace must contain all external and cell signals")
    if len(counts) != len(architecture.populations) or any(len(group) != batch_size for group in counts):
        raise ValueError("population counts must match the logical outputs and batch")
    return counts
