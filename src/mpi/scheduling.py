"""Online task costs and heterogeneous-worker priorities."""

from heapq import heapify, heapreplace
from math import isfinite

from src.core.segmenter import Segment


def estimate_costs(segments: list[Segment]) -> dict[int, float]:
    """Blend source duration and bytes normalized by average segment byte rate."""
    durations = {segment.index: float(segment.duration) for segment in segments}
    sizes = {segment.index: segment.path.stat().st_size for segment in segments}
    byte_rate = sum(sizes.values()) / sum(durations.values())
    return {index: (duration + sizes[index] / byte_rate) / 2 for index, duration in durations.items()}


def longest_first(segments: list[Segment], costs: dict[int, float]) -> list[Segment]:
    return sorted(segments, key=lambda segment: (-costs[segment.index], segment.index))


class AdaptiveCapacity:
    """Estimate normalized task cost per second using completed work only."""

    def __init__(self, costs: dict[int, float]):
        self.costs = costs
        self.observations = {}

    def observe(self, rank: int, index: int, seconds: float) -> None:
        if not isfinite(seconds) or seconds <= 0:
            return
        sample = self.costs[index] / seconds
        previous, count = self.observations.get(rank, (sample, 0))
        self.observations[rank] = ((previous + sample) / 2, count + 1)

    def rate(self, rank: int) -> float:
        peer_rates = [rate for peer, (rate, _) in self.observations.items() if peer != rank]
        observed = self.observations.get(rank)
        prior = sum(peer_rates) / len(peer_rates) if peer_rates else (observed[0] if observed else 1.0)
        if observed is None:
            return prior
        rate, count = observed
        return (rate * count + prior) / (count + 1)

    def choose(self, rank: int, pending, running: dict[int, tuple[int, float]], now: float) -> Segment | None:
        """Choose the longest task this idle rank is predicted to finish earliest."""
        rate = self.rate(rank)
        alternatives = [
            (self.rate(peer), max(0.0, dispatched + self.costs[index] / self.rate(peer) - now))
            for peer, (index, dispatched) in running.items()
        ]
        for segment in pending:
            cost = self.costs[segment.index]
            if all(cost / rate <= wait + cost / peer_rate for peer_rate, wait in alternatives):
                return segment
        return None


def simulate_list_makespan(costs: list[float], workers: int) -> float:
    """Replay fixed task times on interchangeable workers for an offline diagnostic."""
    finishes = [0.0] * workers
    heapify(finishes)
    for cost in costs:
        heapreplace(finishes, finishes[0] + cost)
    return max(finishes)
