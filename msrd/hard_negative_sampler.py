"""Place-level batch sampler that preserves FoL-mined hard-negative edges."""

import math
import random
from collections import deque
from typing import Dict, Iterable, Iterator, List, Sequence

from torch.utils.data import Sampler


class HardNegativePlaceBatchSampler(Sampler[List[int]]):
    """Group connected anchor/negative places without duplicating dataset rows.

    Every dataset index appears exactly once per epoch.  The sampler greedily
    walks the undirected graph induced by ``hard_negative_map`` before filling
    a batch with unrelated places.  Edges that cross a batch boundary remain
    usable through the loss fallback and are reported by training statistics.
    """

    def __init__(
        self,
        place_ids: Sequence[int],
        hard_negative_map: Dict[int, Iterable[int]],
        batch_size: int,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.place_ids = [int(value) for value in place_ids]
        if len(set(self.place_ids)) != len(self.place_ids):
            raise ValueError("place_ids must be unique")
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        index_by_place = {place_id: index for index, place_id in enumerate(self.place_ids)}
        self.graph = {index: set() for index in range(len(self.place_ids))}
        mapped_edges = set()
        requested_edges = 0
        for anchor_id, negative_ids in hard_negative_map.items():
            anchor_id = int(anchor_id)
            anchor_index = index_by_place.get(anchor_id)
            if anchor_index is None:
                continue
            for negative_id in negative_ids:
                requested_edges += 1
                negative_index = index_by_place.get(int(negative_id))
                if negative_index is None or negative_index == anchor_index:
                    continue
                self.graph[anchor_index].add(negative_index)
                self.graph[negative_index].add(anchor_index)
                mapped_edges.add(tuple(sorted((anchor_index, negative_index))))
        self.requested_edges = requested_edges
        self.mapped_edges = len(mapped_edges)
        self.mapped_places = sum(bool(neighbors) for neighbors in self.graph.values())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.place_ids) // self.batch_size
        return math.ceil(len(self.place_ids) / self.batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        unassigned = set(range(len(self.place_ids)))
        connected = [index for index, edges in self.graph.items() if edges]
        isolated = [index for index, edges in self.graph.items() if not edges]
        rng.shuffle(connected)
        rng.shuffle(isolated)
        seed_order = deque(connected + isolated)

        while unassigned:
            batch: List[int] = []
            queued = set()
            queue = deque()
            while len(batch) < self.batch_size and unassigned:
                if not queue:
                    while seed_order and seed_order[0] not in unassigned:
                        seed_order.popleft()
                    if seed_order:
                        seed = seed_order.popleft()
                    else:
                        seed = next(iter(unassigned))
                    queue.append(seed)
                    queued.add(seed)

                index = queue.popleft()
                if index not in unassigned:
                    continue
                unassigned.remove(index)
                batch.append(index)

                neighbors = [
                    neighbor
                    for neighbor in self.graph[index]
                    if neighbor in unassigned and neighbor not in queued
                ]
                rng.shuffle(neighbors)
                for neighbor in neighbors:
                    queue.append(neighbor)
                    queued.add(neighbor)

            if len(batch) == self.batch_size or (batch and not self.drop_last):
                yield batch
