import math
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from flexvocabtree.node import Node
from flexvocabtree.weights import _convert_to_img_descriptor

Dissimilarity = Callable[[np.ndarray, np.ndarray], float]


class InvertedIndex:
    """
    Inverted-file scoring from Nister & Stewenius, "Scalable Recognition with a
    Vocabulary Tree" (CVPR 2006), sections 4 and 5.

    * Only leaf nodes keep explicit inverted files: image id -> m_i, the number of that
      image's descriptors quantised to the leaf.
    * Inner-node files are virtual: the concatenation of the files of the leaves below.
    * N_i is the length of node i's (virtual) inverted file, i.e. the number of database
      images with at least one descriptor path through node i, and w_i = ln(N / N_i)
      (entropy relative to the root).
    * q_i = n_i * w_i and d_i = m_i * w_i, with n_i / m_i raw path counts.
    * The score is ||q/|q|_p - d/|d|_p||_p. Because both vectors are normalised,
      ||q - d||_p^p = 2 + sum over i with q_i != 0 and d_i != 0 of
      (|q_i - d_i|^p - |q_i|^p - |d_i|^p), so only the inverted files of the query's
      non-zero nodes are traversed. Lower = better match.
    * Images can be added at any time (on-line insertion); weights are recomputed lazily.

    Parameters
    ----------
    root : Node
        Root of an assembled vocabulary tree.
    dissimilarity : callable
        Distance used to pick the closest child at each level when descending the tree.
    scoring_levels : int, optional
        The paper's L_e: number of levels, counted up from the leaf level, whose nodes get
        a non-zero weight. ``None`` uses every level; ``1`` scores the leaf level only (the
        paper's best setting). Leaves above the deepest level (branches that stopped early
        because a cluster had a single descriptor) are always scored, since they are words.
    stop_list_max_images : int, optional
        Stop list: nodes whose inverted file lists more than this many images get weight 0.
        ``None`` (default, as in the paper's best setting) disables it.
    """

    def __init__(self, root: Node, dissimilarity: Dissimilarity,
                 scoring_levels: Optional[int] = None,
                 stop_list_max_images: Optional[int] = None) -> None:
        if scoring_levels is not None and scoring_levels < 1:
            raise ValueError('scoring_levels must be >= 1 or None')
        self._root = root
        self._dissimilarity = dissimilarity
        self._scoring_levels = scoring_levels
        self._stop_list_max_images = stop_list_max_images

        self._depth: Dict[int, int] = {}
        self._leaves_below: Dict[int, List[int]] = {}
        self._leaf_files: Dict[int, Dict[int, int]] = {}
        self._children_cache: Dict[int, Tuple[List[np.ndarray], List[Node]]] = {}
        self._max_depth = 0
        self._index_tree(root, 1)

        self._images: Set[int] = set()
        self._weights: Dict[int, float] = {}
        self._document_frequency: Dict[int, int] = {}
        self._db_norms: Dict[int, Dict[int, float]] = {}
        self._dirty = True

    # ----------------------------------------------------------------- tree structure
    def _index_tree(self, node: Node, depth: int) -> List[int]:
        leaves: List[int] = []
        for child in node.children.values():
            idx = child.index
            self._depth[idx] = depth
            if child.children:
                below = self._index_tree(child, depth + 1)
            else:
                below = [idx]
                self._leaf_files[idx] = {}
                self._max_depth = max(self._max_depth, depth)
            self._leaves_below[idx] = below
            leaves.extend(below)
        return leaves

    def _children(self, node: Node) -> Tuple[List[np.ndarray], List[Node]]:
        key = id(node)
        if key not in self._children_cache:
            keys = [_convert_to_img_descriptor(k) for k in node.children.keys()]
            self._children_cache[key] = (keys, list(node.children.values()))
        return self._children_cache[key]

    def quantize(self, descriptor: np.ndarray) -> List[int]:
        """Node indices on the descriptor's path from the root's child down to a leaf."""
        path: List[int] = []
        node = self._root
        while node.children:
            keys, nodes = self._children(node)
            best = min(range(len(keys)), key=lambda i: self._dissimilarity(descriptor, keys[i]))
            node = nodes[best]
            path.append(node.index)
        return path

    # --------------------------------------------------------------- inverted files
    def add_image(self, image_id: int, descriptors: np.ndarray) -> None:
        """Insert a database image: push its descriptors down and update the leaf files."""
        if image_id in self._images:
            raise ValueError('image id already indexed: ' + str(image_id))
        self._images.add(image_id)
        for descriptor in descriptors:
            path = self.quantize(descriptor)
            if path:
                leaf_file = self._leaf_files[path[-1]]
                leaf_file[image_id] = leaf_file.get(image_id, 0) + 1
        self._dirty = True

    def inverted_file(self, node_index: int) -> Dict[int, int]:
        """image id -> m_i for a node; virtual (concatenated from leaves) for inner nodes."""
        leaves = self._leaves_below[node_index]
        if leaves == [node_index]:
            return self._leaf_files[node_index]
        merged: Dict[int, int] = {}
        for leaf in leaves:
            for image_id, count in self._leaf_files[leaf].items():
                merged[image_id] = merged.get(image_id, 0) + count
        return merged

    def _is_scored(self, node_index: int) -> bool:
        if self._scoring_levels is None:
            return True
        is_leaf = self._leaves_below[node_index] == [node_index]
        return is_leaf or self._depth[node_index] > self._max_depth - self._scoring_levels

    def _finalize(self) -> None:
        if not self._dirty:
            return
        total_images = len(self._images)
        for node_index in self._depth:
            frequency = len(self.inverted_file(node_index))
            self._document_frequency[node_index] = frequency
            weight = 0.0
            if frequency > 0 and self._is_scored(node_index):
                weight = math.log(total_images / frequency)
            if self._stop_list_max_images is not None and frequency > self._stop_list_max_images:
                weight = 0.0
            self._weights[node_index] = weight
        self._db_norms = {}
        self._dirty = False

    def weight(self, node_index: int) -> float:
        self._finalize()
        return self._weights[node_index]

    def document_frequency(self, node_index: int) -> int:
        """N_i: number of database images with a descriptor path through the node."""
        self._finalize()
        return self._document_frequency[node_index]

    def _norms(self, norm_ord: int) -> Dict[int, float]:
        if norm_ord not in self._db_norms:
            sums: Dict[int, float] = {}
            for node_index, weight in self._weights.items():
                if weight > 0:
                    for image_id, count in self.inverted_file(node_index).items():
                        sums[image_id] = sums.get(image_id, 0.0) + (count * weight) ** norm_ord
            self._db_norms[norm_ord] = {i: s ** (1.0 / norm_ord) for i, s in sums.items() if s > 0}
        return self._db_norms[norm_ord]

    # ------------------------------------------------------------------- querying
    def query_vector(self, descriptors: np.ndarray) -> Dict[int, float]:
        """Sparse, un-normalised q: node index -> n_i * w_i (zero-weight nodes omitted)."""
        self._finalize()
        counts: Dict[int, int] = {}
        for descriptor in descriptors:
            for node_index in self.quantize(descriptor):
                counts[node_index] = counts.get(node_index, 0) + 1
        return {i: n * self._weights[i] for i, n in counts.items() if self._weights[i] > 0}

    def score(self, descriptors: np.ndarray, norm_ord: int = 1) -> List[Tuple[float, int]]:
        """
        Rank database images against query descriptors.

        Returns
        -------
        list of (score, image id), best (lowest) first. Images with no weighted visual
        word, or a query with none, score ``inf``.
        """
        query = self.query_vector(descriptors)
        p = norm_ord
        query_norm = sum(v ** p for v in query.values()) ** (1.0 / p)
        if query_norm == 0:
            return sorted((math.inf, image_id) for image_id in self._images)

        db_norms = self._norms(p)
        accumulated = {image_id: 0.0 for image_id in db_norms}
        for node_index, q_value in query.items():
            q_value /= query_norm
            weight = self._weights[node_index]
            for image_id, count in self.inverted_file(node_index).items():
                d_value = count * weight / db_norms[image_id]
                accumulated[image_id] += abs(q_value - d_value) ** p - q_value ** p - d_value ** p

        results = []
        for image_id in self._images:
            if image_id in accumulated:
                results.append((max(2.0 + accumulated[image_id], 0.0) ** (1.0 / p), image_id))
            else:
                results.append((math.inf, image_id))
        return sorted(results)
