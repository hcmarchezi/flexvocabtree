import cv2
import numpy as np
from typing import Callable, Dict, List, Tuple
from flexvocabtree.vocabulary_tree import VocabTree, visit_tree, score_calculation
from flexvocabtree.image import image_descriptors_from_file


class Pipeline:
    """
    Query a trained vocabulary tree.

    Parameters
    ----------
    vocab_tree : VocabTree
    descr_extractor : cv2.Feature2D
        Must be the extractor the tree was trained with.
    dissimilarity : callable
        Descriptor distance (dense scoring; the inverted index keeps its own).
    norm_ord : int
        Norm of the score: 1 (default, the paper's best) or 2.
    scoring : str
        'inverted' (default): the paper's inverted-file scoring.
        'dense': compare against every row of the database visit matrix.
    """

    def __init__(
            self,
            vocab_tree: VocabTree,
            descr_extractor: cv2.Feature2D,
            dissimilarity: Callable[[np.ndarray, np.ndarray], float],
            norm_ord: int = 1,
            scoring: str = 'inverted'
    ):
        if scoring not in ('inverted', 'dense'):
            raise ValueError("scoring must be 'inverted' or 'dense', got " + repr(scoring))
        if scoring == 'inverted' and vocab_tree.inverted_index is None:
            raise ValueError('vocab_tree has no inverted index; use scoring="dense"')
        self._vocab_tree = vocab_tree
        self._descr_extractor = descr_extractor
        self._dissimilarity = dissimilarity
        self._norm_ord = norm_ord
        self._scoring = scoring

    def rank(self, query_file: str) -> List[Tuple[float, str]]:
        """(score, database filename) pairs, best (lowest score) first."""
        query_descriptors = image_descriptors_from_file(query_file, descr_extractor=self._descr_extractor)
        filenames = self._vocab_tree.database_filenames

        if self._scoring == 'inverted':
            index = self._vocab_tree.inverted_index
            assert index is not None
            return [(score, filenames[idx]) for score, idx in index.score(query_descriptors, self._norm_ord)]

        query_vector = visit_tree(
            self._vocab_tree.root,
            descriptors=query_descriptors,
            dissimilarity=self._dissimilarity,
            with_weight=True,
            tf_mode=self._vocab_tree.tf_mode)
        scores = [(score_calculation(query_vector, db_item_vector, self._norm_ord), filenames[idx])
                  for idx, db_item_vector in enumerate(self._vocab_tree.visit_matrix)]
        return sorted(scores)

    def execute(self, query_file: str) -> Dict[float, str]:
        """score -> filename. Kept for compatibility: images with equal scores collapse; prefer rank()."""
        return {score: filename for score, filename in self.rank(query_file)}
