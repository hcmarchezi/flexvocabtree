import numpy as np
import pytest

from flexvocabtree.cluster import _average_centroids_move
from flexvocabtree.node import Node
from flexvocabtree.vocabulary_tree import (
    assembly_tree, visit_tree, score_calculation, euclidean_dissimilarity, mean_average
)
from flexvocabtree.weights import update_weights


@pytest.fixture(autouse=True)
def reset_node_state():
    # Node keeps class-level state (node list, descriptor dtype); don't leak float32 into other tests
    yield
    Node.init()


def _float_descriptors() -> np.ndarray:
    rng = np.random.default_rng(0)
    centers = rng.uniform(0, 100, size=(3, 128)).astype(np.float32)
    return np.vstack([c + rng.normal(0, 1, size=(20, 128)).astype(np.float32) for c in centers])


def test_float_descriptor_tree_keeps_dtype_and_separates_clusters():
    np.random.seed(1)
    Node.init()
    Node.set_total_images(3)
    data = _float_descriptors()
    root = Node(root=True)
    root.children = assembly_tree(data, k=3, dissimilarity=euclidean_dissimilarity,
                                  average=mean_average, level=2)
    for img in range(3):
        update_weights(root, img, data[img * 20:(img + 1) * 20], euclidean_dissimilarity)

    vectors = [visit_tree(root, data[i * 20:(i + 1) * 20], euclidean_dissimilarity,
                          with_weight=True, tf_mode='raw') for i in range(3)]
    query = visit_tree(root, data[:5], euclidean_dissimilarity, with_weight=True, tf_mode='raw')

    scores = [score_calculation(query, v, norm_ord=1) for v in vectors]
    assert int(np.argmin(scores)) == 0


def test_raw_tf_counts_visits():
    np.random.seed(1)
    Node.init()
    Node.set_total_images(1)
    data = _float_descriptors()
    root = Node(root=True)
    root.children = assembly_tree(data, k=3, dissimilarity=euclidean_dissimilarity,
                                  average=mean_average, level=1)
    vector = visit_tree(root, data, euclidean_dissimilarity, with_weight=False, tf_mode='raw')
    assert vector.sum() == len(data)


def test_l1_score_identical_vectors_is_zero():
    v = np.array([1.0, 2.0, 0.0, 3.0])
    assert score_calculation(v, v * 5, norm_ord=1) == 0.0


def test_centroid_move_does_not_wrap_for_uint8():
    a = np.array([[1]], dtype=np.uint8)
    b = np.array([[3]], dtype=np.uint8)
    assert _average_centroids_move(a, b) == 2.0
