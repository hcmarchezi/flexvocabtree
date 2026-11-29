import math

import numpy as np
import pytest

from flexvocabtree.inverted_index import InvertedIndex
from flexvocabtree.node import Node
from flexvocabtree.vocabulary_tree import (
    assembly_tree, visit_tree, score_calculation, euclidean_dissimilarity, mean_average
)
from flexvocabtree.weights import update_weights


@pytest.fixture(autouse=True)
def reset_node_state():
    yield
    Node.init()


def _images():
    rng = np.random.default_rng(3)
    centers = rng.uniform(0, 100, size=(4, 16)).astype(np.float32)
    images = []
    for i in range(4):
        # each image mostly from its own center, plus a few from a shared one
        own = centers[i] + rng.normal(0, 2, size=(15, 16))
        shared = centers[(i + 1) % 4] + rng.normal(0, 2, size=(4, 16))
        images.append(np.vstack([own, shared]).astype(np.float32))
    return images


def _build(scoring_levels=None, stop_list_max_images=None):
    np.random.seed(5)
    Node.init()
    images = _images()
    Node.set_total_images(len(images))
    root = Node(root=True)
    root.children = assembly_tree(np.vstack(images), k=3, dissimilarity=euclidean_dissimilarity,
                                  average=mean_average, level=3)
    index = InvertedIndex(root, euclidean_dissimilarity, scoring_levels=scoring_levels,
                          stop_list_max_images=stop_list_max_images)
    for idx, descriptors in enumerate(images):
        update_weights(root, idx, descriptors, euclidean_dissimilarity)
        index.add_image(idx, descriptors)
    return root, index, images


@pytest.mark.parametrize('norm_ord', [1, 2])
def test_inverted_score_equals_dense_score(norm_ord):
    root, index, images = _build()
    query = images[2][:8]
    dense_query = visit_tree(root, query, euclidean_dissimilarity, with_weight=True, tf_mode='raw')
    dense = {i: score_calculation(dense_query,
                                  visit_tree(root, d, euclidean_dissimilarity, with_weight=True, tf_mode='raw'),
                                  norm_ord)
             for i, d in enumerate(images)}

    for score, image_id in index.score(query, norm_ord=norm_ord):
        assert score == pytest.approx(dense[image_id], abs=1e-9)
    assert index.score(query, norm_ord=norm_ord)[0][1] == 2


def test_weights_are_entropy_relative_to_root():
    _, index, _ = _build()
    for node in Node.nodes():
        assert index.document_frequency(node.index) == len(node.images)
        expected = math.log(4 / len(node.images)) if node.images else 0.0
        assert index.weight(node.index) == pytest.approx(expected)


def test_inner_node_file_is_concatenation_of_leaf_files():
    root, index, _ = _build()
    inner = next(child for child in root.children.values() if child.children)

    def leaves(node):
        return [node] if not node.children else [leaf for c in node.children.values() for leaf in leaves(c)]

    expected = {}
    for leaf in leaves(inner):
        for image_id, count in index.inverted_file(leaf.index).items():
            expected[image_id] = expected.get(image_id, 0) + count
    assert index.inverted_file(inner.index) == expected


def test_leaf_level_only_zeroes_inner_nodes():
    _, index, _ = _build(scoring_levels=1)
    for node in Node.nodes():
        if node.children:
            assert index.weight(node.index) == 0.0


def test_stop_list_zeroes_frequent_nodes():
    _, index, _ = _build(stop_list_max_images=2)
    for node in Node.nodes():
        if index.document_frequency(node.index) > 2:
            assert index.weight(node.index) == 0.0


def test_online_insertion_updates_weights():
    _, index, images = _build()
    before = {n.index: index.document_frequency(n.index) for n in Node.nodes()}
    index.add_image(99, images[0])
    after = {n.index: index.document_frequency(n.index) for n in Node.nodes()}
    assert sum(after.values()) > sum(before.values())
    assert index.score(images[0], norm_ord=1)[0][0] == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        index.add_image(99, images[0])
