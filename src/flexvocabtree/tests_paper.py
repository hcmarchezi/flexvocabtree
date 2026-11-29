"""
Retrieval check following Nister & Stewenius, "Scalable Recognition with a Vocabulary
Tree" (CVPR 2006):

* features: MSER regions, affine-normalised, oriented, described with 128-d SIFT
* vocabulary: hierarchical k-means, Euclidean distance, arithmetic-mean centroids
* weights: w_i = ln(N / N_i) (entropy relative to the root), q_i = n_i w_i, d_i = m_i w_i
* score: ||q/|q| - d/|d||| with the L1 norm, computed through leaf inverted files
  (inner-node files virtual)
* paper's best setting (A): L1, no stop list, leaf level only (L_e = 1); --levels selects L_e

Other descriptors, for comparison:
* --detector sift: SIFT keypoints + descriptors (no MSER)
* --detector orb:  this project's design choice: ORB, Hamming distance, bit-wise
  majority centroids
* --detector surf: only if OpenCV was built with the nonfree modules (SURF is patented)

Run from the project root:
    PYTHONPATH=src python src/flexvocabtree/tests_paper.py [--detector mser|sift|orb|surf]
        [-k 10] [-L 3] [--levels 1] [--seed 0]
"""
import argparse
import os
import re
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np
from columnar import columnar

from flexvocabtree.extractors import MserSift
from flexvocabtree.image import image_descriptors_from_file, read_images, image_descriptors_map
from flexvocabtree.inverted_index import InvertedIndex
from flexvocabtree.pipeline import Pipeline
from flexvocabtree.vocabulary_tree import (
    VocabTree, train_voctree, euclidean_dissimilarity, mean_average, orb_dissimilarity, orb_average
)


def make_extractor(name: str, max_features: int) -> Any:
    if name == 'mser':
        return MserSift(max_features)
    if name == 'sift':
        return cv2.SIFT_create(max_features)
    if name == 'orb':
        return cv2.ORB_create(max_features)
    if name == 'surf':
        try:
            return cv2.xfeatures2d.SURF_create(400)
        except (AttributeError, cv2.error) as error:
            raise SystemExit('SURF is not available in this OpenCV build (patented / nonfree): '
                             + str(error).splitlines()[-1][:120])
    raise SystemExit('unknown detector ' + name)


def category(filename: str) -> str:
    """'./imgdb/fruit3-3.jpg' -> 'fruit', './query/shoes.png' -> 'shoe'"""
    match = re.match(r'[a-z]+', os.path.basename(filename).lower())
    return match.group(0).rstrip('s') if match else ''


def brute_force_ranking(query_file: str, filenames: List[str], extractor: Any) -> List[str]:
    """Reference: number of descriptor matches passing Lowe's ratio test (more = better)."""
    query = image_descriptors_from_file(query_file, descr_extractor=extractor)
    db_map = image_descriptors_map(read_images(filenames), descr_extractor=extractor)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING if query.dtype == np.uint8 else cv2.NORM_L2)
    good = {}
    for idx, descriptors in db_map.items():
        count = 0
        if len(descriptors) >= 2 and len(query) >= 2:
            for pair in matcher.knnMatch(query, descriptors, k=2):
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                    count += 1
        good[filenames[idx]] = count
    return sorted(good, key=lambda f: -good[f])


def evaluate(name: str, pipeline: Pipeline, query_files: List[str], filenames: List[str],
             extractor: Any, show_table: bool) -> Tuple[int, float]:
    top1_hits = 0
    precisions: List[float] = []
    for query_file in query_files:
        ranking = [filename for _, filename in pipeline.rank(query_file)]
        relevant = [f for f in filenames if category(f) == category(query_file)]
        hits = sum(category(f) == category(query_file) for f in ranking[:len(relevant)])
        precisions.append(hits / max(len(relevant), 1))
        top1_hits += int(category(ranking[0]) == category(query_file))

        if show_table:
            truth = brute_force_ranking(query_file, filenames, extractor)
            rows = [[query_file if i == 0 else '', os.path.basename(ranking[i]),
                     'yes' if category(ranking[i]) == category(query_file) else '',
                     os.path.basename(truth[i])] for i in range(min(5, len(ranking)))]
            print(columnar(rows, headers=['Query', 'VocabTree top-5', 'Same class', 'BruteForce top-5'],
                           no_borders=True))

    mean_precision = float(np.mean(precisions))
    print(f'{name}: top-1 correct {top1_hits}/{len(query_files)}, precision@|class| {mean_precision:.2f}')
    return top1_hits, mean_precision


def with_index(tree: VocabTree, filenames: List[str], extractor: Any,
               dissimilarity: Callable[[np.ndarray, np.ndarray], float],
               scoring_levels: Optional[int]) -> VocabTree:
    """Same tree, inverted files rebuilt with a different L_e."""
    index = InvertedIndex(tree.root, dissimilarity, scoring_levels=scoring_levels)
    for idx, descriptors in image_descriptors_map(read_images(filenames), descr_extractor=extractor).items():
        index.add_image(idx, descriptors)
    return VocabTree(tree.root, tree.visit_matrix, filenames, tf_mode=tree.tf_mode, inverted_index=index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--detector', default='mser', choices=['mser', 'sift', 'orb', 'surf'])
    parser.add_argument('-k', type=int, default=10, help='branch factor (paper: 10)')
    parser.add_argument('-L', type=int, default=3, help='levels (paper: 6, too deep for 14 images)')
    parser.add_argument('--levels', type=int, default=None,
                        help='L_e, levels scored counted from the leaves (paper best: 1; default all)')
    parser.add_argument('--features', type=int, default=500)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    filenames = sorted('./imgdb/' + f for f in os.listdir('./imgdb/'))
    query_files = sorted('./query/' + f for f in os.listdir('./query/'))
    extractor = make_extractor(args.detector, args.features)
    if args.detector == 'orb':
        dissimilarity, average = orb_dissimilarity, orb_average
    else:
        dissimilarity, average = euclidean_dissimilarity, mean_average

    tree = train_voctree(filenames, extractor, clusters=args.k, max_level=args.L,
                         dissimilarity=dissimilarity, average=average, scoring_levels=args.levels)

    levels = 'all' if args.levels is None else str(args.levels)
    print()
    print(f'== {args.detector.upper()}, k={args.k}, L={args.L}, L_e={levels}: inverted files, raw TF, L1 ==')
    evaluate('inverted files, L1', Pipeline(tree, extractor, dissimilarity),
             query_files, filenames, extractor, show_table=True)

    print()
    print('== Same tree, variants ==')
    evaluate('dense matrix, L1 (must equal inverted when L_e=all)',
             Pipeline(tree, extractor, dissimilarity, scoring='dense'),
             query_files, filenames, extractor, show_table=False)
    evaluate('inverted files, L2', Pipeline(tree, extractor, dissimilarity, norm_ord=2),
             query_files, filenames, extractor, show_table=False)
    other_levels = 1 if args.levels is None else None
    other = with_index(tree, filenames, extractor, dissimilarity, other_levels)
    evaluate(f'inverted files, L1, L_e={other_levels or "all"}', Pipeline(other, extractor, dissimilarity),
             query_files, filenames, extractor, show_table=False)


if __name__ == '__main__':
    main()
