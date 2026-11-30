"""A9.2 route 2: the seeded random draw of VIBE datasets (PREREGISTRATION.md A9).

Runs once, after A9 is frozen and before any dataset file is touched. numpy.random.default_rng(20261209) chooses
without replacement from each stratum's names, sorted: 2 in-distribution, then 1 out-of-distribution. If both
landmark datasets are drawn, the second is redrawn (the generator continues). Output: JSON on stdout.
"""
import json

import numpy as np

SEED = 20261209
IN_DIST = sorted([
    "arxiv-nomic-768-normalized", "ccnews-nomic-768-normalized", "celeba-resnet-2048-cosine",
    "codesearchnet-jina-768-cosine", "gooaq-distilroberta-768-normalized", "imagenet-clip-512-normalized",
    "inaturalist-resnet-2048-cosine", "landmark-dino-768-cosine", "landmark-nomic-768-normalized",
    "simplewiki-openai-3072-normalized", "yahoo-minilm-384-normalized",
])
OOD = sorted(["laion-clip-512-normalized", "coco-nomic-768-normalized"])
LANDMARK = {"landmark-dino-768-cosine", "landmark-nomic-768-normalized"}


def draw():
    rng = np.random.default_rng(SEED)
    chosen, log = [], []
    while len(chosen) < 2:
        pool = [d for d in IN_DIST if d not in chosen]
        pick = pool[int(rng.integers(len(pool)))]
        if pick in LANDMARK and LANDMARK & set(chosen):
            log.append(f"redrawn: {pick} (landmark pair rule)")
            continue
        chosen.append(pick)
    ood = OOD[int(rng.integers(len(OOD)))]
    return {"seed": SEED, "in_distribution_pool": IN_DIST, "ood_pool": OOD,
            "in_distribution": chosen, "out_of_distribution": [ood], "log": log}


if __name__ == "__main__":
    print(json.dumps(draw(), indent=1))
