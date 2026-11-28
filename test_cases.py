"""Basic non-webcam checks for dataset, pairs, embeddings and distance output."""
import numpy as np
import utils
from siamese_nn import build_siamese

x_tr, y_tr, x_te, y_te, people = utils.get_data()
tr_pairs, labels, ids = utils.create_pairs(x_tr, y_tr, pairs_per_image=5, seed=0, return_ids=True)
model, shared = build_siamese()
emb = shared.predict(x_tr[:2], verbose=0)
dist = model.predict([tr_pairs[:10, 0], tr_pairs[:10, 1]], verbose=0)
checks = {
    "400 images loaded": len(x_tr) + len(x_te) == 400,
    "positive pairs same identity": all(a == b for (a, b), label in zip(ids, labels) if label == 1),
    "negative pairs different identity": all(a != b for (a, b), label in zip(ids, labels) if label == 0),
    "128-dimensional embeddings": emb.shape == (2, 128),
    "one distance per pair": dist.shape == (10, 1),
}
for name, passed in checks.items(): print(("PASS" if passed else "FAIL"), name)
if not all(checks.values()): raise SystemExit(1)
