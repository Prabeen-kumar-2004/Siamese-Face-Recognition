"""Train and evaluate the project model using the AT&T face dataset."""
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix
import utils
import siamese_nn

x_tr, y_tr, x_te, y_te, people = utils.get_data()
print("Train:", x_tr.shape, "Test:", x_te.shape,
      "train identities:", len(np.unique(y_tr)), "test identities:", len(np.unique(y_te)))
utils.show_samples(x_tr, y_tr, 10)
tr_pairs, tr_lab, tr_ids = utils.create_pairs(x_tr, y_tr, pairs_per_image=5, seed=0, return_ids=True)
te_pairs, te_lab = utils.create_pairs(x_te, y_te, pairs_per_image=5, seed=1)
print("Train pairs:", tr_pairs.shape, "positives:", int(tr_lab.sum()), "negatives:", int((1-tr_lab).sum()))
utils.show_pairs(tr_pairs, tr_lab, n=5)
model, shared, history, (_, te_lab, te_dist, threshold) = siamese_nn.train(epochs=10, batch_size=128)
siamese_nn.plot_history(history)
print("ROC-AUC:", round(roc_auc_score(te_lab, -te_dist), 4))
print("Confusion matrix:\n", confusion_matrix(te_lab, (te_dist < threshold).astype(int)))
print("Threshold:", threshold)
