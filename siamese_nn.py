"""Build, train, evaluate and save the Siamese neural network."""
import json
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, optimizers
from utils import (INPUT_SHAPE, DATASET_DIR, MODEL_PATH, WEIGHTS_PATH, THRESH_PATH,
                   get_data, create_pairs, create_shared_network,
                   euclidean_distance, contrastive_loss, accuracy)

def build_siamese(input_shape=INPUT_SHAPE):
    shared = create_shared_network(input_shape)
    in_a = layers.Input(shape=input_shape, name="input_1")
    in_b = layers.Input(shape=input_shape, name="input_2")
    dist = layers.Lambda(euclidean_distance, output_shape=(1,), name="distance")([shared(in_a), shared(in_b)])
    return models.Model([in_a, in_b], dist, name="siamese_network"), shared

def best_threshold(distances, labels):
    candidates = np.linspace(float(distances.min()), float(distances.max()), 300)
    accuracies = [np.mean((distances < t) == (labels == 1)) for t in candidates]
    best = int(np.argmax(accuracies))
    return float(candidates[best]), float(accuracies[best])

def plot_history(history):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="validation")
    ax[0].set_title("Contrastive loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="validation")
    ax[1].set_title("Pair accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.show()

def train(epochs=10, batch_size=128, pairs_per_image=5):
    x_tr, y_tr, x_te, y_te, _ = get_data(DATASET_DIR)
    if len(x_te) == 0:
        raise ValueError("Identity-based test split is empty; check the dataset folders.")
    tr_pairs, tr_lab = create_pairs(x_tr, y_tr, pairs_per_image, seed=0)
    te_pairs, te_lab = create_pairs(x_te, y_te, pairs_per_image, seed=1)
    model, shared = build_siamese()
    model.compile(loss=contrastive_loss, optimizer=optimizers.Adam(), metrics=[accuracy])
    model.summary()
    history = model.fit([tr_pairs[:, 0], tr_pairs[:, 1]], tr_lab,
                        batch_size=batch_size, epochs=epochs,
                        validation_data=([te_pairs[:, 0], te_pairs[:, 1]], te_lab))
    model.save(MODEL_PATH)
    shared.save_weights(WEIGHTS_PATH)
    distances = model.predict([te_pairs[:, 0], te_pairs[:, 1]], verbose=0).ravel()
    threshold, val_acc = best_threshold(distances, te_lab)
    with open(THRESH_PATH, "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold, "val_accuracy": val_acc}, f, indent=2)
    print(f"Selected threshold = {threshold:.4f} (validation pair accuracy = {val_acc:.3f})")
    return model, shared, history, (te_pairs, te_lab, distances, threshold)

if __name__ == "__main__":
    train()
