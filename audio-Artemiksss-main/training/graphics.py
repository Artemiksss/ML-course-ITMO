from matplotlib import pyplot as plt
from matplotlib.collections import PathCollection
import typing as tp

from numpy import ndarray


def plot_and_save_embeddings(embeddings_tsne: ndarray, embeddings_umap: ndarray, labels: ndarray, label_encoder: tp.Any,
                             unique_labels: ndarray):
    def create_legend(scatter: PathCollection, unique_labels_: tp.Any, label_encoder_: tp.Any, save_path: str):
        handles, _ = scatter.legend_elements()
        legend_labels = [label_encoder_.classes_[i] for i in unique_labels_]
        plt.legend(handles, legend_labels, title="Genres", bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.figure(figsize=(10, 8))
    scatter_tsne = plt.scatter(embeddings_tsne[:, 0], embeddings_tsne[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.title('t-SNE Embeddings')
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    create_legend(scatter_tsne, unique_labels, label_encoder, 'tsne_legend.png')
    plt.tight_layout()
    plt.savefig('results/tsne_embeddings.png')
    plt.show()


def plot_and_save_metrics(train_losses: list[float], train_accuracies: list[float], num_epochs: int):
    epochs = range(1, num_epochs + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train_losses, label='Train Loss', marker='o')
    plt.title('Train Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/train_loss.png')
    plt.show()

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train_accuracies, label='Train Accuracy', marker='o', color='green')
    plt.title('Train Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/train_accuracy.png')
    plt.show()
