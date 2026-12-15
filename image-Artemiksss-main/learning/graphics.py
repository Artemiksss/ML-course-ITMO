from matplotlib import pyplot as plt
import typing as tp


def draw_graphics_one(epochs_range: range, train_losses_cnn: list[tp.Any], val_losses_cnn: list[tp.Any]):
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, train_losses_cnn, label='Train Loss CNN', marker='o')
    plt.plot(epochs_range, val_losses_cnn, label='Val Loss CNN', marker='o')
    plt.title('CNN: Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.savefig('cnn_loss_plot.png')
    plt.close()


def draw_graphics_two(epochs_range: range, train_accuracies_cnn: list[tp.Any], val_accuracies_cnn: list[tp.Any]):
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, train_accuracies_cnn, label='Train Accuracy CNN', marker='o')
    plt.plot(epochs_range, val_accuracies_cnn, label='Val Accuracy CNN', marker='o')
    plt.title('CNN: Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend()
    plt.savefig('cnn_accuracy_plot.png')
    plt.close()


def draw_graphics_three(epochs_range: range, train_losses_tl: list[tp.Any], val_losses_tl: list[tp.Any]):
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, train_losses_tl, label='Train Loss TL', marker='o')
    plt.plot(epochs_range, val_losses_tl, label='Val Loss TL', marker='o')
    plt.title('Transfer Learning: Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.savefig('tl_loss_plot.png')
    plt.close()


def draw_graphics_four(epochs_range: range, train_accuracies_tl: list[tp.Any], val_accuracies_tl: list[tp.Any]):
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, train_accuracies_tl, label='Train Accuracy TL', marker='o')
    plt.plot(epochs_range, val_accuracies_tl, label='Val Accuracy TL', marker='o')
    plt.title('Transfer Learning: Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend()
    plt.savefig('tl_accuracy_plot.png')
    plt.close()
