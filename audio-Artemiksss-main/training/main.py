import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
import umap
from torch.utils.tensorboard import SummaryWriter
from typing import Tuple, List, Any

from audio_dataset import AudioDataset
from LSTM_model import LSTMModel
from graphics import plot_and_save_embeddings, plot_and_save_metrics
from constants import *


def load_dataset(
        annotations_file: str,
        audio_dir: str,
        fixed_duration: float,
        test_size: float = 0.2,
        train_size: float = 0.8,
        random_state: int = 42,
        batch_size: int = 32
) -> Tuple[DataLoader, DataLoader, int, Any]:
    full_dataset = AudioDataset(
        annotations_file=annotations_file,
        audio_dir=audio_dir,
        fixed_duration=fixed_duration
    )

    train_indices, test_indices = train_test_split(
        range(len(full_dataset)),
        test_size=test_size,
        random_state=random_state,
        stratify=full_dataset.annotations['Genre']
    )

    train_subset = Subset(full_dataset, train_indices)
    test_subset = Subset(full_dataset, test_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )

    num_classes = len(full_dataset.le.classes_)

    return train_loader, test_loader, num_classes, full_dataset.le


def initialize_model(num_classes: int, device: torch.device) -> Tuple[LSTMModel, nn.CrossEntropyLoss, torch.optim.Adam]:
    model = LSTMModel(num_classes=num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    return model, criterion, optimizer


def setup_tensorboard(log_dir: str = 'runs/audio_classification') -> SummaryWriter:
    writer = SummaryWriter(log_dir)
    return writer


def train_one_epoch(
        model: nn.Module,
        data_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for mel_specs, labels in data_loader:
        mel_specs = mel_specs.to(device)
        labels = labels.to(device)

        outputs, _ = model(mel_specs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
        optimizer.step()

        running_loss += loss.item() * mel_specs.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / len(data_loader.dataset)
    accuracy = correct / total

    return avg_loss, accuracy


def validate(
        model: nn.Module,
        data_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device
) -> Tuple[float, float]:
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for mel_specs, labels in data_loader:
            mel_specs = mel_specs.to(device)
            labels = labels.to(device)

            outputs, _ = model(mel_specs)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * mel_specs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    avg_val_loss = val_loss / len(data_loader.dataset)
    val_accuracy = val_correct / val_total

    return avg_val_loss, val_accuracy


def train_and_validate(
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        writer: SummaryWriter,
        num_epochs: int = 5
) -> Tuple[List[float], List[float], List[float], List[float]]:
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    best_accuracy = 0.0

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, test_loader, criterion, device)

        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        print(
            f'Epoch [{epoch + 1}/{num_epochs}], '
            f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, '
            f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}'
        )

        writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch + 1)
        writer.add_scalars('Accuracy', {'train': train_acc, 'val': val_acc}, epoch + 1)

    return train_losses, val_losses, train_accuracies, val_accuracies


def extract_embeddings(
        model: nn.Module,
        data_loader: DataLoader,
        device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    embeddings: List[np.ndarray] = []
    labels_list: List[int] = []

    with torch.no_grad():
        for mel_specs, labels in data_loader:
            mel_specs = mel_specs.to(device)
            outputs, emb = model(mel_specs)
            embeddings.append(emb.cpu().numpy())
            labels_list.extend(labels.numpy())

    embeddings_np = np.vstack(embeddings)
    labels_np = np.array(labels_list)

    return embeddings_np, labels_np


def reduce_dimensions_tsne(embeddings: np.ndarray, random_state: int = 42) -> np.ndarray:
    tsne = TSNE(n_components=2, random_state=random_state)
    embeddings_tsne = tsne.fit_transform(embeddings)
    return embeddings_tsne


def reduce_dimensions_umap(embeddings: np.ndarray, random_state: int = 42) -> np.ndarray:
    reducer = umap.UMAP(n_components=2, random_state=random_state)
    embeddings_umap = reducer.fit_transform(embeddings)
    return embeddings_umap


def visualize_embeddings(
        embeddings_tsne: np.ndarray,
        embeddings_umap: np.ndarray,
        labels: np.ndarray,
        label_encoder: Any,
        unique_labels: np.ndarray
) -> None:
    plot_and_save_embeddings(
        embeddings_tsne,
        embeddings_umap,
        labels,
        label_encoder,
        unique_labels
    )


def main() -> None:


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используемое устройство: {device}")

    train_loader, test_loader, num_classes, label_encoder = load_dataset(
        annotations_file=ANNOTATION_PATH,
        audio_dir=AUDIO_DIR,
        fixed_duration=FIXED_DURATION,
        test_size=TEST_SIZE,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE,
        batch_size=BATCH_SIZE
    )

    for mel_specs, labels in train_loader:
        print(f"Размер спектрограмм в батче: {mel_specs.shape}")
        break

    model, criterion, optimizer = initialize_model(num_classes, device)

    writer = setup_tensorboard('runs/audio_classification')

    train_losses, val_losses, train_accuracies, val_accuracies = train_and_validate(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        writer=writer,
        num_epochs=NUM_EPOCHS
    )

    writer.close()

    plot_and_save_metrics(
        train_losses,
        train_accuracies,
        NUM_EPOCHS
    )

    model.to(device)
    model.eval()

    test_loader_full = DataLoader(test_loader.dataset, batch_size=64, shuffle=False)
    embeddings, labels = extract_embeddings(model, test_loader_full, device)

    embeddings_tsne = reduce_dimensions_tsne(embeddings)
    embeddings_umap = reduce_dimensions_umap(embeddings)
    unique_labels = np.unique(labels)

    visualize_embeddings(
        embeddings_tsne,
        embeddings_umap,
        labels,
        label_encoder,
        unique_labels
    )


if __name__ == '__main__':
    main()
