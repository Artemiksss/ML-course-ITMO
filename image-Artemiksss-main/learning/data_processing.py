from datetime import datetime
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
import torch.nn as nn
from torchvision.models import ResNet
from learning import simpleCNN
from learning.graphics import draw_graphics_one, draw_graphics_two, draw_graphics_three, draw_graphics_four
from simpleCNN import SimpleCNN
from torch.utils.data import DataLoader
from torchvision import transforms, models
from constants import *
from cars_dataset import CarsDataset
import typing as tp

learn_result: list[str] = []


def prepare_data() -> tuple[CarsDataset, DataLoader, DataLoader, int]:
    dataset = CarsDataset(
        CSV_FILE_FILTER,
        IMAGE_DIR,
        transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    )

    train_indices, val_indices = train_test_split(
        list(range(len(dataset))),
        test_size=0.2,
        random_state=42,
        stratify=[dataset.samples[i][1] for i in range(len(dataset))]
    )

    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(dataset.classes)
    return dataset, train_loader, val_loader, num_classes


def train_one_epoch(model: simpleCNN,
                    optimizer: Adam,
                    criterion: CrossEntropyLoss,
                    loader: DataLoader,
                    device: tp.Any) -> tuple[float, float]:
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels).item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model: simpleCNN,
             criterion: CrossEntropyLoss,
             loader: DataLoader,
             device: tp.Any) -> tuple[float, float]:
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels).item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train_cnn(num_classes, train_loader, val_loader, device) -> tuple:
    model_cnn = SimpleCNN(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model_cnn.parameters(), lr=LR)

    train_losses_cnn = []
    val_losses_cnn = []
    train_accuracies_cnn = []
    val_accuracies_cnn = []

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model_cnn, optimizer, criterion, train_loader, device)
        val_loss, val_acc = evaluate(model_cnn, criterion, val_loader, device)

        train_losses_cnn.append(train_loss)
        val_losses_cnn.append(val_loss)
        train_accuracies_cnn.append(train_acc)
        val_accuracies_cnn.append(val_acc)

        epoch_result = (f"Epoch {epoch + 1}/{EPOCHS}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        print(epoch_result)
        learn_result.append(epoch_result)

    return model_cnn, train_losses_cnn, val_losses_cnn, train_accuracies_cnn, val_accuracies_cnn


def get_embeddings(model, loader, device) -> tuple[list[np.ndarray | np.ndarray], list]:
    model.eval()
    embeddings = []
    labels_list = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            feats = model.features(images)
            feats = torch.flatten(feats, 1)
            embeddings.append(feats.cpu().numpy())
            labels_list.extend(labels.numpy())
    embeddings = np.concatenate(embeddings, axis=0)
    return embeddings, labels_list


def plot_tsne(embeddings: list[tp.Any], emb_labels: list[tp.Any], num_classes: int) -> None:
    tsne = TSNE(n_components=2, random_state=42)
    emb_2d = tsne.fit_transform(embeddings)

    colors = plt.cm.get_cmap('tab10', num_classes)
    plt.figure(figsize=(8, 8))

    for class_idx in range(num_classes):
        inds = [i for i, l in enumerate(emb_labels) if l == class_idx]
        plt.scatter(emb_2d[inds, 0], emb_2d[inds, 1], color=colors(class_idx))

    plt.xlabel("TSNE Dimension 1")
    plt.ylabel("TSNE Dimension 2")

    plt.savefig(TSNE_PLOT)
    plt.close()


def get_resnet_model(num_classes: int) -> ResNet:
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for param in backbone.parameters():
        param.requires_grad = False
    in_features = backbone.fc.in_features
    backbone.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes)
    )
    return backbone


def train_transfer_learning(num_classes: int,
                            train_loader: DataLoader,
                            val_loader: DataLoader,
                            device: torch.device):
    model_tl = get_resnet_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model_tl.fc.parameters(), lr=LR)

    train_losses_tl = []
    val_losses_tl = []
    train_accuracies_tl = []
    val_accuracies_tl = []

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model_tl, optimizer, criterion, train_loader, device)
        val_loss, val_acc = evaluate(model_tl, criterion, val_loader, device)

        train_losses_tl.append(train_loss)
        val_losses_tl.append(val_loss)
        train_accuracies_tl.append(train_acc)
        val_accuracies_tl.append(val_acc)

        epoch_result = (f"[TL] Epoch {epoch + 1}/{EPOCHS}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        print(epoch_result)
        learn_result.append(epoch_result)

    return train_losses_tl, val_losses_tl, train_accuracies_tl, val_accuracies_tl


def plot_metrics(train_losses_cnn: list[tp.Any],
                 val_losses_cnn: list[tp.Any],
                 train_accuracies_cnn: list[tp.Any],
                 val_accuracies_cnn: list[tp.Any],
                 train_losses_tl: list[tp.Any],
                 val_losses_tl: list[tp.Any],
                 train_accuracies_tl: list[tp.Any],
                 val_accuracies_tl: list[tp.Any]):
    epochs_range = range(1, EPOCHS + 1)
    draw_graphics_one(epochs_range, train_losses_cnn, val_losses_cnn)
    draw_graphics_two(epochs_range, train_accuracies_cnn, val_accuracies_cnn)
    draw_graphics_three(epochs_range, train_losses_tl, val_losses_tl)
    draw_graphics_four(epochs_range, train_accuracies_tl, val_accuracies_tl)


def main():
    dataset, train_loader, val_loader, num_classes = prepare_data()

    model_cnn, train_losses_cnn, val_losses_cnn, train_accuracies_cnn, val_accuracies_cnn = train_cnn(
        num_classes, train_loader, val_loader, DEVICE
    )
    embeddings, emb_labels = get_embeddings(model_cnn, val_loader, DEVICE)
    plot_tsne(embeddings, emb_labels, num_classes)
    train_losses_tl, val_losses_tl, train_accuracies_tl, val_accuracies_tl = train_transfer_learning(
        num_classes, train_loader, val_loader, DEVICE
    )
    plot_metrics(train_losses_cnn, val_losses_cnn, train_accuracies_cnn, val_accuracies_cnn,
                 train_losses_tl, val_losses_tl, train_accuracies_tl, val_accuracies_tl)


def save_result() -> None:
    with open(RESULTS_DIR, 'w', encoding='utf-8') as f:
        for line in learn_result:
            f.write(line + '\n')


if __name__ == "__main__":
    start_time = datetime.now()
    main()
    save_result()
    end_time = datetime.now()
    print(f"Start: {start_time}, End: {end_time}, Full: {end_time - start_time}")
