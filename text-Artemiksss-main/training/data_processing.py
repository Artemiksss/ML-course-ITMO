import pandas as pd
import torch
import typing as tp
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np

from text_classifier import TextClassifier
from text_dataset import TextDataset
from constants import FILE

train_losses = []
test_metrics = {
    "accuracy": [],
    "precision": [],
    "recall": [],
    "f1_score": []
}


def data_processing() -> (tp.Any, tp.Any):
    data = pd.read_csv(FILE)
    data["text"] = (
            data["Advantages"] + " " + data["Disadvantages"] + " " + data["Comment"]
    )
    vectorizer = CountVectorizer(max_features=5000)
    X = vectorizer.fit_transform(data["text"].fillna("")).toarray()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(data["Rating"])
    return X, y, vectorizer, label_encoder


def main() -> None:
    X, y, vectorizer, label_encoder = data_processing()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    train_dataset = TextDataset(X_train, y_train)
    test_dataset = TextDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)

    input_dim = len(vectorizer.get_feature_names_out())
    hidden_dim = 256
    output_dim = len(label_encoder.classes_)

    model = TextClassifier(input_dim, hidden_dim, output_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    learn(model, train_loader, test_loader, optimizer, criterion)

    plot_train_losses()
    plot_test_metrics()
    visualize_embeddings(model, test_loader)


def learn(model: TextClassifier,
          train_loader: DataLoader,
          test_loader: DataLoader,
          optimizer: Adam,
          criterion: CrossEntropyLoss):
    for epoch in range(20):
        model.train()
        epoch_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch.long())
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Эпоха {epoch + 1}, потери: {avg_loss:.4f}")

        evaluate_test_metrics(model, test_loader)
    quality_assessment(model, train_loader, test_loader)


def evaluate_test_metrics(model, test_loader: DataLoader):
    test_true, test_pred = evaluate_model(model, test_loader)
    test_metrics["accuracy"].append(accuracy_score(test_true, test_pred))
    test_metrics["precision"].append(precision_score(test_true, test_pred, average='weighted', zero_division=0))
    test_metrics["recall"].append(recall_score(test_true, test_pred, average='weighted', zero_division=0))
    test_metrics["f1_score"].append(f1_score(test_true, test_pred, average='weighted', zero_division=0))


def evaluate_model(model: TextClassifier, data_loader: DataLoader) -> (list, list):
    model.eval()
    true_labels = []
    predicted_labels = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            predictions = model(X_batch)
            _, predicted = torch.max(predictions, 1)
            true_labels.extend(y_batch.numpy())
            predicted_labels.extend(predicted.numpy())

    return true_labels, predicted_labels


def plot_train_losses() -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss by Epoch")
    plt.legend()
    plt.savefig('epochs_loss.png')
    plt.show()


def plot_test_metrics() -> None:
    plt.figure(figsize=(12, 8))
    for metric, values in test_metrics.items():
        if values:
            plt.plot(values, label=metric.capitalize())

    plt.xlabel("Epochs")
    plt.ylabel("Score")
    plt.title("Test Metrics by Epoch")
    plt.legend()
    plt.savefig('epochs_score.png')
    plt.show()


def visualize_embeddings(model: TextClassifier, data_loader: DataLoader) -> None:
    embeddings = []
    labels = []

    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            hidden_repr = model.hidden_representation(X_batch).numpy()
            embeddings.extend(hidden_repr)
            labels.extend(y_batch.numpy())

    embeddings = np.array(embeddings)
    labels = np.array(labels)

    pca = PCA(n_components=2)
    reduced_embeddings = pca.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        reduced_embeddings[:, 0], reduced_embeddings[:, 1], c=labels, cmap="jet", alpha=0.7
    )
    plt.colorbar(scatter, label="Classes")
    plt.title("2D Visualization of Text Embeddings")

    plt.savefig('text_embeddings.png')
    plt.show()


def quality_assessment(model: TextClassifier, train_loader: DataLoader, test_loader: DataLoader) -> None:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            predictions = model(X_batch)
            _, predicted = torch.max(predictions, 1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

    print(f"Точность на тестовом наборе: {correct / total:.2f}")
    evaluation_on_the_train_set(model, train_loader)
    evaluation_on_the_test_set(model, test_loader)


def evaluation_on_the_train_set(model: TextClassifier, train_loader: DataLoader) -> None:
    train_true, train_pred = evaluate_model(model, train_loader)
    print(f"Train Accuracy: {accuracy_score(train_true, train_pred):.4f}")
    print(f"Train Precision: {precision_score(train_true, train_pred, average='weighted', zero_division=0):.4f}")
    print(f"Train Recall: {recall_score(train_true, train_pred, average='weighted', zero_division=0):.4f}")
    print(f"Train F1 Score: {f1_score(train_true, train_pred, average='weighted'):.4f}")


def evaluation_on_the_test_set(model: TextClassifier, test_loader: DataLoader) -> None:
    test_true, test_pred = evaluate_model(model, test_loader)
    print(f"Test Accuracy: {accuracy_score(test_true, test_pred):.4f}")
    print(f"Test Precision: {precision_score(test_true, test_pred, average='weighted', zero_division=0):.4f}")
    print(f"Test Recall: {recall_score(test_true, test_pred, average='weighted', zero_division=0):.4f}")
    print(f"Test F1 Score: {f1_score(test_true, test_pred, average='weighted'):.4f}")


if __name__ == "__main__":
    main()
