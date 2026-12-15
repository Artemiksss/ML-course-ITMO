import os
import torch
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import typing as tp

from torchvision.models import ResNet
from torchvision.transforms import Compose

from constants import CSV_FILE, IMAGE_DIR, LABELS_URL


def main() -> None:
    model: ResNet = models.resnet50(pretrained=True)
    labels: list[tp.Any] = pd.read_json(LABELS_URL, typ='series').tolist()
    model.eval()

    transform: Compose = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    results = []
    for img_name in os.listdir(IMAGE_DIR):
        img_path = os.path.join(IMAGE_DIR, img_name)
        if os.path.isfile(img_path):
            class_index = predict_image(img_path, transform, model)
            class_label = labels[class_index] if class_index is not None else "Unknown"
            results.append({"Image": img_name, "Label": class_label})
    save_data(results)


def predict_image(image_path: str, transform: Compose, model: ResNet) -> tp.Any | None:
    try:
        image = Image.open(image_path).convert('RGB')
        image = transform(image).unsqueeze(0)
        with torch.no_grad():
            outputs = model(image)
            _, predicted = outputs.max(1)
        return predicted.item()
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def save_data(results: list[dict[str, str]]) -> None:
    results_df = pd.DataFrame(results)
    results_df.to_csv(CSV_FILE, index=False)

    print(f"Разметка завершена.")


def filter_data() -> None:
    df = pd.read_csv(CSV_FILE)
    counts = df['Label'].value_counts()
    df_filtered = df[df['Label'].map(counts) > 1]
    df_filtered.to_csv("image_labels_filter.csv", index=False)


if '__main__' == __name__:
    # main()
    filter_data()
