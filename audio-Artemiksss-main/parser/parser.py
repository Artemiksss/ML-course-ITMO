from bs4 import BeautifulSoup, ResultSet
import requests
import os
import csv
from constants import *
import typing as tp


def load_html(file_path: str) -> tp.Any:
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


def create_output_dir() -> None:
    os.makedirs(OUTPUT_DIR_MUSIC, exist_ok=True)


def initialize_csv(csv_file_path: str) -> None:
    with open(csv_file_path, mode="w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["Song ID", "Genre"])


def download_song(preview_url: str, output_file: str) -> None:
    response = requests.get(preview_url)
    if response.status_code == 200:
        with open(output_file, "wb") as file:
            file.write(response.content)
        print(f"{output_file} saved.")
    else:
        print(f"Error downloading {preview_url}: {response.status_code}")


def classify_genre(genre: str) -> str:
    genre_mapping = {
        'punk': 'punk',
        'metal': 'metal',
        'rap': 'rap',
        'electro': 'electro',
        'hip hop': 'electro',
        'k-pop': 'k-pop',
        'rock': 'rock',
        'pop': 'pop',
        'classic': 'classic',
        'jazz': 'jazz'
    }
    for key in genre_mapping:
        if key in genre:
            return genre_mapping[key]
    return genre


def append_to_csv(csv_file_path: str, item_id: str, genre: str) -> None:
    with open(csv_file_path, mode="a", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([item_id, genre])


def process_audio_items(audio_items: ResultSet, output_dir: str, csv_file_path: str) -> None:
    for item in audio_items:
        preview_url = item["preview_url"]
        item_id = item["id"]
        genre = item.text.strip().rstrip('»')
        output_file = os.path.join(output_dir, f"{item_id}.mp3")

        if int(item_id[4:]) % 3 == 0:
            print(f"Downloading {preview_url}")
            download_song(preview_url, output_file)
            classified_genre = classify_genre(genre)
            append_to_csv(csv_file_path, item_id, classified_genre)


def main() -> None:
    html_file_path = "music.html"
    csv_file_path = os.path.join(OUTPUT_DIR_ANNOTATIONS, "annotations.csv")

    html_content = load_html(html_file_path)
    soup = BeautifulSoup(html_content, "html.parser")

    create_output_dir()
    initialize_csv(csv_file_path)

    audio_items = soup.find_all("div", {"preview_url": True})
    print(f"Found {len(audio_items)} items.")

    process_audio_items(audio_items, OUTPUT_DIR_MUSIC, csv_file_path)
    print(f"Annotations saved to {csv_file_path}")


if __name__ == "__main__":
    main()
