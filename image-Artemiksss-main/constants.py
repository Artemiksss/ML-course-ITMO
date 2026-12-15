import torch

COUNT_PAGE = 5

URL_1 = "https://yandex.ru/images/search?from=tabbar&text=машины"
URL_2 = "https://yandex.ru/images/search?from=tabbar&text=машины%20обычные"
URL_3 = "https://yandex.ru/images/search?from=tabbar&text=машины%202014х"
URL_4 = "https://yandex.ru/images/search?from=tabbar&text=машины%202015х"

IMAGE_DIR = "/Users/artemzovnir/PycharmProjects/image-Artemiksss/data/images_cars"

CSV_FILE = "/Users/artemzovnir/PycharmProjects/image-Artemiksss/data/image_labels.csv"

LABELS_URL = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"

CSV_FILE_FILTER = "/Users/artemzovnir/PycharmProjects/image-Artemiksss/data/image_labels_filter.csv"

BATCH_SIZE = 32
LR = 0.001
EPOCHS = 15
EMBEDDING_LAYER_NAME = "features"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_DIR = "./logs"
TSNE_PLOT = "tsne_plot.png"

RESULTS_DIR = "/Users/artemzovnir/PycharmProjects/image-Artemiksss/learning/results/results.txt"
