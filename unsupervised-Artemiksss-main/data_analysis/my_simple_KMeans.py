import numpy as np


class SimpleKMeans:
    def __init__(self, n_clusters=3, max_iter=100):
        self.n_clusters: int = n_clusters
        self.max_iter: int = max_iter
        self.labels = None
        self.centroids = None

    def fit(self, X) -> None:
        np.random.seed(42)
        self.centroids = X[np.random.choice(len(X), self.n_clusters, replace=False)]

        for _ in range(self.max_iter):
            self.labels = [self._closest_centroid(x) for x in X]
            new_centroids = np.array([X[np.array(self.labels) == i].mean(axis=0) for i in range(self.n_clusters)])
            if np.all(new_centroids == self.centroids):
                break
            self.centroids = new_centroids

    def _closest_centroid(self, x) -> np.array:
        return np.argmin(np.linalg.norm(x - self.centroids, axis=1))

    def predict(self, X) -> np.array:
        return [self._closest_centroid(x) for x in X]
