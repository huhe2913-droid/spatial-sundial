import numpy as np
from haversine import haversine
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist

class Kriging:

    def __init__(self, nugget=0.0, sill=1.0, range_=100.0):
        self.nugget = nugget
        self.sill = sill
        self.range_ = range_
        self.coords = None
        self.values = None
        self.fitted = False

    def _exponential_variogram(self, h, nugget, sill, range_):
        return nugget + sill * (1 - np.exp(-h / range_))

    def fit(self, data_matrix, coords, max_pairs=5000):
        self.coords = coords
        self.values = data_matrix
        N = data_matrix.shape[1]
        T = data_matrix.shape[0]
        np.random.seed(42)
        distances, semivariances = ([], [])
        time_indices = np.random.choice(T, size=min(T, 100), replace=False)
        for t in time_indices:
            values_t = data_matrix[t, :]
            pairs = np.random.choice(N, size=(min(200, N), 2), replace=True)
            for i, j in pairs:
                if i == j:
                    continue
                dist = haversine(coords[i], coords[j], unit='km')
                if dist == 0:
                    continue
                half_var = 0.5 * (values_t[i] - values_t[j]) ** 2
                distances.append(dist)
                semivariances.append(half_var)
                if len(distances) >= max_pairs:
                    break
            if len(distances) >= max_pairs:
                break
        distances = np.array(distances)
        semivariances = np.array(semivariances)
        bins = np.linspace(0, distances.max(), 30)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_means = []
        for i in range(len(bins) - 1):
            mask = (distances >= bins[i]) & (distances < bins[i + 1])
            if np.sum(mask) > 5:
                bin_means.append(np.mean(semivariances[mask]))
            else:
                bin_means.append(np.nan)
        bin_centers = np.array(bin_centers)[~np.isnan(bin_means)]
        bin_means = np.array(bin_means)[~np.isnan(bin_means)]
        if len(bin_centers) < 3:
            self.sill = np.var(data_matrix)
            self.range_ = 100.0
            self.nugget = 0.0
            self.fitted = True
            return
        try:
            popt, _ = curve_fit(self._exponential_variogram, bin_centers, bin_means, p0=[0.0, np.var(data_matrix), 50.0], bounds=([0, 0, 1], [np.inf, np.inf, 1000]))
            self.nugget, self.sill, self.range_ = popt
        except:
            self.sill = np.var(data_matrix)
            self.range_ = 100.0
            self.nugget = 0.0
        self.fitted = True

    def predict(self, target_idx, known_indices, known_values):
        if not self.fitted:
            raise ValueError('模型尚未拟合！')
        if len(known_indices) == 0:
            return np.mean(self.values)
        coords_target = self.coords[target_idx]
        coords_known = self.coords[known_indices]
        dists = cdist([coords_target], coords_known)[0]
        k = min(10, len(known_indices))
        selected = np.argsort(dists)[:k]
        known_indices = [known_indices[i] for i in selected]
        known_values = known_values[selected]
        n = len(known_indices)
        if dists[selected[-1]] > 300:
            return np.mean(self.values)
        C = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    C[i, j] = self.sill + self.nugget + 1e-4 * self.sill
                else:
                    dist = haversine(self.coords[known_indices[i]], self.coords[known_indices[j]], unit='km')
                    C[i, j] = self.sill * np.exp(-dist / self.range_)
        D = np.zeros(n)
        for i in range(n):
            dist = haversine(coords_target, self.coords[known_indices[i]], unit='km')
            D[i] = self.sill * np.exp(-dist / self.range_)
        C_aug = np.ones((n + 1, n + 1))
        C_aug[:n, :n] = C
        C_aug[n, :n] = 1.0
        C_aug[:n, n] = 1.0
        C_aug[n, n] = 0.0
        D_aug = np.append(D, 1.0)
        try:
            weights = np.linalg.solve(C_aug, D_aug)[:n]
        except np.linalg.LinAlgError:
            weights = np.ones(n) / n
        pred = np.dot(weights, known_values)
        pred = np.clip(pred, -5, 5)
        return pred
