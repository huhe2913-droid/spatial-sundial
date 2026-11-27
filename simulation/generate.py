import numpy as np

distance_threshold = 35

def generate_ring(num_stations=15, time_steps=2000, seed=42):
    """修正：添加随机种子保证可复现"""
    np.random.seed(seed)
    center = np.array([50, 50])
    radius = 40
    angle_step = 2 * np.pi / num_stations
    coords = []
    for i in range(num_stations):
        angle = i * angle_step
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        coords.append([x, y])
    coords = np.array(coords)
    coords = np.clip(coords, 1, 99)
    dist_matrix = np.sqrt(((coords[:, None] - coords[None, :]) ** 2).sum(axis=-1))
    data = np.zeros((num_stations, time_steps))
    station_bias = np.random.uniform(-5, 5, num_stations)
    data[:, 0] = 15 + station_bias + np.random.normal(0, 1, num_stations)
    for t in range(1, time_steps):
        global_trend = 15 + 10 * np.sin(2 * np.pi * t / 50)
        for i in range(num_stations):
            spatial_weights = np.exp(-dist_matrix[i] / 25)
            spatial_weights[i] = 0
            if spatial_weights.sum() > 0:
                spatial_weights /= spatial_weights.sum()
            else:
                spatial_weights[i] = 1
            spatial_effect = 0.4 * np.sum(data[:, t - 1] * spatial_weights)
            local_fluctuation = np.random.normal(0, 1.2)
            data[i, t] = global_trend + spatial_effect + station_bias[i] + local_fluctuation
            data[i, t] = np.clip(data[i, t], 5, 25)
    station_names = [f'station_{i}' for i in range(num_stations)]
    station_to_idx = {name: i for i, name in enumerate(station_names)}
    adj = np.zeros((num_stations, num_stations))
    for i in range(num_stations):
        for j in range(num_stations):
            if i != j and dist_matrix[i, j] < 35:
                adj[i, j] = 1.0
        adj[i, i] = 1.0
    deg = np.diag(np.sum(adj, axis=1) ** (-0.5))
    deg[np.isinf(deg)] = 0
    adj_norm = deg @ adj @ deg
    print(f'数据范围: {np.min(data):.2f} ~ {np.max(data):.2f}')
    print(f'数据均值: {np.mean(data):.2f}, 标准差: {np.std(data):.2f}')
    print(f'平均站点距离: {np.mean(dist_matrix[dist_matrix > 0]):.2f}')
    print(f'环形分布中心: {center}, 半径: {radius}')
    print(f'站点坐标示例（前3个）:\n{coords[:3]}')
    return ({name: data[i] for i, name in enumerate(station_names)}, station_to_idx, adj_norm, dist_matrix, coords)

def generate_uniform(num_stations=15, time_steps=2000, seed=42):
    """修正：添加随机种子+返回坐标+优化邻接矩阵计算"""
    np.random.seed(seed)
    rows = 3
    cols = 5
    x_step = 90 / (cols - 1)
    y_step = 90 / (rows - 1)
    coords = []
    for row in range(rows):
        y = 10 + row * y_step
        for col in range(cols):
            x = 10 + col * x_step
            coords.append([x, y])
    coords = np.array(coords)
    coords = np.clip(coords, 1, 99)
    dist_matrix = np.sqrt(((coords[:, None] - coords[None, :]) ** 2).sum(axis=-1))
    data = np.zeros((num_stations, time_steps))
    station_bias = np.random.uniform(-5, 5, num_stations)
    data[:, 0] = 15 + station_bias + np.random.normal(0, 1, num_stations)
    for t in range(1, time_steps):
        global_trend = 15 + 10 * np.sin(2 * np.pi * t / 50)
        for i in range(num_stations):
            spatial_weights = np.exp(-dist_matrix[i] / 25)
            spatial_weights[i] = 0
            if spatial_weights.sum() > 0:
                spatial_weights /= spatial_weights.sum()
            else:
                spatial_weights[i] = 1
            spatial_effect = 0.4 * np.sum(data[:, t - 1] * spatial_weights)
            local_fluctuation = np.random.normal(0, 1.2)
            data[i, t] = global_trend + spatial_effect + station_bias[i] + local_fluctuation
            data[i, t] = np.clip(data[i, t], 5, 25)
    station_names = [f'station_{i}' for i in range(num_stations)]
    station_to_idx = {name: i for i, name in enumerate(station_names)}
    adj = np.zeros((num_stations, num_stations))
    for i in range(num_stations):
        for j in range(num_stations):
            if i != j and dist_matrix[i, j] < 35:
                adj[i, j] = 1.0
        adj[i, i] = 1.0
    deg = np.diag(np.sum(adj, axis=1) ** (-0.5))
    deg[np.isinf(deg)] = 0
    adj_norm = deg @ adj @ deg
    print(f'数据范围: {np.min(data):.2f} ~ {np.max(data):.2f}')
    print(f'数据均值: {np.mean(data):.2f}, 标准差: {np.std(data):.2f}')
    print(f'平均站点距离: {np.mean(dist_matrix[dist_matrix > 0]):.2f}')
    print(f'规则网格分布: 3行5列 | X步长: {x_step:.2f} | Y步长: {y_step:.2f}')
    print(f'站点坐标示例（前5个）:\n{coords[:5]}')
    return ({name: data[i] for i, name in enumerate(station_names)}, station_to_idx, adj_norm, dist_matrix, coords)

def generate_irregular(num_stations=15, time_steps=2000, seed=42):
    """生成随机站点分布的时空数据（所有模型共用）"""
    np.random.seed(seed)
    coords = np.random.uniform(0, 100, (num_stations, 2))
    dist_matrix = np.sqrt(((coords[:, None] - coords[None, :]) ** 2).sum(axis=-1))
    data = np.zeros((num_stations, time_steps))
    station_bias = np.random.uniform(-5, 5, num_stations)
    data[:, 0] = 15 + station_bias + np.random.normal(0, 1, num_stations)
    for t in range(1, time_steps):
        global_trend = 15 + 10 * np.sin(2 * np.pi * t / 50)
        for i in range(num_stations):
            spatial_weights = np.exp(-dist_matrix[i] / 25)
            spatial_weights[i] = 0
            if spatial_weights.sum() > 0:
                spatial_weights /= spatial_weights.sum()
            else:
                spatial_weights[i] = 1
            spatial_effect = 0.4 * np.sum(data[:, t - 1] * spatial_weights)
            local_fluctuation = np.random.normal(0, 1.2)
            data[i, t] = global_trend + spatial_effect + station_bias[i] + local_fluctuation
            data[i, t] = np.clip(data[i, t], 5, 25)
    station_names = [f'station_{i}' for i in range(num_stations)]
    station_to_idx = {name: i for i, name in enumerate(station_names)}
    adj = np.zeros((num_stations, num_stations))
    for i in range(num_stations):
        for j in range(num_stations):
            if i != j and dist_matrix[i, j] < distance_threshold:
                adj[i, j] = 1.0
        adj[i, i] = 1.0
    deg = np.diag(np.sum(adj, axis=1) ** (-0.5))
    deg[np.isinf(deg)] = 0
    adj_norm = deg @ adj @ deg
    print(f'=== 随机站点数据统计 ===')
    print(f'站点数量: {num_stations} | 时间步长: {time_steps}')
    print(f'数据范围: {np.min(data):.2f} ~ {np.max(data):.2f}')
    print(f'均值/标准差: {np.mean(data):.2f} / {np.std(data):.2f}')
    print(f'平均站点距离: {np.mean(dist_matrix[dist_matrix > 0]):.2f}')
    return ({name: data[i] for i, name in enumerate(station_names)}, station_to_idx, adj_norm, dist_matrix, coords)
