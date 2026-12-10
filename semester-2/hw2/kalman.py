import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class KalmanFilter:
    def __init__(self,
                 A: np.ndarray,
                 H: np.ndarray,
                 Q: np.ndarray,
                 R: np.ndarray,
                 x0: np.ndarray,
                 P0: np.ndarray) -> None:
        """
        Initializes the Kalman Filter.

        Parameters:
        A (ndarray): State transition matrix
        H (ndarray): Observation matrix
        Q (ndarray): Process noise covariance
        R (ndarray): Measurement noise covariance
        x0 (ndarray): Initial state estimate
        P0 (ndarray): Initial state covariance
        """
        self.A = A
        self.H = H
        self.Q = Q
        self.R = R
        self.x = x0
        self.P = P0

    def predict(self) -> None:
        """
        Performs the prediction step.
        """
        # Predict state
        self.x = self.A @ self.x
        # Predict covariance
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, z: np.ndarray) -> None:
        """
        Updates the state estimate with a new measurement.
        """
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        # Update state estimate
        self.x = self.x + K @ y
        # Update covariance estimate
        self.P = (np.eye(self.P.shape[0]) - K @ self.H) @ self.P

    def estimate(self, observations: np.ndarray) -> list[np.ndarray]:
        """Estimates hidden states for a sequence of measurements."""
        hidden_states = []
        for z in observations:
            self.predict()  # Prediction step
            self.update(z)  # Update step
            hidden_states.append(self.x.copy())
        return hidden_states
    

# Загрузка данных
data = pd.read_csv('data.csv')
dt = 0.1  # Временной шаг (пример)

# Определение матриц
A = np.array([
    [1, 0, 0, dt, 0, 0],
    [0, 1, 0, 0, dt, 0],
    [0, 0, 1, 0, 0, dt],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1]
])

H = np.array([
    [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1]
])

Q = np.diag([0.01, 0.01, 0.01, 0.1, 0.1, 0.1])  # Шум процесса
R = np.diag([0.5, 0.5, 0.5])  # Шум измерений

# Начальные условия
x0 = np.zeros(6)
P0 = np.eye(6)

# Инициализация фильтра
kf = KalmanFilter(A, H, Q, R, x0, P0)

# Обработка данных
estimates = []
for _, row in data.iterrows():
    z = row[['accel_x', 'accel_y', 'accel_z']].values
    kf.predict()
    kf.update(z)
    estimates.append(kf.x.copy())

estimates = np.array(estimates)

# Визуализация
plt.figure(figsize=(15, 10))

# Позиции
plt.subplot(2, 1, 1)
plt.plot(estimates[:, 0], label='X position')
plt.plot(estimates[:, 1], label='Y position')
plt.plot(estimates[:, 2], label='Z position')
plt.xlabel('Время (шаги)')
plt.ylabel('Позиция (м)')
plt.title('Траектория положения')
plt.legend()
plt.grid(True)

# Скорости
plt.subplot(2, 1, 2)
plt.plot(estimates[:, 3], label='X velocity')
plt.plot(estimates[:, 4], label='Y velocity')
plt.plot(estimates[:, 5], label='Z velocity')
plt.xlabel('Время (шаги)')
plt.ylabel('Скорость (м/с)')
plt.title('Динамика скорости')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()