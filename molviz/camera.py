# -*- coding: utf-8 -*-
"""视角：旋转、缩放、平移、透视投影。"""

import numpy as np


class Camera:
    def __init__(self):
        self.yaw = 22.0       # 绕 y 轴
        self.pitch = -14.0    # 绕 x 轴
        self.zoom = 1.0
        self.panx = 0.0
        self.pany = 0.0
        self.center = np.zeros(3)
        self.dist = 12.0      # 相机到中心的距离（Å），透视用
        self._mol_radius = 5.0
        self._orbit = np.eye(3)

    # ---------- 视角操作 ----------
    def rotate(self, dx, dy):
        # 屏幕坐标系的轴角增量。左右始终绕屏幕竖轴，上下可越过极点。
        length = np.hypot(dx, dy)
        if not length:
            return
        x, y = dy / length, dx / length
        k = np.array([[0., 0., y], [0., 0., -x], [-y, x, 0.]])
        a = np.radians(length * 0.32)
        step = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)
        self._orbit = step @ self._orbit

    def pan(self, dx, dy, base):
        self.panx += dx
        self.pany += dy

    def zoom_by(self, factor):
        self.zoom = max(0.15, min(12.0, self.zoom * factor))

    def fit(self, mol):
        self.center = mol.centroid()
        self._mol_radius = max(mol.radius(), 1.0)
        self.dist = self._mol_radius * 4.2
        self.zoom = 1.0
        self.panx = 0.0
        self.pany = 0.0

    def reset_angles(self):
        self._orbit = np.eye(3)
        self.yaw = 22.0
        self.pitch = -14.0
        self.zoom = 1.0
        self.panx = 0.0
        self.pany = 0.0

    # ---------- 矩阵 ----------
    def rotation(self):
        a = np.radians(self.yaw)
        b = np.radians(self.pitch)
        ry = np.array([[np.cos(a), 0.0, np.sin(a)],
                       [0.0, 1.0, 0.0],
                       [-np.sin(a), 0.0, np.cos(a)]])
        rx = np.array([[1.0, 0.0, 0.0],
                       [0.0, np.cos(b), -np.sin(b)],
                       [0.0, np.sin(b), np.cos(b)]])
        return self._orbit @ rx @ ry
