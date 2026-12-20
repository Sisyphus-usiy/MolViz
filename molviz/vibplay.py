# -*- coding: utf-8 -*-
"""振动动画数据：只依赖 numpy，可以在没有 PySCF 的 GUI 进程里用。

worker 的 modes.npz 里存的是已经归一化的笛卡尔位移：
每个模的最大原子位移 = 1 Å。播放时只要
    positions = base + amplitude * sin(phase) * displacement
不需要原子质量，也不需要 PySCF。

约定：
- frequencies 单位 cm^-1，按从低到高排列；
- displacements shape = (nmodes, natm, 3)，单位 Å（每模最大原子位移 1 Å）；
- amplitude 单位 Å，默认 0.20 Å（比真实零点振幅大，只为看得见）。
"""
import io

import numpy as np


class ModeData:
    """一组振动模式 + 频率（可选元素符号）。"""

    def __init__(self, frequencies, displacements, symbols=None, convention=None):
        freq = np.asarray(frequencies, dtype=float)
        disp = np.asarray(displacements, dtype=float)
        if freq.ndim != 1:
            raise ValueError("frequencies 必须是一维数组")
        if disp.ndim != 3 or disp.shape[2] != 3:
            raise ValueError("displacements 必须是 (nmodes, natm, 3)")
        if disp.shape[0] != freq.shape[0]:
            raise ValueError("frequencies 与 displacements 的模式数不一致")
        if not np.isfinite(freq).all() or not np.isfinite(disp).all():
            raise ValueError("频率或位移包含非有限值")
        self.convention = convention
        self.frequencies = freq
        self.displacements = disp
        if symbols is None:
            self.symbols = None
        else:
            self.symbols = [str(x) for x in np.asarray(symbols).tolist()]
            if len(self.symbols) != disp.shape[1]:
                raise ValueError("symbols 数量与原子数不一致")

    def __len__(self):
        return int(self.frequencies.shape[0])

    @property
    def natm(self):
        return int(self.displacements.shape[1])

    def mode(self, index):
        """返回 (频率, 位移)；index 从 0 开始，越界抛 IndexError。"""
        i = int(index)
        if i < 0 or i >= len(self):
            raise IndexError("振动模式编号 %d 超出范围 0..%d" % (i, len(self) - 1))
        return float(self.frequencies[i]), self.displacements[i]

    def frames(self, index, base, amplitude=0.20, count=30):
        """选一个模，围绕 base 生成一圈动画帧。"""
        _freq, disp = self.mode(index)
        return frames(base, disp, amplitude=amplitude, count=count)


def load_modes(path):
    """读 worker 写出的 modes.npz。"""
    return _load_modes(str(path))


def load_checked_mode_bytes(blob):
    """Decode already checked stock bytes, without reopening the mode file."""
    return _load_modes(io.BytesIO(blob))


def _load_modes(source):
    with np.load(source, allow_pickle=False) as data:
        if "frequencies" not in data or "displacements" not in data:
            raise ValueError("modes.npz 缺少 frequencies / displacements")
        symbols = data["symbols"] if "symbols" in data else None
        convention = (str(data["displacement_convention"].item())
                      if "displacement_convention" in data else None)
        return ModeData(data["frequencies"], data["displacements"], symbols, convention)


def phase_series(count=30):
    """一圈正弦相位；第 0 帧和偶数帧的中点都是 0（等于原结构）。"""
    n = int(count)
    if n < 3:
        raise ValueError("count 至少为 3")
    phases = np.sin(2 * np.pi * np.arange(n, dtype=float) / n)
    phases[0] = 0.0
    if n % 2 == 0:
        phases[n // 2] = 0.0
    peak = float(np.max(np.abs(phases)))
    if peak <= 0:
        raise ValueError("无法生成非零相位")
    return phases / peak


def frames(base, displacement, amplitude=0.20, count=30):
    """生成一圈帧：base + amplitude * phase * displacement（Angstrom）。"""
    base = np.asarray(base, dtype=float)
    disp = np.asarray(displacement, dtype=float)
    if base.ndim != 2 or base.shape[1] != 3:
        raise ValueError("base 必须是 (natm, 3)")
    if disp.shape != base.shape:
        raise ValueError("displacement 形状必须与 base 相同")
    if not np.isfinite(base).all() or not np.isfinite(disp).all():
        raise ValueError("base 或 displacement 包含非有限值")
    amp = float(amplitude)
    if not np.isfinite(amp) or amp < 0:
        raise ValueError("amplitude 必须是非负有限值")
    phases = phase_series(count)
    if amp == 0:
        return [base.copy() for _ in phases]
    norm = float(np.linalg.norm(disp, axis=1).max())
    if norm <= 0:
        raise ValueError("位移为零，无法播放")
    return [base + amp * float(phase) * disp for phase in phases]
