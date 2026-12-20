# -*- coding: utf-8 -*-
"""片段库：常用分子与官能团模板（不依赖第三方库）。

每个片段是独立刚体：坐标单位为埃，anchor 是插入时用来对准目标原子的
原子下标。整分子模板（水/甲醇/苯…）作为独立分子插入；官能团模板
（-CH3/-OH/-NH2/-C6H5/-COOH）在选中一个原子时会把 anchor 接到该原子上。

坐标是教学级初始几何，不追求实验精度；插入后可用编辑页的 UFF 预优化
把局部几何理顺，再交给量子化学程序。
"""

from __future__ import annotations

from . import elements


class Fragment:
    """一个片段模板。bonds 是 (i, j, order) 三元组。"""

    def __init__(self, key, name_zh, name_en, category, symbols, coords,
                 bonds, anchor=0, charge=0, mult=1):
        if len(symbols) != len(coords):
            raise ValueError("片段 %s 的原子数与坐标数不一致" % key)
        self.key = key
        self.name_zh = name_zh
        self.name_en = name_en
        self.category = category
        self.symbols = tuple(elements.norm(s) for s in symbols)
        self.coords = tuple(tuple(float(v) for v in xyz) for xyz in coords)
        self.bonds = tuple((int(i), int(j), int(o)) for i, j, o in bonds)
        self.anchor = int(anchor)
        self.charge = int(charge)
        self.mult = int(mult)
        if not 0 <= self.anchor < len(self.symbols):
            raise ValueError("片段 %s 的 anchor 越界" % key)

    def name(self, lang="zh"):
        return self.name_en if lang == "en" else self.name_zh

    def label(self, lang="zh"):
        return "%s · %s" % (self.name(lang), self.formula())

    def formula(self):
        counts = {}
        for sym in self.symbols:
            counts[sym] = counts.get(sym, 0) + 1
        if "C" in counts:
            order = ["C"]
            if "H" in counts:
                order.append("H")
            order.extend(sorted(k for k in counts if k not in ("C", "H")))
        else:
            order = sorted(counts)
        out = []
        for sym in order:
            n = counts[sym]
            out.append(sym if n == 1 else "%s%d" % (sym, n))
        return "".join(out)

    def atom_count(self):
        return len(self.symbols)


def _f(key, zh, en, cat, symbols, coords, bonds, anchor=0):
    return Fragment(key, zh, en, cat, symbols, coords, bonds, anchor)


_H = 1.087 / (3.0 ** 0.5)

FRAGMENTS = (
    _f("water", "水", "Water", "molecule", ("O", "H", "H"),
       ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.2399, 0.9270, 0.0)),
       ((0, 1, 1), (0, 2, 1))),
    _f("methane", "甲烷", "Methane", "molecule", ("C", "H", "H", "H", "H"),
       ((0.0, 0.0, 0.0), (_H, _H, _H), (-_H, -_H, _H),
        (-_H, _H, -_H), (_H, -_H, -_H)),
       ((0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1))),
    _f("methanol", "甲醇", "Methanol", "molecule",
       ("C", "O", "H", "H", "H", "H"),
       ((0.0, 0.0, 0.0), (1.43, 0.0, 0.0), (1.75, 0.90, 0.0),
        (-0.36, 0.93, 0.0), (-0.36, -0.465, 0.805),
        (-0.36, -0.465, -0.805)),
       ((0, 1, 1), (1, 2, 1), (0, 3, 1), (0, 4, 1), (0, 5, 1))),
    _f("ethanol", "乙醇", "Ethanol", "molecule",
       ("C", "C", "O", "H", "H", "H", "H", "H", "H"),
       ((-0.77, 0.0, 0.0), (0.77, 0.0, 0.0), (1.28, 1.28, 0.0),
        (2.20, 1.28, 0.0), (-1.13, 0.94, 0.0), (-1.13, -0.47, 0.81),
        (-1.13, -0.47, -0.81), (1.13, 0.47, 0.81), (1.13, -0.94, 0.0)),
       ((0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 4, 1), (0, 5, 1),
        (0, 6, 1), (1, 7, 1), (1, 8, 1))),
    _f("ammonia", "氨", "Ammonia", "molecule", ("N", "H", "H", "H"),
       ((0.0, 0.0, 0.0), (0.94, 0.0, 0.0), (-0.47, 0.81, 0.35),
        (-0.47, -0.81, 0.35)),
       ((0, 1, 1), (0, 2, 1), (0, 3, 1))),
    _f("benzene", "苯", "Benzene", "molecule",
       ("C", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H", "H"),
       ((0.695, -1.2038, 0.0), (1.39, 0.0, 0.0), (0.695, 1.2038, 0.0),
        (-0.695, 1.2038, 0.0), (-1.39, 0.0, 0.0), (-0.695, -1.2038, 0.0),
        (2.48, 0.0, 0.0), (1.24, 2.147, 0.0), (-1.24, 2.147, 0.0),
        (-2.48, 0.0, 0.0), (-1.24, -2.147, 0.0), (1.24, -2.147, 0.0)),
       ((0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2),
        (5, 0, 1), (1, 6, 1), (2, 7, 1), (3, 8, 1), (4, 9, 1),
        (5, 10, 1), (0, 11, 1))),
    _f("acetonitrile", "乙腈", "Acetonitrile", "molecule",
       ("C", "C", "N", "H", "H", "H"),
       ((0.0, 0.0, 0.0), (1.46, 0.0, 0.0), (2.62, 0.0, 0.0),
        (-0.36, 0.93, 0.0), (-0.36, -0.465, 0.805),
        (-0.36, -0.465, -0.805)),
       ((0, 1, 1), (1, 2, 3), (0, 3, 1), (0, 4, 1), (0, 5, 1))),
    _f("dichloromethane", "二氯甲烷", "Dichloromethane", "molecule",
       ("C", "Cl", "Cl", "H", "H"),
       ((0.0, 0.0, 0.0), (1.77, 0.0, 0.0), (-0.885, 1.53, 0.0),
        (-0.885, -1.53, 0.0), (0.0, 0.0, 1.09)),
       ((0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1))),
    _f("chloroform", "氯仿", "Chloroform", "molecule",
       ("C", "Cl", "Cl", "Cl", "H"),
       ((0.0, 0.0, 0.0), (1.77, 0.0, 0.0), (-0.885, 1.53, 0.0),
        (-0.885, -1.53, 0.0), (0.0, 0.0, 1.09)),
       ((0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1))),
    _f("dmso", "二甲基亚砜", "Dimethyl sulfoxide", "molecule",
       ("S", "O", "C", "C", "H", "H", "H", "H", "H", "H"),
       ((0.0, 0.0, 0.0), (1.48, 0.0, 0.0), (-0.78, 1.25, 0.0),
        (-0.78, -1.25, 0.0), (-1.20, 1.62, 0.90), (-1.20, 1.62, -0.90),
        (-0.30, 2.18, 0.0), (-1.20, -1.62, 0.90), (-1.20, -1.62, -0.90),
        (-0.30, -2.18, 0.0)),
       ((0, 1, 2), (0, 2, 1), (0, 3, 1), (2, 4, 1), (2, 5, 1), (2, 6, 1),
        (3, 7, 1), (3, 8, 1), (3, 9, 1))),
    _f("methyl", "甲基", "Methyl", "group", ("C", "H", "H", "H"),
       ((0.0, 0.0, 0.0), (_H, _H, _H), (-_H, -_H, _H), (-_H, _H, -_H)),
       ((0, 1, 1), (0, 2, 1), (0, 3, 1))),
    _f("hydroxyl", "羟基", "Hydroxyl", "group", ("O", "H"),
       ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0)), ((0, 1, 1),)),
    _f("amino", "氨基", "Amino", "group", ("N", "H", "H"),
       ((0.0, 0.0, 0.0), (0.94, 0.0, 0.0), (-0.47, 0.81, 0.0)),
       ((0, 1, 1), (0, 2, 1))),
    _f("phenyl", "苯基", "Phenyl", "group",
       ("C", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H"),
       ((0.695, -1.2038, 0.0), (1.39, 0.0, 0.0), (0.695, 1.2038, 0.0),
        (-0.695, 1.2038, 0.0), (-1.39, 0.0, 0.0), (-0.695, -1.2038, 0.0),
        (2.48, 0.0, 0.0), (1.24, 2.147, 0.0), (-1.24, 2.147, 0.0),
        (-2.48, 0.0, 0.0), (-1.24, -2.147, 0.0)),
       ((0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2),
        (5, 0, 1), (1, 6, 1), (2, 7, 1), (3, 8, 1), (4, 9, 1),
        (5, 10, 1))),
    _f("carboxyl", "羧基", "Carboxyl", "group", ("C", "O", "O", "H"),
       ((0.0, 0.0, 0.0), (1.23, 0.70, 0.0), (-1.23, 0.70, 0.0),
        (-1.80, 1.42, 0.0)),
       ((0, 1, 2), (0, 2, 1), (2, 3, 1))),
)

BY_KEY = {f.key: f for f in FRAGMENTS}


def get(key):
    """按 key 取片段；未知 key 抛 KeyError。"""
    return BY_KEY[str(key)]


def labels(lang="zh"):
    return [f.label(lang) for f in FRAGMENTS]


def keys():
    return [f.key for f in FRAGMENTS]
