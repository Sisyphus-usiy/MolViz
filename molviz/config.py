# -*- coding: utf-8 -*-
"""用户目录与「最近打开」记录。

用户数据默认放 ~/.molviz：AI 配置在 ai.json（见 molviz/ai/config.py），
本模块只管 recent.json。两个文件互不牵连——最近列表损坏不该连带把 AI
设置清掉，反过来也一样。

目录可以用环境变量 MOLVIZ_HOME 整体挪走，测试和便携版都靠它。
"""

from __future__ import annotations

import json
import os

MAX_RECENT = 10
ENV_HOME = "MOLVIZ_HOME"
RECENT_NAME = "recent.json"


def config_dir():
    """用户目录；MOLVIZ_HOME 指到哪就用哪，否则 ~/.molviz。"""
    override = os.environ.get(ENV_HOME, "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.join(os.path.expanduser("~"), ".molviz")


def recent_path(store=None):
    """最近打开列表的文件路径；store 参数给测试留一个显式入口。"""
    if store:
        return os.path.abspath(os.path.expanduser(str(store)))
    return os.path.join(config_dir(), RECENT_NAME)


def _norm(path):
    """规范化成绝对路径；不是字符串/空串一律当作无效。"""
    if not isinstance(path, str):
        return ""
    path = path.strip()
    if not path:
        return ""
    try:
        return os.path.abspath(os.path.expanduser(path))
    except (OSError, ValueError):
        return ""


def normalize(paths, limit=MAX_RECENT):
    """去重（保序）、截断到 limit，顺手把相对路径变成绝对路径。"""
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = MAX_RECENT
    if limit <= 0:
        return []
    if isinstance(paths, str):
        paths = (paths,)
    out = []
    for item in paths or ():
        p = _norm(item)
        if p and p not in out:
            out.append(p)
            if len(out) >= limit:
                break
    return out


def load_recent(store=None, limit=MAX_RECENT):
    """读最近列表。

    文件不存在、读不动、JSON 坏了、字段类型不对——都返回空列表，
    绝不把异常抛给界面（最近列表坏了不值得让程序打不开）。
    """
    try:
        with open(recent_path(store), "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    if isinstance(data, dict):
        data = data.get("recent")
    if not isinstance(data, list):
        return []
    return normalize(data, limit)


def save_recent(paths, store=None, limit=MAX_RECENT):
    """原子写：先写 recent.json.tmp，再 os.replace 换上去。

    写一半崩溃也不会留下半个 JSON；失败抛 OSError，由界面决定怎么提示。
    """
    target = recent_path(store)
    items = normalize(paths, limit)
    folder = os.path.dirname(target)
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp = target + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"recent": items}, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return target


def add_recent(file_path, store=None, limit=MAX_RECENT):
    """把刚打开的文件插到最前（已有的挪上来、不重复），返回新列表。"""
    item = _norm(file_path)
    if not item:
        return load_recent(store, limit)
    target = recent_path(store)
    items = [p for p in load_recent(target, limit) if p != item]
    items.insert(0, item)
    items = normalize(items, limit)
    save_recent(items, target, limit)
    return items


def remove_recent(file_path, store=None, limit=MAX_RECENT):
    """删掉一条（文件已经不在了的时候用），返回新列表。"""
    item = _norm(file_path)
    target = recent_path(store)
    items = load_recent(target, limit)
    if item and item in items:
        items = [p for p in items if p != item]
        save_recent(items, target, limit)
    return items
