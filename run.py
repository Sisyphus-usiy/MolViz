# -*- coding: utf-8 -*-
"""MolViz 启动入口。

    molviz                   打开图形界面
    molviz <结构文件>         打开图形界面并加载该文件
    molviz info|input|batch|parse|render|report|spectrum|run|job|doctor|queue|remote|export|migrate|plugin|serve ... 命令行模式（见 molviz --help）

图形界面走 molviz.app.main；命令行走 molviz.cli.main。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and (not argv[0].startswith("-") or argv[0] in ("-h", "--help", "-V", "--version")):
        from molviz import cli
        # Use the same registry for the source launcher and the installed CLI.
        if argv[0].startswith("-") or argv[0] in cli.build_parser().command_names:
            return cli.main(argv)
    from molviz.app import main as gui_main
    return gui_main(argv)


if __name__ == "__main__":
    sys.exit(main())
