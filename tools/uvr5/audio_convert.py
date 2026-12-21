"""UVR5 各模块调用 ffmpeg 转码的统一入口。"""

import subprocess


def run_ffmpeg(*args: str) -> int:
    """以参数列表调用 ffmpeg（不经 shell），返回退出码。

    输入 / 输出路径来自 WebUI 表单；拼成 shell 命令时，路径里的引号、分号等字符会被 shell 解释，
    所以一律用参数列表直接启动 ffmpeg。
    """
    cmd = ["ffmpeg", *args]
    print(subprocess.list2cmdline(cmd))
    return subprocess.run(cmd, check=False).returncode
