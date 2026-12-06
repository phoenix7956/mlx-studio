#!/usr/bin/env python3
"""**全局串行 的 体检 工具** —— 检查 "所有 事 都 必须 串行" 这 条 硬要求
    **在线上 真的 被 强制 着**, 而不是 只 活在 文档 / 记性 里.

为什么 需要 这个 (2026-12-06):
    11-30 那 次 回滚 (37bd327) 为了 换 回 出片 参数, 把 server.py 整个 换成
    11-27 那 版 —— **顺手 把 全局 GPU 锁 一起 删 了**. 之后 一路 正常, 直到
    12-06 上午 四个 压测 进程 并行 吃 221G / 128G → **内核 panic**.
    文档 里 写着 "机器强制", 但 其实 **没有 任何 人 / 脚本 会 检查** —— 
    所以 锁 能 被 一 次 回滚 悄悄 删掉, 而且 要 到 崩 了 才 知道.
    这个 脚本 把 那 条 检查 **变成 一个 能 跑 的 命令**: 谁 动 完 部署, 谁 跑 一下.

查 什么:
    ① 锁 模块 在 (mlx_mem.gpu_lock, flock)
    ② 服务端 每 个 GPU 入口 都 拿 锁 (出片 / 图片 / 大模型 / 装模型)
    ③ 服务端 出歌 路由 **不** 拿 锁 (ACE 自己 拿 —— 两边 都 拿 = 死等)
    ④ ACE 包装层 拿 锁 + attention 选型 纠正 (sdpa, 不 再 误选 flash-attn3)
    ⑤ 内存 **不封顶** (串行 的 前提; 封顶 会 让 每步 从 31s 涨到 202s)
    ⑥ 脚本 里 没有 `launchctl submit` (崩 了 会被 launchd 自动 重启 成 并行)
    ⑦ 运行目录 里 没有 空 的 kernels/ (PEP 420 namespace package → 假 成功)
    ⑧ 仓库 与 运行目录 指向 **同一把** 锁 (沙箱 里 $HOME 是 假的)

用法:
    python3 tools/check_serial.py            # 仓库 + 运行目录 都 查
    python3 tools/check_serial.py --quiet    # 只 报 结论
    python3 tools/check_serial.py --root DIR # 只 查 某个 目录
退出码: 0 = 全部 OK; 1 = 有 违规项 (逐条 打印)
"""
import os
import re
import sys


def _real_home():
    """真 实 的 用户 home —— 沙箱 里 $HOME 是 假的 (`pwd` 才 是 真的)."""
    try:
        return os.path.expanduser(os.getcwd())
    except Exception:
        return os.path.expanduser("~")


def _runtime_root():
    env = os.environ.get("MLX_STUDIO_HOME")
    if env:
        return env
    return os.path.join(_real_home(), ".ours", "mlx_server")


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return None


def _has_launchctl_submit(path):
    """文件 里 是否 **真的 会 执行** `launchctl submit`.

    注释 / docstring 里 写 "别用 launchctl submit" 是 **提醒**, 不是 违规 ——
    所以 .py 用 ast 把 docstring 剔掉 再 看; .sh 剔掉 # 注释 行 再 看.
    """
    txt = _read(path)
    if not txt:
        return False
    if path.endswith(".sh"):
        for line in txt.splitlines():
            if "launchctl" in line.split("#", 1)[0] and "submit" in line.split("#", 1)[0]:
                return True
        return False
    # .py
    import ast

    try:
        tree = ast.parse(txt)
    except SyntaxError:
        return False
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr) and \
                    isinstance(body[0].value, ast.Constant) and \
                    isinstance(body[0].value.value, str):
                docstrings.add(id(body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and \
                id(node) not in docstrings:
            s = node.value
            if "launchctl" in s and "submit" in s:
                return True
    return False


def _lock_path_of(mlx_mem_path):
    """问 mlx_mem 自己 要 锁 路径 —— 不 自己 猜."""
    import importlib.util

    if not os.path.isfile(mlx_mem_path):
        return None
    try:
        spec = importlib.util.spec_from_file_location("_mlx_mem_probe", mlx_mem_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.gpu_lock_path()
    except Exception:
        return None


def check(root, label, problems, notes):
    """查 一个 目录 (仓库 或 运行目录) 里的 串行 强制 手段."""
    server = _read(os.path.join(root, "server.py"))
    mlx_mem = _read(os.path.join(root, "mlx_mem.py"))
    env_sh = _read(os.path.join(root, "env.sh"))
    ace = _read(os.path.join(root, "ace_serial_app.py"))

    def bad(msg):
        problems.append("[%s] %s" % (label, msg))

    # ① 锁 模块
    if not mlx_mem:
        bad("缺 mlx_mem.py —— 锁 模块 不在")
    elif "def gpu_lock(" not in mlx_mem:
        bad("mlx_mem.py 里 没有 gpu_lock() —— 全局 锁 被 删 了")
    elif "flock" not in mlx_mem:
        bad("gpu_lock() 里 没有 flock —— 不是 跨进程 排他锁")

    # ② 服务端 每个 GPU 入口 都 要 拿 锁
    #    计数 —— 有些 入口 有 两处 (模块级 + 类方法级), 少 一处 就是 回退.
    MIN_CALLS = {"出片": 2, "图片": 2, "大模型": 2, "装模型": 1}
    if server:
        for tag in ("出片", "图片", "大模型", "装模型"):
            n = len(re.findall(r'_gpu_serial\(\s*"%s"' % tag, server))
            if n < MIN_CALLS[tag]:
                bad('server.py 里 _gpu_serial("%s") 只 有 %d 处 (要 >= %d) —— '
                    "这个 GPU 入口 不受 管" % (tag, n, MIN_CALLS[tag]))
        if "mlx_mem.gpu_lock(" not in server:
            bad("server.py 里 没有 直接 调 mlx_mem.gpu_lock() —— 锁 没 接 上")

    # ③ 服务端 出歌 路由 **不能** 拿 锁 (ACE 自己 拿, 两边 都 拿 = 死等)
    if server and re.search(r'_gpu_serial\(\s*"音乐"', server):
        bad('server.py 里 又 出现 了 _gpu_serial("音乐") —— 会 和 ACE 死等')

    # ④ ACE 包装层
    if ace:
        if "mlx_mem.gpu_lock(" not in ace:
            bad("ace_serial_app.py 没有 拿 全局 锁 —— 出歌 不受 管")
        if "_pick_attn_impl" not in ace:
            bad("ace_serial_app.py 没有 attention 选型 纠正 —— 会 误选 flash-attn3")
    else:
        notes.append("[%s] 没有 ace_serial_app.py (这 台 机器 不 装 ACE 也 正常)" % label)

    # ⑤ 内存 不封顶
    if env_sh:
        for var, want in (("MLX_CACHE_LIMIT_GIB", "off"),
                          ("MLX_MEM_LIMIT_GIB", "off"),
                          ("MLX_WIRED_LIMIT_GIB", "0")):
            m = re.search(r"^\s*export\s+%s=(.*)$" % var, env_sh, re.M)
            if not m:
                bad("env.sh 里 没有 %s" % var)
                continue
            val = m.group(1).strip()
            # `${VAR:-off}` 这种 带 默认值 的 写法 → 取 默认值
            dm = re.match(r"^\$\{%s:-(.*)\}$" % var, val)
            if dm:
                val = dm.group(1).strip()
            if val != want:
                bad("env.sh 里 %s=%s —— 串行 的话 应该 是 %s (封顶 会 让 每步 慢 6 倍)"
                    % (var, val, want))

    # ⑥ 没有 launchctl submit
    tools_dir = os.path.join(root, "tools")
    if os.path.isdir(tools_dir):
        for name in sorted(os.listdir(tools_dir)):
            if not name.endswith((".sh", ".py")):
                continue
            if name == os.path.basename(__file__):
                continue  # 体检 工具 自己 当然 提 到 这 个 词
            if _has_launchctl_submit(os.path.join(tools_dir, name)):
                bad("tools/%s 里 有 `launchctl submit` —— 崩 了 会被 launchd 自动 重启" % name)

    # ⑦ 运行目录 里 不能 有 空 的 kernels/ (namespace package 陷阱)
    kdir = os.path.join(root, "kernels")
    if os.path.isdir(kdir) and not os.listdir(kdir):
        bad("存在 空 的 kernels/ 目录 —— `import kernels` 会 假 成功 (PEP 420)")

    return _lock_path_of(os.path.join(root, "mlx_mem.py"))


def main(argv):
    quiet = "--quiet" in argv
    repo = _repo_root()
    runtime = _runtime_root()
    problems, notes = [], []

    only = None
    if "--root" in argv:
        i = argv.index("--root")
        if i + 1 < len(argv):
            only = argv[i + 1]

    if only:
        lock_repo = check(only, "指定目录", problems, notes)
        lock_rt = None
    else:
        lock_repo = check(repo, "仓库", problems, notes)
        lock_rt = (check(runtime, "运行目录", problems, notes)
                   if os.path.isdir(runtime) else None)

    # ⑧ 两边 指向 同一把 锁
    if runtime and os.path.isdir(runtime) and lock_repo and lock_rt:
        if lock_repo != lock_rt:
            problems.append("[锁路径] 仓库 算 出 %s, 运行目录 算 出 %s —— 不是 同一把 锁"
                            % (lock_repo, lock_rt))

    for n in notes:
        print("· %s" % n)
    if problems:
        print("✗ 全局串行 体检: %d 项 不合格" % len(problems))
        for p in problems:
            print("  - %s" % p)
        return 1
    if not quiet:
        print("✓ 全局串行 体检: 全部 OK (锁: %s)" % (lock_rt or lock_repo))
    else:
        print("✓ 全局串行 体检: 全部 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
