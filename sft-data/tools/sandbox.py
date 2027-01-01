#!/usr/bin/env python3
"""budian-mini SFT 数据合成用的极小 Linux 沙箱。

- rootfs 用 busybox-static 构建，约 2MB。
- 每个会话一个独立的 chroot 根，工作目录 /work。
- 提供 4 个工具：view / write / edit / run。
- run 在 chroot + `unshare -n`（断网）里执行完整 shell 命令。
- 所有工具路径限制在 /work 内，不能逃逸。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

BUSYBOX = "/usr/bin/busybox"
HERE = Path(__file__).resolve().parent
EXEC_BIN = HERE / "sandbox_exec"
BASE_DIR = HERE / "sandbox"
TEMPLATE = BASE_DIR / "template"
SESSIONS = BASE_DIR / "sessions"

APPLETS = """sh ls cat echo mkdir rm mv cp touch grep sed awk find head tail
wc sort uniq chmod date sleep printf env id whoami tar gzip base64 md5sum
sha256sum seq tr cut paste diff bc xxd od readlink ln stat dirname basename
xargs tee true false test [ expr uname hostname ps kill free df du""".split()

DEFAULT_TIMEOUT = 10
DEFAULT_MAX_OUTPUT = 8000
UNSHARE_BIN = shutil.which("unshare") or "/usr/bin/unshare"
CHROOT_BIN = shutil.which("chroot") or "/usr/sbin/chroot"


def build_template() -> Path:
    """构建一次干净模板 rootfs。"""
    if TEMPLATE.exists():
        shutil.rmtree(TEMPLATE)
    for d in ("bin", "work", "tmp", "dev", "etc", "proc"):
        (TEMPLATE / d).mkdir(parents=True, exist_ok=True)
    shutil.copy2(BUSYBOX, TEMPLATE / "bin" / "busybox")
    if EXEC_BIN.exists():
        shutil.copy2(EXEC_BIN, TEMPLATE / "bin" / "sandbox_exec")
        os.chmod(TEMPLATE / "bin" / "sandbox_exec", 0o755)
    for a in APPLETS:
        os.symlink("busybox", TEMPLATE / "bin" / a)
    # 设备节点（若权限不足则跳过）
    for name, major, minor in (("null", 1, 3), ("zero", 1, 5), ("random", 1, 8), ("urandom", 1, 9)):
        try:
            os.mknod(TEMPLATE / "dev" / name, 0o666 | 0o020000, os.makedev(major, minor))
        except (PermissionError, FileExistsError, OSError):
            pass
    for d in ("work", "tmp", "dev"):
        os.chmod(TEMPLATE / d, 0o777)
    (TEMPLATE / "etc" / "passwd").write_text("root:x:0:0:root:/work:/bin/sh\n")
    (TEMPLATE / "etc" / "hostname").write_text("sandbox\n")
    return TEMPLATE


def tool_schemas() -> list[dict]:
    """给 DeepSeek function calling 用的 4 个工具定义。"""
    return [
        {
            "type": "function",
            "function": {
                "name": "view",
                "description": "查看沙箱内某个文本文件的内容（路径相对 /work）。",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "相对 /work 的文件路径"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write",
                "description": "在沙箱内写入/覆盖一个文本文件（路径相对 /work），自动建父目录。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit",
                "description": "把沙箱内文件里的 old 子串替换成 new（默认只替换第一次出现）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old": {"type": "string"},
                        "new": {"type": "string"},
                        "all": {"type": "boolean", "description": "是否替换全部，默认 false"},
                    },
                    "required": ["path", "old", "new"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run",
                "description": "在沙箱 /work 目录下执行一条完整的 shell 命令，返回 stdout/stderr 和退出码。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "shell 命令"},
                        "timeout": {"type": "integer", "description": "超时秒数，默认 10"},
                    },
                    "required": ["command"],
                },
            },
        },
    ]


class Sandbox:
    def __init__(self, session_id: str | None = None):
        if not TEMPLATE.exists():
            build_template()
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.root = SESSIONS / self.session_id
        self.work = self.root / "rootfs" / "work"
        if self.root.exists():
            shutil.rmtree(self.root)
        shutil.copytree(TEMPLATE, self.root / "rootfs", symlinks=True)
        self.work.mkdir(parents=True, exist_ok=True)
        os.chmod(self.work, 0o777)
        os.chmod(self.root / "rootfs" / "tmp", 0o777)

    # ---------- 路径安全 ----------
    def _safe_path(self, path: str) -> Path:
        rel = path.lstrip("/")
        work_real = os.path.realpath(self.work)
        full = os.path.realpath(os.path.join(work_real, rel))
        if not (full == work_real or full.startswith(work_real + os.sep)):
            raise ValueError(f"路径越界：{path!r} 不在 /work 内")
        return Path(full)

    # ---------- 4 个工具 ----------
    def view(self, path: str) -> str:
        p = self._safe_path(path)
        if not p.exists():
            raise FileNotFoundError(f"文件不存在：{path}")
        if p.is_dir():
            return "\n".join(sorted(x.name for x in p.iterdir()))
        data = p.read_text(errors="replace")
        if len(data) > DEFAULT_MAX_OUTPUT:
            return data[:DEFAULT_MAX_OUTPUT] + f"\n...[截断，共 {len(data)} 字符]"
        return data

    def write(self, path: str, content: str) -> str:
        p = self._safe_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cur = p.parent
        work_real = Path(os.path.realpath(self.work))
        while True:
            try:
                os.chmod(cur, 0o777)
            except OSError:
                pass
            if cur == work_real or cur.parent == cur:
                break
            cur = cur.parent
        p.write_text(content)
        os.chmod(p, 0o666)
        return f"已写入 {path}（{len(content)} 字符）"

    def edit(self, path: str, old: str, new: str, all: bool = False) -> str:
        p = self._safe_path(path)
        if not p.exists():
            raise FileNotFoundError(f"文件不存在：{path}")
        text = p.read_text()
        if old not in text:
            raise ValueError("old 字符串未找到")
        if all:
            count = text.count(old)
            text = text.replace(old, new)
        else:
            count = 1
            text = text.replace(old, new, 1)
        p.write_text(text)
        return f"已替换 {count} 处"

    def run(self, command: str, timeout: int = DEFAULT_TIMEOUT) -> dict:
        """在 chroot + 断网环境里执行 shell 命令。"""
        rootfs = str(self.root / "rootfs")
        env = {"PATH": "/bin", "HOME": "/work", "TMPDIR": "/tmp",
               "LC_ALL": "C", "LANG": "C", "TERM": "dumb"}
        # busybox sh -c，先 cd /work
        inner = ["/bin/sh", "-c", f"cd /work && {command}"]

        def preexec():
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
            resource.setrlimit(resource.RLIMIT_CPU, (timeout + 5, timeout + 5))
            resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

        argv = [UNSHARE_BIN, "-n", CHROOT_BIN, "--userspec=65534:65534", rootfs,
                "/bin/sandbox_exec"] + inner
        try:
            proc = subprocess.run(
                argv, cwd=self.work, env=env, capture_output=True,
                timeout=timeout, preexec_fn=preexec, stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            return {"exit_code": -1, "stdout": "", "stderr": f"命令超时（{timeout}s）"}
        except FileNotFoundError:
            # 没有 unshare 时退化为不带断网的 chroot
            proc = subprocess.run(
                [CHROOT_BIN, "--userspec=65534:65534", rootfs, "/bin/sandbox_exec"] + inner,
                cwd=self.work, env=env,
                capture_output=True, timeout=timeout, preexec_fn=preexec,
                stdin=subprocess.DEVNULL,
            )
        out = proc.stdout.decode(errors="replace")
        err = proc.stderr.decode(errors="replace")
        if len(out) > DEFAULT_MAX_OUTPUT:
            out = out[:DEFAULT_MAX_OUTPUT] + f"\n...[截断，共 {len(out)} 字符]"
        return {"exit_code": proc.returncode, "stdout": out, "stderr": err}

    def close(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root)


if __name__ == "__main__":
    sb = Sandbox()
    try:
        print(sb.run("echo hi > a.txt && cat a.txt && pwd"))
        print(sb.view("a.txt"))
        sb.edit("a.txt", "hi", "hello")
        print(sb.view("a.txt"))
        print(sb.run("(wget -T 2 -q -O- http://example.com >/dev/null 2>&1 && echo NET-UP) || echo net-blocked"))
        try:
            sb.view("../../etc/passwd")
        except Exception as e:
            print("escape blocked:", e)
    finally:
        sb.close()
