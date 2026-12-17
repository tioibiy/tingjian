"""Verified Windows dataset move. Run without arguments for a read-only inventory."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
DATABASE = Path(os.environ.get("TINGJIAN_DATABASE") or ROOT / "external_data").expanduser().absolute()
ARCHIVE = "train_soundscape.tar.gz"
CEB_MD5 = "56d088cf27def2f22b8a905bb70c925c"  # download_ceb_soundscape.py


@dataclass(frozen=True)
class Dataset:
    source: Path
    target: Path
    receipt: Path

    @property
    def backup(self):
        return self.source.with_name("." + self.source.name + ".sound-backup")

    @property
    def restored(self):
        return self.source.with_name("." + self.source.name + ".sound-restore")

    @property
    def parked(self):
        return self.source.with_name("." + self.source.name + ".sound-restore-link")


def datasets():
    home = DATABASE / "AnimalVoiceLab"
    for name, relative in (("main", "data"), ("bird", "bird-call-lab/data"),
                           ("studio", "animal-sound-studio/data")):
        yield Dataset(ROOT / relative, home / relative, home / "migration" / (name + ".json"))
    yield Dataset(Path(os.environ.get("TINGJIAN_CEB_SOURCE") or ROOT / "archives/CEB").expanduser().absolute(), DATABASE / "CEB", home / "migration/ceb.json")


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def ordinary(path: Path):
    """Require a real directory, including all parents. Never follow stray links."""
    check(path.is_absolute() and path != path.parent and path.resolve() == path,
          f"目录含意外链接或重定向，请检查 {path}")


def fingerprint(path: Path):
    info = path.lstat()
    check(not info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,
          f"发现目录联接或特殊文件，保留原件 {path}")
    if stat.S_ISDIR(info.st_mode):
        return None
    check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, f"特殊文件或硬链接 {path}")
    return [info.st_size, info.st_mtime_ns, info.st_ino]


def scan(root: Path):
    ordinary(root)
    check(fingerprint(root) is None, f"应为目录 {root}")
    entries = {}

    def visit(folder):
        for path in sorted(folder.iterdir()):
            value = fingerprint(path)
            entries[path.relative_to(root).as_posix()] = value
            if value is None:
                visit(path)

    visit(root)
    return entries


def bytes_total(entries):
    return sum(value[0] for value in entries.values() if value is not None)


@contextmanager
def protect_downloads(root, entries):
    # Deny concurrent writers, including the downloader's O_RDWR lock handle.
    # Close handles before renaming the parent directory on Windows.
    import ctypes
    from ctypes.wintypes import DWORD, HANDLE, LPCWSTR
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (LPCWSTR, DWORD, DWORD, ctypes.c_void_p, DWORD, DWORD, HANDLE)
    kernel.CreateFileW.restype = HANDLE
    kernel.CloseHandle.argtypes = (HANDLE,)
    with ExitStack() as stack:
        for name in entries:
            if name.endswith((".download.lock", ".part", ".tar.gz")):
                path = root / name
                handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0, None)
                if handle == HANDLE(-1).value:
                    raise OSError(f"请先停止下载并关闭占用文件的程序 {path}，错误码 {ctypes.get_last_error()}")
                stack.callback(kernel.CloseHandle, handle)
        yield


def points_to(link, target):
    return link.is_junction() and link.resolve(strict=True) == target


def is_link(dataset):
    return points_to(dataset.source, dataset.target)


@contextmanager
def transaction():
    """Prevent two launches from writing to the same resumable copy."""
    import msvcrt
    lock = DATABASE / "AnimalVoiceLab/migration/operation.lock"
    ordinary(lock)
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as f:
        if not f.tell():
            f.write(b"\0")
            f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("数据迁移正在执行，请查看已打开的迁移窗口。") from exc
        yield  # Closing the file also releases its lock on interruption.


def junction(link, target):
    import _winapi
    check(not os.path.lexists(link), f"临时目录被占用 {link}")
    try:
        _winapi.CreateJunction(str(target), str(link))
        check(link.is_junction() and link.resolve(strict=True) == target, f"联接验证失败 {link}")
    except BaseException:
        # CreateJunction can leave an empty directory on unsupported volumes.
        if link.is_dir():
            link.rmdir()
        raise


def transfer(source, target, entries, *, ceb=False):
    """Copy to a private staging tree or verify a pre-existing exact destination."""
    temporary = target.with_name("." + target.name + ".sound-incoming")
    final_exists = os.path.lexists(target)
    folder = target if final_exists else temporary
    ordinary(folder)
    folder.mkdir(parents=True, exist_ok=True)
    existing = scan(folder)
    check(existing.keys() <= entries.keys() and (not final_exists or entries.keys() == existing.keys()),
          f"目录与数据清单冲突，保留现有文件 {folder}")
    required = bytes_total(entries) - bytes_total(existing)
    check(shutil.disk_usage(folder).free >= required + 256 * 1024**2, f"磁盘空间不足 {folder}")
    hashes, checked = {}, {}
    started = time.monotonic()
    copied = 0
    for name, identity in entries.items():
        src, dst = source / name, folder / name
        if identity is None:
            dst.mkdir(exist_ok=True)
            checked[name] = None
            continue
        old = existing.get(name, [0])
        check(old is not None and old[0] <= identity[0] and (not final_exists or old[0] == identity[0]),
              f"文件与原件大小冲突 {dst}")
        digest = hashlib.sha256()
        official = hashlib.md5() if ceb and name == ARCHIVE else None
        with src.open("rb") as reader, ExitStack() as handles:
            prefix = old[0]
            previous = handles.enter_context(dst.open("rb")) if prefix else None
            writer = None
            if name not in existing or prefix < identity[0]:
                check(not final_exists, f"已存在的目标禁止追加写入 {dst}")
                writer = handles.enter_context(dst.open("ab" if name in existing else "xb"))
            while block := reader.read(4 * 1024**2):
                digest.update(block)
                if official:
                    official.update(block)
                n = min(prefix, len(block))
                if n:
                    check(previous.read(n) == block[:n], f"已有文件与原件内容冲突 {dst}")
                    prefix -= n
                if len(block) > n:
                    check(writer is not None, f"源文件在读取时发生变化 {src}")
                    writer.write(block[n:])
                copied += len(block)
                if time.monotonic() - started > 10:
                    print(f"已核对 {copied / 1e9:.2f} GB，当前文件 {name}", flush=True)
                    started = time.monotonic()
            if writer:
                writer.flush()
                if identity[0] > 1024**2:
                    os.fsync(writer.fileno())
        check(fingerprint(src) == identity, f"复制期间源文件变化 {src}")
        if official:
            check(official.hexdigest() == CEB_MD5, f"CEB 官方 MD5 校验失败 {src}")
        if not final_exists:
            shutil.copystat(src, dst)
        checked[name] = fingerprint(dst)
        if final_exists:
            check(checked[name] == old, f"核对时目标文件变化 {dst}")
        if old[0] != identity[0] or name not in existing:
            if identity[0] > 1024**3:
                print(f"正在复读并校验 SHA-256  {dst}", flush=True)
            with dst.open("rb") as stream:
                check(hashlib.file_digest(stream, "sha256").digest() == digest.digest(),
                      f"目标 SHA-256 校验失败 {dst}")
        hashes[name] = digest.hexdigest()
    check(scan(source) == entries and scan(folder) == checked, "校验期间文件发生变化，保留原件")
    if not final_exists:
        folder.rename(target)
    return hashes, checked


def receipt_data(job):
    ordinary(job.receipt)
    data = json.loads(job.receipt.read_text(encoding="utf-8"))
    check(data["source"] == str(job.source) and data["target"] == str(job.target)
          and job.backup.lstat().st_ino == data["source_id"], f"历史备份身份有变化 {job.backup}")
    return data


def recover_interrupted(job):
    """Restore a usable source path after a crash between two directory renames."""
    ordinary(job.source.parent)
    if os.path.lexists(job.parked):
        # Only remove or rename a proven junction. Its target stays untouched.
        check(points_to(job.parked, job.target)
              and not os.path.lexists(job.backup), f"发现意外的恢复路径 {job.parked}")
        if not os.path.lexists(job.source):
            ordinary(job.restored)
            check(job.restored.is_dir(), f"请核查恢复目录 {job.restored}")
            job.parked.rename(job.source)
        else:
            ordinary(job.source)
            check(job.source.is_dir() and not os.path.lexists(job.restored), f"恢复目录冲突 {job.source}")
            job.parked.rmdir()
    if not os.path.lexists(job.source) and job.backup.is_dir():
        receipt = receipt_data(job)
        check(scan(job.backup) == receipt["files"], f"原盘备份仅有部分数据，请核查完整副本 {job.target}")
        job.backup.rename(job.source)


def release_backup(job, *, resume=False):
    """Remove only enumerated originals with a verified, published counterpart."""
    data = receipt_data(job)
    ordinary(job.backup)
    ordinary(job.target)
    check(is_link(job), f"原路径的联接发生变化 {job.source}")
    entries = scan(job.backup)
    check(all(k in data["files"] and data["files"][k] == v for k, v in entries.items()),
          f"备份内容有变化，保留 {job.backup}")
    # File IDs on removable volumes may change across a rename or remount.
    # Recheck bytes before removing anything when an ID or timestamp changed.
    current = scan(job.target)
    check(data["verified"].keys() <= current.keys(), f"目标文件缺失，保留 {job.backup}")
    for name, expected in data["verified"].items():
        actual = current[name]
        if expected is None:
            check(actual is None, f"目标目录变化 {job.target / name}")
            continue
        check(actual is not None and actual[0] == expected[0], f"目标文件大小变化 {job.target / name}")
        if actual != expected or (resume and name in entries):
            with (job.target / name).open("rb") as stream:
                check(hashlib.file_digest(stream, "sha256").hexdigest() == data["sha256"][name],
                      f"目标内容变化，保留备份 {job.target / name}")
        if resume and name in entries:
            with (job.backup / name).open("rb") as stream:
                check(hashlib.file_digest(stream, "sha256").hexdigest() == data["sha256"][name],
                      f"备份内容变化 {job.backup / name}")
    for name, identity in reversed(entries.items()):
        path, copy = job.backup / name, job.target / name
        if identity is None:
            path.rmdir()
            continue
        check(fingerprint(path) == identity and fingerprint(copy) == current[name],
              f"文件变化，保留备份 {path}")
        path.unlink()
    job.backup.rmdir()


def move(job, entries):
    if is_link(job):
        if os.path.lexists(job.backup):
            release_backup(job, resume=True)
        return
    check(not os.path.lexists(job.backup), f"存在待核验备份 {job.backup}")
    ordinary(job.receipt)
    job.receipt.parent.mkdir(parents=True, exist_ok=True)
    with protect_downloads(job.source, entries):
        hashes, verified = transfer(job.source, job.target, entries, ceb=job.source.name == "CEB")
    link = job.source.with_name(".link-" + uuid.uuid4().hex)
    junction(link, job.target)
    try:
        receipt = dict(source=str(job.source), target=str(job.target), source_id=job.source.stat().st_ino,
                       files=entries, verified=verified, sha256=hashes)
        temp = job.receipt.with_name(".receipt-" + uuid.uuid4().hex)
        with temp.open("x", encoding="utf-8") as output:
            json.dump(receipt, output, ensure_ascii=False)
            output.flush()
            os.fsync(output.fileno())
        temp.replace(job.receipt)
        job.source.rename(job.backup)
        try:
            check(scan(job.backup) == entries, f"源目录变化 {job.backup}")
            link.rename(job.source)
            check(is_link(job), f"切换目录联接失败 {job.source}")
        except BaseException:
            if is_link(job):
                job.source.rmdir()
            job.backup.rename(job.source)
            raise
    finally:
        if link.is_junction():
            link.rmdir()
    release_backup(job)


def restore(job, entries):
    """Restore the physical source directory, keeping the destination copy untouched."""
    if not is_link(job):
        return
    check(not os.path.lexists(job.backup), f"请先执行 --move 核验迁移备份 {job.backup}")
    check(not os.path.lexists(job.parked), f"恢复路径已占用 {job.parked}")
    with protect_downloads(job.target, entries):
        transfer(job.target, job.restored, entries, ceb=job.source.name == "CEB")
    check(is_link(job), f"联接发生变化 {job.source}")
    job.source.rename(job.parked)
    try:
        job.restored.rename(job.source)
    except BaseException:
        job.parked.rename(job.source)
        raise
    job.parked.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true", help="只读盘点")
    group.add_argument("--move", action="store_true", help="校验并迁移，原路径保留目录联接")
    group.add_argument("--restore", action="store_true", help="复制恢复原目录，保留目标盘副本")
    args = parser.parse_args()
    check(os.name == "nt" and sys.version_info >= (3, 12), "请使用 Windows Python 3.12 以上版本")
    if args.move or args.restore:
        if not os.environ.get("TINGJIAN_DATABASE") or not os.environ.get("TINGJIAN_CEB_SOURCE"):
            parser.error("请通过 TINGJIAN_DATABASE 与 TINGJIAN_CEB_SOURCE 指定数据目录及原始 CEB 归档目录")
        target = DATABASE.resolve()
        for job in datasets():
            source = job.source.absolute()
            if source.is_relative_to(target) or target.is_relative_to(source):
                parser.error("目标根目录与源目录须彼此独立")
        ordinary(DATABASE)
        with transaction():
            execute(args)
    else:
        execute(args)


def execute(args):
    work = []
    for job in datasets():
        if args.move or args.restore:
            recover_interrupted(job)
        linked = is_link(job)
        base = job.target if linked else job.source
        entries = scan(base)
        check(bytes_total(entries) > 0, f"数据目录为空 {base}")
        if job.source.name == "CEB":
            check(ARCHIVE in entries and set(entries) <= {ARCHIVE, ARCHIVE + ".download.lock", ARCHIVE + ".part"},
                  f"CEB 文件清单已变化，请检查 {base}")
        print(f"{job.source}  →  {job.target}   {'已联接' if linked else '本地'}  "
              f"{sum(x is not None for x in entries.values()):,} 个文件，{bytes_total(entries):,} 字节", flush=True)
        if (args.move and (not linked or job.backup.exists())) or (args.restore and linked):
            work.append((job, entries))
    if not work:
        return
    for job, entries in work:
        ordinary(job.target)
        with protect_downloads(job.target if is_link(job) else job.source, entries):
            if args.move and not is_link(job):
                probe = job.source.with_name(".junction-check-" + uuid.uuid4().hex)
                junction(probe, DATABASE)
                probe.rmdir()
    for job, entries in work:
        print(f"开始处理 {job.source}", flush=True)
        (move if args.move else restore)(job, entries)
        print(f"已完成 {job.source}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, KeyboardInterrupt) as error:
        print(f"操作暂停。{error}\n确认磁盘和文件占用情况后，可用原命令继续。", file=sys.stderr)
        sys.exit(1)
