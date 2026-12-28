"""Leitura de caminhos que um processo não confiável controla: nenhum atalho, em nenhum nível."""
import os
import stat
from pathlib import PurePosixPath


def read_bytes(base, rel, limit=64 << 20):
    """Conteúdo de base/rel. `base` é confiável; cada componente de `rel` é aberto com O_NOFOLLOW."""
    parts = PurePosixPath(rel).parts
    if not parts or any(p in ("..", "/") for p in parts):
        raise ValueError(f"caminho inválido: {rel}")
    fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for i, part in enumerate(parts):
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_DIRECTORY if i < len(parts) - 1 else 0)
            try:
                nxt = os.open(part, flags, dir_fd=fd)
            except OSError as exc:
                raise ValueError(f"não abri {rel}: {exc.strerror} (atalhos não são seguidos)") from None
            os.close(fd)
            fd = nxt
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError(f"não é um arquivo comum dentro do limite: {rel}")
        with os.fdopen(os.dup(fd), "rb") as f:
            return f.read(limit)
    finally:
        os.close(fd)
