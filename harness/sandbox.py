"""Sandbox por lista de permissão: o processo vê o sistema (/usr) e SOMENTE o que for montado.

A versão anterior montava o disco inteiro somente leitura e escondia alguns diretórios; a pasta
pessoal (REPL) e os discos do Windows em /mnt (REPL e solver) continuavam legíveis.
"""
import subprocess
import tempfile


def base():
    return ["bwrap", "--unshare-all", "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--ro-bind-try", "/etc/alternatives", "/etc/alternatives", "--ro-bind-try", "/etc/ld.so.cache",
            "/etc/ld.so.cache", "--proc", "/proc", "--dev", "/dev", "--size", str(512 << 20), "--tmpfs", "/tmp"]


def limits(memory_gb=4, file_mb=128, cpu_s=None):
    """Prefixo que limita o que um processo não confiável consome (herdado pelo bwrap e filhos)."""
    cmd = ["prlimit", f"--as={memory_gb << 30}", f"--fsize={file_mb << 20}", "--core=0"]
    return cmd + ([f"--cpu={int(cpu_s)}"] if cpu_s else []) + ["--"]


def run(cmd, timeout):
    """Executa capturando a saída em arquivos (sujeitos a --fsize), nunca em memória sem limite."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        code = subprocess.run(cmd, stdout=out, stderr=err, timeout=timeout).returncode
        texts = []
        for f, cap in ((out, 4 << 20), (err, 64 << 10)):
            size = f.seek(0, 2)
            f.seek(max(0, size - cap))
            texts.append(f.read().decode(errors="replace"))
    return code, texts[0], texts[1]
