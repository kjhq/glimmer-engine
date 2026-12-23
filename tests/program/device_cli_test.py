"""CPU CLI checks for basalt-device argument parsing."""
import subprocess
import sys


def main(device):
    def run(*args):
        return subprocess.run([device, *args], capture_output=True, text=True)

    r = run("--help")
    assert r.returncode == 0, r.stderr
    for flag in ("--selftest", "--list-devices", "--link-rates", "--integrated"):
        assert flag in r.stdout, (flag, r.stdout)

    for bad in ("--no-such-flag", "stray"):
        r = run(bad)
        assert r.returncode == 2, (bad, r.returncode, r.stdout, r.stderr)
        assert r.stderr.strip(), (bad, "expected error message on stderr")


if __name__ == "__main__":
    main(*sys.argv[1:])
