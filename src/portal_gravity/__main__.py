"""python -m portal_gravity {static|animate} [options]"""
import sys

from .cli import animate_main, static_main

if __name__ == "__main__":
    cmds = {"static": static_main, "animate": animate_main}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__)
        sys.exit(1)
    cmds[sys.argv[1]](sys.argv[2:])
