"""Entry point of the sports tournament scheduler.

    python src/main.py                 start the graphical user interface
    python src/main.py cli <args>      use the command-line interface instead, e.g.
    python src/main.py cli run --n 12 --algo ma --out results/runs/demo
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "cli":
        from tsched.cli import main as cli_main
        cli_main(sys.argv[2:])
    else:
        try:
            from tsched.gui import main as gui_main
        except ImportError as e:
            sys.exit(f"The GUI needs Tkinter, numpy and matplotlib ({e}). "
                     "Install them with: pip install -r requirements.txt")
        gui_main()


if __name__ == "__main__":
    main()
