# Windows compatibility

Windows 11 with Python 3.12.4 ran both solvers with every selection method (ten short runs). See windows_solver_smoke.txt. The batch launcher reached dependency installation, where pip could not resolve the package index. The Windows unit and GUI suites did not start. The existing full-suite results are from Linux.

| Check | Finding |
|---|---|
| Dependencies | numpy and matplotlib have Windows wheels; tkinter ships with the python.org installer |
| Python version | 3.11 or newer needed (tomllib) |
| File paths | pathlib throughout; no hard-coded separators or /tmp paths |
| OS-specific calls | none (no fork, signals or shell commands in src/) |
| Source encoding | all source files are ASCII |
| Text files written | written with the default encoding; content is ASCII, so cp1252 is safe |
| Threads | one worker thread plus a queue polled by the Tk main loop; no multiprocessing |
| Not assessable without a run | font sizes and window layout at Windows display scaling |

To turn this into a test result, run `setup_and_test_windows.bat` in the package folder.
It creates a virtual environment, runs the 91 unit tests and the 47-step GUI test, and
writes the logs to evidence\windows\.
