# HardwareDx (Wen, Markowitz, Gu and others, 2026): code written from the paper

The report is [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

- `code/chain.py`: from repair-window events and the arm of each machine to the mean time to repair by arm, its percent fall and standard error, for H100 and TPU apart.
- `code/decide.py`: the decision rule of Section 3.8 (not used by the main number).
- `code/run_all.py`: one command for everything; `code/settings.json`: every choice the paper leaves open.
- `test/make_fake.py`: made-up records with the paper's sample sizes; `test/run_tests.py`: tests against the generator's truth, with planted errors.
- `inputs/README.txt`: the layout of the expected files. No data are here.
- `log/frozen.txt`: the note written before any code ran.
