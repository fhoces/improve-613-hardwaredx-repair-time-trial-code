# Improvement of "HardwareDx: A Foundational Graph Model System for Datacenter Machine Repairs" (Wen, Markowitz, Gu and others)

arXiv 2611.23398, version 1, 17 November 2026 (NeurIPS 2026).

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, for the step that makes the paper's main number, the percent fall in mean time to repair in its live trial on H100 and TPU
machines (Table 1), with its standard error. The code was tested on made-up files only and has never run on the firm's records, which are private.
It gives no number of the study. Everything is in `improved/`. It holds none of the authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://arxiv.org/abs/2611.23398. The authors published no code and no data. Section 2 of the report lists the places searched.
- **Repair records of the trial** (events of each repair window and the arm of each machine): private to the firm that ran the trial; the paper
  says they cannot be released. `improved/inputs/README.txt` describes the two files the code expects.

## Running

Python 3 with pandas and numpy. From `improved/`:

    python3 test/run_tests.py <empty folder>      # made-up files, tests and planted errors; ends with "ALL PASSED"
    python3 code/run_all.py <folder with events.tsv and assignment.tsv> --targets test/targets.tsv   # on the records, for their holder
