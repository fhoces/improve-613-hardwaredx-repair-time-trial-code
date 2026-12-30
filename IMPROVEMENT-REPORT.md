# Improvement report: code for the trial comparison of repair times in a study of a graph model for datacenter repairs

| | |
|---|---|
| Study | HardwareDx: A Foundational Graph Model System for Datacenter Machine Repairs |
| Authors | Yuanlin Wen, Elan Markowitz, Zubo Gu and others, 2026 |
| Version used | arXiv 2611.23398, version 1 of 17 November 2026 (accepted to NeurIPS 2026), https://arxiv.org/abs/2611.23398 |
| Census score before | 3 of 7: method described in detail; the firm published no code and says the repair records cannot be released |
| Census score after | 4 of 7: code for the step that makes the main number now exists; it cannot run on the firm's records, which are private; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Opus 5.5 (search, code and tests), under the census project's improvement protocol |
| Cost | 4.58 dollars at API list prices: 2.09 for the searches, the code and its checks and 2.49 for the second check and this repository |

## 1. Summary
The paper reports that in a live randomized trial its graph model cut the mean time to repair of datacenter machines by 18.3 percent (one standard error 7.6) on H100 GPU machines and by 16.1 percent (2.6) on TPU machines, against the earlier rules system (Table 1). No code or data were published, and the paper says the repair records cannot be released. This improvement adds Python code, written from the paper, that goes from repair records laid out as the paper describes the repair loop to the percent fall in mean time to repair and its standard error for each platform. **It has no result: it has never been run on the firm's records, and the made-up files it was tested on give no number of the paper.** The score moves from 3 to 4 because the code now exists, and for no other reason.

## 2. What the authors published
The paper only. Its appendix on limitations says that the telemetry, fault logs and repair records are proprietary and cannot be released, and that the live trial cannot be replayed; it points instead to the description of the model in the paper. Earlier searches (25 and 26 December 2026) found no code or data: the arXiv page and its source files, the NeurIPS poster page, GitHub, Hugging Face, the pages of two authors and press coverage. On 29 December 2026 six more requests found nothing new: three GitHub searches (the system's name, a description of the task, and the other name under which the work was listed), the DataCite index (which covers Zenodo, Dataverse and openICPSR), the arXiv record (version 1 is still the only version) and the NeurIPS poster page (no code, data or supplement link).

## 3. What was improved
`code/chain.py` holds the step that makes the main number. It reads two files: one row per event of a repair window (machine taken offline, test, diagnosis, repair, install, return to serving), and one row per machine with its arm of the trial. It checks that each window belongs to one machine and each machine to one arm, and stops otherwise. It computes the time to repair of each window as the paper defines it: the time in the test, diagnosis and repair loop until the machine returns to serving, with install time taken out. It then takes the mean in each arm, the percent fall of the HardwareDx mean against the rules mean, and the standard error, for H100 and TPU apart. Windows keep the arm of their machine even when a diagnosis fell back to the rules system or went to technicians, since the trial was randomized by machine.

`code/decide.py` holds the decision rule of Section 3.8: a component whose predicted probability of being faulty is above 0.5 gets the next action of its component type's repair plan. The plans are read from a file, since the paper prints only one example. The main number does not use this step.

`code/run_all.py` runs everything with one command and writes the results by platform and the checks. `code/settings.json` holds every choice the paper leaves open.

## 4. How it was checked
- A generator (`test/make_fake.py`) writes made-up records with the paper's sizes (225 H100 and 2,567 TPU windows, machines given to HardwareDx at 50 and 20 percent), several windows per machine, fallbacks to rules, manual diagnoses, reinstalls inside the loop, unfinished windows and effects that change from week to week. It also writes each window's true time to repair, summed from the pieces it drew rather than from the time stamps. The effects are drawn at random and have no relation to the printed numbers.
- For three made-up data sets the code gives the counts, the means by arm, the percent fall and its standard error of the generator's truth, computed apart in the test, with differences below one millionth.
- Nine planted errors each failed the tests: a repair counted in both arms (the code stops); time measured from the first test instead of the machine going offline; time measured to the last repair or the last test instead of the return to serving; install time not taken out; GPU and TPU pooled; a mean of weekly percent falls in place of the percent fall of the means; a standard deviation divided by n in place of n minus 1; the standard error of the treatment mean alone. Three faulty inputs each stopped the run: a window under machines of both arms, a machine listed in both arms, a window with no start. Two other readings (the fall against the treatment mean, windows with a fallback left out) also move the result and are reported apart. Each planted error was required to move the percent fall or its standard error itself, not only a count.
- The decision rule was checked on a made-up plan (a probability of exactly 0.5 is not faulty; the next untried action is chosen; an exhausted plan gives no action).
- The same tests and the same run were repeated from a clean copy of the files, with identical outputs.
- A second check by another agent wrote its own version of the step from the paper alone and got the same numbers on the made-up files, to six decimals. It planted three more errors in the switches that select windows (a trial period filtered on the end of a window instead of its start, windows sent to technicians counted as fallbacks, windows with one install kept when windows with an install are to be left out). They passed the first tests, so three tests were added: each of these switches must give the generator's truth restricted the same way. All three errors now fail. The main number on made-up files did not move.
- Nothing was checked against the firm's records, which are private.

## 5. What it does not do
It gives no number of the study. The graph model itself is not rebuilt: some of its input features are left out of the paper for reasons of intellectual property, its final settings are not singled out, and its training data are private. The repair plans by component type are not rebuilt, since the paper gives only one example. The quality assurance measure of Table 1 is not rebuilt, as the service level percentile behind it is not printed. The share of cases diagnosed automatically is not rebuilt. The layout of the records is ours, written from the paper's description of the repair loop; the firm's own files will have other names and may record events in another way.

## 6. Choices the paper does not state
All are switches in `code/settings.json`; their places in the paper are in `out/choices.tsv`.
- When a repair window starts: when the machine is taken offline (default), or at its first test.
- Unfinished windows, with no return to serving: left out (default), or cut at the end of the trial period.
- The trial period: all windows in the file (default), or given dates.
- Windows whose diagnosis fell back to the rules system: kept in their machine's arm (default), or left out.
- Install time: taken out of the window (default), the window left out, or kept.
- The formula of the percent fall: against the rules mean (default). The standard error combines the two stated standard errors of the means by the delta method (default), as the paper does not say how they were combined. Two other readings are switches: the standard error of the treatment mean alone over the rules mean, and the standard error of the difference of the two means over the rules mean. On made-up files each moves the H100 standard error by about 1.5 points.

## 7. How to get the data
The repair records belong to the firm that ran the trial and are not public (the paper's appendix on limitations). No data were obtained. The repository holds no data. `inputs/README.txt` describes the two files the code expects.

## 8. How to run it
From the folder `improved/`, with Python 3.11, pandas 2.2 and numpy 1.26.
- On records laid out as in `inputs/README.txt`: `python3 code/run_all.py <folder with events.tsv and assignment.tsv> --targets test/targets.tsv`
- Tests on made-up files: `python3 test/run_tests.py <empty folder>` (ends with "ALL PASSED").

## 9. Files
- `code/`: the chain, the decision rule, the runner and the settings.
- `test/`: the generator of made-up files, the tests with the planted errors, and the printed targets of the paper (used only to compare a result on the firm's records).
- `inputs/`: the layout of the expected files; no data.
- `out/`: the results and checks of the last run on made-up files (no number of the study), the test results and the list of choices.
- `log/frozen.txt`: the note written before any code ran, with every choice and the tests that must fail, and the lines added at the second check.
