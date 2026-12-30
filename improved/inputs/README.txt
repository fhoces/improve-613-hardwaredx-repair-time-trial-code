No data are here. The repair records of the trial are private: the paper says they cannot be released for security and
confidentiality reasons (Appendix D). The code expects two tab-separated files in one folder:

events.tsv, one row per event of a repair window:
  window_id, machine_id, platform (H100 or TPU), event, time (ISO 8601, UTC), system
  event is one of: offline, test_start, test_end, diagnosis, manual_diagnosis, repair_start, repair_end,
  install_start, install_end, return_to_serving. system is the system that made a diagnosis (hardwaredx, rules or
  manual) on diagnosis rows and blank elsewhere.
assignment.tsv, one row per machine: machine_id, platform, arm (hardwaredx or rules).
columns.tsv (optional): their_name, our_name, to rename the holder's columns without changing the code.
action_plans.tsv (optional, decision rule only): component_type, step, action.

This layout is ours, written from the description of the repair loop in Section 2 and Section 4.1 of the paper.
