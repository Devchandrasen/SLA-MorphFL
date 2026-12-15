# SLA-MorphFL

Code for hierarchical federated learning with class coverage, target matching and admission under communication and modelled energy limits. Version `v10.0.0` adds a separate controlled test of client admission, assignment and waiting time. The previous release remains at `v9.0.0`.

| Experiment | Location | Validation runs | Final runs |
| --- | --- | ---: | ---: |
| Ranked prefixes and link recovery | Repository root | 168 | 2,100 |
| Energy completion and quadratic target matching | `completion/` | 336 | 640 |
| Admission rules, congestion and age weighting | `admission/` | 0 | 100 |

The experiments use CIFAR 10, WISDM and UCI HAR. They share test populations. A seed identifies a training trajectory, not an independent group of people. Each experiment has its own controller, manifests and source checks. Keep the directory layout intact because the completion checks read the original controller.

## Quick checks

Use Python 3.11 or 3.12. The first command needs only the standard library. It checks the two sets of 13 scientific files, the protocol and manifest identities, and all 3,244 case IDs against the recorded partition hashes. The remaining commands use the packages in `requirements.txt`. Install a CUDA build of PyTorch 2.8.0 for training.

```sh
python verify_release.py
python -m pip install -r requirements.txt
python -m unittest test_admission_v8 test_coverage test_batched_objectives test_integrity
python completion/test_completion.py
```

CUDA specific tests are skipped on a CPU installation. The completion test covers the empty prefix case, feasible matching, capacity and energy limits, the byte budget, the quadratic comparator and the original controller with completion switched off.

## Prepare the data

From a clean checkout, run the following commands. The first command downloads the official archives, constructs the client partitions and validates the inputs. The second repeats the local checks without downloading data.

```sh
python prepare_inputs.py
python verify_release.py --prepared
```

For offline preparation, put the original archives in the root `data/` directory with these names before running the first command. The scripts check their SHA256 values. Dataset terms remain with the providers.

| Provider | Local archive name |
| --- | --- |
| [CIFAR 10](https://www.cs.toronto.edu/~kriz/cifar.html) | `cifar-10-python.tar.gz` |
| [WISDM activity recognition](https://www.cis.fordham.edu/wisdm/dataset.php) | `WISDM_ar_v1.1.tar.gz` |
| [UCI Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K) | `uci_har_official.zip` |

The preparation script refuses to overwrite existing prepared data. It checks ten array hashes and the 142 partitions required by the manifests. The arrays are shared by hard link when possible. Treat them as read only. The `config/` directory contains the original audit metadata. The security profiles provide the recorded communication cost calibration.

## Run the experiments

These are full CUDA workloads. Run from the repository root in a Linux shell with a suitable GPU and space for checkpoints and event logs. Use the supplied manifests to keep the configurations fixed. The examples use one worker per stage. Each worker skips completed cases and records any failures locally. Resolve failures before continuing. Run Python with assertions enabled.

### Prefix benchmark

```sh
SLA_MANIFEST=tuning_manifest.json python worker.py --identity prefix_validation
python tuning_protocol.py --select
SLA_MANIFEST=study_manifest.json python worker.py --identity prefix_final
python cluster_analysis.py
python verify_cluster.py
```

### Energy completion

The initial state diagnosis reads the prefix benchmark logs for five CIFAR runs at 12 J. Run the prefix benchmark before this diagnosis.

```sh
SLA_MANIFEST=v9_validation_manifest.json python completion/worker.py --identity completion_validation
python completion/protocol_v9.py select
SLA_MANIFEST=v9_final_manifest.json python completion/worker.py --identity completion_final
python completion/diagnose_v8_energy.py
python completion/audit_v9.py
python completion/analyse_v9.py --audited
python completion/verify_v9_checkpoints.py
```

Validation selection writes `selected_protocol.json` and `completion/v9_selected_protocol.json`. The final manifests already contain the original selected settings. Check any difference in selection before interpreting a new run. Timing measurements can vary with hardware. The separate secondary analysis is tied to the original record hashes and participation histories.

### Admission rules and capacity tests

Run the following from the repository root. The first command checks the added source and the 100 case identities without data. The remaining commands require the prepared data from the earlier step. The worker trains the models. The last three commands use its checkpoints or event records. Run on Linux with a CUDA GPU for training and fresh inference.

    python admission/check_design.py
    python admission/prepare.py
    python admission/scheduler.py
    python admission/stress_summary.py
    python admission/worker.py --identity local
    python admission/audit.py
    python admission/fresh.py
    python admission/replay.py

The assignment simulation uses 1,440 graphs. The four budget checks on a graph reuse its assignment. The stress results are distinct from training. Run the worker on the same GPU family to compare deterministic checkpoint predictions. A single worker may take several hours. The separate decision replay checks alternative choices on the recorded histories of the new runs. Create the logs directory inside admission before using the PBS examples. The PBS examples retain the experimental allocation settings and require compatible site configuration. The Python entry points can run independently of PBS.

Run python admission/summarise.py after the completion and admission experiments to compare against the 50 corresponding reference runs. This requires both sets of result folders and the 20 fresh checks. All 100 additional runs are exploratory. The parent learning settings and data roles are unchanged.

## Verify saved outcomes without training

For the combined numerical resource, extract the ZIP to a separate empty directory and run python verify_resource.py from that directory. It contains the recorded inputs, summaries, checksums and an independent numerical check. Use the instructions below only with the original v9 archive.

### Archived v9 inputs and outcomes

The repository contains code and configuration files. Raw data, output archives, checkpoints and logs are stored separately. If the companion evidence archive is available locally, pass its path directly. Keep it outside the checkout.

```sh
python verify_saved_results.py /path/to/ESM_1_Code_and_Numerical_Evidence.zip
```

This command checks the sealed archive digest, recomputes the completion metrics and validation choices and checks 76,800 final windows and 13 registered contrasts. It writes `verification/independent_numerical_check.json`. It does not train models or re-evaluate checkpoints.

To reuse the archived partitions in a fresh checkout, run `python prepare_inputs.py --evidence /path/to/ESM_1_Code_and_Numerical_Evidence.zip` in place of the normal preparation command. This option reads only the required partition files from the verified evidence. The benchmark archives are still needed to rebuild the arrays.

## Source layout

* `control.py`, `network.py`, `wire.py` and `sampling.py` implement admission, link simulation, communication costs and client sampling.
* `study.py`, `learning.py`, `models.py`, `aggregate.py` and `adaptive_async.py` implement the training and aggregation paths.
* `completion/control.py` implements the quadratic target score and the minimum energy matching step.
* `completion/audit_v9.py` and `completion/analyse_v9.py` check the event records and compute the paired comparisons.

The scientific source files retain their original bytes. The worker entry points run experiments only. The numerical helpers exclude document generation. Git line ending conversion is disabled because the study hashes the source bytes.
