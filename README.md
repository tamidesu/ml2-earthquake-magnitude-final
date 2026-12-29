# Causal Neural Network for Early Earthquake Magnitude Forecasting from the First Seconds of the P-wave, with Calibrated Uncertainty and Cost-Based Alert Timing

**How much can the first 3 seconds tell us?**

Machine Learning 2 final project by Berkinbay Abdigappar and Alzhan Temirlan, group IT2-2307.

We used the first 1, 2 or 3 seconds of a P-wave at one station to estimate earthquake magnitude.
We trained on STEAD. We tested on stations and earthquakes the models had never seen. We also tested on the QZ network in Kazakhstan.

[Report](../report/report.pdf) · [PowerPoint](../report/defense.pptx) · [Slides as PDF](../report/defense.pdf)

## What we found

The table shows the mean absolute error (MAE) after 3 seconds. A smaller number means a better estimate.

| Model | STEAD test (4,853 records) | QZ mb (214 records) |
|---|---:|---:|
| B0 (median for each scale) | 0.377 | 0.447 |
| B1 (linear regression) | 0.277 | 0.413 |
| B2 (gradient boosting) | 0.259 | 0.397 |
| CNN (average of five runs) | 0.260 | 0.348 |

- On STEAD, the CNN and B2 gave almost the same result. The CNN error fell from 0.282 at 1 second to 0.262 at 2 seconds. At 3 seconds it was 0.260.
- On QZ, all four models gave low values on average. We used 125 records from before 2025 to find a correction. On the 89 later records, it cut the CNN error from 0.318 to 0.237.
- The CNN often gave low values for large earthquakes. Its 90% range covered only 27% of the 19 STEAD test records with magnitude 5 or more.
- We tested a rule that decides after each second to give an alert for magnitude 4.5 or more, or to wait. Its average cost was 0.0178 per STEAD test record. Always deciding at 2 seconds cost 0.0180, and at 3 seconds 0.0197. The gain over 2 seconds is not proven. The costs are examples, not measurements.

"Causal" means that an estimate after 1, 2 or 3 seconds uses no later samples.

**This demo is for study only.** The report explains why it cannot be used for earthquake warnings.

## View the results

The notebooks include the plots and tables. You can read them without downloading the waveforms.

[Data and split](notebooks/01_data.ipynb) · [Simple models](notebooks/02_baselines.ipynb) · [CNN](notebooks/03_cnn.ipynb) · [Final test](notebooks/04_final_evaluation.ipynb) · [Extra tests](notebooks/05_experiments.ipynb)

See the full tables for the [STEAD test](results/final_test_main.csv), [QZ test](results/final_qz_mb_main.csv), [QZ correction](results/qz_adaptation.csv) and [alert timing](results/alert_timing_final.csv).

## Try the demo

[Open the live demo](https://ml2-pwave.onrender.com) and choose a record. Use **Share demo** to show the QR code.
The free service can take about a minute to start after 15 minutes of inactivity.

### Run it locally

On Windows, install Python 3.12 with the Python launcher (`py`). Open PowerShell in the project folder. The saved models and six examples are included. You need no GPU or waveform download.

```powershell
py -3.12 -m venv .venv
$mlPython = ".\.venv\Scripts\python.exe"
& $mlPython -m pip install -r requirements.txt
& $mlPython -m pytest -q
& $mlPython -m uvicorn api:app --app-dir src --port 8000
```

Open [the demo](http://127.0.0.1:8000/) and choose a record. The page shows the estimate and a 90% range after each second. The demo uses the CNN from the first run (seed 0). The table shows the average of five runs. Press Ctrl+C to stop it.

[API docs](http://127.0.0.1:8000/docs) · [Examples](http://127.0.0.1:8000/examples) · [Health check](http://127.0.0.1:8000/health)

If you use Docker, you can run the demo with these two commands. Start Docker first.

```powershell
docker.exe build -t magnitude-demo .
docker.exe run --rm -p 127.0.0.1:8000:8000 magnitude-demo
```

## Run the experiments again

Use a new folder so the saved results stay safe. The scoring scripts stop if the predictions already exist. A full run takes hours and needs internet access. Our data folder used about 750 MB. The source data can change, so a new run may give different results.

Run the blocks below in order in one PowerShell window. Stop if a command fails.

### 1. Make a fresh copy

Start in the project folder. If `..\ml2-run` already exists, use a different name in all five lines.

```powershell
New-Item -ItemType Directory -Path ..\ml2-run
Copy-Item -Path src, notebooks, tests, pytest.ini, requirements*.txt -Destination ..\ml2-run -Recurse
New-Item -ItemType Directory -Path ..\ml2-run\annotations, ..\ml2-run\results\figures
Copy-Item annotations\qz_corrections.csv ..\ml2-run\annotations
Set-Location ..\ml2-run
py -3.12 -m venv .venv
$mlPython = ".\.venv\Scripts\python.exe"
& $mlPython -m pip install -r requirements.txt
```

### 2. Get the data and split it

The scripts download STEAD and QZ data into `data/raw/`. The QZ script uses [six changes to P-wave times](annotations/qz_corrections.csv). These changes still need a human check.

```powershell
& $mlPython src/select_stead.py
& $mlPython src/download_stead.py
& $mlPython src/select_qz.py
& $mlPython src/download_qz.py
& $mlPython src/pick_qz.py
& $mlPython src/check_amplitudes.py
& $mlPython src/split.py
```

### 3. Train and test the models

The first commands train the models and compare them on validation data. The `rehearsal` step saves validation predictions for later checks. The `final` step scores the STEAD test set and QZ.

```powershell
& $mlPython src/baselines.py
& $mlPython src/repeated_splits.py
& $mlPython src/distance_reference.py
& $mlPython src/cnn_experiments.py prepare
& $mlPython src/cnn_experiments.py tune
& $mlPython src/cnn_experiments.py train
& $mlPython src/compare_cnn.py
& $mlPython src/final_test.py rehearsal
& $mlPython src/final_test.py final
& $mlPython src/final_tables.py
```

### 4. Run the extra tests

These commands check the inputs, the P-wave time, the QZ correction, other models and the alert timing. They also rebuild the demo and run the notebooks in your new folder.

```powershell
& $mlPython src/ablation.py
& $mlPython src/pick_shift.py
& $mlPython src/adapt_qz.py
& $mlPython src/fine_tune_qz.py tune
& $mlPython src/fine_tune_qz.py score
& $mlPython src/few_earthquakes_qz.py
& $mlPython src/compare_networks.py tune GRU
& $mlPython src/compare_networks.py train GRU
& $mlPython src/compare_networks.py tune attention
& $mlPython src/compare_networks.py train attention
& $mlPython src/compare_networks.py compare
& $mlPython src/weighted_training.py train
& $mlPython src/weighted_training.py compare
& $mlPython src/learning_curve.py train
& $mlPython src/learning_curve.py compare
& $mlPython src/learning_curve.py finer
& $mlPython src/prediction_intervals.py
& $mlPython src/alert_timing.py validation
& $mlPython src/alert_timing.py final
& $mlPython src/prepare_demo.py
& $mlPython -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/*.ipynb
& $mlPython -m pytest -q
```

## Data sources

- **STEAD** — Mousavi et al. (2019), [STanford EArthquake Dataset](https://doi.org/10.1109/ACCESS.2019.2947848). We used the SeisBench mirror.
- **QZ** — [QZ network](https://doi.org/10.7914/SN/QZ). We used waves from EarthScope and event data from EMSC.
- **Sensor settings** — EarthScope, SCEDC and NCEDC station services.
