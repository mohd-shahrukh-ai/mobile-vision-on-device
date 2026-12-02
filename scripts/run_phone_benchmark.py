# Benchmark the 3 TFLite models on an Android phone with benchmark_model.
# Steps: push models, run CPU 1 thread / CPU 4 threads / GPU for each model,
# save raw logs, copy accuracy CSVs, and write benchmarks/phone_results.csv.
#
# Usage:
#   python scripts/run_phone_benchmark.py --serial 48ac83db --outputs_dir "C:/Users/me/Downloads/outputs (1)"
#
# You need adb on PATH and the binary in tools/android_aarch64_benchmark_model. Download it from:
# https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model

import argparse
import csv
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "tools" / "android_aarch64_benchmark_model"
MODELS = ["mnv3_large_pets_fp32", "mnv3_large_pets_fp16", "mnv3_large_pets_int8"]
PHONE_DIR = "/data/local/tmp"

# (backend name, threads, extra flags)
SETTINGS = [
    ("cpu", 1, ["--num_threads=1"]),
    ("cpu", 2, ["--num_threads=2"]),
    ("cpu", 4, ["--num_threads=4"]),
    ("gpu", "", ["--use_gpu=true"]),
]


def adb(serial, *args):
    # run one adb command and return its text output (stdout + stderr)
    result = subprocess.run(["adb", "-s", serial, *args], capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    return result.stdout + result.stderr


def parse_output(text):
    # pull the numbers we need out of the benchmark_model log
    row = {"avg_ms": "", "median_ms": "", "std_ms": "", "init_ms": "", "memory_mb": "", "status": "failed"}

    # the last "count=... avg=... std=... median=..." line is the real run (the first one is warmup), values in us
    runs = re.findall(r"count=\d+ .*?avg=([\d.e+]+) std=([\d.e+]+).*?median=([\d.e+]+)", text)
    if runs:
        row["avg_ms"] = round(float(runs[-1][0]) / 1000, 2)
        row["std_ms"] = round(float(runs[-1][1]) / 1000, 2)
        row["median_ms"] = round(float(runs[-1][2]) / 1000, 2)
        row["status"] = "ok"

    init = re.search(r"Inference timings in us: Init: ([\d.e+]+)", text)
    if init:
        row["init_ms"] = round(float(init.group(1)) / 1000, 2)

    # peak memory is best, otherwise use the overall memory delta
    peak = re.search(r"Overall peak memory footprint \(MB\) via periodic monitoring: ([\d.]+)", text)
    overall = re.search(r"overall=([\d.]+)", text)
    if peak:
        row["memory_mb"] = round(float(peak.group(1)), 2)
    elif overall:
        row["memory_mb"] = round(float(overall.group(1)), 2)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", default="48ac83db")
    parser.add_argument("--outputs_dir", default=str(Path.home() / "Downloads" / "outputs (1)"))
    parser.add_argument("--num_runs", type=int, default=50)
    parser.add_argument("--warmup_runs", type=int, default=5)
    parser.add_argument("--cooldown", type=int, default=20, help="seconds to wait between runs")
    args = parser.parse_args()

    raw_dir = ROOT / "benchmarks" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # step 3: push the binary and the models to the phone
    print(adb(args.serial, "push", str(BINARY), PHONE_DIR + "/benchmark_model").strip())
    adb(args.serial, "shell", "chmod", "+x", PHONE_DIR + "/benchmark_model")
    for name in MODELS:
        print(adb(args.serial, "push", str(ROOT / "models" / (name + ".tflite")), PHONE_DIR + "/").strip())

    # step 4 and 5: run every model with every setting and save the raw output
    rows = []
    first = True
    for name in MODELS:
        for backend, threads, flags in SETTINGS:
            if not first:
                time.sleep(args.cooldown)  # let the phone cool down
            first = False

            cmd = [PHONE_DIR + "/benchmark_model",
                   "--graph=" + PHONE_DIR + "/" + name + ".tflite",
                   "--warmup_runs=" + str(args.warmup_runs),
                   "--num_runs=" + str(args.num_runs),
                   "--min_secs=0",  # stop after exactly num_runs
                   "--report_peak_memory_footprint=true"] + flags
            print("running", name, backend, threads)
            text = adb(args.serial, "shell", " ".join(cmd))

            tag = backend + (str(threads) + "t" if threads else "")
            (raw_dir / (name + "_" + tag + ".txt")).write_text(text, encoding="utf-8")

            row = parse_output(text)

            # XNNPACK in this binary fails on the fp16 model, so retry CPU without XNNPACK
            if backend == "cpu" and row["status"] == "failed":
                time.sleep(args.cooldown)
                print("  XNNPACK failed, retrying with --use_xnnpack=false")
                text = adb(args.serial, "shell", " ".join(cmd + ["--use_xnnpack=false"]))
                (raw_dir / (name + "_" + tag + "_noxnnpack.txt")).write_text(text, encoding="utf-8")
                row = parse_output(text)
                if row["status"] == "ok":
                    row["status"] = "ok (no xnnpack)"

            # GPU can fall back to CPU without failing, so check the delegate really ran
            if backend == "gpu" and row["status"] == "ok" and "with delegate" not in text:
                row["status"] = "gpu not applied"
            print("  ", row)
            rows.append({"model": name.split("_")[-1], "backend": backend, "threads": threads, **row})

    # step 6: copy the accuracy and training log CSVs into results/
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    for f in ["results_accuracy.csv", "mnv3_large_pets_log.csv"]:
        shutil.copy(Path(args.outputs_dir) / f, results_dir / f)

    # step 7: write the summary CSV
    out = ROOT / "benchmarks" / "phone_results.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "backend", "threads", "avg_ms", "median_ms", "std_ms",
                                               "init_ms", "memory_mb", "status"])
        writer.writeheader()
        writer.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()
