# mobile-vision-on-device

I fine-tuned MobileNetV3-Large on the Oxford-IIIT Pets dataset (37 classes) and converted it to TFLite in fp32, fp16 and int8.
Then I measured the accuracy of each version and its speed on a real Android phone.

## Main results

Accuracy is top-1 on the Oxford-IIIT Pets test split (3669 images). Latency is the median of 50 runs on the phone, in milliseconds.

| Model | Top-1 accuracy | Size (MB) | CPU 1 thread | CPU 2 threads | CPU 4 threads | GPU |
|---|---|---|---|---|---|---|
| pytorch | 91.41% | 17.21 | - | - | - | - |
| fp32 | 91.41% | 17.09 | 17.98 | 10.88 | 10.72 | 10.16 |
| fp16 | 91.44% | 8.68 | 26.26 * | not run | 152.15 * | 10.14 |
| int8 | 88.63% | 4.89 | 10.12 | **6.19** | 12.37 | 10.93 |

\* Not comparable. XNNPACK fails on the fp16 model, so these CPU runs used the slower built-in TFLite kernels (`--use_xnnpack=false`). See Limitations.

The pytorch size is the size of the saved checkpoint file. The pytorch model was not run on the phone.

Full numbers (average, median, std, init time, peak memory) are in `benchmarks/phone_results.csv`. Accuracy and size are in `results/results_accuracy.csv`.

## Phone used

- OnePlus Nord CE 3 Lite 5G (model CPH2467)
- Qualcomm Snapdragon 695 (SM6375)
- Android 15

## Key findings

- int8 on 2 CPU threads is the fastest setup: 6.19 ms median. The int8 file is 3.5x smaller than fp32 and about 2.8 points lower in accuracy (88.63% vs 91.41%).
- For int8, 2 threads (6.19 ms) is about 2x faster than 4 threads (12.37 ms). For fp32, 2 and 4 threads are about the same (10.88 ms vs 10.72 ms). This fits with the chip having only 2 fast cores, but I did not test that directly.
- The GPU does not help much here. For fp32 it is only about 0.6 ms faster than CPU with 4 threads, and for int8 it is slower than the CPU. It also adds about 1.4 to 1.6 s of startup time and uses about 2x the memory of the CPU runs for fp32 and fp16 (about 3.5x for int8).
- fp16 costs nothing in accuracy (91.44% vs 91.41%) and makes the file about half the size.

## How it was done

**Dataset.** Oxford-IIIT Pets from torchvision, 37 cat and dog breeds. The `trainval` split is used for training and the `test` split for testing.

**Model.** `mobilenetv3_large_100` from timm, pretrained on ImageNet. The classifier is replaced with a new 37-class layer.

**Training settings.**

- 20 epochs, batch size 64, input size 224
- AdamW, learning rate 1e-3, weight decay 0.05
- Cosine learning rate schedule, updated every iteration
- Cross entropy loss with label smoothing 0.1
- Mixed precision (AMP) on GPU, seed 42
- Train augmentation: RandomResizedCrop(224) and horizontal flip
- Test transform: Resize(256), CenterCrop(224)
- ImageNet mean and std normalization
- The checkpoint with the best test accuracy is kept (epoch 18, 91.41%)

The training log for every epoch is in `results/mnv3_large_pets_log.csv`.

**Conversion and quantization.**

1. **fp32:** the PyTorch model is exported to TFLite with `litert-torch` (the new name of `ai-edge-torch`). The input is one NCHW image of shape 1x3x224x224.
2. **fp16:** made from the fp32 `.tflite` file with AI Edge Quantizer. Weights are stored as float16 and the math still runs in float32.
3. **int8:** made from the fp32 `.tflite` file with AI Edge Quantizer, using 200 calibration images from the training set (with the test transform). The int8 model is full integer quantization (int8 weights and activations). Its input is int8 with scale 0.017376 and zero point -11, so a phone app has to quantize the image before passing it in.

All TFLite models were tested on the full test set with the LiteRT interpreter on CPU, one image at a time.

**Phone benchmark.** The official prebuilt `benchmark_model` binary for android_aarch64 was run through adb with 5 warmup runs and 50 timed runs, and a 20 second rest between runs so the phone could cool down. Every model was tested on CPU with 1, 2 and 4 threads, and on GPU (`--use_gpu=true`). The raw output of every run is in `benchmarks/raw/`.

## How to reproduce

**1. Train, convert and evaluate.** Use one of the notebooks on a GPU runtime:

- Colab: `notebooks/mobile_vision_on_device.ipynb`. Set `DEBUG = False` and run all cells. Outputs go to `/content/outputs`, and a zip is downloaded at the end. This folder is wiped when the runtime resets, so do everything in one session.
- Kaggle: `notebooks/mobile_vision_on_device_kaggle.ipynb`. Turn on the GPU accelerator and Internet access, then run all cells (`DEBUG = False` is already set). Outputs go to `/kaggle/working/outputs`.

**2. Benchmark on a phone.** You need `adb` and an Android phone with USB debugging on.

Download the benchmark binary into `tools/`:

```
mkdir tools
curl -L -o tools/android_aarch64_benchmark_model https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model
```

Put the three `.tflite` files in `models/`, then run:

```
python scripts/run_phone_benchmark.py --serial <your device serial> --outputs_dir "<folder with the extracted outputs zip>"
```

Use `adb devices` to find the serial. The script pushes the models, runs every model with every setting, saves the raw logs in `benchmarks/raw/`, copies the two CSV files from the outputs folder into `results/` and writes `benchmarks/phone_results.csv`. It takes a few minutes because of the 20 second rests.

## Limitations

- There is no separate validation split. The best epoch was picked using test accuracy, so 91.41% is a bit optimistic. The last epoch (epoch 20) got 91.31%.
- XNNPACK fails on the fp16 model on CPU (`failed to delegate DEPTHWISE_CONV_2D node #6`). The fp16 CPU runs used the slow fallback kernels, so those numbers do not show what fp16 can really do on CPU. The fp16 model was also not run with 2 threads.
- For int8, only 105 of 126 ops ran on XNNPACK (the same in the 1, 2 and 4 thread runs). The log does not say which ops were left out. They are likely the 21 HARD_SWISH ops, since the model has exactly 21 of them. These ops ran on slower kernels, so int8 could probably be faster.
- All results are from one phone only. Other phones, especially ones with a different CPU layout, may give different results.

## Repo structure

```
mobile-vision-on-device/
├── notebooks/
│   ├── mobile_vision_on_device.ipynb         # Colab: train, convert, evaluate
│   └── mobile_vision_on_device_kaggle.ipynb  # same, for Kaggle
├── scripts/
│   └── run_phone_benchmark.py                # phone benchmark with adb
├── results/
│   ├── results_accuracy.csv                  # accuracy and size per model
│   └── mnv3_large_pets_log.csv               # training log
├── benchmarks/
│   ├── phone_results.csv                     # phone speed and memory
│   └── raw/                                  # raw benchmark_model output
├── models/                                   # .tflite files (not in git)
└── tools/                                    # benchmark binary (not in git)
```

## Model files

The `.tflite` files are not stored in git. They will be available in GitHub Releases.

## Tools

I used Claude Code as a coding assistant to help write the notebooks, the benchmark script and this README. I planned the experiments, ran the training and the phone tests, and checked every result against the raw files.

## License

MIT. See `LICENSE`.
