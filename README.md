# Single-frame denoising for LED optoacoustic imaging

The goal is real-time denoising for LED optoacoustic imaging. Averaging repeated acquisitions reduces noise and requires waiting for multiple frames. This project tests whether a neural network can recover a usable image from a single noisy frame, using a 16-frame average as a benchmark for image quality.

**V2** is the project's second denoising approach. The model shown here, **V2a**, takes a noisy frame and two background maps. One map captures the average background intensity at each pixel. The other captures how much that intensity varies. A residual U-Net learns what to subtract from the noisy frame.

![Two held-out scan examples showing the noisy input and denoised output on a common intensity scale](demo/selected_comparison.png)

Examples D and F use real mouse scan reconstructions with simulated LED noise. The background maps summarize 100 simulated signal-free frames that share persistent acquisition artifacts with the noisy input. All four panels use the same 0–1 intensity scale.

## Run the demo

From the repository root, install the dependencies in a Python 3.12 environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For offline setup, prepare a directory of wheels for the target operating system, CPU architecture, and Python 3.12. On a matching machine with package-index access, run `python -m pip download --only-binary=:all: -r requirements.txt -d wheelhouse`. Copy that directory to the offline machine and install with `python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt` in the activated environment.

Run both demos with the included [model weights](weights/v2a.pth) and input bundles [D](demo/D_input.npz) and [F](demo/F_input.npz). The bundles contain the noisy frames and background maps. CPU inference requires only the files in this repository.

```bash
for example in D F; do
  python single_image_inference.py --image "demo/${example}_input.npz" --no-show
done
```

The denoised PNGs and predicted residual arrays appear in `results/`. To also save a side-by-side comparison for an individual run, add `--comparison results/D_comparison.png` and use the matching input bundle.

## How it was trained and evaluated

The model trains with automatically generated targets. For each noisy input, the dataset generator simulates 16 separate noisy frames from the same reference signal, averages them, and subtracts the background mean. The [model](model.py) uses a U-Net with squeeze-and-excitation blocks, which learn to reweight feature channels. A reconstruction loss encourages agreement with the training target, and a Sobel edge loss encourages the model to preserve edges.

Evaluation used 1,038 examples from a held-out source dataset under simulated LED noise. The reference was the signal before simulated noise was added. Higher peak signal-to-noise ratio (PSNR) indicates lower pixel error, while higher structural similarity (SSIM) indicates closer agreement in image structure.

| Image | Mean PSNR | Mean SSIM |
| --- | ---: | ---: |
| Single noisy frame | 16.59 dB | 0.180 |
| Background-corrected 16-frame average | 27.92 dB | 0.663 |
| V2a model output | 29.09 dB | 0.753 |

The table reports the original test experiment with supplied background maps. When given a standalone image or 2D `.npy` array, the inference script estimates those maps from the input itself. The supplied D and F bundles reproduce the background-map setup used for evaluation.

## Runtime on D and F

Measured on an Apple M2 Max with PyTorch 2.11.0 on macOS 15.3.2. The CPU test used eight threads and the GPU test used PyTorch's Metal Performance Shaders (MPS) backend. Each 300 × 300 image was processed one frame at a time with its supplied background maps. Each reported timing uses 50 runs after 10 warm-up runs, with the checkpoint and input arrays already in memory.

| Device | Example | Model forward, median | In-memory denoising, median | In-memory denoising, 95th percentile | Average sequential rate |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | D | 182.2 ms | 182.7 ms | 195.7 ms | 5.48 frames/s |
| CPU | F | 182.4 ms | 182.9 ms | 197.2 ms | 5.46 frames/s |
| GPU (MPS) | D | 8.00 ms | 9.09 ms | 9.55 ms | 109.47 frames/s |
| GPU (MPS) | F | 8.00 ms | 9.07 ms | 9.45 ms | 109.81 frames/s |

The forward pass predicts the residual from the padded input tensor. In-memory denoising starts with the loaded NumPy image and background maps and ends with the denoised image and residual back in NumPy. GPU timings wait for Metal work to finish and include device transfers in the NumPy-to-NumPy measurement. The sequential rate is calculated from mean in-memory latency.

At the 95th percentile, GPU denoising fits the 16.7 ms frame budget for 60 FPS on both examples. CPU denoising fits the 200 ms budget for 5 FPS and exceeds the 100 ms budget for 10 FPS. End-to-end real-time performance also depends on the acquisition rate and the time needed for reconstruction and display.
