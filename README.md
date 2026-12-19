# PlateVision

**Grayscale license plate restoration and character recognition on LPBlur**

PlateVision compares seven classical image processing methods with a trained **Residual U-Net**. The desktop app shows each result beside the blurred input and the sharp reference. The notebook explores a second question: does a higher image quality score make the characters easier to read?

[Quick start](#quick-start) · [Dataset](#dataset) · [Results](#results) · [Training](#training) · [Project files](#project-files)

![PlateVision desktop app comparing the input, eight restoration methods and the sharp reference](PlateVisionDL/GUI_Preview.png)

## Quick start

Use **Python 3.12** and open the repository containing the PlateVisionDL folder with `gui.py` in VS Code. The trained weights in `best.pt` support CPU inference. Training is optional.

### Windows PowerShell

Run these commands from the project root. Using the environment's Python directly avoids PowerShell activation issues.

```powershell
Set-Location .\PlateVisionDL
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gui.py
```

If the Python launcher is unavailable, replace `py -3.12` with `python` after checking `python --version`. For the shorter commands below, select the new interpreter in VS Code and open a terminal with that environment active.

### Explore a plate

1. Select a filename or use **Next** or **Random** in **Compare images**.
2. Open **Image metrics & OCR** to compare the predicted text, PSNR, SSIM and MSE for the selected plate.
3. Select a method and choose **Save PNG** to export its output. Choose **All images** to save the comparison grid.
4. Open **Dataset results** to inspect the saved averages or recalculate them for all 1,000 test pairs.

**Open image** expects a cropped plate. External images have no paired reference, so the app leaves reference-based metrics blank. The OCR assumes a fixed layout and uses `?` for uncertain positions.

### Jupyter Notebook

Open [PlateVision.ipynb](PlateVisionDL/PlateVision.ipynb) with the Python and Jupyter extensions in VS Code. Choose the same `.venv` under **Select Kernel** and run the cells in order. Set `index` to a value from 0 to 999 for a single comparison. The notebook also plots intensity histograms, training history and evaluation results.

## Dataset

The project uses [LPBlur from the LPDGAN authors](https://github.com/haoyGONG/LPDGAN). Each blurred image is paired with a sharp reference of the same filename. Both are converted to grayscale and resized to **224 × 112 pixels**. The reference provides the training target or the evaluation baseline. Inference uses only the blurred input.

| Split | Pairs | Manifest | Purpose |
| --- | ---: | --- | --- |
| Training | 7,000 | [train.txt](PlateVisionDL/train.txt) | Learn the correction |
| Validation | 1,000 | [val.txt](PlateVisionDL/val.txt) | Select the checkpoint |
| Test | 1,000 | [sample.txt](PlateVisionDL/sample.txt) | Compare all methods |

**For the GUI and notebook**, the project checks for the 1,000 test pairs. If any are missing, it looks for `LPBlur.zip` beside `plate.py`. If the archive is also missing, it attempts a download and checks its SHA-256 digest before extracting the test subset.

**For training or full verification**, [download the official archive](https://drive.google.com/file/d/1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S/view) and extract the entire archive beside `plate.py`. This also works if automatic download fails. Check that the paths are `LPBlur/blur/grab1406.jpg` and `LPBlur/sharp/grab1406.jpg`. Avoid nesting another `LPBlur` directory inside the first.

```bash
python verify.py
```

This checks manifest sizes, filename separation, exact file overlap across splits and sample inference. Different frames of the same vehicle may still occur across splits. Keep the supplied manifests unchanged when reproducing the experiment.

## Results

The table reports per-image means on **1,000 test pairs**. OCR accuracy uses **37 manually transcribed plates**, with six scored positions each. Unlabeled images are excluded from OCR accuracy. All methods use the same template-based recognizer.

| Method | PSNR ↑ (dB) | SSIM ↑ | MSE ↓ | OCR positions correct ↑ |
| --- | ---: | ---: | ---: | ---: |
| Blurred input | 23.02 | 0.6051 | 553.67 | 10.36% |
| Histogram equalization | 11.76 | 0.3757 | 5740.03 | 6.31% |
| CLAHE | 18.07 | 0.5202 | 1107.24 | 16.67% |
| Gamma correction | 16.57 | 0.5389 | 1473.57 | 5.41% |
| Unsharp masking | 22.88 | 0.5947 | 562.39 | 13.06% |
| Wiener deconvolution | 22.92 | 0.5939 | 561.14 | 12.16% |
| Gaussian smoothing | 23.04 | 0.6065 | 552.73 | 10.81% |
| Median filtering | 23.03 | 0.6063 | 553.23 | 10.81% |
| **Residual U-Net** | 24.21 | 0.7010 | 407.24 | 32.43% |

The Residual U-Net improved mean SSIM from **0.6051 to 0.7010**. The OCR matched **72 of 222 positions** after restoration, compared with 23 on the original inputs. Only **1 of 37** restored plates matched all six positions. The Chinese province symbol is excluded. A visually plausible stroke can be incorrect, so the output is unsuitable for establishing vehicle identity.

![Example comparing all methods on grab1406](PlateVisionDL/results/examples/grab1406.png)

[Summary CSV](PlateVisionDL/results/summary.csv) · [Per-image measurements](PlateVisionDL/results/measurements.csv) · [Lighting analysis](PlateVisionDL/results/lighting.csv) · [Comparison chart](PlateVisionDL/results/comparison.png)

To regenerate the CSV files and 12 example grids without opening the GUI, run `python plate.py`. The lighting comparison uses mean input intensity below 80 as a proxy for dark images. Run the notebook to refresh the charts. The HTML report and presentation are static snapshots.

## Training

The network predicts a correction that is added to the input. PixelUnshuffle rearranges each 4 × 4 block into channels. The encoder reduces spatial resolution twice. Skip connections bring features from each encoder level into the decoder, and PixelShuffle restores the original resolution.

| Setting | Released checkpoint |
| --- | --- |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Training | 30 epochs, one aligned random 48 × 48 crop per pair per epoch |
| Validation | Full 224 × 112 frames |
| Loss | L1 + 0.2 × (1 − block SSIM), using 8 × 8 windows |
| Selection | Lowest validation loss, epoch 27 |

![Training and validation loss over 30 epochs](PlateVisionDL/results/training.png)

To reproduce the training settings, supply all three splits and run the explicit command below. The script defaults for batch size and learning rate differ from the released run.

```bash
python train.py --epochs 30 --batch 64 --lr 0.001
```

Training uses CUDA when available through PyTorch and otherwise runs on CPU. Each run starts from scratch and writes `retrained.pt` and `retrain.csv`. Archive these before another run. Choose model changes using the validation split and reserve the test set for final reporting.

To try a new checkpoint, back up `best.pt` and `history.csv`, copy the new weights and history under those names, then restart the GUI or notebook kernel and recompute results. Keep the matching `model.py` with each checkpoint if the architecture changes.

## Project files

| File | Role |
| --- | --- |
| [gui.py](PlateVisionDL/gui.py) | PySide6 desktop interface |
| [plate.py](PlateVisionDL/plate.py) | Image loading, classical methods, OCR, metrics and evaluation |
| [model.py](PlateVisionDL/model.py) · [best.pt](PlateVisionDL/best.pt) | Residual U-Net definition and trained weights |
| [train.py](PlateVisionDL/train.py) · [history.csv](PlateVisionDL/history.csv) | Training loop and released learning history |
| [verify.py](PlateVisionDL/verify.py) · [split.py](PlateVisionDL/split.py) | Integrity checks and original split generation. Running split.py rewrites manifests and expects the full LPBlur folder one level above the project. |
| [labels.csv](PlateVisionDL/labels.csv) | Unofficial six-position OCR transcriptions |
| [requirements.txt](PlateVisionDL/requirements.txt) | Python dependencies |
| [Report.html](PlateVisionDL/Report.html) · [Presentation.html](PlateVisionDL/Presentation.html) | Open locally in a browser. Use arrow keys to navigate the slides. |

## Data and attribution

Gong et al., [A Dataset and Model for Realistic License Plate Deblurring](https://arxiv.org/abs/2404.13677), IJCAI 2024. [Original dataset repository](https://github.com/haoyGONG/LPDGAN).

Keep the raw dataset and archive outside Git. Review the dataset authors' terms before publicly distributing images, including examples embedded in notebook outputs and screenshots.
