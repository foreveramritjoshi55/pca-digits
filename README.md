# Handwritten Digits with PCA

A project for MATH 270 (Computational Linear Algebra) at South Dakota State University.

I used PCA to reduce 8 x 8 digit images from 64 pixel values to fewer features, then compared a five-nearest-neighbor classifier with and without PCA. The notebook uses NumPy's SVD to calculate the PCA directions and checks the results against scikit-learn.

## Results

| Input | Features | Test accuracy |
| --- | --- | --- |
| Raw pixels | 64 | 354/360 (98.33%) |
| PCA scores | 20 | 355/360 (98.61%) |

The 20 components kept 89.45% of the training variance. They were the smallest count I tested that stayed within 0.50 percentage points of the raw model's mean cross-validation accuracy.

The test difference is only one image, so it doesn't show that PCA is more accurate. The test split had also been inspected earlier. The notebook looks at the changed neighbors to explain why PCA corrected one prediction, and why a better reconstruction doesn't always give a better classification.

## Run it

Use Python 3. Install the packages and open the notebook:

```sh
python -m pip install -r requirements.txt
python -m notebook pca_digits.ipynb
```

Choose **Restart Kernel and Run All Cells**. The digits dataset comes with scikit-learn, so there is no separate download.

The code, plots, explanations, and data references are in [pca_digits.ipynb](pca_digits.ipynb).
