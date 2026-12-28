# Handwritten Digits with PCA

This is my MATH 270 (Computational Linear Algebra) project at South Dakota State University. I compared handwritten digit classification using all 64 pixels with classification using fewer principal component scores.

My main question was: **how much could I reduce the number of features while keeping about the same accuracy?**

I used NumPy's singular value decomposition (SVD) to calculate the PCA directions. I used scikit-learn for the dataset, the nearest-neighbor classifier, cross-validation, and a check against its PCA implementation. The code and plots are in [pca_digits.ipynb](pca_digits.ipynb).

## My project in a few sentences

I took 8 by 8 digit images and reduced their 64 pixel values to 20 PCA scores. I compared the same five-nearest-neighbor classifier on both representations. The raw model got 354 of 360 test images right, and the PCA model got 355 right. I then looked at which neighbors changed to explain that one corrected prediction. My main result is that I used fewer features with similar accuracy; one extra correct image is too small a difference to say PCA is more accurate.

## Data and tools

I used `load_digits()` from scikit-learn. It contains 1,797 grayscale images labeled 0 through 9. Each image has 64 pixels, with intensity values from 0 to 16.

| Array | Shape | What it holds |
| --- | --- | --- |
| `X_train` | 1,437 by 64 | Training images, one flattened image per row |
| `X_test` | 360 by 64 | Test images |
| `y_train` | 1,437 labels | Correct training digits |
| `y_test` | 360 labels | Correct test digits |
| `Z_fit` | 1,437 by 20 | Training images after the selected PCA projection |
| `Z_test` | 360 by 20 | Test images after the same projection |

I used an 80/20 split with `random_state=42` so I could repeat it. `stratify=y` keeps roughly the same digit proportions in both sets.

I used NumPy for the matrix calculations and numerical checks, scikit-learn for the machine learning tools, and Matplotlib for the plots. The notebook also prints the package versions used during a run.

I have two small helper functions: `show_digit()` reshapes a row into an image and displays it on the same 0-to-16 intensity scale, and `new_classifier()` creates a classifier with the same settings for each comparison.

## How my program works

### 1. Center the training images

I calculate the mean of each pixel across the training images and subtract it:

```python
mu = X_train.mean(axis=0)
A = X_train - mu
```

`mu` has 64 entries. `A` is the centered training matrix. Centering lets PCA describe variation around the average image.

I do not divide each pixel by its standard deviation. All pixels already use the same intensity scale. Standardizing them would change how much weight different pixels receive and would be a separate comparison.

Three training pixel columns are constant. After centering, those columns are zero, and the numerical rank of `A` is 61.

### 2. Find the PCA directions with SVD

```python
U, s, Vt = np.linalg.svd(A, full_matrices=False)
V = Vt.T
```

The factorization is `A = U @ diag(s) @ Vt`. The columns of `V` are the principal directions. They are perpendicular unit vectors, ordered by decreasing variance.

For the sample covariance matrix `C = A.T @ A / (n - 1)`, the eigenvalues are `s**2 / (n - 1)`. Each eigenvalue tells me the variance along one principal direction. Keeping the directions with the largest eigenvalues keeps the most variance for that number of components.

I use NumPy to perform the SVD; I did not implement an SVD algorithm myself.

### 3. Turn pixels into PCA scores

After choosing 20 components, I use:

```python
W = V[:, :selected]
Z_fit = Z_train[:, :selected]
Z_test = (X_test - mu) @ W
```

Earlier in the notebook, `Z_train = A @ V` calculates all 64 scores. Taking its first 20 columns gives the selected training features. Each score is a dot product with a principal direction, so it can combine information from all 64 pixels. It is different from just keeping the first 20 pixels.

I use the **training mean and training directions** for the test data. Calculating a separate PCA on the test set would put the test images into a different coordinate system and let the test data influence preprocessing.

PCA does not use the digit labels to find these directions. The labels are used for splitting, fitting the classifier, and evaluating predictions.

I also plot the first two scores to show where training images fall in two dimensions. These two components keep 28.50% of the training variance. That plot is a visualization; the selected classifier uses 20 scores.

### 4. Check reconstructions

For `r` components, I reconstruct an image using:

```python
reconstruction = scores[:r] @ Vt[:r, :] + mu
```

I reshape the result back to 8 by 8 to display it. More components keep more detail. I measure the pixel error with root mean squared error (RMSE), where a smaller number means the reconstruction is closer to the original.

Across the training images, RMSE falls from 3.66 at 2 components to 1.41 at 20. I also check that the squared reconstruction error matches the sum of the squared singular values I left out, with the appropriate normalization.

### 5. Choose a component count using cross-validation

I tested these counts:

```text
2, 5, 10, 15, 20, 30, 40, 50, 64
```

I split the training set into five folds. Each fold takes a turn as validation data while the other four are used for fitting. I use the same splits for the raw and PCA models.

I fit PCA again inside each fold using only that fold's fitting images. Reusing the PCA fitted on all 1,437 training images would let the validation images influence the directions. That would be data leakage.

I allowed the mean validation accuracy to fall by up to 0.50 **percentage points** from the raw model's mean. This is a chosen tolerance, not a statistical significance test.

| Input | Mean validation accuracy | Training variance kept |
| --- | --- | --- |
| Raw pixels | 98.75% | 100% |
| 2 PCs | 63.95% | 28.50% |
| 5 PCs | 90.81% | 54.63% |
| 10 PCs | 97.98% | 73.88% |
| 15 PCs | 97.91% | 83.51% |
| 20 PCs | 98.54% | 89.45% |
| 30 PCs | 98.61% | 95.94% |
| 40 PCs | 98.75% | 98.83% |
| 50 PCs | 98.75% | 99.95% |
| 64 PCs | 98.75% | 100% |

The cutoff was about 98.25%. Twenty was the smallest count I tested that passed it. I did not test 16 through 19, so I cannot claim 20 is the absolute minimum. Changing the tolerance also changes the answer: 0.10 points gives 40 components, and 1.00 point gives 10 among the tested counts.

The variance column comes from PCA fitted on the full training set. The accuracy column comes from the five validation folds.

### 6. Classify the test images

I use `KNeighborsClassifier` with five neighbors, Euclidean distance, uniform votes, and brute-force search. For each query image, it finds the five closest training images and predicts from their labels.

I keep the neighbor count at five for both models. I did not tune it, so the comparison is about changing the features rather than changing the classifier settings.

After selecting the component count, I fit both final models on all 1,437 training images and compare their predictions on the same 360 test images.

## My results and what changed

| Input | Features | Correct test predictions | Test accuracy |
| --- | --- | --- | --- |
| Raw pixels | 64 | 354 / 360 | 98.33% |
| PCA scores | 20 | 355 / 360 | 98.61% |

I use a confusion matrix to see which digits were missed. Its rows are the true labels and its columns are the predictions, so the diagonal contains correct predictions. The PCA model missed three 8s and two 9s.

Two test rows got different predictions between the models. Both models were wrong on row 93. On row 36, the true digit was 6: the raw model predicted 8, and PCA predicted 6.

I checked the actual neighbors of row 36:

```text
Raw neighbor labels: [6, 8, 6, 8, 8] -> prediction 8
PCA neighbor labels: [8, 6, 6, 8, 6] -> prediction 6
```

Four training images appear in both groups. An 8 leaves and a 6 enters. The distance to that 8 goes from 29.24 to 27.14, while the distance to that 6 goes from 31.73 to 25.82. The 6 becomes closer than the 8, changing the vote from 3-2 for 8 to 3-2 for 6.

Keeping all 64 PCA directions preserves Euclidean distances because the transformation is orthogonal. Dropping directions removes part of each squared distance. Different distances lose different amounts, so the neighbor order can change.

## Why a clearer image can still get a wrong prediction

I followed that same 6 while adding components back. At 28 components, the classifier returns 6 on a tied vote between 6 and 8. At 29 components, an 8 replaces a 1 among the five neighbors, and the classifier returns 8. Meanwhile, reconstruction RMSE improves from 0.899 to 0.897.

With all 64 components, the reconstruction matches the original image, but the classifier still predicts 8.

Reconstruction measures closeness to the original image. Classification depends on the labels of nearby training images. These are different goals. PCA keeps high-variance directions; it does not directly choose directions that separate digit labels.

## Checks I included

I use assertions to check centering, SVD reconstruction, orthogonality, and the covariance eigenvector equation. I also check the reconstruction-error formula, compare the selected projection with scikit-learn's PCA, and verify the neighbor distances directly with NumPy.

SVD directions can have their signs flipped without changing the PCA subspace. I compare projection matrices when checking my selected directions against scikit-learn, rather than requiring identical signs.

## Time and storage

For one query, let `n` be the number of training images, `p = 64` the original features, and `r = 20` the selected components.

| Work | Raw pixels | PCA scores |
| --- | --- | --- |
| Projection of a new image | None | O(pr) |
| Distance calculations against training images | O(np) | O(nr) |
| Stored training features | O(np) | O(nr) |

The PCA version also stores the directions and mean, taking O(pr + p) space. Fitting the full SVD has an upfront cost of O(np²) for this case, where `n` is larger than `p`.

The training feature array drops from 91,968 values to 28,740, a 68.75% reduction. That is a reduction in feature entries, not a measured reduction in total RAM or runtime. The notebook keeps both versions for comparison. I have not benchmarked the complete prediction process, including projection.

## Limitations and what I would try next

The PCA test lead is only one image, or about 0.28 percentage points. The raw model actually did slightly better in cross-validation. The test split had already been inspected in the earlier experiment, so I would need fresh test data for an independent evaluation.

I would try 16 through 19 components, compare different neighbor counts using training-set validation, and time projection and search together. With writer IDs, I would also split by writer to check performance on handwriting from people absent from training. These are next steps, not experiments I have already completed.

## Questions I should be able to answer in an interview

**What part did I calculate, and what came from libraries?** I wrote the centering, score projection, reconstruction, and numerical checks using NumPy operations and its SVD. I used scikit-learn's classifier and validation tools, plus its PCA inside validation folds and as a reference check.

**Why did I choose 20 components?** It was the smallest tested count within my chosen 0.50-point validation tolerance. It kept 89.45% of the training variance. It was not chosen because it got one extra test image right.

**Why use five neighbors?** I used it as a fixed baseline and kept it the same in both models. I did not establish that five is the best setting. I would use validation to compare other counts.

**Can five neighbors still produce a tie?** Yes, because there are more than two possible labels. For example, `[6, 8, 6, 8, 1]` ties 6 and 8 with two votes each. In the observed 28-component case, the classifier returns 6.

**Is PCA supervised?** No. It finds directions of variation without the digit labels. The nearest-neighbor classification step uses the labels.

**Why not choose components using explained variance alone?** High variance does not guarantee useful class separation. I checked classification accuracy directly, as well as retained variance and reconstruction error.

**What was the main evaluation issue I avoided?** Fitting PCA on a validation fold before evaluating it. I refit PCA using only the fitting portion of each fold.

**Did I prove PCA is faster or more accurate?** No. I showed fewer features with similar accuracy on this experiment. I would need timing measurements and an independent evaluation to support stronger claims.

**Can I use this to recognize any uploaded handwritten image?** Not directly. This experiment uses the prepared 8 by 8 digits dataset. Other images would need suitable preprocessing and separate testing.

## Run it

Use Python 3. From this folder, install the packages and open the notebook:

```sh
python -m pip install -r requirements.txt
python -m notebook pca_digits.ipynb
```

Choose **Restart Kernel and Run All Cells**. The dataset comes with scikit-learn, so there is no separate download. The notebook includes the dataset attribution and documentation references.
