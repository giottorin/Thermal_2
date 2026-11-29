"""Manual reimplementations of every piece of 'library math' used in the
project pipeline. Each function mirrors a library call used elsewhere in
src/ (sklearn, scipy, torch.nn) and is validated against it on the SAME
data — an independent verification layer, not a pipeline replacement.

Map of what lives where (details in report/manual_math.md):
  metrics.py     - confusion matrix, accuracy, P/R/F1, mean/std/quantiles
                   (statistics)         -> sklearn.metrics, numpy
  probs.py       - softmax, cross-entropy, label smoothing
                   (probability)        -> torch.softmax, nn.CrossEntropyLoss
  cluster.py     - kNN vote, Lloyd k-means with k-means++ init, Otsu
                   (algorithms)         -> sklearn KNN/KMeans, skimage Otsu
  optimize.py    - Gauss-Newton least squares (Newton cooling fit),
                   softmax-regression gradient descent
                   (optimization)       -> scipy curve_fit, torch last layer
  morphology.py  - separable min/max filter, connected components, HOG
                   (image algorithms)   -> scipy.ndimage, skimage.hog
  stats.py       - bootstrap CI, McNemar   (statistics) -> scipy.stats
"""
