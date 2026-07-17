# ResearchPilot evaluation handbook

## Generalization and overfitting

Validation loss measures generalization on held-out data. If training loss keeps decreasing while validation loss rises, the model may be overfitting. Early stopping stops training when validation performance no longer improves. L1 or L2 regularization and dropout can also reduce overfitting.

## Classification metrics

Accuracy is intuitive but can be misleading on imbalanced datasets. F1 score is the harmonic mean of precision and recall and is often more informative when class frequencies differ. Precision measures how many predicted positives are correct, while recall measures how many actual positives are found. Macro F1 gives every class equal weight; micro F1 aggregates decisions across all classes. A confusion matrix exposes false positives and false negatives that a single aggregate score can hide.

## Optimization

Learning rate controls update size. A rate that is too high can cause oscillation or divergence; a rate that is too low can make convergence unnecessarily slow. A learning-rate scheduler can reduce the rate during training. Larger batch sizes produce smoother gradient estimates but require more memory; smaller batches add gradient noise that can sometimes improve generalization.

## Reproducibility and calibration

Reproducible experiments record the random seed, data split, model version, hyperparameters, dependency versions, and hardware. Multiple runs with different seeds help quantify variance. Probability calibration measures whether predicted confidence matches observed correctness; reliability diagrams and expected calibration error are common diagnostics.
