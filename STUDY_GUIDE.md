# Study guide

Work through this project slowly. The code is a starting point, not evidence that the author has already performed clinical research or mastered these techniques.

## 1. Data and preprocessing
Read `brain_tumour/data.py`. Inspect a synthetic image array and its mask. An image has shape (48,48,1) and values between 0 and 1. The mask contains zero or one per pixel. The real-data mode expects you to prepare PNG slices yourself. Explain why the patient—not the slice—must be the independent splitting unit on real data.

## 2. Convolution
Read `conv` in `model.py`. A 3×3 kernel slides across local pixels and computes a weighted sum. Six kernels identify different local features in the first layer. ReLU suppresses negative activations. Pooling lowers spatial resolution, giving deeper filters a wider receptive field.

## 3. U-Net-style segmentation
The skip connection concatenates the high-resolution encoder activation and upsampled bottleneck activation. The decoder learns to recover localization detail. The final 1×1 convolution creates a logit for each pixel; sigmoid converts it to a score from 0 to 1. Thresholding at 0.5 returns a mask.

## 4. Classification and losses
Average and maximum pooling summarize the bottleneck. The two softmax outputs sum to one. Cross-entropy penalizes incorrect binary class predictions. Weighted binary cross-entropy penalizes mask mistakes, especially rare foreground pixels. Backpropagation calculates parameter gradients; Adam adjusts the weights.

## 5. Evaluation math
- Accuracy = (TP + TN) / (TP + TN + FP + FN).
- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2 × precision × recall / (precision + recall).
- Dice = 2 × |prediction ∩ target| / (|prediction| + |target|).
- IoU = |prediction ∩ target| / |prediction ∪ target|.

In this experiment, test Dice and IoU are computed on true positive-label images (including classification mistakes), not only correctly classified images. Negative-mask false positives are reported separately. ROC-AUC measures ranking discrimination, not calibration.

## 6. Explainability
Grad-CAM computes the gradient of a selected class logit with respect to bottleneck feature maps. Mean gradients provide a weight per channel. A positively weighted combination of maps is resized into the input's spatial coordinates and displayed as a heatmap. This is a coarse model explanation.

## 7. Try these improvements
1. Reproduce the included metrics on your machine.
2. Change the classification/segmentation loss weights and compare validation results.
3. Add a classification-only baseline; inspect confusion matrices.
4. Compare the NumPy architecture with a conventional PyTorch U-Net.
5. Replace synthetic input with an approved annotated MRI dataset, preserve patient-level separation, increase resolution, and report actual performance.
6. Test generalisation on a distinct MRI collection with compatible annotations.

## Interview practice
- What are a CNN and a U-Net, and why use a skip connection?
- How does classification differ from semantic segmentation?
- Why is foreground class imbalance important?
- What is the difference between Dice and accuracy?
- What does Grad-CAM show, and what does it not prove?
- What is data leakage and how did you prevent it?
- Why is good performance on synthetic images insufficient for medical use?

Suggested GitHub description: Educational MRI-like lesion detection and segmentation pipeline using a compact U-Net-style CNN, Grad-CAM, reproducible simulated experiments, and a patient-aware data-loading interface.
