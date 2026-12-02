# GC-MS Signal Deconvolution and Ingredient Identification

[中文](README.md) · English · [Deutsch](README_DE.md)

A collaborative research prototype for plant essential-oil mixtures. The input is a one-dimensional total ion chromatogram indexed by retention time (RT–TIC), not a full mass spectrum or multimodal data. The goal was to identify two ingredients from a reference library and estimate the weights used to combine synthetic traces. The research has ended; this is not a production assay or a validated quantitative method.

## Method

Single-ingredient chromatograms are interpolated onto a shared retention-time grid and mixed by weighted linear addition. The model has two classification heads and one ratio regression head. The loss evaluates both label orders and takes the smaller loss for each sample. See the [1D CNN](CNN.py), [CNN + Transformer](CNN_Transformer.py), and [87-class CNN experiment](CNN_B.py).

## Historical results and limitations

| Experiment | Recorded result | Evaluation scope |
| --- | --- | --- |
| Early nine-class synthetic experiment | Order-invariant pair accuracy: 99.44% for CNN and 99.86% for CNN + Transformer. Ratio MAE in label order: 0.203 and 0.202, respectively. | 7,200 synthetic records, including same-class pairs. A single split also supplied data for early stopping. |
| 87-class synthetic experiment | The [previous project README](https://github.com/roclee2692/GC-MS-Signal-Separation/blob/bd89d99ad9519e53bc2b3c0e1e4b0fdef8d7a05f/README.md) cites local training summaries: 88.96% pair accuracy for the CNN without augmentation and 29.00% with stronger augmentation. The public repository does not include those run summaries. | 3,741 distinct ingredient pairs, ten fixed ratios and two orderings per pair, or 74,820 records in total, not the test-set size. The split was by row from the same ingredient-pair library and the evaluation subset was used for model selection. |
| Measured-mixture exploration | The same historical account reports that, across twelve predictions (three mixtures × four models), one top-ranked output matched one true ingredient and none matched the complete pair. The public prediction file confirms the prediction count, but public materials do not give the reference ingredient pairs for all mixtures, so the hit counts cannot be independently verified. | A small transfer check, not a population-level accuracy estimate or production result. |

Order-invariant pair accuracy requires both ingredients to match regardless of their output order. Perturbations were applied before splitting in the 87-class study, so the two evaluation inputs differ and the score difference cannot be attributed to training augmentation alone. The synthetic evaluation does not establish generalization to unseen ingredient pairs. A future study could split synthetic rows by ingredient pair, reserve independent measured mixtures, and test whether incorporating m/z information helps.

## Local demo and technical notes

- [Flask demo guide](webapp/README.md): requires a compatible checkpoint and matching label order; demo weights are not shipped.
- [Windows training notes](DEPLOY.md) (Chinese): early CNN workflow, not instructions for public deployment.
- [Early experiment summary](PROJECT_SUMMARY.md) · [v1 milestone](MILESTONE_v1_pair_identification.md) (Chinese)

Stack: Python, PyTorch, NumPy, pandas, SciPy, Matplotlib and Flask.
