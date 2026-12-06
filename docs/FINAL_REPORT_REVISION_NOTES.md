# Final report: methodology revision required

## Instructor feedback to address

The midterm feedback asked: "What is the justification for the model choices or their settings?"

The final report must explicitly justify model families AND parameter settings, rather than only list them. Cover the rubric's course links, fair baseline, metric rationale, tools, and compute as well.

## Model choices and fixed settings

Use the following as explanatory rationale in the final report. These are methodological reasons for the design, not evidence that the exact parameter values are optimal or that a tuning study was performed.

| Model | Why include it? | Settings and their rationale |
| --- | --- | --- |
| Majority-class Dummy | Establishes what can be achieved without learning any relationship between measurements and labels; exposes misleading results due to class imbalance. | Predict the training majority class. Use the same folds and evaluation metrics as the learned models. |
| Logistic Regression | Provides a simple regularized linear decision boundary against which nonlinear models can be compared. | C=1 is a fixed regularization setting, not a tuned optimum. Standardization makes regularization comparable across input scales. lbfgs is the chosen solver; max_iter=2000 provides a convergence budget, not 2,000 training epochs or a complexity setting. |
| Decision Tree | Tests nonlinear thresholds and interactions using a comparatively simple tree. | Maximum depth 5 limits tree complexity; minimum leaf size 5 discourages rules based on very small groups. These exact values were fixed baseline choices. |
| Random Forest | Tests whether aggregating multiple trees improves generalization relative to a single tree and captures nonlinear interactions. | 200 trees provides a bounded ensemble size; minimum leaf size 2 restricts singleton leaves. Neither value was optimized in a search. |
| XGBoost | Adds a sequential boosted-tree approach to compare against linear learning, one tree, and bagged trees. | 200 trees, depth 3, and learning rate 0.1 define a bounded run with shallow interactions and incremental updates. Full row/column sampling avoids adding stochastic sampling choices to this baseline. Histogram trees provide an efficient implementation. Exact values were not tuned. |

Connect these choices to course concepts: supervised classification, regularization, decision trees, bagging/random forests, boosting, preprocessing pipelines, and cross-validation. Confirm the terminology against the actual course material when writing the report.

## Fairness and limits of the comparison

- Settings were frozen before baseline training; no hyperparameter search was run. Describe the study as a comparison of fixed configurations, not the best achievable performance of each model family.
- Models shared the same dataset-specific cohorts, grouped development folds, measurement scenarios, and evaluation metrics. Preprocessing was learned only on each training fold.
- Equal folds do not mean equal training compute. Report the fixed ensemble budgets and actual runtime/resource measurements without claiming an equal-compute tuning comparison.
- Explain median imputation and missingness indicators, especially for Tanzania's sparse glucose field. Explain why only Logistic Regression required scaling.
- Explain the development selection rule: exceed the dummy macro-F1 by at least 0.01, then prioritize high-risk recall, lower high-to-low errors, macro-F1, and smaller model size. The 0.01 margin is an engineering choice, not a clinically validated threshold.
- Explain sigmoid calibration as a development-only probability adjustment; it does not guarantee improved classification or calibration. Report the observed trade-offs.

## Metric justification to include

- Macro-F1 gives each class equal weight and captures the precision/recall trade-off, important when Tanzania's high-risk class is the majority.
- High-risk recall measures how many recorded high-risk cases are recognized; report it alongside other metrics because predicting everybody high can give perfect recall.
- High-to-low error quantifies the most severe category error in the three-class task. In Tanzania's binary task it equals one minus high-risk recall.
- Log loss, Brier scores, and reliability plots assess probability quality separately from predicted labels.
- Confusion matrices reveal which classes are confused. Model size and latency assess computational requirements; measurement tiers assess input requirements. Do not equate feature count with measured financial cost.

## Tools, compute, and evidence

Use the pinned environments and recorded run metadata for Python/library versions, OS/CPU, worker counts, and timing procedure. Do not infer hardware details or claim a target-device benchmark. Core tools include pandas, scikit-learn, XGBoost, and Jupyter; the presentation dashboard uses FastAPI and HTML/CSS/JavaScript.

Before finalizing, reconcile exact settings and claims with:

- configs/baselines_v1.json
- configs/final_evaluation_v1.json
- docs/BASELINE_METHODS.md
- docs/REVIEW_METHODS.md
- docs/FINAL_METHODS.md
- results/baselines/ and results/final/ metadata

Cite appropriate algorithm references in the final report. Keep frozen methods, configurations, and result artifacts unchanged: this document records a reporting requirement, not a new experiment or a retrospective change to the protocol.
