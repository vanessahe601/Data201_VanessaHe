# Is Your Major Enough to Predict Whether You Code at Work?

## DATA 201 Final Project — Path C, Random Forest Classification

Prediction question
Among graduates with non-computing majors, how much does adding occupation, employer sector, and employer size to college major improve recall when predicting who spends at least 10% of a typical workweek programming or developing systems or applications?

Main finding
On the held-out test set, the random forest using college major alone classified everyone below the 10% threshold. With job information, the forest identified 82 of 253 positive cases, raising recall from 0% to 32.41% under the same settings. The full forest also produced 96 false positives.

Data and source
The 2023 National Survey of College Graduates (NSCG) records one respondent per row. The official data download (ZIP) contains the source CSV at pcg23Public/epcg23.csv.

The project CSV, NSCG2023_selected.csv, contains 12 columns and all 94,606 respondents. I restricted the analysis to 5,771 employed graduates with non-computing majors whose highest degree was a bachelor’s and whose principal employer was in the South Atlantic region. All counts and scores are unweighted. See [Data cleaning](DATA_CLEANING.md) for each filter and its sample count.
- Predictors — College major (NDGMENG), occupation (N3OCPRNG), employer sector (EMSECDT), and employer size (EMSIZE).
- Target — WACOM from survey question A24. Of the eligible graduates, 1,265 (21.92%) met the 10% threshold and 4,506 (78.08%) fell below it.
  
Model path and validation
I chose Path C, random forest classification, with logistic regression as the baseline. I prioritized recall because career advisers could overlook relevant examples of coding outside computing majors. A model that always predicts the majority class would achieve 78.08% accuracy in the full sample while missing every positive case.

I stratified both splits by the target and used random_state=0.

| Split | Respondents | Positive cases | Purpose |
| --- | ---: | ---: | --- |
| Training (60%) | 3,462 | 759 | Fit preprocessing steps and models |
| Validation (20%) | 1,154 | 253 | Select random forest settings |
| Held-out test (20%) | 1,155 | 253 | Evaluate the final models once |

I fit the one-hot encoder on training data only. For logistic regression, I also standardized the encoded features using training statistics.

Validation recall determined two settings. First, I compared 50, 100, 200, and 400 trees with no explicit depth limit. With 50 trees, the forest detected one more validation positive than with 100 trees. I then fixed the count at 50 and compared maximum depths of 3, 6, 12, and no limit. The highest validation recall was 32.41% with 50 trees and no explicit depth limit. Training recall reached 70.36%, suggesting overfitting.

I reused those settings for the major-only forest to isolate the contribution of job information. All models used their default classification rules and class weights.

Final comparison
All three models predicted the same 1,155 held-out respondents after I fixed the settings. The first two rows compare algorithms using all four predictors. The last two rows compare predictor sets using the same algorithm.

| Model | Settings | Test accuracy | Test recall | True positives | False positives |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic regression (baseline, four predictors) | StandardScaler, C=1, max_iter=2000 | 81.47% | 32.41% | 82 | 43 |
| Random forest (four predictors) | 50 trees, max_depth=None, seed=0 | 76.88% | 32.41% | 82 | 96 |
| Random forest (major only) | 50 trees, max_depth=None, seed=0 | 78.10% | 0.00% | 0 | 0 |

Decision. I would use logistic regression to help advisers find examples for discussion. It matched the full forest’s recall with 53 fewer false positives. Both models missed 171 of 253 positive cases, so advisers should verify actual job duties with graduates. These results describe current work and cannot predict a student’s future occupation.
Run the analysis
Place NSCG2023_selected.csv in the working directory with Who_Codes.ipynb. Use Python with NumPy, pandas, Matplotlib, and scikit-learn 1.2 or later. Run the notebook cells in order. The notebook saves plots in figures/.
