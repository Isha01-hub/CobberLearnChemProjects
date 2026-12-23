# CobberLearnChem Machine Learning Projects
This repository contains my Python programming assignments,
machine learning projects, and independent research completed
as part of the CobberLearnChem Machine Learning course.

## AlkaneBoilingPoints
This simple code plots the number  of carbon atoms in the x-axis and the boiling points of that  alkane on the y-axis. It generates a properly labeled graph using Matplotlib.
This is part of the CobberLearnChem Machine Learning course through Concordia College.
Alongside my public coding projects, I'm keeping a private ethics portfolio where I reflect on what I'm learning and how it's shaping the kind of scientist I want to become.
## PubChemFetcher
This project uses the PubChemPy library to retrieve chemical information about theobromine from PubChem. The script displays its PubChem CID, molecular formula, molecular weight, and SMILES string. I also improved the output formatting to make the chemical information easier to read.
# MoleculeExplorer
This project uses RDkit to analyze molecules from their SMILES strings and calculate molecular descriptors. The program calculates exact molecular weight, hydrogen bond donors, hydrogen bond acceptors, TPSA, and number of rings. I tested the program with ethanol, acetic acid, and caffeine.
Through this project, I learned how SMILES can be converted into molecule objects and how different molecular descriptors can provide different information about a molecule's properties and structure.
# MakingDataWhole
This chapter 7 project explores missing ages in the Titanic dataset using Python in Pycharm. I first filled missing ages with the mean, then examined a correlation heatmap. Passenger class and number of siblings or spouses had the strongest numeric correlations with age in this dataset. 
I tested K-nearest neighbors (KNN) by hiding the ages of 143 passengers whose ages were known. It's mean absolute error was "9.96 years". A random forest tested on the same passengers had a slightly lower error of "9.70". I then used KNN to estimate the 177 originally missing ages. The mean age changed from "29.70" to "29.59 years", and no ages remained missing. 
The code saves a prediction plot, a correlation heatmap, and a completed CSV. The CSV marks which ages were estimated. These predictions are useful for analysis but should not be treated as a measured passenger ages.
# Chapter 7 AlkaneAnalysis 
I used the alkane dataset provided for Chapter 7 to study missing values and compare predictions models in PyCharm. Removing every incomplete row left 100 of the original 250 alkanes, so 60% of the dataset was lost. I compared the molecule size before and after deletion and tried mean imputation as a basic way to fill missing numerical values.
I then tested log-linear regression, K-nearest neighbors, random forests, and an averaged ensemble for viscosity, heat capacity, and thermal conductivity. Log-linear regression had the lowest test MAE for viscosity and thermal conductivity, whole the depth-15 random forest performed best for heat capacity. I also counted predictions with relative errors greater than 100%, since an average error can hide large individual mistakes. The code is in 'Chapter 7 AlkaneAnalysis/AlkaneAnalysis.py', and the source file is 'alkane_dataset.csv.'
## Chapter 7 — CobberImpute Concepts: Python Alkane Analysis
I used the alkane dataset in PyCharm to explore missing values. Removing incomplete rows left only 100 of 250 records, so 60% of the data was lost. I tried mean imputation, then compared log-linear regression, KNN, random forests, and an ensemble using MAE.
Log-linear regression performed best for viscosity and thermal conductivity, while the depth-15 random forest performed best for heat capacity on my test split. I used these models to fill the missing values for those three properties and saved the results, imputation flags, and a correlation heatmap. This helped me understand why deleting data can be costly and why estimated values should be clearly marked.
My code and outputs are in Chapter 7 AlkaneAnalysis. This is my Python analysis of the CobberImpute concepts, separate from MakingDataWhole.
## Chapter 8 - Error Metrics
I completed the CobberLearnChem activity for Chapter 8, but realized I had forgotten to complete the separate Error Metrics assignment. I went back and completed it in PyCharm, calculating MAE, MSE, and R² with NumPy and checking them against scikit-learn. The results matched. I created predicted-versus-actual and residual plots, added a readable values table, and highlighted the largest errors.
I also compared the four Chapter 8 datasets in Python. Low scatter performed best, while high scatter had the largest errors. The deviation plots helped me understand that a high R² can still hide systematic prediction errors. My code, datasets, metrics table, and plots are saved on GitHub in the Error Metrics folder.
## Chapter 9 - DecisionTreeClassifier 
I completed the Python solubility project using the 12 molecules provided in the workbook. I trained a decision tree using molecular weight, hydrogen bond donors, and hydrogen bond acceptors, then saved a labeled tree image.
I added colored nodes and readable text, and compared the original tree with one limited to depth 2. Training accuracy dropped from 100% to 83.3%, showing how a simpler tree can miss patterns. These accuracies describe the training data, not new molecules. My code and both tree images are in DecisionTreeClassifier.
## Chapter 10 - ElementClustering
I collected Group 1 atomic radii and first ionization energies from the Royal Society of Chemistry and saved the data with source links. I plotted the trend, standardized the two features, and used KMeans to form clusters with black Xs marking their centers. I also added a loop to try different cluster counts.
With two clusters, lithium and sodium grouped together, while the other four alkali metals formed the second group. With three clusters, the groups were Li–Na, K–Rb, and Cs–Fr. I repeated the analysis with Group 2, where beryllium and magnesium grouped separately from calcium, strontium, barium, and radium. This helped me see how the selected properties and cluster count affect the grouping.

## Chapter 11 – Gradient Descent
In this chapter, I generated a noisy dataset using the equation y = 2x + 5 and trained a linear regression model using scikit-learn. The model obtained a slope of 1.8840 and an intercept of 5.1289, which were close to the original parameters.
I also calculated the Mean Squared Error (MSE) for different combinations of slope and intercept. The best-fit line had an MSE of 3.3006, compared to 3.6206 for the true line and 52.9691 for the manually entered parameters.
The loss landscape helped me visualize how different combinations of slope and intercept affect the error and how minimizing the loss improves the model fit.
**Files:**
- [Python code](GradientDescent/GradientDescent.py)
- [Noisy data plot](GradientDescent/Noisy_Data.png)
- [Linear regression plot](GradientDescent/Regression_Fit.png)
- [Loss landscape](GradientDescent/Loss_Landscape.png)

## Chapter 12 - Weasel
In this chapter, I implemented an evolutionary algorithm inspired by Richard Dawkins' Weasel Program. I started with a random string and used a mutation rate of 5% to generate 100 offspring per generation. The fitness function compared each string with the target phrase, and the best-performing offspring was selected if it improved upon the parent.
The initial fitness was 1/28, and the algorithm reached a perfect fitness score of 28/28 after 63 generations. The fitness graph showed faster improvement during the initial generations and slower improvement as the string approached the target phrase.
This activity helped me understand how mutation and selection work together to improve a solution over multiple generations.
**Files:**
- [Python code](Weasel/Weasel.py)
- [Evolution output](Weasel/Evolution_Output.txt)
- [Fitness evolution plot](Weasel/Fitness_Evolution.png)

## Chapter 13: Artificial Neural Networks (ANNs)
In this chapter, I explored how artificial neural networks can be used to predict the boiling points of alkanes. I compared linear regression with an artificial neural network to understand how different models learn relationships between input variables and boiling points.
### Activities Completed
- Implemented linear regression and examined the residuals.
- Developed an artificial neural network using the ReLU activation function.
- Used butane as a held-out molecule to evaluate model generalization.
- Compared the predictions generated by linear regression and the neural network.
- Visualized the effect of the ReLU activation function.
### Files and Results
- `Artifical Neural Network.py` — Python implementation.
- `step2_linear_regression_fit.png` — Linear regression fit.
- `step2_linear_regression_residuals.png` — Residual analysis.
- `step4_butane_generalization.png` — Model generalization using butane.
- `step5_combined_comparison.png` — Comparison of model predictions.
- `step5_relu_input_plot.png` — ReLU activation visualization.
### Key Takeaway
This activity helped me understand how neural networks can learn nonlinear relationships and why evaluating a model on unseen data is important for determining its ability to generalize.

## Chapter 14: From Numbers to Neighborhoods — How Convolutional Neural Networks See
### Convolution and Feature Detection
In this chapter, I explored how Convolutional Neural Networks (CNNs) identify spatial patterns in images using convolution filters and activation functions.
Using Python, I created a 5 × 5 binary matrix representing a plus sign, where 1 represented a black pixel and 0 represented a white pixel. I applied horizontal, vertical, and diagonal filters using NumPy and SciPy. Zero padding was used to preserve the original image dimensions.
### Results and Observations
- The horizontal filter highlighted horizontal edges.
- The vertical filter highlighted vertical edges.
- The diagonal filter detected patterns near the intersection, with a maximum activation of 3 and a minimum activation of −3.
- ReLU converted negative activation values to zero while preserving positive values.
- Matplotlib was used to visualize and compare the original image, raw feature maps, and ReLU feature maps.
### What I Learned
I learned that convolution filters do not recognize an entire object directly. Instead, they detect numerical patterns within small neighborhoods of pixels. Different filters extract different features from the same image. By stacking multiple convolution layers, CNNs can combine simple features into more complex patterns, such as corners, junctions, and shapes.
This concept is particularly relevant to molecular structure recognition and medical image analysis.
### Sample Output
![Convolution Feature Maps](Chapter%2014%20-%20Convolution/Convolution_Feature_Maps.png)
### Python Code
[Convolution.py](Chapter%2014%20-%20Convolution/Convolution.py)

## Chapter 15 – Reinforcement Learning and Q-Learning
In this chapter, I implemented a Q-learning algorithm using the FrozenLake environment to understand how an agent learns through trial and error. The environment consisted of 16 states and four possible actions. Initially, all the Q-values were set to zero, and the agent gradually learned which actions were more rewarding by updating its Q-table using the Bellman equation.
The agent was trained for 30,000 episodes and tested on 100 episodes without exploration, achieving a success rate of 62%. The learning curve showed that the average reward increased from nearly zero to approximately 0.5 and remained relatively stable after around 11,000 episodes.
Through this exercise, I learned how exploration, exploitation, rewards, and previous experiences influence an agent's decision-making process. I also understood that learning does not necessarily guarantee success every time, especially in an environment where the outcome of an action is uncertain. Further training and hyperparameter optimization could potentially improve the success rate.
**Files:**
- `QLearning.py` – Q-learning implementation and policy evaluation.
- `QLearning_Progress.png` – Visualization of learning progress.
- `trained_q_table.npy` – Saved Q-table for future use.
**Learning Progress:**
![Q-Learning Progress](Chapter%2015%20-%20QLearning/QLearning_Progress.png)

## Chapter 16: California Housing Price Prediction
## Interactive app
https://cobberlearnchemprojects-agwcsmtkaqhcbe8vkdur5u.streamlit.app/ 
## Project Overview
The california housing project compares four regression models using dataset provided specifically for California houses: Linear Regress, Decision Tree, Random Forest, nad Support Vector Regressor. 
The data was split into 80% for training and 20% for testing. 
After training all four models, Random Forest performed the best on the test set, with the R^2 of 0.8046 and a mean absolute error of 0.3277 in $100,000 units and approximately $32,773. Median income had the strongest positive linear correlation with median house value. 
## Files
- 'app.py' : interactive web app.
- 'housing_regression.py' : data exploration, model comparison, graphs, and terminal predictions.
- 'housing_gui.py' : desktop prediction interface.
- 'outputs/' : model results, example predictions, and graphs.
- 'requirements.txt': required python libraries.
## Running locally 
From the repository folder, install the libraires and start the web app: 
```bash
python -m pip install -r CaliforniaHousing/requirements.txt
python -m streamlit run CaliforniaHousing/app.py
```
The app downloads the dataset and trains the model when it starts, so the first load requires an internet connection.
## Limitations
The dataset describes california census block group from 1990. Predictions are educaitonal estimates of median house values, not current market prices or apprisals for individual homes. Changing an input shows how the model responds; it does not establishes a cause-and effect relationship.

## Chapter 17: Iris Clustering — From Petals to Patterns
This project applies K-means clustering to 150 Iris flowers using four measurements: sepal length, sepal width, petal length, and petal width. These numerical features describe each flower, just as distance, angle, and energy describe molecular interactions in the CobberHbond lab.
### Method
The clustering model received only the four measurement columns. Species labels were kept separate and used afterward to evaluate the clusters. The dataset had no missing values. I used three clusters because the dataset contains three known species. However, the model was not given each flower's species. K-means used fit_predict() to find cluster centers and assign each flower to a group
based on its distance from those centers. Choosing a different number, such as seven, would ask the algorithm to divide the flowers into more groups. Those groups would not necessarily represent additional species. The script allows users to choose another cluster count without editing the code.
### Results
Setosa formed a clearly separated group with short, narrow petals. Versicolor and virginica overlapped, so their cluster assignments did not perfectly match their species.
Species percentages within each cluster using raw features:
| Cluster | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| 0 | 0.00% | 77.42% | 22.58% |
| 1 | 100.00% | 0.00% | 0.00% |
| 2 | 0.00% | 5.26% | 94.74% |

Each row describes the composition of one cluster and totals approximately 100%. As an enhancement, I compared raw features with features normalized to a range of 0 to 1.

| Features | Number of clusters | Adjusted Rand Index |
|---|---:|---:|
| Raw | 3 | 0.7302 |
| Normalized | 3 | 0.7163 |
Normalization slightly reduced agreement with the species grouping in this run. It changes the relative influence of the features and does
not guarantee better results. ARI measures agreement between groupings; it is not a percentage accuracy.
### Visualizations and Interpretation
The plots show petal length versus petal width, colored by either cluster assignment or actual species. K-means used all four features, even though the plots display only two.
Coloring by actual species reveals some differences from the cluster assignments, especially where versicolor and virginica overlap.
Cluster numbers and colors are arbitrary and do not identify species by themselves.
If the measurements showed no clear grouping, the plot could look more mixed without distinct gaps. K-means would still produce the requested number of clusters, so the existence of clusters alone does not prove that they are meaningful.
### Connection to Chemistry
Both this project and the hydrogen-bonding lab use unsupervised learning to group observations by numerical features without giving the model the answers. We then interpret the groups using outside knowledge. In the molecular lab, Cluster 1 stood out because its prominent pairs combined O–H or N–H donors with O or N acceptors. Its heatmap also showed a focused region at a preferred separation and direction. In the Iris project, the known species provided a way to check whether the groups
were meaningful.
I learned that clustering can reveal useful patterns without labels, but interpreting and validating those patterns still requires judgment. The 150 Iris samples were enough to show visible patterns in this dataset, although this does not guarantee generalization to all flowers.
### Running the Project
From the repository's main folder: python -m pip install pandas scikit-learn matplotlib
python Clustering/iris_clustering.py
The script saves plots, cluster assignments, species counts, species percentages, summary statistics, and comparison results in
Clustering/outputs. Press Enter at the optional cluster-count prompt to finish, or enter a whole number from 2 to 10 to explore another k.


## RESEARCH PROJECT: ESTROGEN_ANTAGONIST 
**RESEARCH PROJECT: ESTROGEN RECEPTOR ALPHA ANTAGONIST ACTIVITY**

 **Can Molecular Structure Guide Chemical Screening of Endocrine Disruptors? Predicting Estrogen Receptor Alpha Antagonist Activity Using Machine Learning Models**
 ****1. Research Overview**
The objective of this research project was to investigate whether molecular structural information could be used to predict chemical activity in the Tox21 estrogen receptor alpha (ERα) beta-lactamase (BLA) antagonist assay using machine learning.
The project involved dataset preparation, molecular fingerprint generation, chemical representation auditing, classifier comparison, cross-validation, decision threshold optimization, holdout evaluation, and the development of a graphical user interface (GUI) for chemical screening.
The final model was designed as a prioritization tool to identify chemicals that may warrant further experimental investigation rather than as a replacement for laboratory testing.
**2. Explain the BLA Assay Mechanism**
BLA stands for beta-lactamase, an enzyme used as a reporter to measure estrogen receptor activity. The ERα BLA assay uses genetically modified HEK293 cells containing the estrogen receptor ligand-binding domain attached to a GAL4 DNA-binding domain. Activation of this system stimulates the expression of a beta-lactamase reporter gene.
Beta-lactamase cleaves a fluorescent substrate, shifting its fluorescence from green toward blue. The ratio of blue to green fluorescence provides a measurement of reporter activity.
In antagonist mode, cells are exposed to estrogen and a test chemical. Chemicals that interfere with estrogen-induced receptor activity can reduce reporter expression and consequently decrease the fluorescence ratio.
A paired cell viability assay helps identify chemicals for which reduced reporter activity may be associated with cytotoxicity rather than receptor-specific antagonism.
**3. What Part of the Pathway Does an Active Molecule Disrupt?**
The intended biological endpoint is interference with estrogen receptor activation and subsequent gene transcription. A receptor antagonist may interact with the ligand-binding domain and prevent estrogen from fully activating the receptor.
However, activity in the BLA ratio assay does not necessarily establish direct receptor binding or receptor-specific antagonism. Chemicals may also interfere with cellular processes, reporter activity, or fluorescence measurements.
In this project, activity in the BLA ratio assay was used as the prediction target. The paired viability endpoint was examined separately to provide biological context and identify potential cytotoxicity-related confounding.

Viability information was not included as a predictor because the objective was to predict assay activity using molecular structure alone.

**4. How Does the Assay Apply to Women's Health?**

Estrogen signaling plays an important role in reproductive development, fertility, pregnancy, bone health, and hormone-responsive tissues.

Identifying environmental chemicals that interfere with estrogen signaling can help prioritize substances for further investigation of potential endocrine-disrupting effects.

Estrogen receptor antagonism is also relevant to breast cancer research. Certain breast cancers depend on estrogen signaling for growth, and therapeutic agents such as tamoxifen interfere with estrogen signaling in breast tissue.

However, activity in this assay alone does not demonstrate adverse human health effects, clinical effectiveness, or therapeutic safety. Additional mechanistic, toxicological, and exposure-related studies are necessary.

**5. Dataset Description**

The dataset was obtained from the EPA CompTox chemical data resources and contained paired ERα BLA antagonist ratio and cell viability assay information.

The original combined dataset contained 8,305 chemical records and 25 variables.

| Dataset characteristic | Number of records |
|---|---:|
| Original dataset | 8,305 |
| Records excluded due to missing SMILES | 432 |
| Eligible modeling records | 7,873 |
| Active ratio assay records | 999 |
| Inactive ratio assay records | 6,874 |
| Active viability records | 287 |
| Inactive viability records | 7,586 |

Approximately 12.69% of the eligible records were classified as active in the antagonist ratio assay, indicating substantial class imbalance.

#### Dataset Column Descriptions

| Column | Description |
|---|---|
| DTXSID | EPA Distributed Structure-Searchable Toxicity substance identifier. |
| PREFERRED NAME | Preferred chemical name in the source database. |
| CASRN | Chemical Abstracts Service Registry Number. |
| MOLECULAR FORMULA | Elemental composition of the chemical. |
| MONOISOTOPIC MASS | Molecular mass calculated using the principal isotope of each element. |
| SMILES | Text representation of molecular structure and atomic connectivity. |
| Morgan_Fingerprint | Binary molecular fingerprint representing structural environments. |
| TOXCAST ACTIVE | Number of ToxCast endpoints classified as active for a chemical. |
| TOXCAST TOTAL | Total number of ToxCast endpoints with results for a chemical. |
| % TOXCAST ACTIVE | Percentage of ToxCast endpoints classified as active. This is not percent receptor inhibition. |
| HIT CALL | Activity classification for the corresponding assay endpoint. |
| CONTINUOUS HIT CALL | Numerical score supporting the activity classification. |
| TOP | Modeled response amplitude from concentration-response analysis. |
| SCALED TOP | Modeled response scaled relative to the assay activity cutoff. |
| AC50 | Estimated concentration producing 50% of the modeled maximal response. |
| LOGAC50 | Base-10 logarithm of AC50. |

The suffixes `BLA_Ratio` and `BLA_Viability` distinguish measurements associated with the antagonist reporter endpoint and the paired cell viability endpoint, respectively.

AC50 estimates from inactive concentration-response curves should not be interpreted as confirmed biological potency or toxicity concentrations.

**6. Dataset Preparation and Molecular Representation**

Chemical structures were processed using RDKit. Valid SMILES representations were converted into canonical SMILES, and molecular fingerprints were generated using the following parameters:

- Fingerprint type: Morgan fingerprint
- Radius: 2
- Fingerprint length: 2,048 bits
- Representation: Binary
- Chirality: Not included

Molecular fingerprints were used as the sole input features for machine learning.

Chemical identifiers, assay response measurements, viability outcomes, and ToxCast activity summaries were not used as model predictors.

Additional dataset auditing examined:

- Missing structural information
- Repeated chemical identifiers
- Duplicate canonical SMILES
- Identical molecular fingerprints
- Conflicting activity classifications
- Different molecular structures producing identical fingerprints
- Relationships between antagonist activity and cell viability

Records with identical fingerprints were assigned to the same group during dataset splitting and cross-validation to reduce information leakage between training and evaluation datasets.

**7. Machine Learning Methodology**

Six classification approaches were evaluated:

1. Majority Class Baseline
2. Logistic Regression
3. Random Forest
4. Extra Trees
5. Radial Basis Function Support Vector Machine (RBF SVM)
6. XGBoost

The eligible dataset was divided into development and holdout subsets using stratified group-based splitting.

| Dataset | Total | Active | Inactive |
|---|---:|---:|---:|
| Development | 6,299 | 800 | 5,499 |
| Holdout | 1,574 | 199 | 1,375 |
| Total | 7,873 | 999 | 6,874 |

Five-fold stratified group cross-validation was performed on the development dataset using a random seed of 42.

Class weighting was used in the applicable classifiers to address class imbalance. Synthetic oversampling was not performed.

Model performance was assessed using accuracy, balanced accuracy, precision, recall, specificity, F1-score, F2-score, ROC-AUC, average precision, and confusion matrices.

**8. Classifier Comparison**

Average precision was used as an important model comparison metric because of the substantial class imbalance.

| Classifier | Mean Cross-Validation Average Precision |
|---|---:|
| RBF SVM | 0.4353 |
| Extra Trees | 0.4307 |
| Random Forest | 0.4277 |
| XGBoost | 0.3831 |
| Logistic Regression | 0.3323 |
| Majority Class Baseline | 0.1270 |

The RBF SVM achieved the highest mean cross-validation average precision and was selected for further decision threshold optimization.

**9. Decision Threshold Optimization**
The initial classification threshold produced a substantial number of false-negative predictions.

Because the intended application was chemical screening, identifying potentially active chemicals was prioritized over maximizing overall classification accuracy.

Decision threshold optimization was performed using pooled out-of-fold predictions from the development dataset. The F2-score was used because it places greater emphasis on recall than precision.

The selected RBF SVM decision threshold was:

`-0.5992929570030026`

The revised threshold was selected using development predictions rather than holdout predictions. However, the holdout dataset had previously been evaluated using the original threshold and should not be considered a completely untouched external validation dataset.

### 10. Final Model Performance

The optimized RBF SVM was evaluated on the holdout dataset containing 1,574 chemical records.

| Evaluation Metric | Original Threshold | Optimized Threshold |
|---|---:|---:|
| Accuracy | 0.8564 | 0.7008 |
| Balanced Accuracy | 0.6750 | 0.7385 |
| Precision | 0.4322 | 0.2679 |
| Recall | 0.4322 | 0.7889 |
| Specificity | 0.9178 | 0.6880 |
| F1-score | 0.4322 | 0.4000 |
| ROC-AUC | 0.8187 | 0.8187 |
| Average Precision | 0.4155 | 0.4155 |

#### Holdout Confusion Matrix Comparison

| Classification Outcome | Original Threshold | Optimized Threshold |
|---|---:|---:|
| True Positives | 86 | 157 |
| True Negatives | 1,262 | 946 |
| False Positives | 113 | 429 |
| False Negatives | 113 | 42 |

Threshold optimization increased recall from 43.22% to 78.89%, allowing the model to identify 71 additional active chemical records while reducing false negatives from 113 to 42.

This improvement came at the cost of increased false-positive predictions and reduced precision.

The final model therefore represents a recall-oriented chemical screening approach rather than a definitive classification system.

**11. Chemical Screening Graphical User Interface**

A graphical user interface was developed using Python and Tkinter to demonstrate the practical application of the final trained model.

The GUI allows users to:

- Search for chemicals using a DTXSID or CAS Registry Number.
- Retrieve experimentally measured antagonist and viability classifications when available in the local dataset.
- Provide a molecular SMILES representation for chemicals without available measured results.
- Generate Morgan fingerprints using the same parameters employed during model development.
- Obtain a predicted antagonist activity classification.
- View the model decision score.

The GUI distinguishes experimentally measured results from machine learning predictions.

The SVM decision score represents the model's classification score and should not be interpreted as a calibrated probability of antagonist activity.

**12. Environmental Candidate Chemical Screening**

A panel of 20 environmental candidate chemicals was evaluated using the final optimized RBF SVM model.

The candidate screening process examined whether chemicals had matching records in the local assay dataset or identical fingerprints in the modeling dataset before generating predictions.

Of the 20 candidate chemicals:

- 18 were provisionally predicted to be active.
- 2 were provisionally predicted to be inactive.

The following five chemicals were provisionally prioritized for further investigation based on model scores and environmental relevance.

| Chemical | SVM Decision Score |
|---|---:|
| 6PPD-Quinone | 0.276453 |
| HFPO-DA | 0.121832 |
| PFMBA | 0.085545 |
| 9Cl-PF3ONS | 0.043015 |
| Alachlor OA | -0.179394 |

These candidates represent environmental contaminants and transformation products associated with areas such as tire-derived pollution, PFAS contamination, and agricultural chemical degradation.

Candidate chemical identities, supplied molecular structures, and environmental evidence require additional independent verification. Absence from the local assay dataset does not establish that a chemical has never been experimentally tested elsewhere.

The candidate predictions should therefore be interpreted as preliminary research prioritizations.

**13. Repository Organization**

All research files are located within the `Reseach_Estrogen Antagonist` directory.

| File or Directory | Purpose |
|---|---|
| Master_BLA_8000(in) (1).csv | Original combined assay dataset |
| Reseach_Estrogen Antagonist.py | Preliminary exploratory modeling |
| Train_models_v2.py | Dataset preparation and molecular fingerprint generation |
| Train_classifiers.py | Initial classifier training and evaluation |
| Fix_PR_Curve.py | Correction of the initial precision-recall visualization |
| Audit_Dataset_v3.py | Expanded dataset and molecular representation auditing |
| Generate_CV_Confusion_Matrices_v3.py | Cross-validation confusion matrices |
| Revisit_Classifiers_v3.py | Classifier reassessment and threshold optimization |
| Evaluate_Final_Model_V3.py | Final model evaluation |
| Chemical_Screening_GUI_v3.py | Chemical screening graphical user interface |
| Screen_Candidate_Chemicals_v3.py..py | Environmental candidate screening |
| Environmental_candidate_panel (2).xlsx | Environmental candidate input panel |
| Results_v2/ | Initial analysis results and trained model |
| Results_v3/ | Expanded auditing and final research results |
| Results_v3/Final_Model/ | Final trained model, metadata, predictions, and evaluation figures |
| Results_v3/Candidate_Screening/ | Candidate screening results and Excel workbook |
| Results_v3/CV_Confusion_Matrices/ | Cross-validation confusion matrices |
| Results_v3/GUI_Demonstration_PNG screeshots/ | GUI demonstration screenshots |

The V2 results are retained to document the progression of the research. The V3 results represent the final analysis and should be used when interpreting the reported model performance.

**14. Software Requirements**

The project was developed using Python and the following package versions:

| Package | Version |
|---|---|
| NumPy | 2.5.3 |
| pandas | 3.0.6 |
| Matplotlib | 3.11.1 |
| scikit-learn | 1.9.1 |
| RDKit | 2026.3.6 |
| XGBoost | 3.4.1 |
| joblib | 1.6.0 |
| openpyxl | 3.1.5 |
| requests | 2.34.2 |

Required packages can be installed using:

```bash
python -m pip install numpy pandas matplotlib scikit-learn rdkit xgboost joblib openpyxl requests
```

Tkinter is also required for the graphical user interface. It is included with many standard Python installations.

Matching the original package versions is recommended when loading the serialized trained model.

**15. How to Run the Project**

From the repository root, navigate to the research directory:

```bash
cd "Reseach_Estrogen Antagonist"
```

The intended analysis workflow is:

```bash
python Train_models_v2.py
python Train_classifiers.py
python Fix_PR_Curve.py
python Audit_Dataset_v3.py
python Generate_CV_Confusion_Matrices_v3.py
python Revisit_Classifiers_v3.py
python Evaluate_Final_Model_V3.py
```

To launch the chemical screening GUI:

```bash
python Chemical_Screening_GUI_v3.py
```

To perform environmental candidate screening:

```bash
python Screen_Candidate_Chemicals_v3.py..py
```

The trained final model and its associated metadata are included in the repository. Retraining is not intended to be necessary for demonstrating the GUI.

Although the scripts and generated results are provided, complete end-to-end reproducibility on an independent computer has not yet been verified.

**16. Research Limitations**

- The dataset exhibited substantial class imbalance.
- Molecular fingerprints do not capture all aspects of chemical structure and biological activity.
- Different chemical structures may produce identical fingerprints.
- Conflicting experimental classifications were present within some molecular representation groups.
- Fingerprint-based grouping reduces identical-representation leakage but does not establish scaffold-level generalization.
- Antagonist assay activity may be influenced by cytotoxicity or assay interference.
- Increased recall resulted in a higher number of false-positive predictions.
- SVM decision scores are not calibrated probabilities.
- Candidate chemical identities and environmental relevance require further independent verification.
- Experimental validation is necessary before interpreting predictions as confirmed estrogen receptor antagonism or adverse health effects.

**17. Conclusion**

This project demonstrated that molecular structural fingerprints can provide useful information for predicting ERα BLA antagonist assay activity.

Among the evaluated classifiers, the RBF SVM achieved the highest mean cross-validation average precision. Decision threshold optimization improved holdout recall from 43.22% to 78.89%, substantially reducing the number of missed active chemicals.

The final model and graphical user interface demonstrate how machine learning can support chemical screening and environmental research prioritization.

Rather than replacing experimental assays, this approach provides a computational method for identifying chemicals that may warrant additional biological and toxicological investigation.

## Chapter 18 - CartPole Reinforcement Learning
In this chapter, I implemented the CartPole-v1 environment using Gymnasium and compared random and rule-based policies over 20 episodes each. The random policy achieved an average reward of 26.80, while the rule-based policy achieved an average reward of 43.10, showing an improvement of approximately 60.82%.
Both CartPole and CobberTitrator follow the same reinforcement learning cycle of observing a state, selecting an action, receiving a reward, and transitioning to a new state. However, CartPole focuses on balancing a pole, while CobberTitrator focuses on reaching the titration endpoint.
The random actions in CartPole were similar to the early exploration episodes of CobberTitrator, where the agent does not yet have an effective strategy.
I also observed variability between episodes due to differences in initial conditions and action selection. The standard deviation decreased from 20.47 for the random policy to 8.04 for the rule-based policy, showing that the rule-based approach was more consistent.
Although the rule-based policy performed better, neither policy learned over time because no learning algorithm was implemented in this comparison.

## Chapter 19 - ImageClassifier
In this chapter, I used the pretrained VGG16 convolutional neural network with ImageNet weights to classify an image of a Golden Retriever. I resized the image to 224 × 224 pixels, converted it into a numerical array, preprocessed the pixel values, and obtained the top five predicted classes.
The model correctly identified the Golden Retriever with a confidence score of 65.52%. For the extension, I implemented a 70% confidence threshold. Although the highest-ranked prediction was correct, it was not accepted because its confidence was below the selected threshold.
VGG16 identifies patterns such as edges, textures, shapes, and more complex visual features. This is similar to how chemists identify molecular structures by recognizing characteristic patterns in experimental data.
One limitation of the pretrained model is that it can only predict classes from its training categories. Image quality, lighting, background, and unfamiliar objects can affect its predictions. A high confidence score also does not necessarily guarantee a correct classification.
Image classification could be applied in chemistry to analyze microscopy images, identify particles, classify materials, and assist with quality control. However, automated predictions should be validated before being used in scientific decisions. Training data bias, incorrect classifications, transparency, and human oversight are important ethical considerations.
This activity helped me understand how CNNs transform raw pixel data into meaningful predictions and why confidence thresholds are important when interpreting automated classifications.

## Chapter 20 - StructureComparison

In this chapter, I compared the experimentally determined structure of the insulin A-chain (PDB ID: 1TRZ) with its AlphaFold-predicted structure generated using ColabFold.

I used Biopython to load the PDB files, verify matching protein sequences, align the structures using corresponding alpha-carbon atoms, and calculate the root mean square deviation (RMSD).

The structural comparison produced an RMSD of approximately 0.686 Å, indicating excellent agreement between the experimental and predicted structures. The mean per-residue distance was 0.5822 Å, with the largest structural difference occurring at residue 8, where the distance was 1.5299 Å.

I also analyzed AlphaFold's per-residue pLDDT confidence scores. The maximum confidence score was 97.75, while residue 8 had a confidence score of 96.56 despite having the largest structural difference.

For the extension, I investigated the correlation between pLDDT confidence scores and per-residue structural distances. The Pearson correlation coefficient was −0.1296, indicating a weak negative relationship.

The experimental and predicted structures were visualized using a 3D backbone overlay, with the experimental structure in blue and the AlphaFold prediction in red. I also generated a PyMOL script and an interactive NGLView HTML visualization.

This activity helped me understand AlphaFold's ability to predict protein structures accurately and the importance of experimental validation. High prediction confidence does not necessarily guarantee exact structural agreement.

The highest-ranked unrelaxed AlphaFold prediction was used instead of the relaxed prediction specified in the workbook.
**Files:**
- [Python code](Chapter%2020_StructureComparison/StructureComparison.py)
- [Experimental structure](Chapter%2020_StructureComparison/1TRZ_chain_A_cleaned.pdb)
- [Numerical results](Chapter%2020_StructureComparison/StructureComparison_Results.txt)
- [Residue analysis](Chapter%2020_StructureComparison/Residue_Analysis.csv)
- [Residue distances](Chapter%2020_StructureComparison/Residue_Distances.png)
- [AlphaFold confidence](Chapter%2020_StructureComparison/AlphaFold_Confidence.png)
- [Confidence correlation](Chapter%2020_StructureComparison/Confidence_Correlation.png)
- [3D structure overlay](Chapter%2020_StructureComparison/Structure_Overlay.png)
- [Aligned experimental structure](Chapter%2020_StructureComparison/Experimental_Aligned.pdb)
- [Aligned AlphaFold structure](Chapter%2020_StructureComparison/AlphaFold_Aligned.pdb)
- [PyMOL script](Chapter%2020_StructureComparison/visualize_alignment.pml)
- [Interactive HTML visualization](Chapter%2020_StructureComparison/Structure_Visualization.html)
