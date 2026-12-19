---
layout: post
title: "Ensemble Learning in Machine Learning: What Makes XGBoost, LightGBM and CatBoost Different"
author: sole
description: "What is ensemble learning in machine learning? Learn how bagging and boosting work, what problem XGBoost, LightGBM and CatBoost each solve, and when to use each one."
excerpt: "What is ensemble learning in machine learning? Learn how bagging and boosting work, what problem XGBoost, LightGBM and CatBoost each solve, and when to use each one."
categories: [Data Science, Machine Learning]
image: assets/images/posts/ensemble-learning-in-machine-learning/ensemble-learning-cover.png
---

Ensemble learning is behind the models that we use the most with tabular data: random forests, XGBoost, LightGBM and CatBoost. We import them, call `fit()`, and most of the time, they work really well.

But why are there three gradient boosting libraries? What does CatBoost do that XGBoost doesn't? If you can't answer these questions, you are not alone, because most articles about ensemble learning mention the three of them in one sentence, and move on to the code.

**The short answer, up front:** ensemble learning in machine learning consists of combining the predictions of several models to obtain a better one. XGBoost, LightGBM and CatBoost are ensembles of decision trees, and each one was created to solve a different problem: XGBoost controls overfitting, LightGBM makes training fast on large datasets, and CatBoost handles categorical variables without leaking the target.

This article will explore the following:

- What ensemble learning is, and why it works
- The main ensemble learning methods: bagging and boosting
- What XGBoost, LightGBM and CatBoost address, and what makes them powerful
- How they compare on real and simulated data
- When to use each one
- The advantages and limitations of ensemble learning

## What Is Ensemble Learning in Machine Learning?

Ensemble learning is a technique that trains several machine learning models and combines their predictions into one. The group of models is called an ensemble, and each one of its members is a base model, or base learner.

We do the same in real life. Before an important decision, we ask several people for their opinion. Each one has a different view, and different blind spots, so we weigh all the opinions and then decide.

### Why Does Ensemble Learning Work?

Every model makes errors. If the models make different errors, the wrong ones are outvoted by the right ones.

Let's say that we have three models, and each one classifies five observations. The tick means that the model was right:

| | Obs 1 | Obs 2 | Obs 3 | Obs 4 | Obs 5 |
| --- | --- | --- | --- | --- | --- |
| Model 1 | ✓ | ✓ | ✗ | ✓ | ✓ |
| Model 2 | ✓ | ✗ | ✓ | ✓ | ✓ |
| Model 3 | ✗ | ✓ | ✓ | ✓ | ✗ |
| Majority vote | ✓ | ✓ | ✓ | ✓ | ✓ |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

Every model is wrong at least once, but the majority vote is always right. If the three models had failed on the same observations, voting would have changed nothing.

So the key question in ensemble learning is: how do we build models that make different errors?

### Why Are Most Ensembles Made of Decision Trees?

Decision trees capture non-linear relationships, which makes them more versatile than linear models.

A linear model assumes that the target changes at a constant rate with each variable. If we predict the price of a car from its age, for example, it assumes that the car loses the same value every year. In reality, cars lose a lot of value in the first years, and much less later on.

A decision tree doesn't make that assumption. It splits the data with a sequence of questions, like "is the car older than 3 years?", until it reaches a final group, called a leaf. The prediction is the average, or the most frequent class, of the observations in that leaf.

With enough questions, the tree can follow relationships of any shape. So when we combine many trees, we obtain a model that adapts to very different datasets.

## Ensemble Learning Methods

There are two main methods to create ensembles of decision trees: bagging and boosting. They differ in how they train the trees, and in how they combine them.

### Bagging and Random Forests

Bagging stands for bootstrap aggregating. It creates several datasets by sampling rows at random, with replacement, from the training set. Then, it trains one deep tree on each dataset, and averages their predictions:

![Ensemble learning with bagging: several bootstrap samples are drawn from the training set, a decision tree is trained on each one of them, and their predictions are aggregated into the final prediction.]({{ site.baseurl }}/assets/images/posts/ensemble-learning-in-machine-learning/bagging.png)

Random forests go one step further. At each split, they only consider a random subset of the features, so the trees are even more different from each other.

In bagging, the trees are independent. We can train them in parallel, and adding more trees doesn't lead to more overfitting, the performance just stops improving at some point.

### Boosting

In boosting, the trees are trained one after the other, and each tree learns from the errors of the previous ones:

![Ensemble learning with boosting: the trees are trained in sequence, each one learns from the errors of the previous trees, and the final prediction is the weighted sum of the trees.]({{ site.baseurl }}/assets/images/posts/ensemble-learning-in-machine-learning/boosting.png)

The idea comes from a theoretical question: can we turn a model that is slightly better than chance into a very accurate one? In 1990, Robert Schapire proved that we can, and boosting was born.

AdaBoost, the first popular boosting algorithm, gives more weight to the observations that the previous trees got wrong. Gradient boosting machines do something different: each new tree predicts the errors of the ensemble so far.

### Gradient Boosting: An Example

Let's say that we want to predict the price of a house that costs 300. We start by predicting the average price, which is 210, so the error is 90.

The next tree is trained to predict that error. If it predicts exactly 90, and we multiply it by a learning rate of 0.5, the new prediction is 210 + 45 = 255. The error is now 45, and that's what the following tree will try to predict.

The errors are also called residuals, or more generally, **gradients**. Keep this word in mind, because we'll need it to understand XGBoost, LightGBM and CatBoost.

### Bagging vs Boosting

This table summarizes the differences between bagging and boosting:

| | Bagging | Boosting |
| --- | --- | --- |
| Base models | Deep trees | Shallow trees |
| Training | In parallel | In sequence |
| Combination | Average or vote | Weighted sum |
| Mainly reduces | Variance | Bias |
| Examples | Random forests | AdaBoost, XGBoost, LightGBM, CatBoost |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

Variance is the error that comes from being too sensitive to the training data. Bias is the error that comes from a model that is too simple to capture the patterns.

> If you want to understand these models from the inside, check out our course [Master Tree Ensemble Models](https://www.trainindata.com/p/master-tree-ensemble-models). We start with a single decision tree, move on to random forests and AdaBoost, and then take XGBoost, LightGBM and CatBoost apart, piece by piece.

[![Master Tree Ensemble Models, online course.]({{ site.baseurl }}/assets/images/posts/ensemble-learning-in-machine-learning/tree-ensemble-models-course.png)](https://www.trainindata.com/p/master-tree-ensemble-models)

## The Limitations of Traditional Gradient Boosting

Gradient boosting was already very accurate before XGBoost. So why did we need new libraries? Because the original algorithm has three problems:

1. **It overfits easily.** Each tree corrects the errors of the previous ones, so sooner or later, the trees start to learn the noise.
2. **It's slow.** To find the best split, it evaluates every value of every feature, for every node of every tree.
3. **It doesn't know what to do with categories.** We need to encode the categorical variables first, and the most powerful encodings can leak the target.

XGBoost, LightGBM and CatBoost share the same foundation, and each one became famous for solving one of these problems. Let's take a look.

## XGBoost: Gradient Boosting That Controls Overfitting

[XGBoost](https://arxiv.org/abs/1603.02754) stands for extreme gradient boosting. It was presented in a scientific article in 2016, but by then, it was already dominating data science competitions: of the 29 winning solutions published on Kaggle's blog in 2015, 17 used XGBoost.

### A Penalty for Complex Trees

Traditional gradient boosting chooses the splits that reduce the error the most. XGBoost also asks: is the improvement large enough to justify a more complex tree?

It does so by adding a penalty to the function that it optimizes. The penalty has two parts:

- **`gamma`**: the cost of adding a new leaf. If a split doesn't improve the model by more than this value, XGBoost doesn't make it.
- **`lambda`**: shrinks the values that the leaves predict towards 0.

Let's see how `lambda` works with an example. Let's say that the average error of the observations in a leaf is 11. Traditional gradient boosting would predict 11, no matter how many observations there are.

With the squared error, XGBoost divides the sum of the errors by the number of observations plus `lambda`. If `lambda` is 1, and the leaf has 2 observations, the prediction is 22 / (2 + 1) = 7.3. If the leaf has 100 observations, the prediction is 1100 / (100 + 1) = 10.9.

In other words, XGBoost doesn't trust the leaves with few observations, which are the ones that tend to capture noise.

### Gradients and Hessians

Traditional gradient boosting uses the gradient to decide in which direction the prediction should move. XGBoost also uses the second derivative of the loss, the hessian, which tells how quickly the gradient changes.

Think of walking down a hill in the fog. The gradient tells you which way is down. The hessian tells you how the slope is changing, so you can decide how long your next step should be.

Thanks to this, XGBoost finds better values for the leaves, and it works in the same way for any loss function with a first and a second derivative. That's why we can use it for regression, classification and ranking, or even with our own loss function.

### Missing Values Without Imputation

XGBoost was also designed for data with missing values. At each split, it tries to send the observations with missing data to the left, then to the right, and keeps the option that improves the model the most:

![How XGBoost handles missing values: for each candidate split, it sends the missing values to the left and to the right, and it keeps the split and the direction with the highest gain.]({{ site.baseurl }}/assets/images/posts/ensemble-learning-in-machine-learning/xgboost-missing-values.png)

So the fact that a value is missing becomes information. If the customers who don't declare their income are more likely to default, XGBoost can learn it, and we don't need to [impute the missing data](https://blog.trainindata.com/your-guide-to-missing-values-imputation/) first.

With sparse data, that is, data with a lot of zeros or missing values, this algorithm also skips the empty entries. In the experiments of its authors, this was 50 times faster than a version that didn't.

### When to Use XGBoost

- You want fine control over overfitting. XGBoost has many parameters to regularize the trees.
- Your data has missing values, or it's sparse.
- You need a custom loss function.
- You need a mature library, that works with many languages and platforms.

## LightGBM: Gradient Boosting for Large Datasets

[LightGBM](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree) was created at Microsoft, and presented in 2017. Its goal was to train gradient boosting machines on datasets with millions of rows and thousands of features, in a reasonable time.

Most of the training time goes into finding the best split. And that time depends on three things: the number of candidate splits, the number of rows and the number of features. LightGBM reduces all of them.

### Fewer Splits: Histograms

If a variable has 1 million different values, there are almost 1 million ways to split it. LightGBM sorts the values into a maximum of 255 bins, or intervals, before the training, and then evaluates only the limits between the bins:

![How LightGBM uses histograms: the values of a feature are grouped into bins once, before the training, and the same bins are used to find the splits of all the trees.]({{ site.baseurl }}/assets/images/posts/ensemble-learning-in-machine-learning/lightgbm-histogram.png)

We go from almost 1 million candidates to 254. The split may not be the perfect one, but as we'll see later, the performance is practically the same.

### Fewer Rows: GOSS

Not all the observations are equally useful. Those with a large gradient are poorly predicted, so there's a lot to learn from them. Those with a small gradient are already well predicted.

Gradient-based one-side sampling, or GOSS, keeps all the observations with large gradients, and takes a random sample of the rest. Then, it gives more weight to the sampled ones, to compensate for those that were left out.

### Fewer Features: EFB

When we [one-hot encode](https://blog.trainindata.com/one-hot-encoding-categorical-variables/) a variable with 100 categories, we obtain 100 features, and for each row, only one of them is different from 0.

Exclusive feature bundling, or EFB, detects the features that are almost never different from 0 at the same time, and merges them into one. So LightGBM can go through 1 feature instead of 100, with little or no loss of information.

### Leaf-Wise Tree Growth

XGBoost grows the trees level by level: it splits all the nodes at one depth before moving on to the next. LightGBM always splits the leaf that improves the model the most, wherever it is:

![Depth-wise vs leaf-wise growth: XGBoost splits the nodes closest to the root first, while LightGBM splits the leaf with the highest gain.]({{ site.baseurl }}/assets/images/posts/ensemble-learning-in-machine-learning/depth-wise-vs-leaf-wise.png)

With the same number of leaves, leaf-wise trees usually reduce the error faster. The price is that they can become very deep in some branches, and end up with leaves that contain few observations.

That's why LightGBM can overfit small datasets. To avoid it, reduce `num_leaves`, increase `min_data_in_leaf`, or set a limit with `max_depth`.

### When to Use LightGBM

- Your dataset is large, with hundreds of thousands of rows or more.
- You have many features, and especially if they are sparse.
- You need to train many models, for example, to [tune the hyperparameters](https://blog.trainindata.com/hyperparameter-tuning-for-machine-learning/).

## CatBoost: Gradient Boosting for Categorical Variables

[CatBoost](https://arxiv.org/abs/1706.09516) stands for categorical boosting. It was created at Yandex, and its authors focused on a different problem: **target leakage**.

### The Problem With Target Encoding

Let's say that we want to predict if a customer will buy a product, and one of the variables is the city. If there are thousands of cities, one-hot encoding would create thousands of features.

A popular alternative is [target encoding](https://blog.trainindata.com/target-encoder-a-powerful-categorical-encoding-method/), which replaces each city with the average of the target. The problem is that the target of each customer is part of that average.

If there's only one customer from Boston, and they bought the product, the encoding for Boston is 1, which is the answer. The model learns to trust the encoding, but with new customers, it won't contain the answer anymore.

### Ordered Target Statistics

CatBoost solves this with a very elegant idea. It sorts the rows at random, as if they had arrived one after the other, and encodes each row using only the rows that came before:

![Target encoding vs CatBoost's ordered encoding: target encoding uses the target of the row itself, so the only customer from Boston is encoded with their own target. Ordered encoding only uses the previous rows, so it starts with a prior value.]({{ site.baseurl }}/assets/images/posts/ensemble-learning-in-machine-learning/ordered-target-statistics.png)

In this example, the prior is the average of the target in the entire dataset, 0.6. It's the value that we use when we don't have previous information about the city.

With ordered encoding, the customer from Boston gets a 0.6, so the target doesn't leak. The last customer from New York gets a 0.53, calculated with the two previous customers from New York and the prior.

The first rows have little history, so their encodings are not very reliable. To compensate for this, CatBoost uses several random orders.

### Ordered Boosting

The authors of CatBoost noticed that gradient boosting has a similar leak. The errors that we use to train the next tree come from a model that has already seen those same rows, so they are smaller than the errors with new data.

Ordered boosting applies the same trick: the error of each row is calculated with a model that was trained only on the previous rows. In the experiments of the authors, it helped mainly with small datasets.

### Feature Combinations

Sometimes, the information is in the combination of two variables. Maybe people from New York buy from their phones, and people from Seattle buy from their computers, so neither the city nor the device is predictive on its own.

CatBoost combines the categorical variables automatically while it grows the trees, and encodes the combinations, like "New York + phone", in the same way. In the experiments of its authors, combining pairs of variables gave most of the improvement.

### Symmetric Trees

Finally, CatBoost uses a special type of tree, called symmetric or oblivious. All the nodes at the same level ask the same question:

![CatBoost's symmetric tree: all the nodes at the same depth use the same feature and threshold to split the data.]({{ site.baseurl }}/assets/images/posts/ensemble-learning-in-machine-learning/catboost-oblivious-tree.png)

These trees are less flexible, so they are less prone to overfitting. And they are very fast at making predictions: a tree with 6 levels only needs to answer 6 questions, and the answers give directly the position of the leaf.

### When to Use CatBoost

- You have categorical variables, and especially if they have many categories, like a postcode or a product ID.
- You want good results without much tuning, or without encoding the variables yourself.
- You need fast predictions.

## XGBoost vs LightGBM vs CatBoost: A Comparison

Let's see if these unique selling points hold up in practice.

### CatBoost and Categorical Variables

For the first test, I used the [Amazon employee access](https://www.openml.org/d/4135) dataset, where the goal is to predict if an employee will be granted access to a resource. It has 32,769 rows and 9 variables, all of them categorical, and one of them has 7,518 categories.

We'll compare two ways of handling the categorical variables:

- **Native support:** we pass the variables as they are, and each library handles them in its own way.
- **Target encoding:** we replace each category with the mean of the target, with the [MeanEncoder](https://feature-engine.trainindata.com/en/latest/api_doc/encoding/MeanEncoder.html) from Feature-engine, and then train the model.

To make the comparison fair, all the models have 300 trees and a learning rate of 0.1. The encoder goes inside a pipeline, so in each fold of the cross-validation, it learns the encodings from the training data only:

```
from catboost import CatBoostClassifier
from feature_engine.encoding import MeanEncoder
from lightgbm import LGBMClassifier
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

data = fetch_openml(data_id=4135, as_frame=True, parser="liac-arff")

X = data.data.astype(str).astype("category")
y = (data.target == "1").astype(int)

# The same number of trees and learning rate for all the models
params = {"n_estimators": 300, "learning_rate": 0.1, "random_state": 0}

xgboost = XGBClassifier(enable_categorical=True, **params)
lightgbm = LGBMClassifier(verbose=-1, **params)
catboost = CatBoostClassifier(verbose=0, **params)

# Target encoding: replaces each category with the mean of the target
encoder = MeanEncoder(
    variables=list(X.columns), smoothing="auto", unseen="encode",
)

models = {
    "xgboost": xgboost,
    "lightgbm": lightgbm,
    "catboost": catboost,
    "target encoding + xgboost": make_pipeline(encoder, xgboost),
    "target encoding + lightgbm": make_pipeline(encoder, lightgbm),
    "target encoding + catboost": make_pipeline(encoder, catboost),
}

# CatBoost needs to know which variables are categorical
fit_params = {"catboost": {"cat_features": list(X.columns)}}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

for name, model in models.items():
    scores = cross_val_score(
        model, X, y, cv=cv, scoring="roc_auc", params=fit_params.get(name),
    )
    print(name, scores.mean().round(3), scores.std().round(3))
```

These are the [ROC-AUC](https://blog.trainindata.com/auc-roc-analysis/) values:

| Model | Native support | Target encoding |
| --- | --- | --- |
| CatBoost | 0.893 ± 0.010 | 0.804 ± 0.008 |
| XGBoost | 0.870 ± 0.009 | 0.795 ± 0.007 |
| LightGBM | 0.854 ± 0.009 | 0.801 ± 0.012 |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

With its native support, CatBoost has the best performance. When we encode the variables before training, it loses its advantage, and the 3 libraries perform similarly.

I repeated the comparison with 500 and 1,000 trees, and CatBoost was still the best. With only 100 trees, XGBoost was slightly better, 0.868 against 0.857, so give CatBoost enough trees.

I also repeated it with 2 datasets whose variables have few categories, and there, the 3 libraries had a similar performance. In the adult dataset, for example, the ROC-AUC was between 0.928 and 0.930 for all of them.

### Training and Prediction Speed

For the second test, I simulated a dataset with 1 million rows and 50 numerical variables, and trained 300 trees with each library. Then, I made predictions for 250,000 new rows:

| Model | Training | Prediction | Test ROC-AUC |
| --- | --- | --- | --- |
| XGBoost, exact splits | 157 s | 73 ms | 0.946 |
| XGBoost, histograms | 6 s | 77 ms | 0.946 |
| LightGBM | 8 s | 428 ms | 0.945 |
| LightGBM, with GOSS | 6 s | 429 ms | 0.944 |
| CatBoost | 10 s | 30 ms | 0.944 |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

The histograms made XGBoost 25 times faster, with the same performance. And CatBoost, with its symmetric trees, was the fastest at making predictions.

These times come from my laptop, with one dataset and without tuning, so they'll be different on your computer. But in this test, LightGBM was no longer much faster than the others.

### The Three Libraries Learn From Each Other

XGBoost adopted the histograms, and today, it uses them by default. It can also grow the trees leaf-wise, and handle categorical variables. CatBoost can grow other types of trees too.

So if you read that LightGBM is 10 times faster than XGBoost, check the date of the article.

### Check the Default Parameters

Here's something that surprises a lot of people: some of the most famous features of these libraries are off by default. These are the defaults in the latest versions, at the time of writing:

| Library | On by default | Off by default |
| --- | --- | --- |
| XGBoost | `lambda` (1), histograms, missing values | `gamma` (0), so there's no cost for adding leaves |
| LightGBM | Histograms, EFB, leaf-wise growth | GOSS, use `data_sample_strategy="goss"` |
| CatBoost | Ordered encoding, symmetric trees | Ordered boosting on CPU, use `boosting_type="Ordered"` |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

And CatBoost's encoding only works if we indicate which variables are categorical, with the parameter `cat_features`. If you encode the variables before, you are giving up its main advantage.

## Which Ensemble Learning Algorithm Should You Use?

Use this table to decide where to start, and then compare the models on your own data.

| Your situation | Try first | Why |
| --- | --- | --- |
| Categorical variables with many categories | CatBoost | Ordered encoding, feature combinations |
| Millions of rows, or thousands of sparse features | LightGBM or XGBoost | Histograms, plus EFB in LightGBM |
| Missing or noisy data, custom loss | XGBoost | Regularization, learned direction for missing data |
| Very fast predictions | CatBoost | Symmetric trees |
| Little time for tuning | CatBoost or random forests | Good performance with the defaults |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

 When I compared [classifiers on 37 imbalanced datasets](https://blog.trainindata.com/best-classifiers-for-imbalanced-data/), XGBoost had the highest ROC-AUC in 10, random forests in 8, LightGBM in 6 and CatBoost in 3, so there's no universal winner.

When the performance is similar, choose the one that is easier to train, deploy and maintain.

## Advantages of Ensemble Learning

- **Better performance.** Ensembles usually outperform the individual models. With medium-sized tabular datasets, [tree ensembles even outperformed deep learning](https://arxiv.org/abs/2207.08815) in a comparison across 45 datasets.
- **More stable predictions.** They depend less on the particularities of the training set.
- **Little data preparation.** Tree ensembles don't need us to scale the variables, and they are robust to outliers in the features.

## Limitations of Ensemble Learning

- **They are harder to interpret.** We can follow the decisions of one tree, but not those of 500. We need additional methods to [interpret the models](https://blog.trainindata.com/machine-learning-interpretability/).
- **They need more resources.** We train, store and run many models instead of one.
- **They can overfit.** Boosting in particular needs a good number of trees and learning rate, and early stopping helps to find it.
- **They can't extrapolate.** Ensembles of trees can't predict values outside of the range that they saw during training, which matters in [forecasting](https://blog.trainindata.com/machine-learning-forecasting/).

## Ensemble Learning: Frequently Asked Questions

### What Is the Difference Between Bagging and Boosting?

Bagging trains the models in parallel, on different samples of the data, and averages their predictions. Boosting trains them in sequence, and each model learns from the errors of the previous ones.

### Is XGBoost an Ensemble Learning Algorithm?

Yes. XGBoost is an ensemble of decision trees trained with gradient boosting. The same is true for LightGBM and CatBoost.

### Is Random Forest Bagging or Boosting?

Random forests use bagging. They train each tree on a bootstrap sample, and consider a random subset of the features at each split.

### Which One Is Better, XGBoost, LightGBM or CatBoost?

It depends on your data. CatBoost stands out with categorical variables, and XGBoost and LightGBM are very fast with large datasets. In many datasets, the three have a similar performance, so compare them on your own data.

## Conclusion

Ensemble learning in machine learning combines several models to make better predictions. Bagging averages independent models, and boosting trains them in sequence, so that each one learns from the errors of the previous ones.

XGBoost, LightGBM and CatBoost are all based on boosting, but they address different problems. XGBoost penalizes complex trees, LightGBM reduces the work needed to find the splits, and CatBoost prevents the target from leaking into the features.

When you know what each library does, you know which one to try first, which parameters to tune, and what to suspect when the model fails. That's what we teach in [Master Tree Ensemble Models](https://www.trainindata.com/p/master-tree-ensemble-models): how these algorithms work, from the first decision tree to the last detail of CatBoost, and how to train and tune them in Python.

## References

- Chen and Guestrin. 2016. [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754). arXiv.
- Ke et al. 2017. [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree). Advances in Neural Information Processing Systems.
- Prokhorenkova et al. 2018. [CatBoost: Unbiased Boosting With Categorical Features](https://arxiv.org/abs/1706.09516). arXiv.
- Grinsztajn et al. 2022. [Why Do Tree-Based Models Still Outperform Deep Learning on Tabular Data?](https://arxiv.org/abs/2207.08815). arXiv.
- [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html), [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html) and [CatBoost parameters](https://catboost.ai/docs/en/references/training-parameters/common). Official documentation.
