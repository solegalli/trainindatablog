---
layout: post
title: "Model Stacking in Machine Learning: What It Is and When to Use It"
author: sole
description: "What is model stacking? Learn why combining models works, and how to go from averaging to blending and multi-layer stacking, with Python code, and when stacking is worth it."
excerpt: "What is model stacking? Learn why combining models works, and how to go from averaging to blending and multi-layer stacking, with Python code, and when stacking is worth it."
categories: [Data Science, Machine Learning]
image: assets/images/posts/model-stacking/model-stacking-cover.png
---

When we start a machine learning project, we usually train several models, keep the best one, and throw away the rest. But what if the models that we discard know something that the best one doesn't?

Model stacking puts all of them to work. It's behind many winning solutions in data science competitions, and yet, you won't see big stacks very often in production.

**In short:** model stacking consists of training a model, called the meta-model, on the predictions of other models, so that it learns how to combine them. We can repeat the process, and build an ensemble with several layers.

This article will explore the following:

- Why combining models works
- Bagging and boosting, which combine models of the same type
- Averaging, the simplest way to combine different models
- Blending, where a model learns how to combine the others
- Model stacking, where we add more layers
- Which models to stack, and how to do it in Python
- Where stacking is used, its advantages and its limitations
- Whether you should stack models in the industry

## Why Does Combining Models Work?

Stacking is one of several methods to combine models, which are known as ensemble methods. Before we see how they work, let's understand why it's a good idea to combine models in the first place.

### Different Models Make Different Errors

Every model makes errors.

A linear model captures linear relationships, so it misses the rest. A tree-based model captures interactions between variables, but it can't extrapolate. K-nearest neighbors looks at similar observations, and it struggles when there aren't any.

Since each model learns something different from the data, they also make different mistakes. When we combine them, part of those mistakes cancel out.

### No Algorithm Is the Best for Every Dataset

We don't know in advance which algorithm will perform best. In one dataset, it's a gradient boosting machine, and in the next one, it's a neural network or a simple linear model.

When we combine several models, we don't need to bet on one of them.

### The Evidence for Combining Models

Researchers have been showing that combining models works for more than 30 years:

- [Breiman](https://link.springer.com/article/10.1007/BF00117832) stacked regression trees of different sizes in 1996, and reduced the error by about 10%, compared with the best tree.
- [Caruana and colleagues](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf) created ensembles from a library of about 2,000 models in 2004, and outperformed the best individual model in the 10 metrics that they tested.
- [Polley and van der Laan](https://biostats.bepress.com/ucbbiostat/paper266/) found in 2010 that their stacking method, the super learner, outperformed the individual algorithms across 13 datasets.

Note that most of these studies combined models that were a lot simpler than the ones we use today. When the best individual model is a well-tuned gradient boosting machine, there's less room for improvement.

## Bagging and Boosting: Combining Models of the Same Type

You have probably combined models already, maybe without noticing. Random forests, XGBoost, LightGBM and CatBoost are all combinations of decision trees:

![Bagging vs boosting: in bagging, the trees are trained in parallel on different samples of the data, and their predictions are averaged. In boosting, the trees are trained in sequence, each one fixes the errors of the previous ones, and their predictions are added up.]({{ site.baseurl }}/assets/images/posts/model-stacking/bagging-and-boosting.png)

- **Bagging** trains many trees in parallel, each one on a different sample of the data, and averages their predictions. Random forests are the best-known example.
- **Boosting** trains the trees one after the other. Each tree corrects the errors of the previous ones, and their predictions are added up. XGBoost, LightGBM and CatBoost work in this way.

In both cases, the combination is part of the algorithm, so from the outside, they look like a single model. I explain them in more detail in the article about [ensemble learning](https://blog.trainindata.com/ensemble-learning-in-machine-learning/).

> Random forests and gradient boosting machines are also the models that we combine the most. In the course [Master Tree Ensemble Models](https://www.trainindata.com/p/master-tree-ensemble-models), you'll learn how random forests, XGBoost, LightGBM and CatBoost work, how they differ, and how to choose the right one for your data.

[![Master Tree Ensemble Models, online course.]({{ site.baseurl }}/assets/images/posts/model-stacking/tree-ensemble-models-course.png)](https://www.trainindata.com/p/master-tree-ensemble-models)

In the rest of the article, we'll take the idea one step further: we'll combine models of different types. Let's start with the easiest way.

## Averaging: The Simplest Way to Combine Models

To average models, we train each one of them separately, obtain their predictions, and take the mean:

![Averaging models: a linear model, a random forest, KNN and a neural network are trained on the same data, and the final prediction is the average of their predictions.]({{ site.baseurl }}/assets/images/posts/model-stacking/averaging-models.png)

### An Example of Model Averaging

Let's say that we want to predict the price of a house, and we trained two models. These are their predictions, in thousands:

| House | Real price | Model A | Model B | Average |
| --- | --- | --- | --- | --- |
| 1 | 235 | 210 | 250 | 230 |
| 2 | 160 | 180 | 165 | 172.5 |
| 3 | 340 | 320 | 300 | 310 |
| 4 | 100 | 95 | 110 | 102.5 |
| Mean error | | 17.5 | 17.5 | 12.5 |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

Models A and B are equally good: on average, they are wrong by 17.5. But for houses 1 and 4, one model predicts too much and the other one too little, so when we average them, the errors partially cancel out, and the mean error goes down to 12.5.

For houses 2 and 3, both models are wrong in the same direction, so the average can't fix it. That's why we want models that make different errors.

### Averaging for Classification

If the models return probabilities, we average them in the same way. This is also called soft voting.

If the models return only the class, we choose the most frequent one, which is called majority voting.

### The Limitation of Averaging

With averaging, there's no additional model to train, and it works surprisingly well when the models have a similar performance.

The downside is that all the models have the same vote. If one of them is much worse than the rest, it drags the ensemble down.

We could give more weight to the better models. For example, if model A is twice as good as model B, we can multiply its predictions by 2, add those of model B, and divide by 3.

But what does twice as good mean? And how do we choose the weights when we have 10 models?

## Blending: Learning How to Combine Models

Instead of choosing the weights by hand, we can train another model to find them. This is the idea behind blending.

The models that make the first predictions are the **base models**. The model that learns how to combine them is the **meta-model**:

![Blending models: a linear model, a decision tree, KNN and an SVM are trained on the training set. Their predictions are the input of the meta-model, a linear model, which returns the final prediction.]({{ site.baseurl }}/assets/images/posts/model-stacking/blending-models.png)

### How Does Blending Work?

Blending has two steps:

1. We train the base models to predict the target from the original features, like we always do.
2. We train the meta-model to predict the same target, but this time, the features are the predictions of the base models.

So for the meta-model, each base model is just another column in the dataset. And its job is to find out how to combine those columns to get as close as possible to the target.

When we have new data, it follows the same path. The base models make their predictions, the meta-model combines them, and that's the final prediction.

### What Does the Meta-Model Learn?

In our example with the houses, the features of the meta-model are the predictions of models A and B, and the target is the real price.

If the meta-model is a linear regression, it learns one coefficient per model, for example, `price = 0.6 * A + 0.4 * B`. These coefficients are the weights that we didn't know how to choose, and they tell us how much the ensemble trusts each model.

## Model Stacking: Adding More Layers

Model stacking, also called stacked generalization, was introduced by [David Wolpert in 1992](https://doi.org/10.1016/S0893-6080(05)80023-1). It takes the idea behind blending further: if training a model on the predictions of other models improves the performance, we can do it again, and add more layers.

### How Does Multi-Layer Stacking Work?

Instead of training a single meta-model on the predictions of the base models, we train several. And then, we train another model on their predictions:

![Multi-layer stacking: the level 1 predictions are the input of the level 2 models, a GBM, a linear model and a neural network. The level 2 predictions are combined by the final model.]({{ site.baseurl }}/assets/images/posts/model-stacking/multi-layer-stacking.png)

Each layer learns from the predictions of the previous one:

- **Level 1 models**: the base models, trained on the original features.
- **Level 2 models**: trained on the predictions of the level 1 models.
- **Final model**: combines the predictions of the level 2 models into one.

We can add as many layers as we want. Each one can improve the performance a bit more, and it also adds more models to train.

### Stacking Can Reuse the Original Features

We can also pass the original features to the level 2 models, next to the predictions. This way, they can learn when to trust each model: maybe model A is better for new customers, and model B for the rest.

AutoGluon stacks models in this way. I explain the details in [how AutoGluon works](https://blog.trainindata.com/how-autogluon-works/).

### A Note on the Names

Not everyone uses the same words. Many people use blending and stacking as synonyms, and others call it stacking as soon as there's a meta-model, even if there's only one layer.

You'll also find layer instead of level, and meta-learner, blender or final estimator instead of meta-model.

> In my course [Stacking Machine Learning Models](https://www.trainindata.com/p/stacking-machine-learning-models), we follow this same path in Python: we start by averaging models, then learn their weights, and finish with multi-layer stacks and AutoGluon.

[![Stacking Machine Learning Models, online course.]({{ site.baseurl }}/assets/images/posts/model-stacking/stacking-machine-learning-models-course.png)](https://www.trainindata.com/p/stacking-machine-learning-models)

## Which Models Should You Stack?

Stacking works best when the base models are accurate, and different from each other. If two models return almost the same predictions, adding the second one brings nothing new.

There are several ways to obtain different models:

- Use different algorithms: linear models, tree ensembles, neural networks.
- Train the models on different features, or encode the variables in different ways.
- Use different hyperparameters.

### Stacking Gradient Boosting Machines

With tabular data, the models that we stack the most are gradient boosting machines: XGBoost, LightGBM and CatBoost. They tend to be the best individual models, so they are usually the first ones to enter the stack.

But they are also similar to each other. When I trained them to predict hospital readmissions, the correlation between the predictions of XGBoost, LightGBM and scikit-learn's histogram gradient boosting was between 0.96 and 0.98. Once one of them was in the ensemble, the others added very little.

So instead of stacking three nearly identical boosting machines, try one or two, plus a model that works in a different way, like extra trees, a neural network or a linear model.

### How to Choose the Meta-Model

Any algorithm can be the meta-model. However, the simple ones tend to work best: a linear regression for regression, and a logistic regression for classification.

The base models have already done the hard work, so the meta-model only needs to decide how much to trust each one. A more complex meta-model, like a gradient boosting machine, can overfit the predictions more easily.

Two more tips:

- **For classification, use the probabilities.** [Ting and Witten](https://arxiv.org/abs/1105.5466) found that stacking works best when the meta-model receives the confidence of the models, instead of just the predicted class.
- **Consider non-negative weights.** The predictions of the base models are very correlated, so a linear model can return large positive and negative weights that cancel each other out. Breiman solved this by forcing the weights to be 0 or greater, which also removes the models that don't help.

## Model Stacking in Python

Let's average, blend and stack the same models, and see what we gain with each step.

We'll use the bank marketing dataset, where the goal is to predict whether a client will subscribe to a term deposit. Let's load the data, and separate it into a training and a test set:

```
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.datasets import fetch_openml
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = fetch_openml(
    name="bank-marketing", version=1, as_frame=True, parser="liac-arff",
)

X = pd.get_dummies(data.data)
y = (data.target == "2").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y,
)
```

With `get_dummies`, we turned the categorical variables into binary ones. Now, let's define the base models:

```
models = [
    ("logistic", make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000),
    )),
    ("random_forest", RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1,
    )),
    ("lightgbm", LGBMClassifier(
        n_estimators=300, learning_rate=0.05, random_state=0, verbose=-1,
    )),
    ("catboost", CatBoostClassifier(random_state=0, verbose=0)),
]
```

### Averaging Models in Python

Scikit-learn averages models with the `VotingClassifier`. With `voting="soft"`, it averages the probabilities:

```
average = VotingClassifier(estimators=models, voting="soft")
average.fit(X_train, y_train)

pred = average.predict_proba(X_test)[:, 1]
print(roc_auc_score(y_test, pred))
```

### Blending Models in Python

To blend the models, we use the [StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html), or the `StackingRegressor` if the target is continuous. As we've just seen, the names vary, and scikit-learn calls it stacking from the first meta-model.

Our meta-model is a logistic regression:

```
blend = StackingClassifier(
    estimators=models,
    final_estimator=LogisticRegression(),
    cv=5,
)
blend.fit(X_train, y_train)

pred = blend.predict_proba(X_test)[:, 1]
print(roc_auc_score(y_test, pred))
```

With `cv=5`, scikit-learn uses cross-validation to obtain the predictions that train the meta-model, so they always come from models that didn't see those observations.

### Stacking Models in Python

To add a second layer, we use another `StackingClassifier` as the final estimator. In the second layer, we'll have a logistic regression and a LightGBM with small trees:

```
layer_2 = StackingClassifier(
    estimators=[
        ("logistic", LogisticRegression()),
        ("lightgbm", LGBMClassifier(
            n_estimators=100, learning_rate=0.05, num_leaves=7,
            random_state=0, verbose=-1,
        )),
    ],
    final_estimator=LogisticRegression(),
    cv=5,
)

stack = StackingClassifier(
    estimators=models, final_estimator=layer_2, cv=5,
)
stack.fit(X_train, y_train)

pred = stack.predict_proba(X_test)[:, 1]
print(roc_auc_score(y_test, pred))
```

### Was Stacking Worth It?

The following table shows the [ROC-AUC](https://blog.trainindata.com/auc-roc-analysis/) on the test set. I also evaluated every model with 5-fold cross-validation on the training set, to see how much the performance varies. The training times depend on your computer:

| Model | CV ROC-AUC | Test ROC-AUC | Training time |
| --- | --- | --- | --- |
| Logistic regression | 0.907 ± 0.005 | 0.9055 | 0.03 s |
| Random forest | 0.932 ± 0.005 | 0.9318 | 0.8 s |
| LightGBM | 0.937 ± 0.004 | 0.9357 | 1.3 s |
| CatBoost | 0.939 ± 0.004 | 0.9355 | 2.9 s |
| Average | 0.938 ± 0.004 | 0.9365 | 4.9 s |
| Blend | 0.938 ± 0.005 | 0.9373 | 27.5 s |
| Stack with 2 layers | 0.938 ± 0.004 | 0.9368 | 28.5 s |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

In the cross-validation, none of the ensembles was better than CatBoost on its own. On the test set, the blend had the highest ROC-AUC, 0.9373 against 0.9357 for LightGBM, the best individual model. That's a difference of 0.0016, smaller than the variation that we see from fold to fold.

In exchange, the blend took more than 9 times longer to train than CatBoost, because it trains each one of the 4 models 6 times: 5 for the cross-validation, and once more on all the data. In this dataset, the second layer didn't improve the performance further.

These models are not tuned, so there may be room for improvement. But the pattern is very common: when we already have a good gradient boosting machine, stacking adds a little performance and a lot of work.

## Where Is Model Stacking Used?

### Data Science Competitions

In a competition, the difference between the first and the tenth position can be in the fourth decimal. Any improvement counts, so stacking is very popular. These are two examples:

- **Netflix Prize, 2009:** the winning solution blended hundreds of models.
- **Kaggle Playground, April 2025:** Chris Deotte won with a stack of [75 models](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-a-kaggle-competition-with-stacking-using-cuml/), which he selected from 500 experiments.

If you want to learn more about how competitors combine models, [The Kaggle Book](https://github.com/PacktPublishing/The-Kaggle-Book-2nd-Edition) by Banachewicz, Massaron and Tunguz has an entire chapter on ensembles.

### AutoML

[AutoML](https://blog.trainindata.com/what-is-automl/) tools train many models, so combining them is the natural next step. AutoGluon and H2O AutoML, the two most established open-source AutoML libraries, both stack models automatically.

### Industry

In the industry, stacking is less common, and when it's used, the ensembles are much smaller. Netflix is the best-known example.

The company paid 1 million dollars for the winning solution, and never used it. In the words of its engineers, the additional accuracy "did not seem to justify the engineering effort" ([Netflix TechBlog, 2012](https://netflixtechblog.com/netflix-recommendations-beyond-the-5-stars-part-1-55838468f429)).

What did they use instead? Two of the algorithms from an earlier stage of the competition, combined. A simple ensemble made it to production, and the huge one didn't.

## Advantages of Model Stacking

- **It can improve performance.** A good stack usually matches the best individual model, and often outperforms it by a small margin.
- **It learns how to combine the models.** We don't need to choose the weights, or to remove the bad models by hand.
- **It works with any algorithm.** We can mix linear models, trees, neural networks and any other model that returns a prediction.
- **It reduces the risk of choosing the wrong model.** When several models perform similarly, we don't need to bet on one.

## Limitations of Model Stacking

- **The gain is usually small.** It's often in the third or fourth decimal of the metric.
- **It takes longer to train.** With 5-fold cross-validation, we train each base model 6 times.
- **It's slower to make predictions.** Every model in the stack has to make its prediction before we have the final one.
- **It's harder to interpret.** We need to explain the meta-model, and every model below it. If you need to explain the predictions, start with a model that's easier to [interpret](https://blog.trainindata.com/machine-learning-interpretability/).
- **It's harder to maintain.** We need to deploy, monitor and retrain several models. If one of them fails, the entire stack fails.
- **It's easy to get wrong.** If the meta-model learns from predictions on data that the base models have seen, the performance will look great, until the model is in production.

## Should You Use Model Stacking in the Industry?

In a competition, the model is evaluated once, and nobody has to maintain it afterwards. In the industry, the model makes predictions every day, and someone has to keep it running for months or years.

So the question is whether a tiny increase in performance justifies a big increase in complexity. Most of the time, it doesn't.

### Simple Stacks vs Complex Stacks

To illustrate this, I compared ensembles of different sizes for my course. The goal was to predict whether a patient will be readmitted to the hospital within 30 days, with data from about 70,000 patients:

| Ensemble | Models needed to predict | Test ROC-AUC |
| --- | --- | --- |
| CatBoost alone | 1 | 0.657 |
| Weighted average | 3 | 0.661 |
| Blend with a logistic regression | 5 | 0.660 |
| Stack with 2 layers | 14 | 0.660 |
| AutoGluon | 80 | 0.655 |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

The weighted average of 3 models, CatBoost, extra trees and a neural network, was as good as the stack with 14 models, and it did better than the 80 models from AutoGluon. Going from 1 to 3 models helped a bit. Going from 3 to 80 only added complexity.

These differences are small, and this is only one dataset. But the conclusion is the same that Netflix reached: a small ensemble gives you most of the gain.

### My Advice: Keep the Ensemble Simple

If you are going to stack models in a real project, this is what I'd do:

1. **Start with one good model.** Tune a gradient boosting machine, and use it as the baseline. [Hyperparameter tuning](https://blog.trainindata.com/hyperparameter-tuning-for-machine-learning/) and [feature engineering](https://blog.trainindata.com/feature-engineering-for-machine-learning/) come before stacking.
2. **Try an average first.** Combine 2 or 3 different models with a simple average, which is the easiest ensemble to maintain.
3. **If you stack, use a single meta-model, and make it linear.** Keep 2 to 5 models, and remove those with a weight close to 0.
4. **Compare the ensemble with the best model, fold by fold.** If it doesn't win in most folds, keep the single model.
5. **Translate the gain into business value.** How much money does an increase of 0.002 in the ROC-AUC bring? If the answer is not clear, the stack is probably not worth it.

There are exceptions. If you make millions of decisions, and each one involves money, like in [finance](https://blog.trainindata.com/data-science-for-finance/), a tiny improvement can pay for the additional complexity.

## Conclusion

Combining models works because different models make different errors. The simplest way is to average their predictions. Blending trains a meta-model to learn how to combine them, and stacking adds more layers.

Stacking is one of the most popular techniques in data science competitions and AutoML. In the industry, the story changes: the increase in performance is usually tiny, and the increase in complexity is big.

So if you are going to stack models in a real project, keep the ensemble simple: a few different models, and a linear meta-model on top.

If you'd like to learn more, check out these courses:

- [Stacking Machine Learning Models](https://www.trainindata.com/p/stacking-machine-learning-models), where we go from averaging and weighting to multi-layer stacking and AutoGluon, and evaluate whether each additional layer is worth it.
- [Master Tree Ensemble Models](https://www.trainindata.com/p/master-tree-ensemble-models), where you'll learn how the models that we stack the most work, from random forests to XGBoost, LightGBM and CatBoost.

## References

- Wolpert. 1992. [Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1). Neural Networks.
- Breiman. 1996. [Stacked Regressions](https://link.springer.com/article/10.1007/BF00117832). Machine Learning.
- Ting and Witten. 1999. [Issues in Stacked Generalization](https://arxiv.org/abs/1105.5466). Journal of Artificial Intelligence Research.
- Caruana et al. 2004. [Ensemble Selection from Libraries of Models](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf). Proceedings of the 21st International Conference on Machine Learning.
- Polley and van der Laan. 2010. [Super Learner in Prediction](https://biostats.bepress.com/ucbbiostat/paper266/). U.C. Berkeley Division of Biostatistics Working Paper Series.
- Banachewicz, Massaron and Tunguz. 2025. [The Kaggle Book, 2nd edition](https://github.com/PacktPublishing/The-Kaggle-Book-2nd-Edition). Packt.
- Amatriain and Basilico. 2012. [Netflix Recommendations: Beyond the 5 Stars](https://netflixtechblog.com/netflix-recommendations-beyond-the-5-stars-part-1-55838468f429). Netflix TechBlog.
