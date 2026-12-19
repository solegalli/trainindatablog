---
layout: post
title: "How AutoGluon Works Under the Hood"
author: sole
description: "How does AutoGluon work? I read the source code to explain its model portfolio, k-fold bagging, weighted ensembles, multi-layer stacking, dynamic stacking and presets."
excerpt: "How does AutoGluon work? I read the source code to explain its model portfolio, k-fold bagging, weighted ensembles, multi-layer stacking, dynamic stacking and presets."
categories: [Data Science, Machine Learning]
image: assets/images/posts/how-autogluon-works/how-autogluon-works-cover.png
---

AutoGluon has a great reputation. With three lines of code, it trains dozens of models, combines them, and returns predictions that are very hard to beat. It is also a regular in winning Kaggle solutions.

Most articles I found about AutoGluon stop there: they show you the three lines of code and an impressive score.

But what happens inside `fit()`? Which models does AutoGluon train, and where do their hyperparameters come from? And what on earth is a `WeightedEnsemble_L3`?

To find out, I read the source code. In this article, I'll explain how AutoGluon works under the hood, step by step.

**The short answer, up front:** AutoGluon trains a large portfolio of models with hyperparameters that were selected in advance, validates them with k-fold cross-validation, combines them with a weighted ensemble, and, when it pays off, stacks them in a second layer. There is no magic, and there is no hyperparameter tuning on your data.

This article will explore the following:

- What AutoGluon is and what happens inside `fit()`
- How AutoGluon prepares the data
- Which models it trains, and where their hyperparameters come from
- How it validates the models with k-fold bagging
- How the weighted ensemble and multi-layer stacking work
- How dynamic stacking decides whether to stack
- How AutoGluon spends the time budget
- How to choose a preset, and read the leaderboard

Everything I describe here comes from [AutoGluon v1.6.3](https://github.com/autogluon/autogluon/tree/v1.6.3). The defaults change between versions, so check the code if you work with a different one.

> AutoGluon automates methods that you can also apply yourself: averaging, weighting and stacking models. I teach all of them, with Python code, in my course [Stacking Machine Learning Models](https://www.trainindata.com/p/stacking-machine-learning-models).

## What Is AutoGluon?

AutoGluon is an open-source AutoML library developed at AWS. AutoML stands for automated machine learning: tools that take care of training, validating, selecting and combining models, so that we don't have to write that code ourselves.

AutoGluon works with tables, time series, images and text. Here, we'll focus on AutoGluon Tabular, the module for data that comes in rows and columns.

Its entry point is the `TabularPredictor`, which predicts the values of one column from all the others. It supports classification and regression:

```
from autogluon.tabular import TabularPredictor

predictor = TabularPredictor(label="target")
predictor.fit(train_df)
predictor.predict(test_df)
```

AutoGluon is popular in competitions too. Its repository keeps a [list of competition solutions](https://github.com/autogluon/autogluon/blob/v1.6.3/AWESOME.md) that used it, including several first places on Kaggle.

## How AutoGluon Works: What Happens Inside fit()

The following diagram shows how AutoGluon works when we use the `best_quality` preset. A preset is a bundle of settings, and we'll compare them all towards the end of the article.

![How AutoGluon works: it cleans and encodes the data, trains the layer 1 models with k-fold bagging, fits a weighted ensemble, trains the layer 2 models, fits a second weighted ensemble, and selects the model with the best validation score.]({{ site.baseurl }}/assets/images/posts/how-autogluon-works/autogluon-fit-pipeline.png)

These are the steps:

1. AutoGluon cleans and encodes the data.
2. It trains a portfolio of models, which make up layer 1.
3. It combines the models from layer 1 with a weighted ensemble.
4. If stacking is on, it trains the models again in layer 2, using the original features plus the predictions of layer 1.
5. It combines the models of both layers with another weighted ensemble.
6. It selects the model with the best validation score, and uses it to make predictions.

None of these steps is new. AutoGluon's merit lies in putting well-known methods together, with sensible defaults. Let's go through them one by one.

## Step 1: How AutoGluon Prepares the Data

AutoGluon processes the data in two stages. First, it applies some general transformations to the entire dataset. Then, each model applies its own.

### Does AutoGluon Do Feature Engineering?

Mostly, AutoGluon cleans and encodes the variables. This is what it does, depending on the type of variable:

| Variable | What AutoGluon does |
| --- | --- |
| Numerical | Leaves it as it is |
| Categorical | Converts it to pandas categories |
| Datetime | Converts it to a number, and extracts year, month, day and day of the week |
| Text | Counts words and symbols, and creates n-grams |
| Constant or duplicated | Removes it |
{: .table .table-bordered .table-sm}

N-grams are sequences of consecutive words. For example, the text "late payment fee" contains the 2-grams "late payment" and "payment fee". AutoGluon counts how many times each n-gram appears in the text, and uses those counts as features.

How does AutoGluon tell text from categories? If more than 1% of the values in the column are unique, and those values have 3 or more words on average, it treats the column as text. Otherwise, it's a categorical variable.

Notice what's missing from the table: with the default presets, AutoGluon doesn't create new features from your numerical variables. Ratios, differences, aggregations, and any variable that captures your knowledge of the business are still your job. That's why [feature engineering](https://blog.trainindata.com/feature-engineering-for-machine-learning/) still matters when you use AutoML.

### How AutoGluon Encodes Categorical Variables

AutoGluon doesn't choose a single encoding for the categorical variables. Each model decides how to handle them:

| Model | Categorical variables |
| --- | --- |
| LightGBM | Its native handling |
| CatBoost | Its native handling |
| XGBoost | One-hot encoding, native in some configurations |
| Random forest, extra trees | Ordinal encoding, categories become integers |
| Neural network (PyTorch) | Embeddings, one-hot encoding if fewer than 4 categories |
| Neural network (fastai) | Embeddings |
{: .table .table-bordered .table-sm}

[One-hot encoding](https://blog.trainindata.com/one-hot-encoding-categorical-variables/) creates one binary variable per category. Embeddings represent each category with a short vector of numbers that the neural network learns during training.

So different models see the same variable in different ways. They will then make different mistakes, and that diversity is what makes combining them worthwhile.

### How AutoGluon Handles Missing Values

Missing values are also handled by each model:

| Model | Missing numerical values |
| --- | --- |
| LightGBM, CatBoost, XGBoost | Their native handling |
| Random forest, extra trees | Replaced with 0 |
| Neural network (PyTorch) | Replaced with the median |
| Neural network (fastai) | Replaced with the mean |
{: .table .table-bordered .table-sm}

Pay attention to the second row. If your variable takes values between 500 and 1000, a 0 sits far from all other observations, and if 0 is a legitimate value, the forests can't tell it apart from a missing one.

So if missing values matter in your data, consider [imputing them](https://blog.trainindata.com/your-guide-to-missing-values-imputation/) yourself before calling `fit()`.

## Step 2: Which Models Does AutoGluon Train?

With the `best_quality` preset, AutoGluon uses a portfolio called `zeroshot`. It contains 7 types of models and about 110 hyperparameter configurations:

| Model | Configurations |
| --- | --- |
| LightGBM | 16 |
| CatBoost | 20 |
| XGBoost | 10 |
| Random forest | 9 in classification, 8 in regression |
| Extra trees | 9 in classification, 8 in regression |
| Neural network (PyTorch) | 21 |
| Neural network (fastai) | 23 |
| **Total** | **108 in classification, 106 in regression** |
{: .table .table-bordered .table-sm}

LightGBM, CatBoost and XGBoost are implementations of gradient boosting machines, which train decision trees one after the other, each one correcting the errors of the previous ones. Random forests and extra trees train many trees independently, and average their predictions.

So yes, AutoGluon trains several versions of the same algorithm. Each one has different hyperparameters, and each one is a separate model in the ensemble.

### Does AutoGluon Tune Hyperparameters?

By default, AutoGluon doesn't tune hyperparameters on your data. This surprises a lot of people, because we tend to associate AutoML with [hyperparameter tuning](https://blog.trainindata.com/hyperparameter-tuning-for-machine-learning/).

Where do the 110 configurations come from, then? The AutoGluon team evaluated 1,310 models on 200 datasets, and stored the results in a repository called [TabRepo](https://arxiv.org/abs/2311.02971). Then, they searched for a set of configurations that work well **together** across those datasets.

That is what "zero-shot" means in this context: the search was done once, offline, on other people's data. When you call `fit()`, AutoGluon reuses the result, and spends all your computing time training models instead of searching for hyperparameters.

### AutoGluon Trains the Models in Order

The portfolio has an order. AutoGluon first trains the default configuration of each algorithm, and then moves on to the rest.

The order matters because AutoGluon works within a time limit. When the time runs out, the remaining models are skipped. So the time limit decides how many of those 110 models you actually get.

If you don't have the time or the resources to train 110 models, you can build an ensemble with just a handful of them. The key is to choose models that complement each other, and combine them well. I show you how to do that in Python in my course [Stacking Machine Learning Models](https://www.trainindata.com/p/stacking-machine-learning-models):

[![Stacking Machine Learning Models, online course.]({{ site.baseurl }}/assets/images/posts/how-autogluon-works/stacking-machine-learning-models-course.png)](https://www.trainindata.com/p/stacking-machine-learning-models)

## Step 3: How AutoGluon Validates Models With K-Fold Bagging

Next, AutoGluon needs to know how good each model is. With the `good`, `high` and `best` presets, it uses k-fold cross-validation, which AutoGluon calls bagging.

In k-fold cross-validation, we split the training data into k parts, or folds. We train the model on all the folds but one, and use it to predict the fold that we left out. Then we repeat the process until every fold has been left out once:

![K-fold bagging in AutoGluon. The training data is split into folds, and each model is trained on all folds but one, which is used for validation.]({{ site.baseurl }}/assets/images/posts/how-autogluon-works/autogluon-k-fold-bagging.png)

AutoGluon uses 8 folds by default, and between 5 and 7 if the dataset has fewer than 80 rows.

### Out-of-Fold Predictions: The Key to AutoGluon

At the end of the cross-validation, we have a prediction for every row of the training set, made by a model that did not see that row during training. These are called **out-of-fold predictions**.

If you take away one concept from this article, make it this one, because AutoGluon uses the out-of-fold predictions for everything that comes next:

- To calculate the validation score of each model.
- To find the weights of the weighted ensemble.
- As input features for the models in layer 2.

Why not use the predictions on the training data instead? Because models partially memorize the data they were trained on, so those predictions look better than they should. A method that learns from them would trust the models that memorize the most.

### AutoGluon Keeps the Fold Models

In a typical project, we use cross-validation to evaluate a model, and then discard the models trained in each fold. AutoGluon keeps them.

When new data comes in, AutoGluon obtains a prediction from each of the 8 fold models, and returns the average. So what the leaderboard shows as a single model is actually 8 models under the hood.

Random forests and extra trees are the exception. Each tree in the forest is trained on a random sample of the rows, so the rows that were left out, called out-of-bag, can be used for validation. AutoGluon takes advantage of this: it trains one single forest on all the data, and uses the out-of-bag predictions as out-of-fold predictions.

### Repeated Bagging in AutoGluon

AutoGluon can also repeat the k-fold split with a different shuffle of the data. With 8 folds and 3 repeats, we would train 24 models per configuration.

The [original AutoGluon paper](https://arxiv.org/abs/2003.06505), from 2020, repeats the bagging when there is time left. That description no longer matches the defaults. Today, AutoGluon does 1 repeat regardless of the size of the data, and a [comment in the code](https://github.com/autogluon/autogluon/blob/v1.6.3/tabular/src/autogluon/tabular/configs/pipeline_presets.py#L37-L39) explains that more repeats didn't seem to help, and appeared to overfit the validation data.

If you want to repeat the bagging anyway, use the parameter `num_bag_sets`:

```
predictor.fit(train_df, presets="best_quality", num_bag_sets=3)
```

## Step 4: The AutoGluon Weighted Ensemble

After training the models in layer 1, AutoGluon combines them with a weighted ensemble: a weighted average of their predictions, where better and more complementary models get a larger weight.

To find the weights, AutoGluon uses [ensemble selection](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf), a method described by Rich Caruana and colleagues in 2004. It is surprisingly simple:

1. Start with an empty ensemble.
2. Try adding each one of the models, and keep the one that improves the validation score the most.
3. Repeat for 25 rounds. The same model can be added more than once.
4. Keep the ensemble from the round that returned the best score.

The weight of a model is the number of times it was selected, divided by the size of the ensemble. For example, if the best ensemble has 25 members, and CatBoost was selected 11 times, its weight is 11 / 25 = 0.44.

![Example of the weights of an AutoGluon weighted ensemble: CatBoost 0.44, LightGBM 0.32, neural network 0.16 and XGBoost 0.08.]({{ site.baseurl }}/assets/images/posts/how-autogluon-works/autogluon-weighted-ensemble.png)

The numbers in the plot are just an example, but they illustrate an important point. Models that are never selected get a weight of 0, so AutoGluon may train 100 models and use only a handful in the final ensemble.

The weighted ensemble learns from the out-of-fold predictions only. It never sees the original features. And it optimizes the metric that you pass to the `TabularPredictor`, so choose that metric carefully.

## Step 5: How AutoGluon Stacking Works

Stacking consists of training a model on the predictions of other models. The second model, or stacker, learns when to trust each one of the base models.

Most stacking tutorials use a simple linear model as a stacker. AutoGluon goes further: it trains the **entire portfolio again**, as layer 2.

### What Goes Into Layer 2

The layer 2 models learn from the original features, plus the out-of-fold predictions of the layer 1 models:

![AutoGluon stacking. The layer 2 models are trained on the original features together with the out-of-fold predictions of the layer 1 models.]({{ site.baseurl }}/assets/images/posts/how-autogluon-works/autogluon-layer-2-stacking.png)

By seeing the original features, the stackers can learn things like "trust CatBoost when the customer is new, and the neural network otherwise".

AutoGluon doesn't pass all the layer 1 predictions to layer 2. For each type of model, it keeps only those with the best validation score: 1 per type if the data has fewer than 1,000 rows, and up to 12 per type from 50,000 rows. This keeps the number of features under control in small datasets.

The layer 2 models are also trained with k-fold bagging, with a different split of the data. So at the end of layer 2 we also have out-of-fold predictions.

### From Two Layers to One Prediction

Now we can put the entire stack together:

![AutoGluon multi-layer stacking. WeightedEnsemble_L2 combines the models from layer 1. The layer 2 models learn from the predictions of layer 1. WeightedEnsemble_L3 combines the models from both layers.]({{ site.baseurl }}/assets/images/posts/how-autogluon-works/autogluon-multi-layer-stacking.png)

There are two weighted ensembles, and this is where their confusing names come from:

- `WeightedEnsemble_L2` combines the models from layer 1. It sits on top of them, hence L2.
- `WeightedEnsemble_L3` combines the models from layers 1 **and** 2.

So which one makes the final prediction? AutoGluon compares the validation scores of all the models, and picks the best one. That's usually a weighted ensemble, but if a single model has the best score, then that is the model that `predict()` uses.

To find out which model AutoGluon selected, run `predictor.model_best`.

## Step 6: Dynamic Stacking, or When AutoGluon Doesn't Stack

Stacking sounds great, but it doesn't always help.

### What Is Stacked Overfitting?

When we stack models, there can be overfitting. AutoGluon calls this **stacked overfitting**, and defines it very precisely: it occurs when the best layer 2 model beats the best layer 1 model on the validation data, but not on data that none of them has seen. For example:

| Model | Validation | Held-out data |
| --- | --- | --- |
| Best model without stacking | 0.86 | **0.85** |
| Best model with stacking | **0.88** | 0.84 |
{: .table .table-bordered .table-sm}

If we looked only at the validation score, we'd choose stacking, and we'd be wrong.

### How Dynamic Stacking (DyStack) Works

To avoid stacked overfitting, AutoGluon carries out a rehearsal before the actual training. This is called dynamic stacking, or DyStack:

![AutoGluon dynamic stacking. AutoGluon fits the stack on 8/9 of the data and checks for stacked overfitting on the remaining 1/9. If there is overfitting, it does not stack. Otherwise, it keeps layer 2.]({{ site.baseurl }}/assets/images/posts/how-autogluon-works/autogluon-dynamic-stacking.png)

1. AutoGluon sets aside 1/9 of the training data.
2. It trains the full stack on the remaining 8/9, using a quarter of the time budget.
3. It evaluates all the models on the held-out data, and checks for stacked overfitting.
4. If it finds stacked overfitting, it switches off layer 2. Otherwise, it keeps it.
5. It discards the models from the rehearsal, and trains again on all the data, with the time that is left.

So even with `best_quality`, stacking is never guaranteed. It depends on your data.

### When Does AutoGluon Stack?

In addition to the result of the rehearsal, stacking depends on the preset and the size of the data:

| Setting | Does AutoGluon stack? |
| --- | --- |
| `medium`, the default | No, without bagging there are no out-of-fold predictions |
| `good`, `high`, `best`, below 1M rows | DyStack decides |
| `good`, `high`, `best`, from 1M rows | Yes, without DyStack |
| `extreme` | No |
{: .table .table-bordered .table-sm}

AutoGluon never adds more than one stacking layer on its own. If you want more, you need to ask for them with the parameter `num_stack_levels`.

## How AutoGluon Spends the Time Budget

All of this happens within a time limit. The `good`, `high` and `best` presets have a default limit of 1 hour, and this is how AutoGluon distributes it:

![AutoGluon time budget. Out of 3,600 seconds, dynamic stacking takes 900, layer 1 takes around 1,800, and layer 2 takes around 900.]({{ site.baseurl }}/assets/images/posts/how-autogluon-works/autogluon-time-budget.png)

DyStack takes up to a quarter of the time. From what's left, layer 1 gets two thirds, and layer 2 gets the rest.

So with a limit of 1 hour, the layer 1 models that you end up using were trained in about 30 minutes. On a large dataset, AutoGluon may only have time to train a fraction of its portfolio. If you are after performance, increasing `time_limit` is the simplest thing you can do.

## Fold Models or Retraining: best_quality vs high_quality

Once the training is over, we have 8 fold models per configuration. And now we have two options: we keep them all and average their predictions, or we retrain each model once, on all the data.

The `best_quality` preset keeps the fold models. Its predictions tend to be more accurate, but the predictor takes more space and is slower, because each prediction requires running 8 models per configuration.

The `high_quality` and `good_quality` presets retrain. They take the best model, and all the models it depends on, and fit them again on 100% of the training data. According to the notes in the source code, `high_quality` is about 8 times faster than `best_quality` at making predictions.

The retrained models carry the suffix `_FULL`. Keep in mind that they were trained on all the data, so there are no rows left to validate them, and they come without a validation score. Evaluate them on a test set before you use them.

## How to Choose an AutoGluon Preset

Now that we know how AutoGluon works, the presets are easy to understand. They are combinations of the choices that we've just discussed:

| Preset | Models | Validation | Stacking | Retrains | Time limit |
| --- | --- | --- | --- | --- | --- |
| medium | 11 configurations, 9 in regression | Single validation set | No | No | None |
| good | Lighter version of `medium` | 8 folds | DyStack | Yes | 1 hour |
| high | About 110 configurations | 8 folds | DyStack | Yes | 1 hour |
| best | About 110 configurations | 8 folds | DyStack | No | 1 hour |
| extreme | 7 configurations, with foundation models | 8 folds | No | No | 1 hour |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto;"}

If you don't choose a preset, you get `medium`, which doesn't use cross-validation, doesn't stack, and trains a small number of models. If you tried AutoGluon with the default settings and were not impressed, this could be the reason.

My suggestion is to use:

- `medium` to check that everything runs, and to get a first baseline.
- `best` when you care about performance and have time to make predictions.
- `high` or `good` when the model goes to production, and predictions need to be fast.
- `extreme` if you have a GPU. It uses tabular foundation models, which are neural networks pre-trained on a large number of tables.

There are also two newer presets, `best_v150` and `high_v150`, with 50 configurations and no stacking. They are the exception to what I said about feature engineering: some of their LightGBM models combine numerical variables, create interactions between categories, and apply [target encoding](https://blog.trainindata.com/target-encoder-a-powerful-categorical-encoding-method/).

## AutoGluon in Python: Reading the Leaderboard

Let's see all of this in action. We'll use the bank marketing dataset, where the goal is to predict whether a client will subscribe to a term deposit.

Let's load the data and split it into a training and a test set:

```
from autogluon.tabular import TabularPredictor
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

data = fetch_openml(
    name="bank-marketing", version=1, as_frame=True, parser="auto",
)
df = data.data.copy()
df["target"] = (data.target == "2").astype(int)

train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["target"],
)
```

Now, we train AutoGluon with the `best_quality` preset and a time limit of 10 minutes:

```
predictor = TabularPredictor(label="target", eval_metric="roc_auc")
predictor.fit(train_df, presets="best_quality", time_limit=600)
```

I set `eval_metric` to the [ROC-AUC](https://blog.trainindata.com/auc-roc-analysis/) because only 12% of the clients subscribe. The default metric for classification is the accuracy, which is misleading for [imbalanced data](https://blog.trainindata.com/machine-learning-with-imbalanced-data/).

After the training, we obtain the leaderboard, with every model that AutoGluon trained:

```
predictor.leaderboard(test_df)[
    ["model", "score_test", "score_val", "stack_level"]
]
```

These are some of the rows, sorted by the validation score. Your results will vary, depending on your computer and the version of AutoGluon:

| Model | Validation | Test | Layer |
| --- | --- | --- | --- |
| WeightedEnsemble_L3 | 0.9427 | 0.9387 | 3 |
| WeightedEnsemble_L2 | 0.9422 | 0.9380 | 2 |
| CatBoost_BAG_L2 | 0.9415 | 0.9383 | 2 |
| CatBoost_r177_BAG_L2 | 0.9414 | 0.9384 | 2 |
| LightGBMXT_BAG_L1 | 0.9394 | 0.9363 | 1 |
| CatBoost_BAG_L1 | 0.9392 | 0.9351 | 1 |
| RandomForestEntr_BAG_L1 | 0.9283 | 0.9285 | 1 |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

### How to Read the AutoGluon Model Names

Now we have everything we need to decode the names of the models:

![How to read the AutoGluon model names. In CatBoost_r177_BAG_L1, CatBoost is the model family, r177 is the configuration in the portfolio, BAG means that it was trained with k-fold bagging, and L1 is the stack layer.]({{ site.baseurl }}/assets/images/posts/how-autogluon-works/autogluon-model-names.png)

The default configurations don't have a number. For example, `CatBoost_BAG_L2` is a CatBoost with the default configuration, trained with bagging, in layer 2.

### What the Leaderboard Tells Us

The leaderboard, together with the training logs, shows everything we discussed in this article:

- **The time limit matters.** In 10 minutes, AutoGluon trained 22 of the 108 configurations in layer 1, and 17 in layer 2.
- **DyStack did its job.** It used about 2.5 minutes, a quarter of the time, did not find stacked overfitting, and kept layer 2.
- **The weighted ensemble is selective.** AutoGluon trained 39 models, and `WeightedEnsemble_L3` uses 14 of them, from both layers.
- **The best validation score won.** AutoGluon selected `WeightedEnsemble_L3` to make the predictions.

Now, look at the size of the differences. The best single model in layer 1 has a ROC-AUC of 0.936 in the test set, and the full stack, with all its machinery, reaches 0.939.

In a competition, that difference can be worth many positions. In many business applications, a single LightGBM that is easier to deploy, explain and maintain could be the better choice. AutoGluon gives you the leaderboard, and the decision is yours.

## The AutoGluon Parameters Worth Knowing

Any argument that you pass to `fit()` overrides the preset. These are the ones I find most useful:

| Parameter | What it controls |
| --- | --- |
| `time_limit` | The time budget, in seconds |
| `num_bag_folds`, `num_bag_sets` | The number of folds and repeats |
| `num_stack_levels` | The number of stacking layers |
| `dynamic_stacking` | Whether to check for stacked overfitting |
| `refit_full` | Whether to retrain on all the data |
| `included_model_types`, `excluded_model_types` | Which algorithms to train |
| `calibrate_decision_threshold` | Whether to tune the classification threshold |
{: .table .table-bordered .table-sm}

The metric, `eval_metric`, goes in the `TabularPredictor` instead. It is probably the most important choice you'll make, because AutoGluon uses it to decide when to stop training, to find the weights of the ensemble, and to select the final model.

## Conclusion

So, how does AutoGluon work? It trains a diverse portfolio of models with hyperparameters selected in advance, obtains out-of-fold predictions with k-fold bagging, combines the models with ensemble selection, and adds a stacking layer if it passes the overfitting check.

Knowing what's inside helps you use it better. You can choose the right preset, give it enough time, understand the leaderboard, and put your effort into what AutoGluon won't do for you: framing the problem, choosing the metric, and creating good features.

It also means that you can apply these methods yourself, when you need more control or a smaller model. If you'd like to learn how, check out my course [Stacking Machine Learning Models](https://www.trainindata.com/p/stacking-machine-learning-models), where we go from simple averaging to stacking, and finish with AutoGluon.

## References

- Erickson et al. 2020. [AutoGluon-Tabular: Robust and Accurate AutoML for Structured Data](https://arxiv.org/abs/2003.06505). arXiv.
- Salinas and Erickson. 2023. [TabRepo: A Large Scale Repository of Tabular Model Evaluations and its AutoML Applications](https://arxiv.org/abs/2311.02971). arXiv.
- Caruana et al. 2004. [Ensemble Selection from Libraries of Models](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf). Proceedings of the 21st International Conference on Machine Learning.
- [AutoGluon source code, v1.6.3](https://github.com/autogluon/autogluon/tree/v1.6.3). GitHub.
