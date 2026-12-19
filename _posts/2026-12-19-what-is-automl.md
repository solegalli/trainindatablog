---
layout: post
title: "What Is AutoML? Automated Machine Learning Explained"
author: sole
description: "What is AutoML? Learn which steps of the machine learning pipeline it automates, how it works, its benefits and limitations, and which AutoML libraries are still maintained."
excerpt: "What is AutoML? Learn which steps of the machine learning pipeline it automates, how it works, its benefits and limitations, and which AutoML libraries are still maintained."
categories: [Data Science, Machine Learning]
image: assets/images/posts/what-is-automl/what-is-automl-cover.png
---

Building a machine learning model involves a lot of repetitive work. We prepare the data, train a few algorithms, tune their hyperparameters, compare the results, and reiterate.

AutoML promises to do all of that for us, with a few lines of code. So what is AutoML exactly, what does it automate, and what is still our job?

**The short answer, up front:** AutoML, or automated machine learning, is the process of automating the machine learning pipeline, from feature engineering and model training, including hyperparameter tuning, to obtaining the predictions. We provide the data and the target, and the AutoML tool returns a model that is ready to make predictions.

This article will explore the following:

- What AutoML is, and which steps of the machine learning pipeline it automates
- How AutoML works, step by step
- Which open-source AutoML libraries are still maintained
- How to use AutoML in Python
- The benefits and limitations of AutoML
- When to use AutoML, and whether it will replace data scientists

## What Is AutoML?

AutoML stands for automated machine learning. It refers to the methods and tools that automate the steps we follow to go from a dataset to a model that makes predictions.

Let's say that we want to predict which customers will cancel their subscription. Without AutoML, we'd clean the data, encode the categorical variables, train a logistic regression, a random forest and a gradient boosting machine, tune each one of them, and select the best.

With AutoML, we tell the tool which column contains the target, which metric we care about, and how much time it has. The tool takes care of the rest.

### AutoML vs Traditional Machine Learning

In both cases, the steps are the same. What changes is who carries them out:

| Step | Traditional machine learning | AutoML |
| --- | --- | --- |
| Define the problem | You | You |
| Collect the data | You | You |
| Choose the metric | You | You |
| Encode variables, impute missing data | You | Automated |
| Create features from domain knowledge | You | You |
| Train and compare models | You | Automated |
| Tune the hyperparameters | You | Automated |
| Combine the models | You | Automated |
| Check that the model makes sense | You | You |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

Look at the rows that say "You" in both columns. We'll come back to them when we discuss the limitations of AutoML.

## What Does AutoML Automate?

The following diagram shows the steps of the machine learning pipeline that AutoML automates:

![What is AutoML: the diagram shows the training data going into AutoML, which automates data preparation and feature engineering, model training, hyperparameter tuning, validation, ensembling and model selection, and returns the predictions.]({{ site.baseurl }}/assets/images/posts/what-is-automl/automl-pipeline.png)

Not every tool automates every step, and some tools carry them out in a different order. But these are the building blocks, so let's go through them one by one.

### Automated Data Preparation and Feature Engineering

Most machine learning algorithms can't work with raw data. They need numbers instead of categories, and many of them don't accept missing values.

AutoML tools detect the type of each variable, and transform it accordingly. They [encode categorical variables](https://blog.trainindata.com/one-hot-encoding-categorical-variables/), [impute missing data](https://blog.trainindata.com/your-guide-to-missing-values-imputation/), extract the year, month or day from dates, and remove variables that are constant.

This is the most basic side of [feature engineering](https://blog.trainindata.com/feature-engineering-for-machine-learning/). Features that capture our knowledge of the business, like the ratio between the debt and the income of a customer, are usually not created by the tool.

### Automated Model Training

No algorithm is the best for every dataset. That's why, when we start a project, we try several.

AutoML tools do the same, at a larger scale. They train linear models, random forests, gradient boosting machines and neural networks, each with different configurations. It's common for an AutoML tool to train tens, or even hundreds, of models.

### Automated Hyperparameter Tuning

Hyperparameters are the settings of an algorithm that we choose before training, like the depth of a decision tree or the learning rate of a gradient boosting machine. [Hyperparameter tuning](https://blog.trainindata.com/hyperparameter-tuning-for-machine-learning/) is the process of finding the values that return the best performance.

This is the step that most people associate with AutoML. There are several ways to automate it:

- **Random search:** samples combinations of hyperparameters at random from a list of possible values. H2O AutoML uses [random search](https://blog.trainindata.com/grid-search-vs-random-search-which-one-should-you-use/).
- **Bayesian optimization:** uses the results of previous trials to decide which combination to try next. Auto-sklearn uses this method.
- **Genetic programming:** combines and mutates the best pipelines, generation after generation, imitating natural selection. This is how TPOT works.
- **Portfolios:** uses a list of configurations that worked well on many other datasets, so there is no search on your data. This is AutoGluon's approach.

> Do you want to understand what the AutoML tools do when they search for hyperparameters? In my course [Hyperparameter Optimization for Machine Learning](https://www.trainindata.com/p/master-hyperparameter-optimization-for-tabular-learning), I cover grid and random search, Bayesian optimization, multi-fidelity methods and Optuna.

[![Hyperparameter Optimization for Machine Learning, online course.]({{ site.baseurl }}/assets/images/posts/what-is-automl/hyperparameter-tuning-course.png)](https://www.trainindata.com/p/master-hyperparameter-optimization-for-tabular-learning)

### Automated Validation and Model Selection

With so many models, we need a fair way to compare them. AutoML tools set aside part of the training data, or use [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), to evaluate each model on data that it did not see during training.

In cross-validation, we split the data into several parts, called folds. We train the model on all the folds but one, evaluate it on the fold that we left out, and repeat until every fold has been used for the evaluation.

The results end up in a leaderboard: a table with all the models, sorted by their performance. The model at the top is the one that makes the predictions.

### Automated Ensembling

Most articles about AutoML end with the selection of the best model. But the most popular AutoML libraries go one step further: they combine the models.

A combination of models is called an ensemble. Different models make different mistakes, so when we combine their predictions, some of those mistakes cancel out. The result is often a bit better than the best individual model.

The simplest ensemble is the average of the predictions. We can also give more weight to the better models, or train another model to learn how to combine them, which is called [model stacking](https://blog.trainindata.com/model-stacking/).

> Ensembling is the part of AutoML that's explained the least. In my course [Stacking Machine Learning Models](https://www.trainindata.com/p/stacking-machine-learning-models), we build these ensembles from scratch in Python, from simple averaging to multi-layer stacking, and then look inside AutoGluon.

[![Stacking Machine Learning Models, online course.]({{ site.baseurl }}/assets/images/posts/what-is-automl/stacking-machine-learning-models-course.png)](https://www.trainindata.com/p/stacking-machine-learning-models)

## How Does AutoML Work?

Now that we know the building blocks, let's see how AutoML puts them together. Going back to the customers that cancel their subscription, this is what happens when we launch an AutoML tool:

1. We pass a table with one row per customer, and tell the tool that the target is the column `cancelled`.
2. The tool looks at the target, and decides if this is a classification or a regression problem.
3. It prepares the features, for example, by encoding the type of subscription and extracting the month from the sign-up date.
4. It splits the data to validate the models.
5. It trains the first models, usually those that are fast or that tend to work well.
6. It continues training models with different algorithms and hyperparameters, until the time runs out.
7. It combines the models, and ranks the models and the ensembles on the leaderboard.
8. It uses the best one to predict which of the new customers will cancel.

### The Time Limit in AutoML

There's always one more model to try, so AutoML needs to know when to stop. That's why most tools have a time limit, sometimes called the time budget.

With more time, the tool trains more models, and the performance usually improves. But the improvement gets smaller and smaller: most of it comes from the first models.

The time limit also means that the results can change from one run to the next. On a slower computer, the tool trains fewer models in the same time, so the final model may be different.

### The Test Set Is Still Your Job

AutoML compares many models on the same validation data, and keeps the best. The more models we compare, the more likely it is that one of them looks good just by chance.

So always set aside a test set that the AutoML tool never sees, and use it to evaluate the final model. If the performance on the test set is much lower than on the leaderboard, be suspicious.

## Which AutoML Libraries Are Still Maintained?

Many articles about AutoML recommend the same open-source libraries: Auto-sklearn, TPOT, AutoKeras, Auto-PyTorch. The problem is that several of them have not been updated in a long time.

Why does this matter? A library that's not maintained stops working with the new versions of Python, scikit-learn or pandas. Nobody fixes its bugs or its security issues, and sooner or later, you'll have to replace it.

So I went to GitHub and checked when each project last merged a pull request, that is, when the maintainers last accepted a change to the code. If the last one was more than a year ago, I consider that the library is no longer actively maintained.

This is what I found in December 2026:

| AutoML library | Last merged pull request | Actively maintained |
| --- | --- | --- |
| [AutoGluon](https://github.com/autogluon/autogluon) | December 2026 | Yes |
| [H2O AutoML](https://github.com/h2oai/h2o-3) | November 2026 | Yes |
| [FLAML](https://github.com/microsoft/FLAML) | December 2026 | Yes |
| [MLJAR](https://github.com/mljar/mljar-supervised) | December 2026 | Yes |
| [AutoKeras](https://github.com/keras-team/autokeras) | November 2025 | No |
| [TPOT](https://github.com/EpistasisLab/tpot) | August 2025 | No |
| [EvalML](https://github.com/alteryx/evalml) | November 2024 | No, archived |
| [Auto-sklearn](https://github.com/automl/auto-sklearn) | April 2023 | No |
| [Auto-PyTorch](https://github.com/automl/Auto-PyTorch) | October 2022 | No |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

TPOT is a good example. It was one of the first AutoML libraries in Python, and it has more than 10,000 stars on GitHub. But its last pull request was merged in August 2025, and its last release is from July 2025.

PyCaret, another popular library, is a special case. Its last pull request was merged in March 2025, but its developers published test versions of a new release in May 2026, so it may come back.

Of the libraries that are still maintained, AutoGluon and H2O AutoML are the two most established, and the ones that I'd look at first. FLAML and MLJAR are smaller projects, and FLAML focuses on finding good models with little computing power.

## AutoGluon

[AutoGluon](https://auto.gluon.ai) is an open-source AutoML library developed at AWS. It works with tables, time series, images and text.

For tabular data, its strategy is to train many models and combine them. Its best presets use about 110 configurations of gradient boosting machines, random forests and neural networks. The hyperparameters were selected in advance, by testing more than a thousand models on 200 datasets.

Then, AutoGluon finds the best weight for each model, and, when it helps, stacks the models in a second layer. I explain the process step by step in [how AutoGluon works](https://blog.trainindata.com/how-autogluon-works/).

This is how we use AutoGluon in Python:

```
from autogluon.tabular import TabularPredictor

predictor = TabularPredictor(label="target", eval_metric="roc_auc")
predictor.fit(train_df, presets="best_quality", time_limit=3600)

predictor.leaderboard(test_df)
predictor.predict_proba(test_df)
```

We pass a dataframe with the features and the target, the name of the target, the metric, and the time limit in seconds. With `leaderboard()`, we see the performance of every model that it trained.

## H2O AutoML

[H2O AutoML](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html) is part of H2O-3, the open-source machine learning platform of the company H2O.ai. We can use it from Python or R, but the models are trained in Java, so you need to have Java installed.

H2O AutoML trains 12 models whose hyperparameters were chosen by the developers: XGBoost, H2O's own gradient boosting machine, random forests, a linear model and a neural network. After that, it uses random search to train more boosting machines and neural networks, until it runs out of time.

This is what happens under the hood:

![How H2O AutoML works: it sets up 5-fold cross-validation, trains base models with fixed configurations, runs a random grid search, builds stacked ensembles after each group of models, ranks them all on a leaderboard, and uses the leader to make predictions.]({{ site.baseurl }}/assets/images/posts/what-is-automl/h2o-automl-pipeline.png)

Along the way, H2O builds stacked ensembles. Some combine all the models trained so far, and others only the best model of each type, for example, the best XGBoost, the best random forest and the best neural network.

This is how we use H2O AutoML in Python:

```
import h2o
from h2o.automl import H2OAutoML

h2o.init()

train = h2o.H2OFrame(train_df)
test = h2o.H2OFrame(test_df)

# for classification, the target must be a factor
train["target"] = train["target"].asfactor()
test["target"] = test["target"].asfactor()

aml = H2OAutoML(max_runtime_secs=3600, sort_metric="AUC", seed=1)
aml.train(y="target", training_frame=train)

aml.leaderboard
aml.predict(test)
```

First, we start H2O with `h2o.init()`, and convert the dataframes to H2O's own format. If you don't set any limit, H2O AutoML stops after 1 hour.

One detail to keep in mind: H2O assigns the rows to the folds by their position, without shuffling them first. If your data is sorted, shuffle it before the training, unless the order matters, as in time series.

### AutoGluon vs H2O AutoML

Both tools train many models, cross-validate them, and stack them. These are the main differences:

| | AutoGluon | H2O AutoML |
| --- | --- | --- |
| Hyperparameters | Portfolio selected in advance | 12 fixed models, plus random search |
| Cross-validation | 8 folds in its best presets | 5 folds |
| How it combines models | Ensemble selection, stacking | Stacking with a linear model |
| Data types | Tables, time series, images, text | Tables |
| Languages | Python | Python, R |
{: .table .table-bordered .table-sm style="font-size: 0.85rem; display: block; overflow-x: auto; width: fit-content; max-width: 100%;"}

Which one is better? It depends on the dataset. The authors of the [AutoML benchmark](https://jmlr.org/papers/v25/22-0493.html) compared 9 AutoML frameworks on 104 tasks, looking at accuracy, inference time and failures, and it's a good place to start if you need to choose.

My suggestion is to start with AutoGluon if you work in Python and you are after performance. H2O is a good option if you work in R, or if your company runs its models in Java.

### What About Commercial AutoML Tools?

The main cloud providers also offer AutoML: Google Cloud in Vertex AI, Microsoft in Azure Machine Learning, and Amazon in SageMaker. They add a graphical interface and make it easier to deploy the model, in exchange for a fee.

Under the hood, they use the same techniques. For example, the ensembling mode of [SageMaker Autopilot](https://docs.aws.amazon.com/sagemaker/latest/dg/autopilot-model-support-validation.html) uses AutoGluon to train and stack the models.

## Benefits of AutoML

A [review of 162 sources](https://arxiv.org/abs/2401.11366), from scientific articles to blogs, identified 18 benefits of AutoML. These are some of the most relevant:

- **It saves coding time.** AutoML trains and compares models in a few lines. It would take us hours to code it ourselves.
- **It gives us a strong baseline.** If AutoML reaches a ROC-AUC of 0.85, we know what our own model needs to aim for.
- **It tells us if the data is useful.** If no model can predict the target, we probably need better data, rather than a better model.
- **It applies good practices by default.** AutoML tools validate every model in the same way, which prevents some common mistakes.
- **It makes machine learning more accessible.** People with less experience can train a good model with a few lines of code.

## Limitations of AutoML

The same review identified 25 limitations. These are the ones that I'd keep in mind:

- **It doesn't know your business.** AutoML can't tell you if you are predicting the right thing, or if the model will be useful.
- **It doesn't fix your data.** If a variable contains information that won't be available at the time of the prediction, AutoML will happily use it. This is called data leakage, and it makes the model look much better than it is.
- **The models are complex.** The final model may combine tens of models, which makes it hard to [interpret](https://blog.trainindata.com/machine-learning-interpretability/), slower to make predictions, and harder to maintain.
- **It needs computing power.** Training hundreds of models takes time and money.
- **It gives us less control.** We can change some settings, but if we need something specific, it's often easier to train the model ourselves.

Pay attention to the metric too. Most tools optimize a default metric if you don't choose one. With [imbalanced data](https://blog.trainindata.com/machine-learning-with-imbalanced-data/), for example, the accuracy is misleading, so you need to tell the tool to use something else, like the ROC-AUC.

### Is the Extra Performance of AutoML Worth It?

AutoML ensembles often have the highest performance, but the difference with a simpler model can be small.

For my course, I trained AutoGluon to predict whether a patient will be readmitted to the hospital. It used 80 models to make the predictions, and obtained a ROC-AUC of 0.655 on the test set. A weighted average of just 3 tuned models reached 0.661.

That's only one dataset, and the result could be the opposite in yours. But it shows why it's worth comparing the AutoML model with a simpler one before you take it to production.

## When Should You Use AutoML?

AutoML is a good choice when:

- You have tabular data and a clear target to predict.
- You need a baseline quickly.
- You have many similar problems, and no time to build a model by hand for each one.
- You care about performance more than about interpretability.

And it's better to build the model yourself when:

- You need to explain each prediction, for example, to a regulator.
- The predictions need to be very fast.
- You have very little data, so it's easy to overfit the validation set by trying hundreds of models.
- The value lies in the features, and these require knowledge of the business.

In practice, we can do both. We can use AutoML at the start of a project, to find out what performance is possible, and which algorithms work best with the data. Then we can decide whether a simpler model gets close enough.

## Will AutoML Replace Data Scientists?

I don't think so. AutoML automates the part of our job that was already repetitive: trying algorithms and hyperparameters.

The rest is still on us. We need to understand the problem, find the right data, create good features, choose the metric, and check that the model makes sense. The review that I mentioned before reached a similar conclusion: today, AutoML tools are used to increase human expertise rather than to replace it.

What does change is what we need to know. If a tool trains and stacks 100 models for us, we need to understand cross-validation, hyperparameter tuning and ensembles well enough to tell whether the result can be trusted.

## AutoML: Frequently Asked Questions

### What Does AutoML Stand For?

AutoML stands for automated machine learning: the process of automating the steps of the machine learning pipeline, from preparing the features to training and tuning the models and obtaining the predictions.

### Is AutoML Free?

The open-source libraries, like AutoGluon and H2O AutoML, are free. You only pay for the computer where you run them. The AutoML services of the cloud providers charge for their use.

### What Is the Difference Between Machine Learning and AutoML?

Machine learning is the field: algorithms that learn patterns from data. AutoML is a way of doing machine learning, where a tool carries out many of the steps that we'd otherwise code ourselves.

### How Long Does AutoML Take?

As long as you let it. Most tools have a time limit, and they train as many models as they can before it runs out. With small datasets, a few minutes are enough for a first model. For the final one, 1 hour is a common default.

## Conclusion

So, what is AutoML? It's the process of automating the machine learning pipeline: preparing the features, training the models, tuning their hyperparameters, combining them, and obtaining the predictions.

If you want to try it, start with AutoGluon or H2O AutoML, which are actively maintained. And before you choose any other library, check when its last pull request was merged.

AutoML works best in the hands of someone who understands what it does. If you'd like to learn the methods behind it, check out my courses:

- [Hyperparameter Optimization for Machine Learning](https://www.trainindata.com/p/master-hyperparameter-optimization-for-tabular-learning), to learn how to search for the best hyperparameters, from grid search to Bayesian optimization.
- [Stacking Machine Learning Models](https://www.trainindata.com/p/stacking-machine-learning-models), to learn how to combine models, from simple averaging to AutoGluon.

## References

- Azevedo et al. 2024. [A Multivocal Literature Review on the Benefits and Limitations of Automated Machine Learning Tools](https://arxiv.org/abs/2401.11366). arXiv.
- Gijsbers et al. 2024. [AMLB: an AutoML Benchmark](https://jmlr.org/papers/v25/22-0493.html). Journal of Machine Learning Research.
- Erickson et al. 2020. [AutoGluon-Tabular: Robust and Accurate AutoML for Structured Data](https://arxiv.org/abs/2003.06505). arXiv.
- Salinas and Erickson. 2023. [TabRepo: A Large Scale Repository of Tabular Model Evaluations and its AutoML Applications](https://arxiv.org/abs/2311.02971). arXiv.
- [H2O AutoML documentation](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html). H2O.ai.
