############################################################
# Fairness and Explainability Analysis of Income Prediction
# Language: R
# Environment: Positron
############################################################

# -----------------------------
# 1. Libraries
# -----------------------------
library(tidyverse)
library(caret)
library(keras3)
library(DALEX)
library(fairmodels)
library(pROC)
library(ggplot2)


set.seed(123)

# -----------------------------
# 2. Load Dataset (LOCAL)
# -----------------------------


adult <- read.csv(
  "Final Project code/adultIncome.csv",
  header = FALSE,
  stringsAsFactors = FALSE,
  strip.white = TRUE
)

colnames(adult) <- c(
  "age", "workclass", "fnlwgt", "education", "education_num",
  "marital_status", "occupation", "relationship", "race", "sex",
  "capital_gain", "capital_loss", "hours_per_week",
  "native_country", "income"
)



# -----------------------------
# 3. Data Cleaning
# -----------------------------
adult <- adult %>%
  filter(!if_any(everything(), ~ .x == "?")) %>%
  mutate(
    income = ifelse(income == ">50K", 1, 0),
    sex = as.factor(sex),
    race = as.factor(race)
  )

# -----------------------------
# 4. Train / Test Split
# -----------------------------
idx <- createDataPartition(adult$income, p = 0.7, list = FALSE)
train <- adult[idx, ]
test  <- adult[-idx, ]

# -----------------------------
# 5. Logistic Regression (Baseline)
# -----------------------------
glm_model <- glm(
  income ~ .,
  data = train,
  family = binomial
)

glm_probs <- predict(glm_model, test, type = "response")
glm_preds <- ifelse(glm_probs > 0.5, 1, 0)

glm_acc <- mean(glm_preds == test$income)
print(paste("Logistic Regression Accuracy:", round(glm_acc, 3)))

# -----------------------------
# 6. Neural Network (Deep Learning)
# -----------------------------
# Build design matrix on full data
x_all <- model.matrix(income ~ . -1, adult)

# Split using the same indices
x_train <- x_all[idx, ]
x_test  <- x_all[-idx, ]

y_train <- adult$income[idx]
y_test  <- adult$income[-idx]


nn_model <- keras_model_sequential() %>%
  layer_dense(32, activation = "relu", input_shape = ncol(x_train)) %>%
  layer_dense(16, activation = "relu") %>%
  layer_dense(1, activation = "sigmoid")

nn_model %>% compile(
  optimizer = "adam",
  loss = "binary_crossentropy",
  metrics = "accuracy"
)

nn_model %>% fit(
  x_train, y_train,
  epochs = 15,
  batch_size = 32,
  validation_split = 0.2,
  verbose = 0
)


nn_probs <- nn_model %>% predict(x_test)
nn_preds <- ifelse(nn_probs > 0.5, 1, 0)

nn_acc <- mean(nn_preds == y_test)
print(paste("Neural Network Accuracy:", round(nn_acc, 3)))

# -----------------------------
# 7. Accuracy Comparison Plot
# -----------------------------
accuracy_df <- tibble(
  Model = c("Logistic Regression", "Neural Network"),
  Accuracy = c(glm_acc, nn_acc)
)

ggplot(accuracy_df, aes(Model, Accuracy, fill = Model)) +
  geom_col(width = 0.6) +
  ylim(0, 1) +
  labs(title = " Accuracy Comparison of model") +
  theme_minimal() +
  theme(legend.position = "none")

# -----------------------------
# 8. Fairness: Positive Prediction Rate by Gender
# -----------------------------
fair_df <- test %>%
  mutate(
    glm_pred = glm_preds,
    nn_pred  = nn_preds
  ) %>%
  group_by(sex) %>%
  summarise(
    GLM_Positive_Rate = mean(glm_pred),
    NN_Positive_Rate  = mean(nn_pred),
    .groups = "drop"
  ) %>%
  pivot_longer(-sex, names_to = "Model", values_to = "PositiveRate")

ggplot(fair_df, aes(sex, PositiveRate, fill = Model)) +
  geom_col(position = "dodge") +
  labs(
    title = "Positive Prediction Rate by Gender",
    y = "Rate of >50K Prediction"
  ) +
  theme_minimal()

# -----------------------------
# 9. Disparate Impact Ratio
# -----------------------------
di_df <- fair_df %>%
  pivot_wider(names_from = sex, values_from = PositiveRate) %>%
  mutate(DisparateImpact = Female / Male)

ggplot(di_df, aes(Model, DisparateImpact, fill = Model)) +
  geom_col(width = 0.6) +
  geom_hline(yintercept = 0.8, linetype = "dashed", color = "red") +
  labs(
    title = "Disparate Impact Ratio (Female / Male)",
    y = "Disparate Impact"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

# -----------------------------
# 10. ROC Curve
# -----------------------------
roc_glm <- roc(test$income, glm_probs)
roc_nn  <- roc(y_test, nn_probs)

plot(roc_glm, col = "blue", main = "ROC Curve Comparison")
lines(roc_nn, col = "red")
legend(
  "bottomright",
  legend = c("Logistic Regression", "Neural Network"),
  col = c("blue", "red"),
  lwd = 2
)

# -----------------------------
# 11. Explainability (XAI)
# -----------------------------
explainer_nn <- explain(
  model = nn_model,
  data = x_test,
  y = y_test,
  label = "Neural Network"
)

plot(model_parts(explainer_nn))

# -----------------------------
# 12. Fairness Metrics Dashboard
# -----------------------------
explainer_glm <- explain(
  model = glm_model,
  data = test %>% select(-income),
  y = test$income,
  label = "Logistic Regression"
)
fair_obj <- fairness_check(
  x = explainer_glm,
  protected = test$sex,
  privileged = "Male"
)

plot(fair_obj)






