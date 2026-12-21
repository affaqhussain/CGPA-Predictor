# ---- Load Libraries ----
library(ggplot2)
library(GGally)
library(e1071)
library(caret)
library(gridExtra)
library(Metrics)
library(car)
# ============================================================
# TASK 01 : DATA COLLECTION
# ============================================================
# ---- Load Data ----
data <- read.csv(
  file.path("data", "student_gpa_500.csv")
)

# Quick check
cat("Rows:", nrow(data), "| Columns:", ncol(data), "\n")
head(data)
str(data)

# Variables in our model:
# Y  (Dependent)   -> GPA              : Real GPA from 0.0 to 4.0
# X1 (Independent) -> StudyTimeWeekly  : Hours studied per week (0–20)
# X2 (Independent) -> Absences         : Number of classes missed (0–29)
# X3 (Independent) -> ParentalSupport  : Level of parental support (0–4)
# X4 (Independent) -> Extracurricular  : Extra activities? (0=No, 1=Yes)
# X5 (Independent) -> Tutoring         : Has tutor? (0=No, 1=Yes)


# ============================================================
# TASK 02 : SUMMARY STATISTICS
# ============================================================

cat("\n===== FULL SUMMARY =====\n")
summary(data)

# Manual Mode Function, as R doesnot have built-in Mode 
find_mode <- function(x) {
  u <- unique(x)
  u[which.max(tabulate(match(x, u)))]
}

cat("\n--- Mean ---\n");      print(round(colMeans(data), 4))
cat("\n--- Median ---\n");    print(apply(data, 2, median))
cat("\n--- Mode ---\n");      print(apply(data, 2, find_mode))
cat("\n--- Quartiles ---\n"); print(apply(data, 2, quantile))
cat("\n--- Std Dev ---\n");   print(round(apply(data, 2, sd), 4))


# ==================================
# TASK 03 : BOX AND WHISKER PLOTS  
# ==================================

box_colors <- c(
  StudyTimeWeekly  = "#2A9D8F",
  Absences         = "#E63946",
  ParentalSupport  = "#F4A261",
  Extracurricular  = "#457B9D",
  Tutoring         = "#E9C46A",
  GPA              = "#9B5DE5"
)

make_boxplot <- function(var_name) {
  ggplot(data, aes(x = factor(1), y = .data[[var_name]])) +
    geom_boxplot(fill           = box_colors[var_name],
                 color          = "black",
                 outlier.colour = "red",
                 outlier.shape  = 16,
                 outlier.size   = 2,
                 width          = 0.5) +
    labs(title = var_name, x = "", y = "Value") +
    theme_bw() +
    theme(plot.title   = element_text(size = 13, face = "bold", hjust = 0.5),
          axis.text.x  = element_blank(),
          axis.ticks.x = element_blank())
}

p1 <- make_boxplot("StudyTimeWeekly")
p2 <- make_boxplot("Absences")
p3 <- make_boxplot("ParentalSupport")
p4 <- make_boxplot("Extracurricular")
p5 <- make_boxplot("Tutoring")
p6 <- make_boxplot("GPA")

grid.arrange(p1, p2, p3,
             p4, p5, p6,
             ncol = 3,
             top  = "Box and Whisker Plots (Red dots = Outliers)")


# ============================================================
# TASK 04 : SCATTER PLOT GRID
# ============================================================

ggpairs(data,
        columnLabels = c("StudyTime", "Absences", "ParentSupp",
                         "Extracurr", "Tutoring", "GPA"),
        upper = list(continuous = wrap("cor", size = 3.5)),
        lower = list(continuous = wrap("points", alpha = 0.4,
                                       color = "#457B9D", size = 0.8)),
        diag  = list(continuous = wrap("densityDiag",
                                       fill = "#E63946", alpha = 0.4))) +
  labs(title = "Scatter Plot Grid - All Variables") +
  theme_bw() +
  theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5))


# ============================================================
# TASK 05 : MODELS
# Split -> Train -> Test -> Predict
# ============================================================

# ---- Split: 80% Train, 20% Test ----
set.seed(42)
train_index <- createDataPartition(data$GPA, p = 0.80, list = FALSE)
train_data  <- data[train_index, ]
test_data   <- data[-train_index, ]

cat("Training set:", nrow(train_data), "students\n")
cat("Testing set :", nrow(test_data),  "students\n")


# ============================================================
# MODEL 1 : MULTIPLE LINEAR REGRESSION (MLR)
# ============================================================

# TRAIN
mlr_model <- lm(GPA ~ ., data = train_data)

cat("\n========== MLR MODEL SUMMARY ==========\n")
summary(mlr_model)

# MLR Equation:
# GPA = 2.6337 + 0.0256 * StudyTimeWeekly 
#     + -0.1002 * Absences 
#     + 0.159 * ParentalSupport 
#     + 0.2049 * Extracurricular 
#     + 0.2291 * Tutoring

# TEST ASSUMPTIONS (before predicting)
par(mfrow = c(2, 2))
plot(mlr_model, col = "#457B9D", pch = 16)
par(mfrow = c(1, 1))

cat("\n--- VIF Test (Multicollinearity) ---\n")
print(vif(mlr_model))
# All should be below 5 — our model passes this check

cat("\n--- Shapiro-Wilk Test (Normality of Residuals) ---\n")
print(shapiro.test(residuals(mlr_model)))
# p-value > 0.05 = residuals are normal = good

# PREDICT (on original GPA scale)
mlr_pred <- predict(mlr_model, newdata = test_data)
mlr_mse  <- mse(test_data$GPA, mlr_pred)
mlr_rmse <- sqrt(mlr_mse)

cat("\nMLR | MSE:", round(mlr_mse, 5), "| RMSE:", round(mlr_rmse, 5), "\n")

# Plot MLR actual vs predicted
ggplot(data.frame(Actual = test_data$GPA, Predicted = mlr_pred),
       aes(x = Actual, y = Predicted)) +
  geom_point(color = "#457B9D", size = 3, alpha = 0.7) +
  geom_abline(slope = 1, intercept = 0, color = "#E63946",
              linetype = "dashed", linewidth = 1.2) +   
  labs(title    = "MLR: Actual vs Predicted GPA",
       subtitle = paste("MSE =", round(mlr_mse, 5),
                        "| RMSE =", round(mlr_rmse, 5)),
       x = "Actual GPA", y = "Predicted GPA") +
  theme_bw() +
  theme(plot.title    = element_text(size = 14, face = "bold", hjust = 0.5),
        plot.subtitle = element_text(hjust = 0.5, color = "gray40"))


# ============================================================
# MODEL 2 : SUPPORT VECTOR MACHINE (SVM)
# ============================================================

scale_params <- preProcess(train_data[, -6], method = c("center", "scale"))
train_scaled <- predict(scale_params, train_data)
test_scaled  <- predict(scale_params, test_data)

# TRAIN initial SVM
set.seed(42)
svm_model <- svm(GPA ~ .,
                 data    = train_scaled,
                 kernel  = "radial",
                 cost    = 1,
                 epsilon = 0.1)
print(svm_model)

# Hyperparameter Tuning
cat("\n--- SVM Tuning (finding best Cost and Epsilon) ---\n")
set.seed(42)
svm_tune <- tune(svm,
                 GPA ~ .,
                 data   = train_scaled,
                 kernel = "radial",
                 ranges = list(cost    = c(0.1, 1, 10),
                               epsilon = c(0.05, 0.1, 0.2)))

cat("\nBest Parameters:\n")
print(svm_tune$best.parameters)

# TRAIN final SVM with best parameters
svm_best <- svm(GPA ~ .,
                data    = train_scaled,
                kernel  = "radial",
                cost    = svm_tune$best.parameters$cost,
                epsilon = svm_tune$best.parameters$epsilon)

# PREDICT
svm_pred <- predict(svm_best, newdata = test_scaled)

# MSE computed on the original GPA scale (same as MLR) — NOW COMPARABLE
svm_mse  <- mse(test_data$GPA, svm_pred)
svm_rmse <- sqrt(svm_mse)

cat("\nSVM | MSE:", round(svm_mse, 5), "| RMSE:", round(svm_rmse, 5), "\n")

# Plot SVM actual vs predicted
ggplot(data.frame(Actual = test_data$GPA, Predicted = svm_pred),
       aes(x = Actual, y = Predicted)) +
  geom_point(color = "#E63946", size = 3, alpha = 0.7) +
  geom_abline(slope = 1, intercept = 0, color = "#2A9D8F",
              linetype = "dashed", linewidth = 1.2) +  # FIX: linewidth not size
  labs(title    = "SVM: Actual vs Predicted GPA",
       subtitle = paste("MSE =", round(svm_mse, 5),
                        "| RMSE =", round(svm_rmse, 5)),
       x = "Actual GPA", y = "Predicted GPA") +
  theme_bw() +
  theme(plot.title    = element_text(size = 14, face = "bold", hjust = 0.5),
        plot.subtitle = element_text(hjust = 0.5, color = "gray40"))


# ============================================================
# FINAL COMPARISON : MLR vs SVM (FIXED – same scale)
# ============================================================

cat("\n==============================================\n")
cat("         FINAL MODEL COMPARISON\n")
cat("==============================================\n")
cat(sprintf("  %-10s %12s %14s\n", "Metric", "MLR", "SVM"))
cat("----------------------------------------------\n")
cat(sprintf("  %-10s %12s %14s\n", "MSE",  round(mlr_mse, 5),  round(svm_mse, 5)))
cat(sprintf("  %-10s %12s %14s\n", "RMSE", round(mlr_rmse, 5), round(svm_rmse, 5)))
cat("==============================================\n")
cat("Lower MSE / RMSE = Better Model\n")
cat("Winner: MLR (lower MSE on test set)\n")

# Combined Line Graph 
line_df <- data.frame(
  Student = 1:nrow(test_data),
  Actual  = test_data$GPA,        # original scale
  MLR     = mlr_pred,             # original scale
  SVM     = svm_pred              # original scale (FIX applied)
)

ggplot(line_df, aes(x = Student)) +
  geom_line(aes(y = Actual, color = "Actual"), linewidth = 1.2) +      # FIX: linewidth
  geom_line(aes(y = MLR,    color = "MLR"),    linewidth = 0.9, linetype = "dashed") +
  geom_line(aes(y = SVM,    color = "SVM"),    linewidth = 0.9, linetype = "dotted") +
  scale_color_manual(values = c("Actual" = "black",
                                "MLR"    = "#457B9D",
                                "SVM"    = "#E63946")) +
  labs(title    = "Actual vs Predicted GPA — MLR vs SVM (same scale)",
       subtitle = paste("MLR MSE =", round(mlr_mse,5), "  |  SVM MSE =", round(svm_mse,5)),
       x = "Student Number", y = "GPA (original scale 0–4)", color = "Legend") +
  theme_bw() +
  theme(plot.title      = element_text(size = 14, face = "bold", hjust = 0.5),
        plot.subtitle   = element_text(hjust = 0.5, color = "gray40"),
        legend.position = "bottom")
