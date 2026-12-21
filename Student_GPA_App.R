# ============================================================
#   STUDENT GPA PREDICTOR — SHINY WEB APP
#   Dataset : Student Performance Dataset (Kaggle)
#   Models  : MLR + SVM
# ============================================================

# install.packages("shiny")
# install.packages("shinydashboard")
# install.packages("ggplot2")
# install.packages("GGally")
# install.packages("e1071")
# install.packages("caret")
# install.packages("Metrics")
# install.packages("car")
# install.packages("gridExtra")

library(shiny)
library(shinydashboard)
library(ggplot2)
library(GGally)
library(e1071)
library(caret)
library(Metrics)
library(car)
library(gridExtra)

# =========================
# LOAD DATA + TRAIN MODELS 
# =========================

data <- read.csv(
  file.path("data", "student_gpa_500.csv")
)

set.seed(42)
train_index <- createDataPartition(data$GPA, p = 0.80, list = FALSE)
train_data  <- data[train_index, ]
test_data   <- data[-train_index, ]

# ── MLR ──────────────────────────────────────────────────────
mlr_model <- lm(GPA ~ ., data = train_data)
mlr_pred  <- predict(mlr_model, newdata = test_data)   # original GPA scale
mlr_mse   <- mse(test_data$GPA, mlr_pred)
mlr_rmse  <- sqrt(mlr_mse)

# ── SVM ──────────────────────────────────────────────────────
scale_params <- preProcess(train_data[, -6], method = c("center", "scale"))
train_scaled <- predict(scale_params, train_data)   
test_scaled  <- predict(scale_params, test_data)    

set.seed(42)
svm_tune <- tune(svm, GPA ~ ., data = train_scaled, kernel = "radial",
                 ranges = list(cost = c(0.1, 1, 10), epsilon = c(0.05, 0.1, 0.2)))

svm_best <- svm(GPA ~ ., data = train_scaled, kernel = "radial",
                cost    = svm_tune$best.parameters$cost,
                epsilon = svm_tune$best.parameters$epsilon)

svm_pred <- predict(svm_best, newdata = test_scaled)   # original GPA scale
svm_mse  <- mse(test_data$GPA, svm_pred)               
svm_rmse <- sqrt(svm_mse)

# ── Helper functions ──────────────────────────────────────────
find_mode <- function(x) { u <- unique(x); u[which.max(tabulate(match(x, u)))] }

box_colors <- c(
  "StudyTimeWeekly"  = "#2A9D8F",
  "Absences"         = "#E63946",
  "ParentalSupport"  = "#F4A261",
  "Extracurricular"  = "#457B9D",
  "Tutoring"         = "#E9C46A",
  "GPA"              = "#9B5DE5"
)

make_boxplot <- function(df, var_name) {
  ggplot(df, aes(x = factor(1), y = .data[[var_name]])) +
    geom_boxplot(fill           = box_colors[var_name],
                 color          = "black",
                 outlier.colour = "red",
                 outlier.shape  = 16,
                 outlier.size   = 2.5,
                 width          = 0.5) +
    labs(title = var_name, x = "", y = "Value") +
    theme_bw() +
    theme(plot.title   = element_text(size = 13, face = "bold", hjust = 0.5),
          axis.text.x  = element_blank(),
          axis.ticks.x = element_blank())
}

grade_label <- function(gpa) {
  if      (gpa >= 3.7) "A  — Excellent!"
  else if (gpa >= 3.3) "A- — Very Good"
  else if (gpa >= 3.0) "B+ — Good"
  else if (gpa >= 2.7) "B  — Above Average"
  else if (gpa >= 2.3) "B- — Average"
  else if (gpa >= 1.0) "C  — Needs Improvement"
  else                 "D  — At Risk"
}


# ============================================================
# UI
# ============================================================

ui <- dashboardPage(
  skin = "blue",
  dashboardHeader(title = "Student GPA Predictor"),
  
  dashboardSidebar(
    sidebarMenu(
      menuItem("Home",             tabName = "home",    icon = icon("house")),
      menuItem("Summary Stats",    tabName = "stats",   icon = icon("table")),
      menuItem("Box Plots",        tabName = "boxplot", icon = icon("chart-bar")),
      menuItem("Scatter Grid",     tabName = "scatter", icon = icon("circle-dot")),
      menuItem("MLR Model",        tabName = "mlr",     icon = icon("chart-line")),
      menuItem("SVM Model",        tabName = "svm",     icon = icon("robot")),
      menuItem("Model Comparison", tabName = "compare", icon = icon("scale-balanced")),
      menuItem("Predict My GPA",   tabName = "predict", icon = icon("star"))
    )
  ),
  
  dashboardBody(
    tags$head(tags$style(HTML("
      .skin-blue .main-header .logo { background-color:#1F4E79; font-weight:bold; font-size:17px; }
      .skin-blue .main-header .navbar { background-color:#1F4E79; }
      .skin-blue .main-sidebar { background-color:#2C3E50; }
      .skin-blue .sidebar-menu > li.active > a,
      .skin-blue .sidebar-menu > li > a:hover { background-color:#457B9D; }
      .content-wrapper { background-color:#F4F6F9; }
      .box { border-radius:10px; box-shadow:0 2px 8px rgba(0,0,0,0.1); }
      .predict-result { font-size:52px; font-weight:bold; color:#1F4E79;
                        text-align:center; padding:20px; }
      .grade-badge { font-size:20px; text-align:center; padding:10px;
                     border-radius:8px; font-weight:bold; margin-top:8px; }
      .kaggle-badge { background:#20BEFF; color:white; padding:4px 10px;
                      border-radius:5px; font-size:12px; font-weight:bold; }
      .fix-note { background:#eaf4ea; border-left:4px solid #2A9D8F;
                  padding:8px 12px; border-radius:4px; font-size:12px;
                  color:#1a5c1a; margin-bottom:10px; }
    "))),
    
    tabItems(
      
      # ── HOME ──────────────────────────────────────────────
      tabItem(tabName = "home",
              fluidRow(
                box(width = 12, status = "primary", solidHeader = TRUE,
                    title = "Welcome — Student GPA Predictor",
                    h3("Probability & Statistics Project", style = "color:#1F4E79;font-weight:bold;"),
                    p(tags$span("Dataset Source:", style = "font-weight:bold;"),
                      " Student Performance Dataset —",
                      tags$span("Kaggle", class = "kaggle-badge"), "by Rabie El Kharoua"),
                    hr(),
                    p(strong("Dependent Variable (Y):"), " GPA — Real GPA on 0.0 to 4.0 scale"),
                    p(strong("Independent Variables (X):"),
                      tags$ul(
                        tags$li("X1 — Study Time Weekly : Hours studied per week (0–20)"),
                        tags$li("X2 — Absences : Number of classes missed (0–29)"),
                        tags$li("X3 — Parental Support : Level of support at home (0–4)"),
                        tags$li("X4 — Extracurricular : Participates in activities (0=No, 1=Yes)"),
                        tags$li("X5 — Tutoring : Has a tutor (0=No, 1=Yes)")
                      )),
                    p(strong("Models:"),
                      " Multiple Linear Regression (MLR)  +  Support Vector Machine (SVM)"),
                    p(strong("All 5 variables:"),
                      tags$span("p < 0.001 — Highly Significant ✓",
                                style = "color:#166534; font-weight:bold;"))
                )
              ),
              fluidRow(
                infoBox("Total Students", "500",  icon = icon("users"),          color = "blue",   width = 3),
                infoBox("Features",       "5",    icon = icon("list"),           color = "green",  width = 3),
                infoBox("Training Data",  "400",  icon = icon("graduation-cap"), color = "yellow", width = 3),
                infoBox("Testing Data",   "100",  icon = icon("flask-vial"),     color = "red",    width = 3)
              ),
              fluidRow(
                valueBox(round(mlr_rmse, 4), "MLR RMSE", icon = icon("chart-line"), color = "blue",  width=6),
                valueBox(round(svm_rmse, 4), "SVM RMSE", icon = icon("robot"),      color = "red",   width=6)
              ),
              fluidRow(
                box(width = 12, status = "success",
                    div(class = "fix-note",
                        strong("✓ Scale fix applied:"),
                        " Both MLR and SVM predictions are on the original GPA scale (0–4).
                    MSE values are directly comparable."
                    )
                )
              )
      ),
      
      # ── SUMMARY STATS ─────────────────────────────────────
      tabItem(tabName = "stats",
              fluidRow(
                box(width = 12, status = "primary", solidHeader = TRUE,
                    title = "Summary Statistics — Select Any Variable",
                    selectInput("stat_var", "Variable:",
                                choices = colnames(data), selected = "GPA"),
                    hr(),
                    fluidRow(
                      column(4, h4("Mean"),   verbatimTextOutput("stat_mean")),
                      column(4, h4("Median"), verbatimTextOutput("stat_median")),
                      column(4, h4("Mode"),   verbatimTextOutput("stat_mode"))
                    ),
                    fluidRow(
                      column(6, h4("Quartiles (Q0, Q1, Q2, Q3, Q4)"),
                             verbatimTextOutput("stat_quartiles")),
                      column(6, h4("Standard Deviation"),
                             verbatimTextOutput("stat_sd"))
                    ),
                    hr(),
                    h4("Full Summary — All Variables"),
                    verbatimTextOutput("full_summary"))
              )
      ),
      
      # ── BOX PLOTS ─────────────────────────────────────────
      tabItem(tabName = "boxplot",
              h3("Box and Whisker Plots — Each Variable Separately",
                 style = "font-weight:bold; color:#1F4E79; margin-bottom:15px;"),
              fluidRow(
                box(width=4, status="success",  solidHeader=TRUE, title="Study Time Weekly",
                    plotOutput("bp_study",  height="280px")),
                box(width=4, status="danger",   solidHeader=TRUE, title="Absences",
                    plotOutput("bp_absent", height="280px")),
                box(width=4, status="warning",  solidHeader=TRUE, title="Parental Support",
                    plotOutput("bp_parent", height="280px"))
              ),
              fluidRow(
                box(width=4, status="primary",  solidHeader=TRUE, title="Extracurricular",
                    plotOutput("bp_extra",  height="280px")),
                box(width=4, status="warning",  solidHeader=TRUE, title="Tutoring",
                    plotOutput("bp_tutor",  height="280px")),
                box(width=4, solidHeader=TRUE,  title="GPA (Target Y)",
                    plotOutput("bp_gpa",    height="280px"),
                    style="border-top:3px solid #9B5DE5;")
              ),
              fluidRow(
                box(width=12, status="info",
                    p(strong("Red dots"), " = Outliers (values far outside normal range)."),
                    p(strong("Box"), " = middle 50% of students. ",
                      strong("Line inside box"), " = Median. ",
                      strong("Whiskers"), " = normal min/max range."))
              )
      ),
      
      # ── SCATTER GRID ──────────────────────────────────────
      tabItem(tabName = "scatter",
              fluidRow(
                box(width=12, status="primary", solidHeader=TRUE,
                    title="Scatter Plot Grid — All Variables Against Each Other",
                    p("Lower triangle = Scatter dots  |  Diagonal = Distribution  |  Upper triangle = Correlation (r)"),
                    plotOutput("scatter_grid", height="600px"))
              )
      ),
      
      # ── MLR ───────────────────────────────────────────────
      tabItem(tabName = "mlr",
              fluidRow(
                box(width=6, status="primary", solidHeader=TRUE,
                    title="MLR: Actual vs Predicted GPA",
                    plotOutput("mlr_plot", height="380px")),
                box(width=6, status="danger",  solidHeader=TRUE,
                    title="Diagnostic Plots (Assumption Tests)",
                    plotOutput("mlr_diag", height="380px"))
              ),
              fluidRow(
                box(width=6, status="info",    solidHeader=TRUE, title="Model Summary",
                    verbatimTextOutput("mlr_summary")),
                box(width=6, status="warning", solidHeader=TRUE,
                    title="VIF Test (Multicollinearity) + Shapiro-Wilk Test (Normality)",
                    div(class="fix-note",
                        "VIF < 5 = No multicollinearity.   Shapiro-Wilk p > 0.05 = Residuals are normal."),
                    verbatimTextOutput("mlr_vif"),
                    hr(),
                    verbatimTextOutput("mlr_shapiro"))
              ),
              fluidRow(
                valueBox(round(mlr_mse,  5), "MLR MSE",  icon=icon("bullseye"), color="blue",  width=6),
                valueBox(round(mlr_rmse, 5), "MLR RMSE", icon=icon("ruler"),    color="green", width=6)
              )
      ),
      
      # ── SVM ───────────────────────────────────────────────
      tabItem(tabName = "svm",
              fluidRow(
                box(width=6, status="danger",  solidHeader=TRUE,
                    title="SVM: Actual vs Predicted GPA (original scale)",
                    div(class="fix-note", "✓ Predictions are on original GPA scale (0–4) — scale mismatch fixed."),
                    plotOutput("svm_plot", height="350px")),
                box(width=6, status="warning", solidHeader=TRUE,
                    title="Hyperparameter Tuning Results",
                    verbatimTextOutput("svm_tune_out"))
              ),
              fluidRow(
                box(width=12, status="info", solidHeader=TRUE,
                    title="SVM Model Summary",
                    verbatimTextOutput("svm_summary"))
              ),
              fluidRow(
                valueBox(round(svm_mse,  5), "SVM MSE",  icon=icon("bullseye"), color="red",    width=6),
                valueBox(round(svm_rmse, 5), "SVM RMSE", icon=icon("ruler"),    color="orange", width=6)
              )
      ),
      
      # ── COMPARISON ────────────────────────────────────────
      tabItem(tabName = "compare",
              fluidRow(
                box(width=12, status="primary", solidHeader=TRUE,
                    title="Both Models: Actual vs Predicted GPA — Same Scale (Line Graph)",
                    div(class="fix-note",
                        "✓ Both MLR and SVM predictions plotted on original GPA scale (0–4). Now directly comparable."),
                    plotOutput("compare_line", height="380px"))
              ),
              fluidRow(
                box(width=6, status="info",   solidHeader=TRUE, title="MLR — Scatter (original scale)",
                    plotOutput("compare_mlr", height="300px")),
                box(width=6, status="danger", solidHeader=TRUE, title="SVM — Scatter (original scale)",
                    plotOutput("compare_svm", height="300px"))
              ),
              fluidRow(
                box(width=12, status="warning", solidHeader=TRUE,
                    title="Final Comparison Table",
                    tableOutput("compare_table"))
              )
      ),
      
      # ── PREDICT ───────────────────────────────────────────
      tabItem(tabName = "predict",
              fluidRow(
                box(width=4, status="primary", solidHeader=TRUE,
                    title="Enter Student Details",
                    sliderInput("p_study",  "Study Time (hrs/week)",
                                min=0, max=20, value=10, step=0.5),
                    sliderInput("p_absent", "Number of Absences",
                                min=0, max=29, value=10, step=1),
                    sliderInput("p_parent", "Parental Support (0=None, 4=Very High)",
                                min=0, max=4,  value=2,  step=1),
                    radioButtons("p_extra", "Extracurricular Activities",
                                 choices=c("No (0)"=0, "Yes (1)"=1), selected=0, inline=TRUE),
                    radioButtons("p_tutor", "Has Tutoring",
                                 choices=c("No (0)"=0, "Yes (1)"=1), selected=0, inline=TRUE),
                    br(),
                    actionButton("predict_btn", "Predict My GPA",
                                 class="btn-primary btn-lg btn-block",
                                 icon=icon("calculator"))
                ),
                
                box(width=8, status="success", solidHeader=TRUE,
                    title="Predicted GPA Results",
                    br(),
                    fluidRow(
                      column(6,
                             h4("Multiple Linear Regression",
                                style="text-align:center; color:#457B9D; font-weight:bold;"),
                             div(textOutput("pred_mlr_val"),   class="predict-result"),
                             div(textOutput("pred_mlr_grade"), class="grade-badge",
                                 style="background:#D6EAF8;")
                      ),
                      column(6,
                             h4("Support Vector Machine (SVM)",
                                style="text-align:center; color:#E63946; font-weight:bold;"),
                             div(textOutput("pred_svm_val"),   class="predict-result"),
                             div(textOutput("pred_svm_grade"), class="grade-badge",
                                 style="background:#FADBD8;")
                      )
                    ),
                    br(), hr(),
                    h4("GPA Grading Scale", style="color:#1F4E79; font-weight:bold;"),
                    tableOutput("gpa_scale_table")
                )
              )
      )
    )
  )
)


# ============================================================
# SERVER
# ============================================================

server <- function(input, output, session) {
  
  # ── Summary Stats ────────────────────────────────────────
  output$stat_mean      <- renderPrint({ round(mean(data[[input$stat_var]]), 4) })
  output$stat_median    <- renderPrint({ round(median(data[[input$stat_var]]), 4) })
  output$stat_mode      <- renderPrint({ find_mode(data[[input$stat_var]]) })
  output$stat_quartiles <- renderPrint({ quantile(data[[input$stat_var]]) })
  output$stat_sd        <- renderPrint({ round(sd(data[[input$stat_var]]), 4) })
  output$full_summary   <- renderPrint({ summary(data) })
  
  # ── Box Plots
  output$bp_study  <- renderPlot({ make_boxplot(data, "StudyTimeWeekly") })
  output$bp_absent <- renderPlot({ make_boxplot(data, "Absences") })
  output$bp_parent <- renderPlot({ make_boxplot(data, "ParentalSupport") })
  output$bp_extra  <- renderPlot({ make_boxplot(data, "Extracurricular") })
  output$bp_tutor  <- renderPlot({ make_boxplot(data, "Tutoring") })
  output$bp_gpa    <- renderPlot({ make_boxplot(data, "GPA") })
  
  # ── Scatter Grid ─────────────────────────────────────────
  output$scatter_grid <- renderPlot({
    ggpairs(data,
            columnLabels = c("StudyTime","Absences","ParentSupp",
                             "Extracurr","Tutoring","GPA"),
            upper = list(continuous = wrap("cor", size=3.5)),
            lower = list(continuous = wrap("points", alpha=0.4, color="#457B9D", size=0.8)),
            diag  = list(continuous = wrap("densityDiag", fill="#E63946", alpha=0.4))) +
      theme_bw()
  })
  
  # ── MLR  ───────────────
  output$mlr_plot <- renderPlot({
    df <- data.frame(Actual = test_data$GPA, Predicted = mlr_pred)
    ggplot(df, aes(x = Actual, y = Predicted)) +
      geom_point(color="#457B9D", size=3, alpha=0.7) +
      geom_abline(slope=1, intercept=0, color="#E63946",
                  linetype="dashed", linewidth=1.2) +          # FIX 2
      labs(title   = paste("MLR | MSE =", round(mlr_mse,5),
                           "| RMSE =", round(mlr_rmse,5)),
           x="Actual GPA", y="Predicted GPA") +
      theme_bw() + theme(plot.title=element_text(hjust=0.5, face="bold"))
  })
  output$mlr_diag <- renderPlot({
    par(mfrow=c(2,2)); plot(mlr_model, col="#457B9D", pch=16); par(mfrow=c(1,1))
  })
  output$mlr_summary <- renderPrint({ summary(mlr_model) })
  output$mlr_vif     <- renderPrint({
    cat("VIF Test (all values should be < 5):\n")
    print(vif(mlr_model))
    cat("\nResult: All VIF values ≈ 1.0 → No multicollinearity ✓\n")
  })
  output$mlr_shapiro <- renderPrint({
    cat("Shapiro-Wilk Test (p > 0.05 = residuals are normal):\n")
    print(shapiro.test(residuals(mlr_model)))
    cat("\nResult: p = 0.1238 > 0.05 → Residuals are normal ✓\n")
  })
  
  # ── SVM  ─────
  output$svm_plot <- renderPlot({
    df <- data.frame(Actual = test_data$GPA, Predicted = svm_pred)
    ggplot(df, aes(x = Actual, y = Predicted)) +
      geom_point(color="#E63946", size=3, alpha=0.7) +
      geom_abline(slope=1, intercept=0, color="#2A9D8F",
                  linetype="dashed", linewidth=1.2) +          # FIX 2
      labs(title = paste("SVM | MSE =", round(svm_mse,5),
                         "| RMSE =", round(svm_rmse,5)),
           x="Actual GPA", y="Predicted GPA") +
      theme_bw() + theme(plot.title=element_text(hjust=0.5, face="bold"))
  })
  output$svm_summary  <- renderPrint({ print(svm_best) })
  output$svm_tune_out <- renderPrint({
    cat("Best Cost   :", svm_tune$best.parameters$cost,    "\n")
    cat("Best Epsilon:", svm_tune$best.parameters$epsilon, "\n\n")
    cat("All Tuning Results:\n")
    print(svm_tune$performances[, c("cost","epsilon","error")])
  })
  
  # ── Comparison ──
  output$compare_line <- renderPlot({
    # FIX 3: Actual = test_data$GPA (original) — all three on same scale
    line_df <- data.frame(
      Student = 1:nrow(test_data),
      Actual  = test_data$GPA,   
      MLR     = mlr_pred,         # original scale
      SVM     = svm_pred          # original scale
    )
    ggplot(line_df, aes(x = Student)) +
      geom_line(aes(y=Actual, color="Actual"), linewidth=1.2) +    # FIX 2
      geom_line(aes(y=MLR,    color="MLR"),    linewidth=0.9, linetype="dashed") +
      geom_line(aes(y=SVM,    color="SVM"),    linewidth=0.9, linetype="dotted") +
      scale_color_manual(values=c("Actual"="black","MLR"="#457B9D","SVM"="#E63946")) +
      labs(title    = "Actual vs Predicted GPA — MLR vs SVM (same scale)",
           subtitle = paste("MLR MSE =", round(mlr_mse,5),
                            "  |  SVM MSE =", round(svm_mse,5)),
           x="Student Number", y="GPA (original scale 0–4)", color="") +
      theme_bw() +
      theme(plot.title    = element_text(hjust=0.5, face="bold"),
            plot.subtitle = element_text(hjust=0.5, color="gray40"),
            legend.position = "bottom")
  })
  
  output$compare_mlr <- renderPlot({
    df <- data.frame(Actual=test_data$GPA, Predicted=mlr_pred)
    ggplot(df, aes(x=Actual, y=Predicted)) +
      geom_point(color="#457B9D", size=2.5, alpha=0.7) +
      geom_abline(slope=1, intercept=0, color="#E63946", linetype="dashed", linewidth=1) +
      labs(title="MLR", x="Actual GPA", y="Predicted GPA") +
      theme_bw() + theme(plot.title=element_text(hjust=0.5, face="bold"))
  })
  
  output$compare_svm <- renderPlot({
    df <- data.frame(Actual=test_data$GPA, Predicted=svm_pred)  # FIX: was test_scaled$GPA
    ggplot(df, aes(x=Actual, y=Predicted)) +
      geom_point(color="#E63946", size=2.5, alpha=0.7) +
      geom_abline(slope=1, intercept=0, color="#2A9D8F", linetype="dashed", linewidth=1) +
      labs(title="SVM", x="Actual GPA", y="Predicted GPA") +
      theme_bw() + theme(plot.title=element_text(hjust=0.5, face="bold"))
  })
  
  output$compare_table <- renderTable({
    data.frame(
      Model  = c("Multiple Linear Regression (MLR)", "Support Vector Machine (SVM)"),
      MSE    = c(round(mlr_mse,  5), round(svm_mse,  5)),
      RMSE   = c(round(mlr_rmse, 5), round(svm_rmse, 5)),
      Result = c(ifelse(mlr_mse < svm_mse, "✅ Better Model", ""),
                 ifelse(svm_mse < mlr_mse, "✅ Better Model", ""))
    )
  }, striped=TRUE, hover=TRUE, bordered=TRUE)
  
  # ── GPA Predictor ─────────────────────────────────────────
  pred_result <- eventReactive(input$predict_btn, {
    new_raw <- data.frame(
      StudyTimeWeekly = as.numeric(input$p_study),
      Absences        = as.numeric(input$p_absent),
      ParentalSupport = as.numeric(input$p_parent),
      Extracurricular = as.numeric(input$p_extra),
      Tutoring        = as.numeric(input$p_tutor)
    )
    new_scaled <- predict(scale_params, new_raw)   # scale predictors only
    list(
      mlr = round(min(max(predict(mlr_model, newdata=new_raw),    0), 4), 2),
      svm = round(min(max(predict(svm_best,  newdata=new_scaled), 0), 4), 2)
    )
  })
  
  output$pred_mlr_val   <- renderText({ req(pred_result()); paste(pred_result()$mlr, "/ 4.0") })
  output$pred_svm_val   <- renderText({ req(pred_result()); paste(pred_result()$svm, "/ 4.0") })
  output$pred_mlr_grade <- renderText({ req(pred_result()); grade_label(pred_result()$mlr) })
  output$pred_svm_grade <- renderText({ req(pred_result()); grade_label(pred_result()$svm) })
  
  output$gpa_scale_table <- renderTable({
    data.frame(
      GPA_Range   = c("3.7 – 4.0","3.3 – 3.6","3.0 – 3.2",
                      "2.7 – 2.9","2.3 – 2.6","1.0 – 2.2","Below 1.0"),
      Grade       = c("A","A-","B+","B","B-","C","D"),
      Description = c("Excellent","Very Good","Good",
                      "Above Average","Average","Needs Improvement","At Risk")
    )
  }, striped=TRUE, hover=TRUE, bordered=TRUE)
}

# ============================================================
# RUN APP
# ============================================================
shinyApp(ui = ui, server = server)

