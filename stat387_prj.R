rm(list = ls())

library(ggplot2)
library(gridExtra)
library(scales)
library(e1071)
library(class)
library(caret)

data <- read.csv("admission.csv")
data$De <- NULL

data$Group <- as.factor(data$Group)

# -------------------------------------------------------------------------
#test and train

group1 <- data[data$Group == 1, ]
group2 <- data[data$Group == 2, ]
group3 <- data[data$Group == 3, ]

test <- rbind(
  tail(group1, 5),
  tail(group2, 5),
  tail(group3, 5)
)

train <- rbind(
  head(group1, -5),
  head(group2, -5),
  head(group3, -5)
)

train$Group <- as.factor(train$Group)
test$Group  <- as.factor(test$Group)

# -------------------------------------------------------------------------
# a 

#Scatterplot Matrix Showing Pairwise Relationships Among GPA, GMAT and Admission Groups.
plot(data)

#Summary Statistics of Quantitative Predictors (GPA and GMAT) 
summary(data$GPA)
summary(data$GMAT)

# Numerics
str(train)
head(train)
tail(train)

summary(train)
sd(train$GPA)
sd(train$GMAT)

# Pairs
pairs(train)

# Scatterplot
ggplot(train, aes(x = GMAT, y = GPA, color = Group)) +
  geom_point(size = 2) +
  scale_color_manual(
    name = "Admission Status",
    values = c("1" = "darkgreen",
               "2" = "red",
               "3" = "purple"),
    labels = c("Admitted",
               "Do Not Admit",
               "Borderline")
  ) +
  geom_smooth(method = "lm") + 
  labs(title = "GPA vs GMAT (Training Data)") +
  theme_minimal()

#Box and whisker
p1<-ggplot(train, 
           aes(x = factor(Group,
                          labels = c("admit",
                                     "do not admit",
                                     "borderline")),
               y = GPA, color =factor(Group))) + 
  geom_boxplot(size = 1, 
               outlier.shape = 1,
               outlier.color = "black",
               outlier.size = 3) + 
  geom_jitter(alpha = 0.5,
              width = .2) +
  scale_y_continuous(
    limits = c(2, 4.2),
    breaks = seq(2, 4.2, 0.2)) +
  scale_color_manual(values = c("darkgreen", "red", "purple")) +
  
  labs(
    title = "GPA Distribution by Admission Group",
    x = "Admission Decision",
    y = "GPA") +
  theme_minimal() +
  theme(legend.position = "none")

p2<-ggplot(train, 
           aes(x = factor(Group,
                          labels = c("admit", 
                                     "do not admit",
                                     "borderline")),
               y = GMAT, color = factor(Group))) + 
  geom_boxplot(size = 1, 
               outlier.shape = 1,
               outlier.color = "black",
               outlier.size = 3) + 
  geom_jitter(alpha = 0.5,
              width = .2) +
  scale_y_continuous(
    limits = c(300, 700),
    breaks = seq(300, 700, 50)) +
  scale_color_manual(values = c("darkgreen", "red", "purple")) +
  labs(
    title = "GMAT Distribution by Group",
    x = "Group",
    y = "GMAT") +
  theme_minimal() +
  theme(legend.position = "none")

grid.arrange(p1, p2)

#Frequency of Admission Decision Group(Admit, Do Not Admit, Borderline)
freq_table<-table(data$Group)
costume_col <- c("darkgreen", "red", "purple")
barplot(freq_table, main = "Group Class Frequencies", xlab = "Groups", col = costume_col, width = .75, space = .3)

cor(train$GPA, train$GMAT)

# scale after EDA
scaled <- data
numeric_cols <- sapply(data, is.numeric)
scaled[numeric_cols] <- scale(data[numeric_cols])

group1 <- scaled[scaled$Group == 1, ]
group2 <- scaled[scaled$Group == 2, ]
group3 <- scaled[scaled$Group == 3, ]

test <- rbind(
  tail(group1, 5),
  tail(group2, 5),
  tail(group3, 5)
)

train <- rbind(
  head(group1, -5),
  head(group2, -5),
  head(group3, -5)
)

train$Group <- as.factor(train$Group)
test$Group  <- as.factor(test$Group)
# -------------------------------------------------------------------------
#b
set.seed(25)

tune.linear <- tune(
  svm,
  Group ~ GPA + GMAT,
  data = train,
  kernel = "linear",
  ranges = list(cost = c(0.01, 0.1, 1, 10, 100)),
  tunecontrol = tune.control(cross = 10)
)

best.linear <- tune.linear$best.model

summary(best.linear)
tune.linear$best.parameters
tune.linear$best.performance

pred.linear <- predict(best.linear, newdata = test)

table(Predicted = pred.linear, Actual = test$Group)
mean(pred.linear != test$Group)


plot(best.linear, train)
# -------------------------------------------------------------------------
#c
set.seed(25)

tune.poly <- tune(
  svm,
  Group ~ GPA + GMAT,
  data = train,
  kernel = "polynomial",
  degree = 2,
  ranges = list(cost = c(0.01, 0.1, 1, 10, 100)),
  tunecontrol = tune.control(cross = 10)
)

best.poly <- tune.poly$best.model

summary(best.poly)
tune.poly$best.parameters
tune.poly$best.performance

pred.poly <- predict(best.poly, newdata = test)

table(Predicted = pred.poly, Actual = test$Group)
mean(pred.poly != test$Group)

plot(best.poly, train)
# -------------------------------------------------------------------------
#d
set.seed(25)

tune.radial <- tune(
  svm,
  Group ~ GPA + GMAT,
  data = train,
  kernel = "radial",
  ranges = list(
    cost = c(0.01, 0.1, 1, 10, 100),
    gamma = c(0.01, 0.1, 1, 2)
  ),
  tunecontrol = tune.control(cross = 10)
)

best.radial <- tune.radial$best.model

summary(best.radial)
tune.radial$best.parameters
tune.radial$best.performance

pred.radial <- predict(best.radial, newdata = test)

table(Predicted = pred.radial, Actual = test$Group)
mean(pred.radial != test$Group)

plot(best.radial, train)
# -------------------------------------------------------------------------
#KNN

set.seed(25)

train_x <- as.matrix(train[, c("GPA", "GMAT")])
test_x  <- as.matrix(test[, c("GPA", "GMAT")])

k.values <- 1:15
cv.errors <- numeric(length(k.values))

for (i in seq_along(k.values)) {
  pred <- knn.cv(train_x, train$Group, k = k.values[i])
  cv.errors[i] <- mean(pred != train$Group)
}

plot(k.values, cv.errors, type="b", main = 'KNN Elbow Plot')

pred.knn <- knn(train_x, test_x, train$Group, k = 11)
mean(pred.knn != test$Group)

table(Predicted = pred.knn, Actual = test$Group)

# KNN Decision Boundary Plot

x_min <- min(train$GPA) - 0.5
x_max <- max(train$GPA) + 0.5
y_min <- min(train$GMAT) - 0.5
y_max <- max(train$GMAT) + 0.5

decision_grid <- expand.grid(
  GPA = seq(x_min, x_max, length.out = 200),
  GMAT = seq(y_min, y_max, length.out = 200)
)

grid_pred <- knn(
  train_x,
  as.matrix(decision_grid),
  train$Group,
  k = 11
)

decision_grid$Group <- grid_pred

ggplot() +
  geom_tile(data = decision_grid, aes(x = GPA, y = GMAT, fill = Group), alpha = 0.3) +
  geom_point(data = train, aes(x = GPA, y = GMAT, color = Group), size = 2) +
  scale_color_manual(values = c("1"="darkgreen", "2"="red", "3"="purple")) +
  scale_fill_manual(values = c("1"="darkgreen", "2"="red", "3"="purple")) +
  labs(title = "KNN (K=11) Decision Boundary",
       x = "GPA",
       y = "GMAT") +
  theme_minimal()
# -------------------------------------------------------------------------
# sensitivity and specificity function

sens_spec <- function(pred, actual){
  cm <- confusionMatrix(data = as.factor(pred), reference = as.factor(actual))
  print(cm$table)
  print(cm$byClass[, c("Sensitivity", "Specificity")])
}

# -----------------------
#Linear SVC
sens_spec(pred.linear, test$Group)

#Polynomial SVM
sens_spec(pred.poly, test$Group)

#Radial SVM
sens_spec(pred.radial, test$Group)


#KNN
sens_spec(pred.knn, test$Group)

# -------------------------------------------------------------------------
# e  
results <- data.frame(
  Model = c("Linear SVM", "Polynomial SVM", "Radial SVM", "KNN"),
  Error_Rate = c(
    mean(pred.linear != test$Group),
    mean(pred.poly   != test$Group),
    mean(pred.radial != test$Group),
    mean(pred.knn    != test$Group)
  )
)

print(results)
