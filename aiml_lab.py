EX 1
import heapq

graph = {
    'A': [('B',1), ('C',4)],
    'B': [('D',2), ('E',5)],
    'C': [('E',1)],
    'D': [('G',5)],
    'E': [('G',2)],
    'G': []
}

heuristic = {
    'A':5,
    'B':4,
    'C':2,
    'D':5,
    'E':1,
    'G':0
}

start = 'A'
goal = 'G'
pq = []

heapq.heappush(pq, (0,0,start))

visited = []
parent = {start: None}
g_cost = {start: 0}

while pq:
    f, g, node = heapq.heappop(pq)
    print("Visited :", node)

    if node == goal:
        print("\nGoal Reached!")
        path = []
        temp = node

        while temp is not None:
            path.append(temp)
            temp = parent[temp]

        path.reverse()
        print("Optimal Path :", " -> ".join(path))
        print("Total Cost :", g_cost[node])
        print("Parent Tracking Table:", parent)
        break

    if node not in visited:
        visited.append(node)

        for neighbour, weight in graph[node]:
            if neighbour not in visited:
                new_g = g + weight
                new_f = new_g + heuristic[neighbour]
                g_cost[neighbour] = new_g
                parent[neighbour] = node
                heapq.heappush(pq, (new_f, new_g, neighbour))
EX 2
board = [
    [' ', ' ', ' '],
    [' ', ' ', ' '],
    [' ', ' ', ' ']
]

AI = 'X'
HUMAN = 'O'

def print_board():
    for row in board:
        print("|".join(row))
        print("-" * 5)

def check_winner():
    for row in board:
        if row[0] == row[1] == row[2] != ' ':
            return row[0]

    for col in range(3):
        if board[0][col] == board[1][col] == board[2][col] != ' ':
            return board[0][col]

    if board[0][0] == board[1][1] == board[2][2] != ' ':
        return board[0][0]

    if board[0][2] == board[1][1] == board[2][0] != ' ':
        return board[0][2]

    return None

def is_full():
    for row in board:
        if ' ' in row:
            return False
    return True

def minimax(is_maximizing):
    winner = check_winner()

    if winner == AI:
        return 10
    if winner == HUMAN:
        return -10
    if is_full():
        return 0

    if is_maximizing:
        best_score = -1000

        for i in range(3):
            for j in range(3):
                if board[i][j] == ' ':
                    board[i][j] = AI
                    score = minimax(False)
                    board[i][j] = ' '
                    best_score = max(best_score, score)

        return best_score
    else:
        best_score = 1000

        for i in range(3):
            for j in range(3):
                if board[i][j] == ' ':
                    board[i][j] = HUMAN
                    score = minimax(True)
                    board[i][j] = ' '
                    best_score = min(best_score, score)

        return best_score

def best_move():
    best_score = -1000
    move = (-1, -1)

    for i in range(3):
        for j in range(3):
            if board[i][j] == ' ':
                board[i][j] = AI
                score = minimax(False)
                board[i][j] = ' '

                if score > best_score:
                    best_score = score
                    move = (i, j)

    return move

while True:
    print_board()
    r = int(input("Enter row (0-2): "))
    c = int(input("Enter column (0-2): "))

    if board[r][c] != ' ':
        print("Invalid Move")
        continue

    board[r][c] = HUMAN

    if check_winner() == HUMAN:
        print_board()
        print("Human Wins!")
        break

    if is_full():
        print_board()
        print("Draw!")
        break

    row, col = best_move()
    board[row][col] = AI
    print("\nAI Played:\n")

    if check_winner() == AI:
        print_board()
        print("AI Wins!")
        break

    if is_full():
        print_board()
        print("Draw!")
        break
EX 3
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("housing.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

df['total_bedrooms'] = df['total_bedrooms'].fillna(df['total_bedrooms'].median())

print("\nMissing values after handling:")
print(df.isnull().sum())

X_simple = df[['median_income']]
y = df['median_house_value']

X_train_simple, X_test_simple, y_train_simple, y_test_simple = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

print("Training samples:", len(X_train_simple))
print("Testing samples:", len(X_test_simple))

simple_model = LinearRegression()
simple_model.fit(X_train_simple, y_train_simple)

print("Simple Linear Regression model trained successfully!")

y_pred_simple = simple_model.predict(X_test_simple)

mse_simple = mean_squared_error(y_test_simple, y_pred_simple)
r2_simple = r2_score(y_test_simple, y_pred_simple)

print("Simple Linear Regression Results")
print("----------------------------------")
print("MSE:", mse_simple)
print("R² Score:", r2_simple)

plt.figure(figsize=(8, 6))
plt.scatter(y_test_simple, y_pred_simple, alpha=0.5)
plt.plot(
    [y_test_simple.min(), y_test_simple.max()],
    [y_test_simple.min(), y_test_simple.max()]
)
plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title("Simple Linear Regression: Actual vs Predicted")
plt.show()

X_multiple = df[['longitude', 'latitude', 'housing_median_age',
                 'total_rooms', 'total_bedrooms', 'population',
                 'households', 'median_income']]

y_multiple = df['median_house_value']

X_train_multiple, X_test_multiple, y_train_multiple, y_test_multiple = train_test_split(
    X_multiple, y_multiple, test_size=0.2, random_state=42
)

print("Training samples:", len(X_train_multiple))
print("Testing samples:", len(X_test_multiple))

multiple_model = LinearRegression()
multiple_model.fit(X_train_multiple, y_train_multiple)

print("Multiple Linear Regression model trained successfully!")

y_pred_multiple = multiple_model.predict(X_test_multiple)

mse_multiple = mean_squared_error(y_test_multiple, y_pred_multiple)
r2_multiple = r2_score(y_test_multiple, y_pred_multiple)

print("Multiple Linear Regression Results")
print("-----------------------------------")
print("MSE:", mse_multiple)
print("R² Score:", r2_multiple)

plt.figure(figsize=(8, 6))
plt.scatter(y_test_multiple, y_pred_multiple, alpha=0.5)
plt.plot(
    [y_test_multiple.min(), y_test_multiple.max()],
    [y_test_multiple.min(), y_test_multiple.max()]
)
plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title("Multiple Linear Regression: Actual vs Predicted")
plt.show()

results = pd.DataFrame({
    'Model': ['Simple Linear Regression', 'Multiple Linear Regression'],
    'MSE': [mse_simple, mse_multiple],
    'R² Score': [r2_simple, r2_multiple]
})

print(results)

print("\nMODEL COMPARISON")
print("\nSimple Linear Regression:")
print("MSE:", mse_simple)
print("R² Score:", r2_simple)

print("\nMultiple Linear Regression:")
print("MSE:", mse_multiple)
print("R² Score:", r2_multiple)

print("\nCOMPARISON RESULT")

if mse_simple < mse_multiple:
    print("Simple Linear Regression has lower MSE.")
else:
    print("Multiple Linear Regression has lower MSE.")

if r2_simple > r2_multiple:
    print("Simple Linear Regression has higher R².")
else:
    print("Multiple Linear Regression has higher R².")

EX 4
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score,classification_report
df=pd.read_csv("IRIS.csv")
x=df.drop('species',axis=1)
y=df['species']
print(df.isnull().sum())
print(df.duplicated().sum())
default=df.drop_duplicates()
print(df.duplicated().sum())

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
dt=DecisionTreeClassifier(random_state=42)
dt.fit(x_train,y_train)
yp=dt.predict(x_test)
print(confusion_matrix(y_test,yp))
print(accuracy_score(y_test,yp))
rf=RandomForestClassifier(n_estimators=100,random_state=42)
rf.fit(x_train,y_train)
yp1=rf.predict(x_test)
print(confusion_matrix(y_test,yp1))
print(accuracy_score(y_test,yp1))
plt.bar(['Decision tree','Random forest'], [accuracy_score(y_test,yp),accuracy_score(y_test,yp1)])
plt.ylabel("Accuracy")
plt.show()
print(classification_report(y_test,yp))
print(classification_report(y_test,yp1))

plt.figure(figsize=(12,6))
plot_tree(dt,feature_names=x.columns,class_names=dt.classes_,filled=True)
plt.show()

EX 5
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score,classification_report
from sklearn.preprocessing import StandardScaler
df=pd.read_csv("winequality-red.csv")
print(df.head())
print(df.isnull().sum())
print(df.duplicated().sum())
df=df.drop_duplicates()
print(df.duplicated().sum())
x= df[['alcohol', 'volatile acidity']]
y = (df['quality'] >= 6).astype(int)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)
model=SVC(kernel='linear')
model.fit(x_train,y_train)
yp=model.predict(x_test)
print(confusion_matrix(y_test,yp))
print(accuracy_score(y_test,yp))
plt.scatter(y_test,yp)
plt.xlabel("actual")
plt.ylabel("predicted")
plt.show()

plt.scatter(x.iloc[:,0],x.iloc[:,1],c=y)
plt.xlabel("alcohol")
plt.ylabel("alocohol volatile")
plt.title("graph")
plt.show()

plt.scatter(x_train[:,0],x_train[:,1],c=y_train)

w=model.coef_[0]
b=model.intercept_[0]
plt.plot(x_train[:,0],-(w[0]*x_train[:,0]+b)/w[1])
plt.xlabel("alcohol")
plt.ylabel("alocohol volatile")
plt.title("graph")
plt.show()

EX 6

# K-Means Clustering

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 2. Load dataset
df = pd.read_csv("Mall_Customers.csv")

# 3. Explore dataset
print(df.head())
print("Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())

# 4. Select input columns
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
X = X.dropna()


# Elbow Method
wcss = []

for i in range(1, 11):
    model = KMeans(n_clusters=i)
    model.fit(X)
    wcss.append(model.inertia_)

plt.plot(wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Apply K-Means
model = KMeans(n_clusters=5)
model.fit(X)
pred = model.predict(X)
df['Cluster'] = pred

# Display Results
print(df.head())

# Visualize Clusters
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=df['Cluster'])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.show()
EX 7

# Principal Component Analysis (PCA)

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 2. Load dataset
df = pd.read_csv("diabetes.csv")

# 3. Explore dataset
print(df.head())
print("Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())

# 4. Select input features
X = df.drop('Outcome', axis=1)

# 5. Scale the data
sc = StandardScaler()
X_scaled = sc.fit_transform(X)

# 6. Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 7. Display results
print("Original Shape:", X.shape)
print("Reduced Shape:", X_pca.shape)
print("Eigenvalues:", pca.explained_variance_)
print("Eigenvectors:\n", pca.components_)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)

# 8. Visualize PCA
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['Outcome'])
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization")
plt.show()

EX 8

# Artificial Neural Network

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# 2. Load dataset
df = pd.read_csv("diabetes.csv")

# 3. Explore dataset
print(df.head())
print("Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())

# 4. Select input and output
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Scale the data
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# 7. Build ANN model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(4, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# 8. Compile and train model
model.compile(optimizer='adam',loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(X_train, y_train, epochs=50, batch_size=32)

# 9. Predict and evaluate
pred = model.predict(X_test)
pred = (pred > 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

# 10. Plot accuracy
plt.plot(history.history['accuracy'])
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("ANN Training Accuracy")
plt.show()
