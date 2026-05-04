# ==========================================
# RECOMMENDATION SYSTEM (SVD - SHORT VERSION)
# ==========================================

# Install once if needed:
# pip install scikit-surprise

from surprise import Dataset, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

# 1. LOAD DATASET
# MovieLens dataset with user-item ratings
data = Dataset.load_builtin('ml-100k')

# Split into training and testing sets
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)


# 2. BUILD MODEL (Matrix Factorization using SVD)
model = SVD()  # Default parameters work as baseline

# Train the model
model.fit(trainset)


# 3. MAKE PREDICTIONS
predictions = model.test(testset)


# 4. EVALUATE MODEL
# RMSE → measures prediction error
print("RMSE:", accuracy.rmse(predictions))

# MAE → average absolute error
print("MAE:", accuracy.mae(predictions))


# 5. GENERATE SAMPLE RECOMMENDATION
# Predict rating for a given user-item pair
user_id = 1
item_id = 50

pred = model.predict(uid=user_id, iid=item_id)

print("\nSample Recommendation:")
print(f"User {user_id} → Item {item_id} predicted rating: {pred.est:.2f}")
