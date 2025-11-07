import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib


df = pd.read_excel(r"dataset.xlsx")

df = df[
    [
        "danceability",
        "energy",
        "Artist.gender",
        "Group.Solo",
        "Song.In.English",
        "Points",
    ]
]

df["danceability"] = df["danceability"].fillna(df["danceability"].mean())
df["energy"] = df["energy"].fillna(df["energy"].mean())
df["Points"] = df["Points"].fillna(df["Points"].mean())


df["Artist.gender"] = df["Artist.gender"].fillna(df["Artist.gender"].mode()[0])
df["Group.Solo"] = df["Group.Solo"].fillna(df["Group.Solo"].mode()[0])

valid_gender = ["Male", "Female", "Both"]
valid_group = ["Group", "Solo"]
df = df[df["Artist.gender"].isin(valid_gender)]
df = df[df["Group.Solo"].isin(valid_group)]


df["Artist.gender"] = df["Artist.gender"].map({"Male": 0, "Female": 1, "Both": 2})
df["Group.Solo"] = df["Group.Solo"].map({"Group": 0, "Solo": 1})


df.dropna(inplace=True)


print(f"🧪 Rows after cleaning: {len(df)}")

if len(df) == 0:
    print("❌ No data available after cleaning. Please check your dataset.")
else:
    X = df[["danceability", "energy", "Artist.gender", "Group.Solo", "Song.In.English"]]
    y = df["Points"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GradientBoostingRegressor()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"✅ Model trained. MAE: {mae:.2f}")

    joblib.dump(model, "model.pkl")
    print("📦 Model saved as model.pkl")
