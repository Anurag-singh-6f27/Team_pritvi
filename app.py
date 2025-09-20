# import pandas as pd
# import numpy as np
# from flask import Flask, url_for, request, render_template
# from markupsafe import Markup
# from sklearn.preprocessing import LabelEncoder
# from sklearn.ensemble import RandomForestClassifier
# import pickle, json
# import warnings
# import requests


# app = Flask(__name__, static_url_path='/static')


# # ---------------- Home Routes ---------------- #
# @app.route('/')
# def home():
#     return render_template('homepage.html')


# @app.route('/details')
# def details():
#     return render_template('Details.html')

# @app.route("/predict", methods=["POST"])
# def predict():
#     try:
#         # Collect inputs from the form
#         input_data = {
#             # "past_crops_last3": request.form["past_crops_last3"],
#             # "irrigation_type": request.form["irrigation_type"],
#             # "soil_texture": request.form["soil_texture"],
#             "soil_ph": float(request.form["soil_ph"]),
#             "soil_N": float(request.form["soil_N"]),
#             "soil_P": float(request.form["soil_P"]),
#             "soil_K": float(request.form["soil_K"]),
#             "temp_7d_avg_C": float(request.form["temp_7d_avg_C"]),
#             "humidity_7d_avg_pct": float(request.form["humidity_7d_avg_pct"]),
#             "rainfall_7d_mm": float(request.form["rainfall_7d_mm"])
#             # "market_price_per_qtl": float(request.form["market_price_per_qtl"]),
#             # "sustainability_score": float(request.form["sustainability_score"])
#         }

#         # Call recommendation function
#         recommendations = recommend_crops(input_data, top_n=3, use_nn=False)

#         # Render results page
#         return render_template("crop_data.html", recommendations=recommendations)

#     except Exception as e:
#         return f"⚠️ Error during prediction: {str(e)}"
    


# @app.route('/government')
# def government():
#     return render_template('gov.html')

# @app.route('/crop_result')
# def crop_details():
#     return render_template('Crop_data.html')


# # ---------------- Chatbot Route ---------------- #
# # @app.route('/chatbot', methods=['POST'])
# # def chatbot():
# #     user_message = request.json.get("message", "")

# #     if not user_message:
# #         return jsonify({"response": "⚠️ Please type a message."}), 400

# #     try:
# #         loop = asyncio.new_event_loop()
# #         asyncio.set_event_loop(loop)
# #         result = loop.run_until_complete(agent.run(task=user_message))

# #         last_message = result.messages[-1].content.strip()
# #         return jsonify({"response": last_message})

# #     except Exception as e:
# #         return jsonify({"response": f"⚠️ Error: {str(e)}"}), 500



# # ---------------- Main ---------------- #
# if __name__ == '__main__':
#     app.run(debug=True)

# import pandas as pd
# import numpy as np
from flask import Flask, url_for, request, render_template
from markupsafe import Markup
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle, json
import warnings
import requests
import pandas as pd
import numpy as np
from flask import Flask, request, render_template
from flask import Flask, url_for, request, render_template, jsonify
import joblib
import os
from groq import Groq
from dotenv import load_dotenv


# --- LangChain / OpenAI for chatbot ---
# from langchain_openai import ChatOpenAI
# from langchain_core.messages import HumanMessage
# from langgraph.graph import StateGraph, END
load_dotenv("sb.env")  # loads .env file
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

app = Flask(__name__, static_url_path='/static')

# ---------------- Load Models ---------------- #
MODEL_DIR = "models"

rf_model_path = os.path.join(MODEL_DIR,"rf_model.pkl")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
le_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
X_path = os.path.join(MODEL_DIR, "X_columns.pkl")

rf_model = joblib.load(rf_model_path)
scaler = joblib.load(scaler_path)
le = joblib.load(le_path)
X = joblib.load(X_path)

# Load dataset for avg price/yield
df = pd.read_csv("dataset/bhuvan22.csv")

# Categorical columns used in training
cat_cols = ["past_crops_last3", "irrigation_type", "soil_texture"]

# ---------------- Recommendation Function ---------------- #
def recommend_crops(input_data: dict, top_n=3, use_nn=False):
    df_input = pd.DataFrame([input_data])
    df_input = pd.get_dummies(df_input, columns=cat_cols, drop_first=True, dtype=int)
    df_input = df_input.reindex(columns=X, fill_value=0)
    scaled_input = scaler.transform(df_input)

    probs = rf_model.predict_proba(scaled_input)[0]
    top_indices = np.argsort(probs)[::-1][:top_n]
    results = []

    for idx in top_indices:
        crop = le.inverse_transform([idx])[0]
        match_score = round(probs[idx] * 100, 2)

        avg_price = int(df[df["current_crop_label"] == crop]["market_price_per_qtl"].mean())
        avg_yield = round(df[df["current_crop_label"] == crop]["sustainability_score"].mean() / 2, 2)

        if avg_price * avg_yield > 200000:
            profit = "High"
        elif avg_price * avg_yield > 100000:
            profit = "Medium"
        else:
            profit = "Low"

        results.append({
            "crop": crop,
            "match_score": f"{match_score}%",
            "market_price": f"₹{avg_price}/quintal",
            "expected_yield": f"{avg_yield} quintals/hectare",
            "profitability": profit
        })

    return results

# ---------------- Groq Client ---------------- #
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ---------------- Routes ---------------- #
@app.route('/')
def home():
    return render_template('homepage.html')

@app.route('/details')
def details():
    return render_template('Details.html')

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = {
            "past_crops_last3": request.form["past_crops_last3"],
            "irrigation_type": request.form["irrigation_type"],
            "soil_texture": request.form["soil_texture"],
            "soil_ph": float(request.form["soil_ph"]),
            "soil_N": float(request.form["soil_N"]),
            "soil_P": float(request.form["soil_P"]),
            "soil_K": float(request.form["soil_K"]),
            "temp_7d_avg_C": float(request.form["temp_7d_avg_C"]),
            "humidity_7d_avg_pct": float(request.form["humidity_7d_avg_pct"]),
            "rainfall_7d_mm": float(request.form["rainfall_7d_mm"])
        }

        recommendations = recommend_crops(input_data, top_n=3, use_nn=False)
        return render_template("crop_data.html", recommendations=recommendations)

    except Exception as e:
        return f"⚠️ Error during prediction: {str(e)}"

# @app.route('/government')
# def government():
#     return render_template('gov.html')

@app.route('/crop_result')
def crop_details():
    return render_template('Crop_data.html')

# --- Chatbot UI --- #
@app.route('/chat')
def chat():
    return render_template('chatbot.html')

# --- Chatbot API --- #
@app.route('/chatbot', methods=["POST"])
def chatbot():
    user_message = request.json.get("message", "")
    if not user_message:
        return jsonify({"response": "⚠️ Please type a message."}), 400
    
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",   # ✅ Updated model
            messages=[{"role": "user", "content": user_message}]
        )
        reply = response.choices[0].message.content
        return jsonify({"response": reply})
    except Exception as e:
        return jsonify({"response": f"⚠️ Error: {str(e)}"}), 500

# ---------------- Run ---------------- #
if __name__ == '__main__':
    app.run(debug=True)
