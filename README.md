#  Simple Model Pipeline

A FastAPI-powered machine learning pipeline for car price prediction.

---

## 📦 Project Structure

```
├── app.py                        # FastAPI app for serving predictions
├── car_sales_data.csv            # Training data
├── Car_Sales.ipynb               # Model training & analysis notebook
├── column_transformer_preprocessor.pkl  # Saved preprocessor
├── decision_tree_regressor_model.pkl    # Saved model
├── README.md                     # Project documentation
```

---

## 🚀 How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Start the API server:**
    ```bash
   python app.py
   ```

3. **Test with Postman:**
   - Endpoint: `POST http://localhost:8000/predict`
   - Body (JSON):
     ```json
     {
       "Manufacturer": "Toyota",
       "Model": "Corolla",
       "Engine_size": 1.8,
       "Fuel_type": "Petrol",
       "Year_of_manufacture": 2018,
       "Mileage": 35000
     }
     ```

---

## 📊 Monitoring Model Performance in Production

To ensure the deployed Decision Tree Regressor for car price prediction remains reliable over time, monitor performance using these strategies:

- **Prediction Logging & Accuracy Tracking:** Log inputs and predictions; when actual car prices are available, compute metrics (R², MSE) on recent batches to detect drops in accuracy.
- **Data Drift Detection:** Compare production input feature distributions against the training dataset (e.g., shifts in mileage or fuel type). Use tools like Evidently AI or Prometheus for automated drift alerts.
- **Concept Drift Monitoring:** Track whether the relationship between features and prices changes due to market trends, using both statistical metrics and business KPIs (e.g., revenue alignment).
- **Alerts & Retraining Policies:** Define error thresholds that trigger notifications; retrain the model with recent data if performance degrades beyond acceptable limits.
- **Versioning & Rollbacks:** Keep versioned model artifacts to quickly revert to a stable model if a new deployment underperforms.

---

## 🛠️ Technologies Used
- FastAPI
- scikit-learn
- pandas
- joblib
- uvicorn
- nest_asyncio

---

## ✨ Author
**Kwabena Adipah Osei**

---

## 📄 License
This project is licensed under the MIT License.
