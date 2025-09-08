from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn
import nest_asyncio

decision_model = joblib.load('decision_tree_regressor_model.pkl')
preprocessor = joblib.load('column_transformer_preprocessor.pkl')

class CarFeatures(BaseModel):
	Manufacturer: str
	Model: str
	Engine_size: float = None
	Fuel_type: str = None
	Year_of_manufacture: int = None
	Mileage: int

app = FastAPI()

@app.post("/predict")
def predict_price(car_features: CarFeatures):
	data = car_features.model_dump()
	mapped_data = {
		"Manufacturer": data["Manufacturer"],
		"Model": data["Model"],
		"Engine size": data["Engine_size"],
		"Fuel type": data["Fuel_type"],
		"Year of manufacture": data["Year_of_manufacture"],
		"Mileage": data["Mileage"]
	}
	df = pd.DataFrame([mapped_data])
	preprocessed_data = preprocessor.transform(df)
	prediction = decision_model.predict(preprocessed_data)
	return {"predicted_price": prediction[0]}

nest_asyncio.apply()

if __name__ == "__main__":
	uvicorn.run(app, host="0.0.0.0", port=8000)
