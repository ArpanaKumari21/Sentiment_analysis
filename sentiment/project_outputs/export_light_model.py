# Paste as a NEW CELL at the end of the notebook (after section 11, "Model interpretation") and run it.
# It saves the CountVectorizer + IDF + Logistic Regression model as a small JSON file (a few MB)
# that the Streamlit app can use WITHOUT Spark, Java or Hadoop.
import json

assert IS_BINARY, "The lightweight predictor supports binary sentiment only."
cv_stage, idf_stage, lr_final = interp_model.stages[2], interp_model.stages[3], interp_model.stages[4]

light = {
    "vocab": cv_stage.vocabulary,
    "idf": [round(float(x), 5) for x in idf_stage.idf.toArray()],
    "coef": [round(float(x), 5) for x in lr_final.coefficients.toArray()],
    "intercept": float(lr_final.intercept),
    "stop_words": list(STOP_WORDS),
    "classes": LABEL_NAMES,
}
OUT = ("/kaggle/working" if os.path.isdir("/kaggle/working") else ".") + "/light_model.json"
with open(OUT, "w") as fh:
    json.dump(light, fh)
print("Saved", OUT, "-", round(os.path.getsize(OUT) / 1e6, 1), "MB")
