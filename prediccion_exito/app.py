from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Cargar modelo entrenado
modelo = joblib.load("modelo_prediccion_exito.pkl")

# Campos esperados
campos_esperados = [
    "gender_female", "gender_male",
    "parent_education_associate", "parent_education_bachelor",
    "parent_education_high school", "parent_education_some college",
    "test_prep_course_completed", "test_prep_course_none",
    "math_score", "reading_score", "writing_score"
]

@app.route("/evaluar_exito", methods=["POST"])
def evaluar_exito():
    try:
        data = request.get_json()

        # Validar campos
        for campo in campos_esperados:
            if campo not in data:
                return jsonify({"error": f"Falta el campo: {campo}"}), 400

        # Convertir datos a array
        entrada = np.array([[
            data["gender_female"],
            data["gender_male"],
            data["parent_education_associate"],
            data["parent_education_bachelor"],
            data["parent_education_high school"],
            data["parent_education_some college"],
            data["test_prep_course_completed"],
            data["test_prep_course_none"],
            data["math_score"],
            data["reading_score"],
            data["writing_score"]
        ]])

        # Predicción del modelo
        prediccion = modelo.predict(entrada)[0]
        probabilidad = max(modelo.predict_proba(entrada)[0])  # confianza

        # Lógica adicional para escenarios especiales
        math = data["math_score"]
        reading = data["reading_score"]
        writing = data["writing_score"]
        promedio = (math + reading + writing) / 3
        rango = max(math, reading, writing) - min(math, reading, writing)

        if math == 0 and reading == 0 and writing == 0:
            mensaje = "¡Bienvenida! Aún no tenemos tu avance, pero estás a punto de comenzar un camino increíble. Te recomendamos cursos introductorios para que empieces con confianza."
            categoria = "Nueva"
        elif rango >= 30:
            mensaje = "Tienes fortalezas en algunas áreas y otras que puedes reforzar. Aquí tienes cursos para equilibrar tus habilidades."
            categoria = "Mixta"
        else:
            if promedio < 60:
                categoria = "Baja"
                mensaje = "Necesitas un poco más de apoyo para lograr tus metas. Empieza con estos cursos básicos que te ayudarán a tomar confianza."
            elif 60 <= promedio < 80:
                categoria = "Media"
                mensaje = "Vas por buen camino. Con un poco más de práctica, podrás dominar los cursos. Aquí tienes algunos cursos para reforzar tus habilidades."
            else:
                categoria = "Alta"
                mensaje = "¡Felicidades! Tienes un gran potencial de éxito. Aquí tienes cursos avanzados que te ayudarán a convertirte en experta."

        return jsonify({
            "probabilidad_exito": prediccion,
            "categoria": categoria,
            "confianza": round(probabilidad, 2),
            "mensaje": mensaje
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)