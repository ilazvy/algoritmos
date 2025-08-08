from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Cargar el modelo entrenado
modelo = joblib.load("modelo_evaluador_progreso.pkl")

# Campos esperados por el modelo
campos_esperados = [
    "gender_female", "gender_male",
    "parent_education_associate", "parent_education_bachelor", 
    "parent_education_high school", "parent_education_some college",
    "test_prep_course_completed", "test_prep_course_none",
    "math_score", "reading_score", "writing_score"
]

@app.route("/evaluar", methods=["POST"])
def evaluar():
    try:
        data = request.get_json()

        # Validar campos faltantes
        for campo in campos_esperados:
            if campo not in data:
                return jsonify({"error": f"Falta el campo: {campo}"}), 400

        # Convertir datos a array de numpy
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

        #  Hacer predicción con el modelo actualizado
        progreso = modelo.predict(entrada)[0]

        #  Validaciones adicionales para escenarios especiales
        math = data["math_score"]
        reading = data["reading_score"]
        writing = data["writing_score"]
        promedio = (math + reading + writing) / 3
        rango_puntajes = max(math, reading, writing) - min(math, reading, writing)

        es_nueva = False
        if math == 0 and reading == 0 and writing == 0:
            mensaje = " ¡Bienvenida! Aún no tenemos tu avance, pero estás a punto de comenzar un camino increíble."
            progreso = "Bajo"  # Por si acaso
            es_nueva = True
        elif rango_puntajes >= 30:
            mensaje = " Tienes fortalezas en algunas áreas y otras que puedes reforzar. Aquí tienes cursos para equilibrar tus habilidades."
        elif promedio >= 60 and promedio < 80 and progreso == "Bajo":
            progreso = "Medio"  #  Parche lógico para corregir
            mensaje = " Vas por muy buen camino. Con un poco más de práctica, alcanzarás un gran nivel."
        elif promedio >= 80 and progreso != "Alto":
            progreso = "Alto"  #  Parche lógico para asegurar “Alto”
            mensaje = " ¡Felicidades! Tu progreso es sobresaliente. Sigue así para convertirte en una experta en STEAM."
        elif progreso == "Bajo":
            mensaje = " Estás comenzando, sigue practicando y pronto avanzarás mucho más."
        elif progreso == "Medio":
            mensaje = " Vas por muy buen camino. Con un poco más de práctica, alcanzarás un gran nivel."
        elif progreso == "Alto":
            mensaje = " ¡Felicidades! Tu progreso es sobresaliente. Sigue así para convertirte en una experta en STEAM."
        else:
            mensaje = " Continúa avanzando, tu esfuerzo está marcando la diferencia."

        return jsonify({
            "progreso": progreso,
            "es_nueva": es_nueva,
            "mensaje": mensaje
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
