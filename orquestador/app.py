from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# 📂 Cargar modelos desde las carpetas
base_path = os.path.dirname(__file__)
modelo_recomendador = joblib.load(os.path.join(base_path, "../recomendador_cursos/modelo_recomendador_knn.pkl"))
modelo_progreso = joblib.load(os.path.join(base_path, "../evaluador_progreso/modelo_evaluador_progreso.pkl"))
modelo_exito = joblib.load(os.path.join(base_path, "../prediccion_exito/modelo_prediccion_exito.pkl"))

# 📘 Cursos usados por el recomendador
cursos = [
    "Tecnología", "IA con Python", "Robótica", "Ingeniería",
    "Diseño de Apps", "Artes", "Música digital", "Pintura",
    "Matemáticas", "Ciencias"
]

# 👤 Datos simulados (puedes conectar con tu base luego)
usuarios = {
    "Ines":    [1, 1, 1, 0, 0, 0, 0, 0, 1, 1],
    "Eva":     [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
    "Maria":   [0, 0, 0, 0, 0, 1, 1, 1, 0, 0],
    "Leonila": [0, 1, 1, 1, 0, 0, 0, 0, 0, 1],
    "Janis":   [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    "Raquel":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "Adriana": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
}

# 📢 Mensajes por progreso
mensajes_progreso = {
    "Bajo": "Estás comenzando un gran camino. Sigue adelante, cada paso cuenta y tu esfuerzo dará frutos.",
    "Medio": "¡Vas por buen camino! Refuerza tus conocimientos y alcanza tu máximo potencial.",
    "Mixto": "Tienes áreas fuertes y otras por reforzar. Explora estas áreas para balancear tus conocimientos.",
    "Nuevo": "¡Bienvenida! Estamos listas para acompañarte en tu primer paso hacia el mundo STEAM."
}

# 📢 Mensajes por éxito
mensajes_exito = {
    "Baja": "Aún tienes retos importantes por delante, pero con apoyo y dedicación puedes lograrlo.",
    "Media": "Vas bien, sigue consolidando tus habilidades para asegurar tu éxito.",
    "Alta": "¡Felicidades! Tienes un gran potencial para triunfar en tus cursos y proyectos.",
    "Nuevo": "Aún no podemos evaluar tu éxito, pero conforme avances podremos predecir mejor tu desempeño."
}

# 📢 Mensaje recomendación sin vecinos
mensaje_populares = "Estos son los cursos más populares entre la comunidad para que puedas iniciar tu viaje."
mensaje_similares = "Estas recomendaciones se basan en personas con intereses similares al tuyo."
mensaje_sin_recomendaciones = (
    "¡Felicidades! Has terminado todos los cursos disponibles. "
    "Estamos preparando nuevos contenidos para ti o podrías considerar ser mentora en la plataforma."
)

@app.route("/orquestador", methods=["POST"])
def orquestador():
    try:
        data = request.get_json()

        # ✅ Validar usuario
        nombre = data.get("nombre")
        if not nombre or nombre not in usuarios:
            return jsonify({"error": "Usuario no encontrado"}), 400

        perfil_usuario = np.array([usuarios[nombre]])

        # 🔥 Modelo 1: Recomendador
        distancias, indices = modelo_recomendador.kneighbors(perfil_usuario)
        cursos_usuario = perfil_usuario[0]
        recomendaciones = []

        for idx in indices[0][1:]:  # Omitir el mismo usuario
            vecino = list(usuarios.values())[idx]
            for i, (tomo, vecino_tomo) in enumerate(zip(cursos_usuario, vecino)):
                if tomo == 0 and vecino_tomo == 1 and cursos[i] not in recomendaciones:
                    recomendaciones.append(cursos[i])

        # 🔥 Modelo 2: Evaluador de progreso
        progreso = modelo_progreso.predict(perfil_usuario)[0]

        # 📝 Mensaje especial para progreso ALTO con todos los cursos completos
        if progreso == "Alto" and all(val == 1 for val in cursos_usuario):
            mensaje_progreso = (
                "¡Has terminado todos los cursos disponibles! 👩‍🏫 "
                "¿No has pensado en ser mentora para ayudar a otras chicas a iniciar su camino STEAM?"
            )
            recomendaciones = []  # ✅ No hay cursos que recomendar
            mensaje_recomendacion = mensaje_sin_recomendaciones
        else:
            mensaje_progreso = mensajes_progreso.get(progreso, "Progreso desconocido.")
            # 🔥 Determinar mensaje de recomendación
            if not recomendaciones or all(val == 0 for val in cursos_usuario):
                recomendaciones = cursos  # Nueva usuaria o sin vecinos
                mensaje_recomendacion = mensaje_populares
            else:
                mensaje_recomendacion = mensaje_similares

        # 🔥 Modelo 3: Predicción de éxito
        if all(val == 0 for val in cursos_usuario):
            exito = "Nuevo"
            confianza_exito = None
        else:
            columnas_exito = list(modelo_exito.feature_names_in_)
            entrada_exito = [float(data.get(col, 0)) for col in columnas_exito]
            entrada_exito = np.array([entrada_exito])
            exito = modelo_exito.predict(entrada_exito)[0]
            confianza_exito = max(modelo_exito.predict_proba(entrada_exito)[0])

        mensaje_exito = mensajes_exito.get(exito, "Categoría desconocida.")

        # 📄 Resultado final
        resultado = {
            "usuario": nombre,
            "progreso": {
                "nivel": progreso,
                "mensaje": mensaje_progreso
            },
            "prediccion_exito": {
                "categoria": exito,
                "confianza": round(confianza_exito, 2) if confianza_exito is not None else None,
                "mensaje": mensaje_exito
            },
            "recomendaciones": {
                "lista": recomendaciones,
                "mensaje": mensaje_recomendacion
            }
        }

        return jsonify(resultado)

    except Exception as e:
        print(f"🔥 Error interno: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
