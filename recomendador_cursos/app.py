from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Cargar el modelo entrenado
modelo = joblib.load("modelo_recomendador_knn.pkl")

# Cursos usados en el entrenamiento
cursos = [
    "Tecnología", "IA con Python", "Robótica", "Ingeniería",
    "Diseño de Apps", "Artes", "Música digital", "Pintura",
    "Matemáticas", "Ciencias"
]

# Simulación de base de datos (puedes conectar a una real más adelante)
datos_simulados = {
    "Ines":      [1, 1, 1, 0, 0, 0, 0, 0, 1, 1],
    "Eva":       [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
    "Maria":     [0, 0, 0, 0, 0, 1, 1, 1, 0, 0],
    "Leonila":   [0, 1, 1, 1, 0, 0, 0, 0, 0, 1],
    "Janis":     [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    "Raquel":    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "Adriana":   [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
}

@app.route("/recomendar", methods=["POST"])
def recomendar():
    data = request.get_json()
    nombre = data.get("nombre")

    if not nombre or nombre not in datos_simulados:
        return jsonify({"mensaje": "Nombre no encontrado en la base de datos", "recomendaciones": []})

    perfil = np.array([datos_simulados[nombre]])
    cursos_usuario = np.array(perfil[0])

    # Caso: Nueva usuaria (todos ceros)
    if np.sum(cursos_usuario) == 0:
        mensaje = "¡Bienvenida! Estos cursos son ideales para iniciar tu camino STEAM."
        recomendaciones = cursos
        return jsonify({"nombre": nombre, "mensaje": mensaje, "recomendaciones": recomendaciones})

    # Caso: Avanzada (todos unos)
    if np.sum(cursos_usuario) == len(cursos):
        mensaje = "¡Felicidades! Has completado todos los cursos disponibles. Pronto vendrán más."
        recomendaciones = []
        return jsonify({"nombre": nombre, "mensaje": mensaje, "recomendaciones": recomendaciones})

    # Caso: Recomendación personalizada con KNN
    distancias, indices = modelo.kneighbors(perfil)
    recomendaciones = []

    for idx in indices[0][1:]:  # Saltar el mismo perfil
        vecino = list(datos_simulados.values())[idx]
        for i, (tomo, vecino_tomo) in enumerate(zip(cursos_usuario, vecino)):
            if tomo == 0 and vecino_tomo == 1 and cursos[i] not in recomendaciones:
                recomendaciones.append(cursos[i])

    # Si no hubo recomendaciones personalizadas, dar cursos que no ha tomado
    if not recomendaciones:
        mensaje = "Aquí tienes algunos cursos que aún no has tomado. ¡Anímate a explorar más!"
        recomendaciones = [c for i, c in enumerate(cursos) if cursos_usuario[i] == 0]
    else:
        mensaje = "Estos cursos podrían interesarte basados en personas con gustos similares."

    return jsonify({
        "nombre": nombre,
        "mensaje": mensaje,
        "recomendaciones": recomendaciones
    })

if __name__ == "__main__":
    app.run(debug=True)
