# Detección Temprana de Asteroides Peligrosos (PHA)

Sistema de aprendizaje automático y visualización orbital 3D para la clasificación temprana de asteroides potencialmente peligrosos (*Potentially Hazardous Asteroids*, PHA). Combina preprocesamiento orbital, entrenamiento de modelos con **TensorFlow/Keras** y **Random Forest** (evaluando estrategias de balanceo mediante pesos de clase y SMOTE), y una interfaz web interactiva en HTML (`asteroides.html`).

## Características principales

- **Pipeline completo de datos orbitales:** Conversión de parámetros keplerianos (`a`, `e`, `i`, `om`, `w`, `M`) a coordenadas cartesianas 3D (`orbital_to_cartesian`) en `preprocess.py`.
- **Modelado y manejo de desbalanceo:** Experimentación comparativa en notebooks con **pesos de clase** y **SMOTE**, evaluando el impacto con y sin variables críticas (`MOID`, `H`).
- **Entrenamiento híbrido:** Modelos de redes neuronales profundas (**TensorFlow/Keras** con `BatchNormalization`, `Dropout` y `EarlyStopping`) y **Random Forest** (`scikit-learn`).
- **Visualización interactiva:** Exportación de resultados a `asteroides_data.json` para su exploración en `asteroides.html`.

## Stack tecnológico

- **Lenguaje:** Python 3.9++
- **Deep Learning y ML:** TensorFlow / Keras, Scikit-learn, Imbalanced-learn (SMOTE)
- **Procesamiento de Datos:** Pandas, NumPy, Jupyter Notebooks
- **Visualización Web:** HTML5, CSS3, JavaScript (`asteroides.html`)

## Estructura del proyecto

```text
Deteccion-temprana-de-asteroides-/
├── Modelo_Pesos_Sin_Moid_H.ipynb         # Experimento con pesos de clase (sin MOID ni H)
├── Modelo_Pesos_Todas_Variables.ipynb    # Experimento con pesos de clase (todas las variables)
├── Modelo_SMOTE_Sin_MOID_H.ipynb         # Experimento con SMOTE (sin MOID ni H)
├── Modelo_SMOTE_Todas_Variables.ipynb    # Experimento con SMOTE (todas las variables)
├── preprocess.py                         # Pipeline CSV → Coordenadas 3D → ML → JSON
├── train_model.py                        # Script de entrenamiento del modelo
├── asteroids_data.csv                    # Dataset de parámetros orbitales
├── asteroides_data.json                  # Datos procesados para visualización
└── asteroides.html                       # Interfaz web de visualización 3D
```

## Capturas de pantalla

[Agregar captura aquí]

## Instalación y ejecución local

1. **Clonar el repositorio y acceder al directorio:**
```bash
git clone https://github.com/Ordones18/Deteccion-temprana-de-asteroides-.git
cd Deteccion-temprana-de-asteroides-
```

2. **Crear y activar un entorno virtual:**
```bash
python -m venv .venv
# En Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# En Linux / macOS:
source .venv/bin/activate
```

3. **Instalar dependencias:**
```bash
pip install numpy pandas scikit-learn imbalanced-learn tensorflow
```

4. **Ejecutar el pipeline de preprocesamiento y entrenamiento:**
```bash
python preprocess.py
python train_model.py
```

5. **Visualizar resultados:**
   Abrir `asteroides.html` en el navegador (preferiblemente mediante un servidor local, por ejemplo `python -m http.server`).

## Autor

**Luis Gonzalo Ordoñez Yaguana** — Ciencia de Datos e IA (UNACH) | [LinkedIn](https://www.linkedin.com/in/luisordonez25) | [GitHub](https://github.com/Ordones18)
