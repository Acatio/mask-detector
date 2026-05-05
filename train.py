import os
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Importamos nuestra fábrica de datos
from src.data.dataset_loader import DatasetLoader

def main():
    print("--- Iniciando Fase de Entrenamiento ---")

    # 1. Cargar y procesar los datos
    loader = DatasetLoader(dataset_path="dataset", target_size=(224, 224))
    X, y = loader.load_data()

    # 2. Preparar las etiquetas (One-Hot Encoding)
    # Convierte el [0, 1, 2] en vectores matemáticos: [1,0,0], [0,1,0], [0,0,1]
    y = to_categorical(y, num_classes=3)

    # 3. Dividir el dataset (80% para estudiar, 20% para el examen final)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    print("[INFO] Construyendo la arquitectura del modelo (MobileNetV2)...")

    # 4. Cargar el modelo base (MobileNetV2 sin su "cabeza" original)
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_tensor=Input(shape=(224, 224, 3)))

    # 5. Construir nuestra propia "cabeza" (El clasificador de cubrebocas)
    head_model = base_model.output
    head_model = AveragePooling2D(pool_size=(7, 7))(head_model)
    head_model = Flatten(name="flatten")(head_model)
    head_model = Dense(128, activation="relu")(head_model)
    head_model = Dropout(0.5)(head_model) # Evita que el modelo se memorice las fotos (Overfitting)
    head_model = Dense(3, activation="softmax")(head_model) # 3 neuronas de salida para nuestras 3 clases

    # 6. Unir el cuerpo de MobileNetV2 con nuestra nueva cabeza
    model = Model(inputs=base_model.input, outputs=head_model)

    # 7. Congelar el cuerpo base (Solo queremos entrenar la cabeza)
    for layer in base_model.layers:
        layer.trainable = False

    # 8. Compilar el modelo
    print("[INFO] Compilando el modelo...")
    opt = Adam(learning_rate=1e-4)
    model.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])

    # 9. ¡Entrenar! (Hacer que estudie)
    print("[INFO] Entrenando la Red Neuronal...")
    # Epochs = Cuántas veces va a leer el libro completo
    # Batch Size = Cuántas fotos procesa al mismo tiempo antes de actualizarse
    H = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=15,
        batch_size=32
    )

    # 10. Guardar el cerebro entrenado
    print("[INFO] Guardando el modelo entrenado...")
    os.makedirs("src/models/weights", exist_ok=True)
    model.save("src/models/weights/mask_detector.h5")
    
    print("--- ¡Entrenamiento Finalizado! ---")

if __name__ == "__main__":
    main()