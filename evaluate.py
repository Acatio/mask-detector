import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split

# Importar tu cargador de datos
from src.data.dataset_loader import DatasetLoader

def main():
    print("--- Evaluador de Modelo ---")
    
    # 1. Cargar las mismas imágenes
    loader = DatasetLoader(dataset_path="dataset", target_size=(224, 224))
    X, y = loader.load_data()
    
    # 2. Separar exactamente el mismo 20% de prueba (usando random_state=42)
    # No necesitamos X_train ni y_train, solo queremos los de prueba (_test)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    print(f"\n[INFO] Evaluando sobre {len(X_test)} imágenes que el modelo NUNCA ha visto.")

    # 3. Cargar el modelo entrenado
    model = load_model("src/models/weights/mask_detector.h5")
    
    # 4. Hacer predicciones
    predicciones = model.predict(X_test)
    # Convertir probabilidades a la clase ganadora (0, 1 o 2)
    y_pred_classes = np.argmax(predicciones, axis=1)

    # 5. Generar Reportes Matemáticos
    etiquetas = ["ausente", "bien_colocado", "mal_colocado"]
    
    print("\n" + "="*40)
    print("MÉTRICAS DE RENDIMIENTO (Classification Report)")
    print("="*40)
    print(classification_report(y_test, y_pred_classes, target_names=etiquetas))

    print("\n" + "="*40)
    print("MATRIZ DE CONFUSIÓN (Errores)")
    print("="*40)
    print(confusion_matrix(y_test, y_pred_classes))

if __name__ == "__main__":
    main()