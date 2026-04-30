# Sistema de detección de uso de cubrebocas en tiempo real

## Descripción del proyecto

Este sistema es una aplicación de visión por computadora desarrollada en Python que permite detectar en tiempo real si una persona está utilizando cubrebocas de manera correcta, incorrecta o si no lo está utilizando.

El sistema utiliza la cámara web para capturar video en vivo y clasifica cada rostro detectado en una de tres categorías:

- bien_colocado  
- mal_colocado  
- ausente  

---

## Objetivo

Desarrollar un modelo de aprendizaje profundo capaz de analizar imágenes en tiempo real y clasificar el uso de cubrebocas en personas mediante una cámara web.

---

## Alcance del sistema

El sistema permite:

- Capturar video en tiempo real desde una cámara web  
- Detectar rostros dentro de cada frame  
- Extraer la región facial  
- Clasificar el uso de cubrebocas en tres categorías  
- Mostrar el resultado directamente en pantalla  

---

## Limitaciones

El sistema no incluye:

- Reconocimiento de identidad de personas  
- Almacenamiento de historial o registros  
- Control de acceso o seguridad física  
- Uso de múltiples cámaras  
- Procesamiento en dispositivos móviles  

---

## Requisitos funcionales

- Captura de video en tiempo real  
- Detección de rostros en imágenes  
- Clasificación en tres clases  
- Visualización de resultados en pantalla  
- Procesamiento continuo de frames  

---

## Requisitos no funcionales

- Ejecución en PC de gama media  
- Uso de modelo ligero basado en redes convolucionales  
- Procesamiento en tiempo cercano a tiempo real  
- Compatibilidad con cámaras web estándar  

---

## Tecnologías utilizadas

- Python  
- TensorFlow / Keras  
- OpenCV  
- NumPy  
- scikit-learn  

---

## Flujo del sistema

Cámara web → Captura de frame → Detección de rostro → Preprocesamiento → Modelo de clasificación → Resultado en pantalla  

---

## Nota

El sistema está diseñado como un prototipo académico basado en aprendizaje profundo y visión por computadora, utilizando transferencia de aprendizaje para optimizar el rendimiento en hardware de gama media.