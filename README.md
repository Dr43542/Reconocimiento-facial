SecureFace Pro: Sistema Biométrico con Anti-Spoofing & Cifrado AES

SecureFace Pro es una solución avanzada de reconocimiento facial desarrollada en Python. A diferencia de los sistemas básicos, este proyecto integra múltiples capas de seguridad, incluyendo detección de vida (Liveness Detection), protección contra ataques de presentación (fotos o videos) y almacenamiento de datos mediante criptografía de grado militar.
🚀 Características Principales

    Reconocimiento Facial de Alta Precisión: Basado en el modelo HOG (Histogram of Oriented Gradients) y dlib.

    Detección de Vida Proactiva (Liveness):

        Análisis de Parpadeo: Cálculo del EAR (Eye Aspect Ratio) para asegurar la presencia física.

        Micro-movimientos: Detección de movimientos naturales involuntarios.

        Seguimiento de Cabeza: Validación de profundidad mediante rotación leve.

    Mecanismos Anti-Spoofing:

        Análisis de Textura: Uso de varianza Laplaciana para detectar texturas de pantallas o papel (baja varianza).

        Flujo Óptico (Farneback): Análisis de movimiento 2D vs 3D.

        Análisis de Bordes (Sobel): Detección de bordes artificiales comunes en fotos.

    Seguridad y Privacidad:

        Cifrado AES-256 GCM: Los metadatos de los usuarios y las firmas faciales se almacenan cifrados.

        Derivación de Claves PBKDF2: Protección de la clave maestra mediante hashing robusto con salts aleatorios.

    Panel Administrativo: Interfaz para gestionar, editar y eliminar registros bajo autenticación de administrador.
