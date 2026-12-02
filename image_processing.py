import cv2
import numpy as np
from PIL import Image
from pathlib import Path


def shades_of_gray(img_rgb: np.ndarray, p: int = 6) -> np.ndarray:
    """
    Aplica el algoritmo Shades of Gray para normalización e invariancia de iluminación.

    Parámetros:
        img_rgb: Imagen de entrada en formato RGB (NumPy uint8).
        p: Norma Minkowski (p=6 es el valor estándar recomendado en la literatura).
    """
    img_float = img_rgb.astype(np.float32)

    # 1. Calcular la norma Minkowski Lp para cada canal (R, G, B)
    minkowski_norm = np.power(np.mean(np.power(img_float, p), axis=(0, 1)), 1.0 / p)

    # 2. Normalizar el vector de iluminación estimado
    norm_factor = np.sqrt(np.sum(minkowski_norm ** 2))
    if norm_factor == 0:
        return img_rgb

    minkowski_norm = minkowski_norm / norm_factor

    # 3. Escalar canales hacia el punto de gris neutro (1/sqrt(3))
    estimated_illumination = minkowski_norm * np.sqrt(3)

    # Prevenir división por cero si un canal es muy oscuro
    estimated_illumination[estimated_illumination == 0] = 1.0

    # 4. Ajustar los canales de la imagen
    output = img_float / estimated_illumination
    output = np.clip(output, 0, 255).astype(np.uint8)

    return output


def _dull_razor_with_mask(
    img_rgb: np.ndarray,
    filter_size: int = 9,
    threshold: int = 18,
    inpaint_radius: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Ejecuta DullRazor y devuelve la imagen limpia junto con la máscara binaria de vello."""
    # 1. Convertir a escala de grises para detectar estructuras lineales oscuras
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 2. Transformación Black Hat morfológica (resalta elementos oscuros sobre fondos claros)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (filter_size, filter_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # 3. Umbralización para generar la máscara binaria del vello
    _, hair_mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)

    # 4. Inpainting para rellenar los píxeles del vello usando los píxeles circundantes
    cleaned_img = cv2.inpaint(img_rgb, hair_mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)
    return cleaned_img, hair_mask


def dull_razor(img_rgb: np.ndarray, filter_size: int = 9, threshold: int = 18, inpaint_radius: int = 3) -> np.ndarray:
    """
    Aplica el algoritmo DullRazor para detectar y remover vello en imágenes dermatoscópicas.

    Parámetros:
        img_rgb: Imagen de entrada en formato RGB (NumPy uint8).
        filter_size: Tamaño del kernel morfológico (debe ser impar). Aumentar si el vello es grueso.
        threshold: Umbral para aislar la máscara del vello (valores típicos entre 8 y 15).
        inpaint_radius: Radio de reconstrucción/difuminado para el inpainting.
    """
    cleaned_img, _ = _dull_razor_with_mask(
        img_rgb,
        filter_size=filter_size,
        threshold=threshold,
        inpaint_radius=inpaint_radius,
    )
    return cleaned_img


def process_rgb_pipeline(
    rgb_img: np.ndarray,
    p: int = 6,
    filter_size: int = 9,
    threshold: int = 12,
    inpaint_radius: int = 3,
) -> tuple[np.ndarray, dict]:
    """
    Ejecuta el pipeline completo del notebook (Shades of Gray + DullRazor) sobre un array RGB
    y devuelve la imagen procesada junto con métricas resumidas.
    """
    # Paso 1: Balance de iluminación (Shades of Gray)
    balanced_img = shades_of_gray(rgb_img, p=p)

    # Paso 2: Remoción de vello (DullRazor)
    cleaned_img, hair_mask = _dull_razor_with_mask(
        balanced_img,
        filter_size=filter_size,
        threshold=threshold,
        inpaint_radius=inpaint_radius,
    )
    hair_pct = float(np.count_nonzero(hair_mask)) / float(hair_mask.size) * 100.0
    meta = {
        "shades_of_gray_p": p,
        "dull_razor_kernel": filter_size,
        "dull_razor_threshold": threshold,
        "hair_removed_pct": round(hair_pct, 2),
    }
    return cleaned_img, meta


def preprocess_pil_image(
    img: Image.Image,
    p: int = 6,
    filter_size: int = 9,
    threshold: int = 12,
    inpaint_radius: int = 3,
) -> tuple[Image.Image, dict]:
    """Aplica Shades of Gray + DullRazor a un PIL.Image en memoria y devuelve (PIL.Image, meta)."""
    rgb_img = np.asarray(img.convert("RGB"), dtype=np.uint8)
    cleaned_img, meta = process_rgb_pipeline(
        rgb_img,
        p=p,
        filter_size=filter_size,
        threshold=threshold,
        inpaint_radius=inpaint_radius,
    )
    return Image.fromarray(cleaned_img), meta


def preprocess_dermatoscopy_image(image_path: str) -> Image.Image:
    """
    Pipeline unificado que lee la imagen, aplica Shades of Gray + DullRazor
    y la devuelve como un objeto PIL Image listo para PyTorch.
    """
    bgr_img = cv2.imread(str(image_path))
    if bgr_img is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen en: {image_path}")

    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    cleaned_img, _ = process_rgb_pipeline(rgb_img, p=6, filter_size=9, threshold=12)
    return Image.fromarray(cleaned_img)


def process_dataset(dataset_path: str = "release_v0/images/", output_path: str = "release_v0/processed_images/") -> None:
    """Procesa en lote las imágenes del dataset siguiendo el flujo del notebook."""
    directories = [f.name for f in Path(dataset_path).iterdir() if f.is_dir()]
    for directory in directories:
        Path(output_path + directory).mkdir(parents=True, exist_ok=True)

    for directory in directories:
        subdirectory_path = Path(dataset_path + directory + "/")
        print(directory)
        for item in subdirectory_path.iterdir():
            img_path = item.absolute()
            processed_img = preprocess_dermatoscopy_image(str(img_path))
            processed_img.save(output_path + directory + "/" + item.name)


if __name__ == "__main__":
    process_dataset()
